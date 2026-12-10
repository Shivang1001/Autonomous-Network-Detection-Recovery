"""Mininet backend: the same interface as SimBackend, driving a real Linux network.

Design
  * Every node (hosts AND switches) is a Linux namespace; "switches" s1-s4 are LinuxRouters
    (ip_forward=1) so they can be pinged and traced. Each node has a loopback address used as probe
    source/destination, so probes never depend on which interface address Linux picks.
  * Routing is static and destination-based, installed from NetPlan.compute_fib().
  * Faults:
      link_down     ip link set dev <if> down           (both ends)
      high_latency  tc netem delay (+mag ms)            (both ends, so RTT grows by 2*mag)
      packet_loss   tc netem loss (mag %)               (one end; each probe is lost with p=mag%)
      congestion    netem rate limit + iperf UDP flood across the link
      blackhole     iptables -I FORWARD -j DROP         (drops transit traffic, answers its own)
  * Telemetry: parallel `ping` per flow; `ip -j -s link` + `tc -s qdisc` per interface.

Needs root, Mininet, iproute2 (with -j), iptables, iperf. Run `python -m netsage selftest --backend mininet`
first: it checks every fault type against the real kernel and tells you what to tune.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import time

from .models import LINK_FAULTS, Fault, FlowSample, LinkSample
from .netplan import NetPlan
from .parsers import netem_cmd, parse_iface, parse_ping, parse_ttl_probe
from .sim import DEFAULT_MAGNITUDE
from .topology import Topology, link_id

LINK_MBIT = 100.0          # nominal link capacity used to turn byte counters into utilisation %
FLOOD_MBIT = 120           # UDP flood rate used for the congestion fault
CONGESTION_QUEUE_PKTS = 250


class MininetRunner:
    """Executes commands inside Mininet nodes. Anything with the same two methods works (tests use a fake)."""

    def __init__(self, net):
        self.net = net

    def cmd(self, node: str, command: str) -> str:
        return self.net.get(node).cmd(command)

    def run_parallel(self, jobs: list[tuple[str, str]]) -> list[str]:
        procs = [self.net.get(n).popen(shlex.split(c), stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, universal_newlines=True)
                 for n, c in jobs]
        return [p.communicate()[0] for p in procs]


class MininetBackend:
    name = "mininet"

    def __init__(self, runner, topology: Topology | None = None, interval_s: float = 1.0, probes: int = 20):
        self.runner = runner
        self.topo = topology or Topology.default()
        self.plan = NetPlan(self.topo)
        self.interval_s, self.probes = interval_s, probes
        self.tick_no = 0
        self.faults: list[Fault] = []
        self.fib = self.plan.compute_fib()
        self._avoid_links: set[str] = set()
        self._avoid_nodes: set[str] = set()
        self._prev: dict[tuple[str, str], tuple[float, int, int]] = {}
        self._last_links: dict[str, LinkSample] = {}
        self._bg: dict[str, list[tuple[str, str]]] = {}   # link -> [(node, pid)] flood processes

    # ---- setup / teardown ----------------------------------------------
    def configure(self):
        """One-time setup after the Mininet net has started."""
        lo = self.plan.loopback
        for n in self.topo.nodes:
            self.runner.cmd(n, f"ip link set lo up; ip addr add {lo[n]}/32 dev lo 2>/dev/null; "
                               "sysctl -qw net.ipv4.icmp_ratelimit=0; "
                               "for f in /proc/sys/net/ipv4/conf/*/rp_filter; do echo 0 > $f; done")
            if self.topo.nodes[n] == "switch":
                self.runner.cmd(n, "sysctl -qw net.ipv4.ip_forward=1; iptables -F FORWARD")
        for lid in self.topo.links:
            self._sync_netem(lid)
        self._install_fib()

    def reset(self):
        """Back to a clean, healthy network (called between incidents)."""
        for lid in self.topo.links:
            self._stop_flood(lid)
            for node, iface in self.plan.ends(lid):
                self.runner.cmd(node, f"ip link set dev {iface} up")
        self.faults.clear()
        for lid in self.topo.links:
            self._sync_netem(lid)
        for n in self.topo.switches():
            self.runner.cmd(n, "iptables -F FORWARD")
        self._avoid_links.clear(); self._avoid_nodes.clear()
        self.fib = self.plan.compute_fib()
        self._install_fib()
        self._prev.clear()

    def _install_fib(self):
        per_node: dict[str, list[str]] = {n: [] for n in self.topo.nodes}
        for src, table in self.fib.items():
            for dst, nh in table.items():
                per_node[src].append(f"ip route replace {self.plan.loopback[dst]}/32 via "
                                     f"{self.plan.link_ip[(nh, src)]} dev {self.plan.iface[(src, nh)]}")
        for n, cmds in per_node.items():
            if cmds:
                self.runner.cmd(n, "; ".join(cmds))

    # ---- routing -------------------------------------------------------
    def route(self, src: str, dst: str):
        for n in (src, dst):
            if n not in self.topo.nodes:
                raise ValueError(f"unknown node '{n}'")
        return NetPlan.walk(self.fib, src, dst)

    def routes(self):
        return {f: self.route(*f) for f in self.topo.flows}

    # ---- faults --------------------------------------------------------
    @staticmethod
    def _mag(f: Fault) -> float:
        return f.magnitude or DEFAULT_MAGNITUDE.get(f.kind, 0.0)

    def _link_faults(self, lid):
        return [f for f in self.faults if f.kind in LINK_FAULTS and f.target == lid]

    def _sync_netem(self, lid: str):
        """(Re)build the qdisc on both ends of a link from base latency + active faults."""
        base, faults = self.topo.links[lid].latency_ms, self._link_faults(lid)
        for idx, (node, iface) in enumerate(self.plan.ends(lid)):
            delay, loss, rate, limit = base, 0.0, None, None
            for f in faults:
                if f.kind == "high_latency":
                    delay += self._mag(f)
                elif f.kind == "packet_loss" and idx == 0:
                    loss = self._mag(f)
                elif f.kind == "congestion" and idx == 0:
                    rate, limit = LINK_MBIT, CONGESTION_QUEUE_PKTS
            self.runner.cmd(node, netem_cmd(iface, delay, 0.2, loss, rate, limit))
        want_flood = any(f.kind == "congestion" for f in faults)
        if want_flood and lid not in self._bg:
            self._start_flood(lid)
        elif not want_flood:
            self._stop_flood(lid)

    def _start_flood(self, lid: str):
        (a, _), (b, _) = self.plan.ends(lid)
        ip_b = self.plan.link_ip[(b, a)]
        pids = []
        for node, cmd in ((b, f"nohup iperf -u -s -B {ip_b} >/dev/null 2>&1 & echo $!"),
                           (a, f"nohup iperf -u -c {ip_b} -b {FLOOD_MBIT}M -t 86400 >/dev/null 2>&1 & echo $!")):
            found = re.findall(r"^\d+$", self.runner.cmd(node, cmd), re.M)
            if found:
                pids.append((node, found[-1]))
        self._bg[lid] = pids

    def _stop_flood(self, lid: str):
        for node, pid in self._bg.pop(lid, []):
            self.runner.cmd(node, f"kill {pid} 2>/dev/null")

    def inject(self, fault: Fault):
        if fault.kind in LINK_FAULTS:
            if fault.target not in self.topo.links:
                raise ValueError(f"unknown link '{fault.target}'")
        elif fault.kind == "blackhole":
            if fault.target not in self.topo.switches():
                raise ValueError(f"unknown switch '{fault.target}'")
        else:
            raise ValueError(f"unknown fault kind '{fault.kind}'")
        self.faults.append(fault)
        if fault.kind == "link_down":
            for node, iface in self.plan.ends(fault.target):
                self.runner.cmd(node, f"ip link set dev {iface} down")
        elif fault.kind == "blackhole":
            self.runner.cmd(fault.target, "iptables -I FORWARD 1 -j DROP")
        else:
            self._sync_netem(fault.target)

    # ---- telemetry -----------------------------------------------------
    def tick(self):
        t0 = time.monotonic()
        self.tick_no += 1
        lo = self.plan.loopback
        jobs = [(s, f"ping -c {self.probes} -i 0.05 -W 1 -w 4 -n -I {lo[s]} {lo[d]}") for s, d in self.topo.flows]
        flows = []
        for (s, d), out in zip(self.topo.flows, self.runner.run_parallel(jobs)):
            p = parse_ping(out)
            flows.append(FlowSample(self.tick_no, s, d, p["rtt_ms"] if p["received"] else None, p["loss_pct"]))
        links = self._poll_links()
        time.sleep(max(0.0, self.interval_s - (time.monotonic() - t0)))
        return flows, links

    def _poll_links(self) -> list[LinkSample]:
        now, out = time.monotonic(), []
        for lid in self.topo.links:
            ups, utils, drops = [], [0.0], 0.0
            for node, iface in self.plan.ends(lid):
                st = parse_iface(self.runner.cmd(
                    node, f"ip -j -s link show dev {iface}; echo ---; tc -s qdisc show dev {iface}"))
                ups.append(st["up"])
                prev = self._prev.get((node, iface))
                if prev:
                    dt = max(now - prev[0], 1e-3)
                    utils.append(max(0, st["tx_bytes"] - prev[1]) * 8 / (dt * LINK_MBIT * 1e6) * 100)
                    drops += max(0, st["drops"] - prev[2]) / dt
                self._prev[(node, iface)] = (now, st["tx_bytes"], st["drops"])
            up = int(all(ups))
            out.append(LinkSample(self.tick_no, lid, up, round(min(max(utils), 100.0) if up else 0.0, 1),
                                  round(drops if up else 0.0, 1)))
        self._last_links = {l.link: l for l in out}
        return out

    # ---- tools exposed to the investigator -----------------------------
    def ping(self, src: str, dst: str, count: int = 10) -> dict:
        self.route(src, dst)  # validates names
        lo = self.plan.loopback
        p = parse_ping(self.runner.cmd(src, f"ping -c {count} -i 0.1 -W 1 -w 4 -n -I {lo[src]} {lo[dst]}"))
        ok = p["received"] > 0
        return {"reachable": ok, "rtt_ms": round(p["rtt_ms"], 1) if ok and p["rtt_ms"] is not None else None,
                "loss_pct": p["loss_pct"]}

    def probe_link(self, a: str, b: str, count: int = 10) -> dict:
        """Probe ONE specific link: ping b's address on that link from a's address on it (direct, connected route)."""
        lid = link_id(a, b)
        if lid not in self.topo.links:
            raise ValueError(f"no link between '{a}' and '{b}'")
        ia, ib = self.plan.link_ip[(a, b)], self.plan.link_ip[(b, a)]
        p = parse_ping(self.runner.cmd(a, f"ping -c {count} -i 0.1 -W 1 -w 4 -n -I {ia} {ib}"))
        ok = p["received"] > 0
        return {"reachable": ok, "rtt_ms": round(p["rtt_ms"], 1) if ok and p["rtt_ms"] is not None else None,
                "loss_pct": p["loss_pct"]}

    def traceroute(self, src: str, dst: str) -> dict:
        path = self.route(src, dst) or [src]
        lo, hops = self.plan.loopback, []
        for ttl in range(1, max(len(path), 2)):
            r = parse_ttl_probe(self.runner.cmd(
                src, f"ping -c 1 -t {ttl} -W 1 -n -I {lo[src]} {lo[dst]}"), self.plan.ip_to_node)
            if r["kind"] == "ttl_exceeded" and r["node"]:
                hops.append({"hop": ttl, "node": r["node"], "rtt_ms": None})
            elif r["kind"] == "reply":
                hops.append({"hop": ttl, "node": dst, "rtt_ms": None})
                return {"hops": hops, "reached": True}
            else:   # silence or 'unreachable' from the router adjacent to the break
                hops.append({"hop": ttl, "node": None, "rtt_ms": None})
                return {"hops": hops, "reached": False}
        return {"hops": hops, "reached": False}

    def link_stats(self, lid: str) -> dict:
        if lid not in self.topo.links:
            raise ValueError(f"unknown link '{lid}'")
        s = self._last_links.get(lid)
        if s is None:
            return {"link": lid, "note": "no samples yet"}
        return {"link": lid, "up": s.up, "util_pct": s.util_pct, "drops_per_s": s.drops_per_s}

    # ---- remediation ---------------------------------------------------
    def apply_action(self, action: dict) -> dict:
        t, tgt = action.get("type"), action.get("target")
        if t == "restore_link" and tgt in self.topo.links:
            self.faults = [f for f in self.faults if not (f.kind == "link_down" and f.target == tgt)]
            for node, iface in self.plan.ends(tgt):
                self.runner.cmd(node, f"ip link set dev {iface} up")
            self._install_fib()      # Linux drops static routes when an interface goes down
        elif t == "rollback_config" and tgt in self.topo.links:
            self.faults = [f for f in self.faults
                           if not (f.kind in ("high_latency", "packet_loss", "congestion") and f.target == tgt)]
            self._sync_netem(tgt)
        elif t == "restart_node" and tgt in self.topo.switches():
            self.faults = [f for f in self.faults if not (f.kind == "blackhole" and f.target == tgt)]
            self.runner.cmd(tgt, "iptables -F FORWARD")
        elif t == "reroute_around":
            return self._reroute_around(tgt)
        else:
            return {"ok": False, "detail": f"invalid action {t} on '{tgt}'"}
        return {"ok": True, "detail": f"{t} executed on {tgt}"}

    def _reroute_around(self, tgt: str) -> dict:
        links, nodes = set(self._avoid_links), set(self._avoid_nodes)
        if tgt in self.topo.links:
            links.add(tgt)
        elif tgt in self.topo.switches():
            nodes.add(tgt)
        else:
            return {"ok": False, "detail": f"invalid target '{tgt}'"}
        alt = self.plan.compute_fib(frozenset(links), frozenset(nodes))
        for (s, d), path in self.routes().items():
            if path and (tgt in self.topo.path_links(path) or tgt in path[1:-1]) and NetPlan.walk(alt, s, d) is None:
                return {"ok": False, "detail": f"no alternate path for {s}>{d}"}
        for src, table in alt.items():          # unreachable destinations keep their old entry
            self.fib[src].update(table)
        self._avoid_links, self._avoid_nodes = links, nodes
        self._install_fib()
        return {"ok": True, "detail": f"rerouted around {tgt}"}


def build_net(topo: Topology, plan: NetPlan):
    from mininet.net import Mininet
    from mininet.node import Node

    class LinuxRouter(Node):
        def config(self, **params):
            r = super().config(**params)
            self.cmd("sysctl -qw net.ipv4.ip_forward=1")
            return r

        def terminate(self):
            self.cmd("sysctl -qw net.ipv4.ip_forward=0")
            super().terminate()

    net = Mininet(controller=None)
    for n, kind in topo.nodes.items():
        if kind == "switch":
            net.addHost(n, cls=LinuxRouter, ip=None)
        else:
            net.addHost(n, ip=None)
    for lid in sorted(topo.links):
        l = topo.links[lid]
        net.addLink(l.a, l.b, intfName1=plan.iface[(l.a, l.b)], intfName2=plan.iface[(l.b, l.a)],
                    params1={"ip": f"{plan.link_ip[(l.a, l.b)]}/24"},
                    params2={"ip": f"{plan.link_ip[(l.b, l.a)]}/24"})
    net.start()
    return net


class MininetSession:
    """Context-manager style lifecycle: start() builds + configures the network, stop() tears it down."""

    def __init__(self, topo: Topology | None = None, interval_s: float = 1.0):
        self.topo, self.interval_s, self.net = topo or Topology.default(), interval_s, None

    def start(self) -> MininetBackend:
        try:
            import mininet  # noqa: F401
        except ImportError as e:
            raise RuntimeError("Mininet is not installed (sudo apt install mininet iperf traceroute)") from e
        if os.geteuid() != 0:
            raise RuntimeError("Mininet needs root: run with sudo (use `sudo -E env PATH=$PATH python3 -m netsage ...`)")
        from mininet.log import setLogLevel
        setLogLevel("warning")
        plan = NetPlan(self.topo)
        self.net = build_net(self.topo, plan)
        backend = MininetBackend(MininetRunner(self.net), self.topo, self.interval_s)
        backend.configure()
        return backend

    def stop(self):
        if self.net is not None:
            self.net.stop()
            self.net = None
