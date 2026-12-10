"""Mininet backend logic against a fake runner: verifies commands, routing, parsing. NOT kernel behaviour
(for that run `python -m netsage selftest --backend mininet` on a machine with Mininet)."""
import json

from netsage.mininet_backend import MininetBackend
from netsage.models import Fault
from netsage.netplan import NetPlan
from netsage.parsers import netem_cmd, parse_iface, parse_ping, parse_ttl_probe
from netsage.topology import Topology

PING_OK = """PING 10.255.0.4 (10.255.0.4) from 10.255.0.1 : 56(84) bytes of data.
64 bytes from 10.255.0.4: icmp_seq=1 ttl=60 time=22.3 ms

--- 10.255.0.4 ping statistics ---
20 packets transmitted, 19 received, 5% packet loss, time 1010ms
rtt min/avg/max/mdev = 21.8/22.4/23.1/0.3 ms
"""
PING_DEAD = """--- 10.255.0.4 ping statistics ---
20 packets transmitted, 0 received, +20 errors, 100% packet loss, time 19ms
"""


class FakeRunner:
    def __init__(self, topo):
        self.plan, self.log, self.down, self.tx, self.drops = NetPlan(topo), [], set(), 0, 0
        self.ping_out, self.ttl_out = PING_OK, {}

    def cmd(self, node, command):
        self.log.append((node, command))
        if command.startswith("ip -j -s link show dev"):
            iface = command.split("dev ")[1].split(";")[0]
            self.tx += 1_000_000
            flags = ["BROADCAST", "MULTICAST"] + ([] if iface in self.down else ["UP", "LOWER_UP"])
            return (json.dumps([{"ifname": iface, "flags": flags, "stats64": {"tx": {"bytes": self.tx}}}])
                    + f"\n---\nqdisc netem 8001: root refcnt 2\n Sent 1 bytes 1 pkt (dropped {self.drops}, overlimits 0)\n")
        if "iperf" in command:
            return "[1] 4242\n4242\n"
        if command.startswith("ping -c 1 -t "):
            return self.ttl_out.get(int(command.split("-t ")[1].split()[0]), "")
        if command.startswith("ping"):
            return self.ping_out
        return ""

    def run_parallel(self, jobs):
        self.log.extend(jobs)
        return [self.ping_out] * len(jobs)

    def cmds(self, node=None, contains=""):
        return [c for n, c in self.log if (node is None or n == node) and contains in c]


def make():
    topo = Topology.default()
    r = FakeRunner(topo)
    b = MininetBackend(r, topo, interval_s=0.0)
    b.configure()
    return b, r, b.plan


# ---------------- pure logic ----------------
def test_parsers():
    p = parse_ping(PING_OK)
    assert (p["sent"], p["received"], p["loss_pct"], p["rtt_ms"]) == (20, 19, 5.0, 22.4)
    d = parse_ping(PING_DEAD)
    assert d["received"] == 0 and d["loss_pct"] == 100.0 and d["rtt_ms"] is None
    assert parse_ping("connect: Network is unreachable")["loss_pct"] == 100.0
    ips = {"10.0.1.2": "s1", "10.0.2.1": "s2"}
    assert parse_ttl_probe("From 10.0.1.2 icmp_seq=1 Time to live exceeded", ips) == {"kind": "ttl_exceeded", "node": "s1"}
    assert parse_ttl_probe("From 10.0.2.1 (10.0.2.1) icmp_seq=1 Time to live exceeded", ips)["node"] == "s2"
    assert parse_ttl_probe("From 10.0.2.1 icmp_seq=1 Destination Net Unreachable", ips)["kind"] == "unreachable"
    assert parse_ttl_probe("", ips)["kind"] == "none"
    assert parse_ttl_probe(PING_OK, ips)["kind"] == "reply"


def test_iface_parser_and_netem():
    out = json.dumps([{"flags": ["UP", "LOWER_UP"], "stats64": {"tx": {"bytes": 5000}}}]) + \
          "\n---\nqdisc netem 8001: root\n Sent 1 bytes 1 pkt (dropped 7, overlimits 0 requeues 0)\n"
    assert parse_iface(out) == {"up": True, "tx_bytes": 5000, "drops": 7}
    peer_down = json.dumps([{"flags": ["UP", "NO-CARRIER"], "stats64": {"tx": {"bytes": 1}}}]) + "\n---\n"
    assert parse_iface(peer_down)["up"] is False
    assert netem_cmd("s2-s3", 84.0, loss_pct=20) == "tc qdisc replace dev s2-s3 root netem delay 84.0ms 0.2ms loss 20%"
    assert "rate 100mbit limit 250" in netem_cmd("x", 3, rate_mbit=100, limit=250)


def test_netplan_addressing_and_fib():
    topo = Topology.default()
    plan = NetPlan(topo)
    ips = list(plan.loopback.values()) + list(plan.link_ip.values())
    assert len(ips) == len(set(ips)), "duplicate IP in plan"
    assert all(len(i) <= 15 for i in plan.iface.values())
    fib = plan.compute_fib()
    for s in topo.nodes:
        for d in topo.nodes:
            if s != d:
                assert NetPlan.walk(fib, s, d) == topo.shortest_path(s, d), (s, d)
    assert plan.ip_to_node[plan.link_ip[("s2", "s3")]] == "s2"


# ---------------- backend command generation ----------------
def test_configure_installs_static_routes():
    b, r, plan = make()
    want = (f"ip route replace {plan.loopback['h4']}/32 via {plan.link_ip[('s3', 's2')]} dev {plan.iface[('s2', 's3')]}")
    assert any(want in c for c in r.cmds("s2")), "s2 must route to h4 via s3"
    assert r.cmds("s1", "ip_forward=1") and r.cmds("h1", "ip addr add 10.255.0.")
    assert b.route("h1", "h4") == ["h1", "s1", "s2", "s3", "h4"]


def test_link_down_and_restore():
    b, r, plan = make()
    b.inject(Fault("link_down", "s2-s3"))
    assert r.cmds("s2", "ip link set dev s2-s3 down") and r.cmds("s3", "ip link set dev s3-s2 down")
    n = len(r.log)
    assert b.apply_action({"type": "restore_link", "target": "s2-s3"})["ok"]
    after = [c for _, c in r.log[n:]]
    assert any("ip link set dev s2-s3 up" in c for c in after) and any("ip route replace" in c for c in after)
    assert not b.faults


def test_blackhole_and_restart():
    b, r, _ = make()
    b.inject(Fault("blackhole", "s3"))
    assert r.cmds("s3", "iptables -I FORWARD 1 -j DROP")
    n = len(r.log)
    b.apply_action({"type": "restart_node", "target": "s3"})
    assert any("iptables -F FORWARD" in c for _, c in r.log[n:]) and not b.faults


def test_loss_applies_to_one_end_only_and_latency_to_both():
    b, r, _ = make()
    b.inject(Fault("packet_loss", "s1-s2"))
    assert len(r.cmds(None, "loss 20%")) == 1
    b.inject(Fault("high_latency", "s2-s3"))
    assert r.cmds("s2", "dev s2-s3 root netem delay 84.0ms") and r.cmds("s3", "dev s3-s2 root netem delay 84.0ms")


def test_congestion_floods_and_rollback_kills_flood():
    b, r, plan = make()
    b.inject(Fault("congestion", "h3-s2"))
    assert r.cmds(None, "iperf -u -s") and r.cmds(None, "iperf -u -c") and "h3-s2" in b._bg
    assert r.cmds(None, "rate 100mbit")
    b.apply_action({"type": "rollback_config", "target": "h3-s2"})
    assert r.cmds(None, "kill 4242") and "h3-s2" not in b._bg


def test_reroute_logic():
    b, r, _ = make()
    bad = b.apply_action({"type": "reroute_around", "target": "h1-s1"})        # access link: no alternative
    assert not bad["ok"] and b.route("h1", "h4") == ["h1", "s1", "s2", "s3", "h4"]
    assert not b.apply_action({"type": "reroute_around", "target": "s2"})["ok"]  # h3 is single-homed
    good = b.apply_action({"type": "reroute_around", "target": "s2-s3"})
    assert good["ok"] and b.route("h1", "h4") == ["h1", "s1", "s4", "s3", "h4"]
    assert b.route("h1", "h3") == ["h1", "s1", "s2", "h3"]                       # unaffected flows untouched


def test_rejects_invalid_targets():
    b, _, _ = make()
    for bad in (Fault("link_down", "s9-s1"), Fault("blackhole", "h1"), Fault("meltdown", "s1")):
        try:
            b.inject(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    assert not b.apply_action({"type": "restore_link", "target": "nope"})["ok"]


# ---------------- telemetry ----------------
def test_tick_parses_flows_and_links():
    b, r, _ = make()
    flows, links = b.tick()
    assert len(flows) == 5 and flows[0].loss_pct == 5.0 and flows[0].latency_ms == 22.4
    r.ping_out = PING_DEAD
    flows, _ = b.tick()
    assert all(f.latency_ms is None and f.loss_pct == 100.0 for f in flows)
    r.down.add("s2-s3")
    _, links = b.tick()
    ls = {l.link: l for l in links}
    assert ls["s2-s3"].up == 0 and ls["s1-s2"].up == 1
    r.drops = 400                     # counter jump between ticks -> drops/s > 0 on a healthy link
    _, links = b.tick()
    assert any(l.drops_per_s > 0 for l in links)


def test_traceroute_blackhole_semantics():
    b, r, plan = make()
    r.ttl_out = {1: f"From {plan.link_ip[('s1', 'h1')]} icmp_seq=1 Time to live exceeded",
                 2: f"From {plan.link_ip[('s2', 's1')]} icmp_seq=1 Time to live exceeded",
                 3: f"From {plan.link_ip[('s3', 's2')]} icmp_seq=1 Time to live exceeded"}   # hop 4: silence
    tr = b.traceroute("h1", "h4")
    assert [h["node"] for h in tr["hops"]] == ["s1", "s2", "s3", None] and tr["reached"] is False
    r.ttl_out[4] = PING_OK
    tr = b.traceroute("h1", "h4")
    assert tr["reached"] and tr["hops"][-1]["node"] == "h4"


def test_probe_link_pings_the_specific_link_addresses():
    b, r, plan = make()
    out = b.probe_link("s2", "s3")
    cmd = r.cmds("s2", "-I " + plan.link_ip[("s2", "s3")])[-1]
    assert cmd.endswith(plan.link_ip[("s3", "s2")]) and out["reachable"] and out["rtt_ms"] == 22.4
    r.ping_out = PING_DEAD
    assert not b.probe_link("s3", "s2")["reachable"]
    try:
        b.probe_link("h1", "h4")                       # not adjacent
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a non-link")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")
