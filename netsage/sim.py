"""Pure-Python network simulator implementing the NetSage backend interface.

Backend interface (a Mininet backend would implement the same methods):
    topo, tick_no, tick() -> (flow_samples, link_samples), inject(fault),
    route(src,dst), routes(), ping(), traceroute(), link_stats(), apply_action()

Semantics worth knowing (also documented in runbooks/):
  * link_down      : link state goes down, every flow crossing it is lost.
  * packet_loss    : netem-style loss on a link; interface drop counter rises.
  * high_latency   : netem-style delay on a link; NO interface counter changes.
  * congestion     : delay + mild loss, utilisation ~95%, interface drops rise.
  * blackhole      : a switch silently drops TRANSIT traffic, but still answers
                     probes addressed to itself. Links and counters look healthy.
"""
from __future__ import annotations

import random

from .models import LINK_FAULTS, Fault, FlowSample, LinkSample
from .topology import Topology, link_id

DEFAULT_MAGNITUDE = {"high_latency": 80.0, "packet_loss": 20.0, "congestion": 40.0}
PROBES = 20


class SimBackend:
    name = "sim"

    def __init__(self, topology: Topology | None = None, seed: int = 0):
        self.topo = topology or Topology.default()
        self.rng = random.Random(seed)
        self.tick_no = 0
        self.faults: list[Fault] = []
        self.overrides: dict[tuple[str, str], list[str]] = {}
        self._util = {lid: self.rng.uniform(8, 30) for lid in self.topo.links}
        self._last_links: dict[str, LinkSample] = {}

    def reset(self):
        """Remove all faults and route overrides (parity with persistent backends)."""
        self.faults.clear()
        self.overrides.clear()

    # ---- routing -------------------------------------------------------
    def _check_node(self, n: str):
        if n not in self.topo.nodes:
            raise ValueError(f"unknown node '{n}'")

    def route(self, src: str, dst: str):
        self._check_node(src); self._check_node(dst)
        if (src, dst) in self.overrides:
            return list(self.overrides[(src, dst)])
        return self.topo.shortest_path(src, dst)

    def routes(self) -> dict[tuple[str, str], list[str]]:
        return {f: self.route(*f) for f in self.topo.flows}

    # ---- faults --------------------------------------------------------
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

    def _link_faults(self, lid):
        return [f for f in self.faults if f.kind in LINK_FAULTS and f.target == lid]

    def _blackholed(self, node):
        return any(f.kind == "blackhole" and f.target == node for f in self.faults)

    @staticmethod
    def _mag(f: Fault) -> float:
        return f.magnitude or DEFAULT_MAGNITUDE.get(f.kind, 0.0)

    # ---- probing -------------------------------------------------------
    def _probe(self, path, n: int = PROBES) -> dict:
        """Send n probes along `path`. Intermediate nodes are transit; endpoints are not."""
        loss, extra, base = 0.0, 0.0, 0.0
        dead = {"rtt_ms": None, "loss_pct": 100.0}
        for a, b in zip(path, path[1:]):
            lid = link_id(a, b)
            base += self.topo.links[lid].latency_ms * self.rng.uniform(0.92, 1.08)
            for f in self._link_faults(lid):
                if f.kind == "link_down":
                    return dead
                if f.kind == "high_latency":
                    extra += self._mag(f) * self.rng.uniform(0.9, 1.1)
                elif f.kind == "packet_loss":
                    loss = 1 - (1 - loss) * (1 - self._mag(f) / 100)
                elif f.kind == "congestion":
                    extra += self._mag(f) * self.rng.uniform(0.5, 1.5)
                    loss = 1 - (1 - loss) * (1 - 0.04)
        for node in path[1:-1]:
            if self._blackholed(node):
                return dead
        lost = sum(self.rng.random() < loss for _ in range(n))
        if lost == n:
            return dead
        rtt = 2 * (base + extra) + self.rng.gauss(0, 0.4)
        return {"rtt_ms": max(rtt, 0.1), "loss_pct": 100.0 * lost / n}

    def tick(self):
        """Advance one polling interval; return (flow_samples, link_samples)."""
        self.tick_no += 1
        flows = []
        for s, d in self.topo.flows:
            r = self._probe(self.route(s, d))
            flows.append(FlowSample(self.tick_no, s, d, r["rtt_ms"], r["loss_pct"]))
        links = []
        for lid in self.topo.links:
            fs = self._link_faults(lid)
            up = 0 if any(f.kind == "link_down" for f in fs) else 1
            util = self._util[lid] * self.rng.uniform(0.9, 1.1)
            drops = max(0.0, self.rng.gauss(0.3, 0.3))
            for f in fs:
                if f.kind == "congestion":
                    util, drops = self.rng.uniform(92, 99), self.rng.uniform(25, 60)
                elif f.kind == "packet_loss":
                    drops = self._mag(f) * self.rng.uniform(0.8, 1.2)
                elif f.kind == "link_down":
                    util, drops = 0.0, 0.0
            links.append(LinkSample(self.tick_no, lid, up, round(util, 1), round(drops, 1)))
        self._last_links = {l.link: l for l in links}
        return flows, links

    # ---- tools exposed to the investigator -----------------------------
    def ping(self, src: str, dst: str, count: int = 10) -> dict:
        path = self.route(src, dst)
        r = self._probe(path, n=count)
        return {"reachable": r["rtt_ms"] is not None,
                "rtt_ms": None if r["rtt_ms"] is None else round(r["rtt_ms"], 1),
                "loss_pct": r["loss_pct"]}

    def probe_link(self, a: str, b: str, count: int = 10) -> dict:
        """Probe ONE specific link end to end (not whatever route a->b would take). Used by the learned policy."""
        if link_id(a, b) not in self.topo.links:
            raise ValueError(f"no link between '{a}' and '{b}'")
        r = self._probe([a, b], n=count)
        return {"reachable": r["rtt_ms"] is not None,
                "rtt_ms": None if r["rtt_ms"] is None else round(r["rtt_ms"], 1),
                "loss_pct": r["loss_pct"]}

    def traceroute(self, src: str, dst: str) -> dict:
        path = self.route(src, dst)
        hops = []
        for i in range(1, len(path)):
            r = self._probe(path[: i + 1], n=3)
            if r["rtt_ms"] is None:
                hops.append({"hop": i, "node": None, "rtt_ms": None})
                return {"hops": hops, "reached": False}
            hops.append({"hop": i, "node": path[i], "rtt_ms": round(r["rtt_ms"], 1)})
        return {"hops": hops, "reached": True}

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
        if t == "restore_link":
            kinds, valid = ("link_down",), tgt in self.topo.links
        elif t == "rollback_config":
            kinds, valid = ("high_latency", "packet_loss", "congestion"), tgt in self.topo.links
        elif t == "restart_node":
            kinds, valid = ("blackhole",), tgt in self.topo.switches()
        elif t == "reroute_around":
            return self._reroute_around(tgt)
        else:
            return {"ok": False, "detail": f"unknown action '{t}'"}
        if not valid:
            return {"ok": False, "detail": f"invalid target '{tgt}' for {t}"}
        self.faults = [f for f in self.faults if not (f.kind in kinds and f.target == tgt)]
        return {"ok": True, "detail": f"{t} executed on {tgt}"}

    def _reroute_around(self, tgt: str) -> dict:
        avoid_links = frozenset([tgt]) if tgt in self.topo.links else frozenset()
        avoid_nodes = frozenset([tgt]) if tgt in self.topo.switches() else frozenset()
        if not avoid_links and not avoid_nodes:
            return {"ok": False, "detail": f"invalid target '{tgt}'"}
        new = {}
        for (s, d), path in self.routes().items():
            crosses = tgt in self.topo.path_links(path) or tgt in path[1:-1]
            if crosses:
                alt = self.topo.shortest_path(s, d, avoid_links, avoid_nodes)
                if alt is None:
                    return {"ok": False, "detail": f"no alternate path for {s}>{d}"}
                new[(s, d)] = alt
        self.overrides.update(new)
        return {"ok": True, "detail": f"rerouted {len(new)} flow(s) around {tgt}"}
