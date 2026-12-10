"""Investigation environment built on the NetSage simulator, scorer and detector.

An episode = one random topology + one injected fault, already detected and scored. The agent then chooses
actions until it submits a root cause:
    probe(link)  -> noisy 'bad' / 'ok' observation from the simulator (cost per probe)
    submit(c)    -> terminal; correct iff c is the injected component
The ground truth is only read by the evaluator, never by a policy.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from ..detector import Detector
from ..models import FAULT_KINDS, Fault
from ..rca import rank_candidates
from ..sim import SimBackend
from .topogen import random_topology

HINTS = ("link_down", "high_latency", "packet_loss", "congestion", "blackhole")
N_FEATURES = 24


@dataclass
class Episode:
    topo: object
    backend: SimBackend
    fault: Fault | None
    cands: list
    failing: set
    routes: dict
    comps: list = field(default_factory=list)       # links (sorted) then switches (sorted)
    is_link: np.ndarray = None
    S: np.ndarray = None                            # static features  (n x 16)
    A: np.ndarray = None                            # row-normalised neighbour matrix (n x n)
    probed: np.ndarray = None
    bad: np.ndarray = None
    t: int = 0

    @property
    def n(self):
        return len(self.comps)

    def reset(self):
        self.probed = np.zeros(self.n, bool)
        self.bad = np.zeros(self.n, bool)
        self.t = 0

    @property
    def truth(self) -> int:                         # evaluator only
        return self.comps.index(self.fault.target)

    def ambiguous(self) -> bool:
        top = self.cands[0].score
        return sum(1 for c in self.cands if c.score >= top - 1e-6) > 1

    def probe(self, i: int) -> bool:
        """Probe link comps[i] end to end via the backend. Noisy: 10 probes; 'bad' on timeout, any loss, or a large RTT."""
        link = self.topo.links[self.comps[i]]
        r = self.backend.probe_link(link.a, link.b, 10)
        bad = (not r["reachable"]) or r["loss_pct"] >= 10 or r["rtt_ms"] > 2 * (2 * link.latency_ms) + 15
        self.probed[i], self.bad[i] = True, bool(bad)
        self.t += 1
        return bool(bad)

    def features(self, horizon: int) -> np.ndarray:
        probed, bad = self.probed.astype(float), self.bad.astype(float)
        ok = probed - bad
        dyn = np.column_stack([probed, bad, ok, self.A @ ok, self.A @ bad, self.A @ probed])
        glob = np.tile([self.t / horizon, float(self.bad.any())], (self.n, 1))
        return np.hstack([self.S, dyn, glob])


def _build(topo, backend, fault, cands, failing, routes) -> Episode:
    comps = sorted(topo.links) + topo.switches()
    index = {c: i for i, c in enumerate(comps)}
    n = len(comps)
    is_link = np.array([c in topo.links for c in comps])
    thru = {c: set() for c in comps}
    for (s, d), p in routes.items():
        name = f"{s}>{d}"
        for lid in topo.path_links(p):
            thru[lid].add(name)
        for nd in p[1:-1]:
            if nd in thru:
                thru[nd].add(name)
    allf = {f"{s}>{d}" for s, d in routes}
    healthy = allf - failing
    cand = {c.component: c for c in cands}
    top = cands[0].score
    n_top = sum(1 for c in cands if c.score >= top - 1e-6)
    S = np.zeros((n, 16))
    for c, i in index.items():
        T, cd = thru[c], cand.get(c)
        hit = len(T & failing)
        S[i, 0], S[i, 1] = is_link[i], not is_link[i]
        if cd:
            S[i, 2], S[i, 3] = cd.score, cd.score / top
            S[i, 4] = float(cd.score >= top - 1e-6)
            S[i, 5] = min(n_top, 6) / 6 if cd.score >= top - 1e-6 else 0.0
            S[i, 6] = cd.direct_score
            S[i, 7 + HINTS.index(cd.hint)] = 1.0
        S[i, 12] = hit / len(failing) if failing else 0.0
        S[i, 13] = hit / len(T) if T else 0.0
        S[i, 14] = len(T & healthy) / len(healthy) if healthy else 0.0
    incident = {nd: [] for nd in topo.nodes}
    for lid, l in topo.links.items():
        incident[l.a].append(lid); incident[l.b].append(lid)
    A = np.zeros((n, n))
    for c, i in index.items():
        if c in topo.links:
            l = topo.links[c]
            nb = set(incident[l.a]) | set(incident[l.b]) | {x for x in (l.a, l.b) if x in index}
            nb.discard(c)
        else:
            nb = set(incident[c])
        for x in nb:
            A[i, index[x]] = 1.0
    A /= np.maximum(A.sum(1, keepdims=True), 1.0)
    S[:, 15] = A @ S[:, 3]
    ep = Episode(topo, backend, fault, cands, failing, routes, comps, is_link, S, A)
    ep.reset()
    return ep


def make_episode(seed: int, n_switches=(4, 7), kinds=FAULT_KINDS):
    rng = random.Random(seed)
    topo = random_topology(rng, rng.randint(*n_switches))
    backend = SimBackend(topo, seed=seed)
    det = Detector(warmup=10)
    for _ in range(12):
        det.feed(*backend.tick())
    routes = backend.routes()
    carried = sorted({l for p in routes.values() for l in topo.path_links(p)})
    transit = sorted({n for p in routes.values() for n in p[1:-1] if topo.nodes[n] == "switch"})
    kind = rng.choice(kinds)
    pool = transit if kind == "blackhole" else carried
    if not pool:
        return None
    fault = Fault(kind, rng.choice(pool))
    backend.inject(fault)
    if not any(det.feed(*backend.tick()) for _ in range(20)):
        return None
    for _ in range(4):
        det.feed(*backend.tick())
    anomalies = det.recent(8)
    cands = rank_candidates(topo, routes, anomalies)
    if not cands:
        return None
    failing = {a.subject for a in anomalies if a.kind.startswith("flow_")}
    return _build(topo, backend, fault, cands, failing, routes)


def make_dataset(n: int, seed0: int, n_switches=(4, 7), kinds=FAULT_KINDS) -> list[Episode]:
    out, s = [], seed0
    while len(out) < n:
        ep = make_episode(s, n_switches, kinds)
        s += 1
        if ep is not None:
            out.append(ep)
    return out


def build_live_episode(topo, backend, cands, anomalies, routes) -> Episode:
    """Wrap a LIVE incident (simulator or Mininet) so a trained policy can act on it. No ground truth exists here."""
    failing = {a.subject for a in anomalies if a.kind.startswith("flow_")}
    return _build(topo, backend, None, cands, failing, routes)
