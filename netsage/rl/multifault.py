"""Multi-fault episodes and passive (no-probe) baselines for the complexity study.

An episode injects k simultaneous faults (distinct components) into a random topology, runs the real simulator and
detector, and keeps the anomalies the monitoring system would have raised. Ground truth is the SET of faulty components.

Passive baselines (they only read anomalies, topology and routes, never ground truth):
    naive_topk       the scorer's k best-ranked components (k = true number of faults, which is generous)
    greedy_setcover  explain-away: repeatedly pick the component that explains most of the still-unexplained failing
                     flows (weighted by purity), until nothing is left. Chooses its own set size.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from ..detector import Detector
from ..models import FAULT_KINDS, Fault
from ..rca import rank_candidates
from ..sim import SimBackend
from .topogen import random_topology


@dataclass
class MFEpisode:
    seed: int
    topo: object
    routes: dict
    anomalies: list
    faults: list
    backend: object            # the live simulator, so probes can be issued later

    @property
    def truth(self) -> frozenset:
        return frozenset(f.target for f in self.faults)


def make_multifault_episode(seed: int, n_faults: int, n_switches=(4, 7), kinds=FAULT_KINDS):
    """Returns an MFEpisode, or None if the faults were not detected (rare) or the topology cannot host k faults."""
    rng = random.Random(seed)
    topo = random_topology(rng, rng.randint(*n_switches))
    backend = SimBackend(topo, seed=seed)
    det = Detector(warmup=10)
    for _ in range(12):
        det.feed(*backend.tick())
    routes = backend.routes()
    carried = sorted({l for p in routes.values() for l in topo.path_links(p)})
    transit = sorted({n for p in routes.values() for n in p[1:-1] if topo.nodes[n] == "switch"})
    faults, used = [], set()
    for _ in range(80):
        if len(faults) == n_faults:
            break
        kind = rng.choice(kinds)
        pool = transit if kind == "blackhole" else carried
        if not pool:
            continue
        target = rng.choice(pool)
        if target not in used:
            used.add(target)
            faults.append(Fault(kind, target))
    if len(faults) < n_faults:
        return None
    for f in faults:
        backend.inject(f)
    if not any(det.feed(*backend.tick()) for _ in range(20)):
        return None
    for _ in range(4):
        det.feed(*backend.tick())
    anomalies = det.recent(8)
    if not anomalies:
        return None
    return MFEpisode(seed, topo, routes, anomalies, faults, backend)


def through_sets(topo, routes) -> dict:
    """component -> set of monitored flow names that traverse it (links: on the path; switches: as transit)."""
    thru = {l: set() for l in topo.links}
    thru.update({s: set() for s in topo.switches()})
    for (s, d), p in routes.items():
        name = f"{s}>{d}"
        for l in topo.path_links(p):
            thru[l].add(name)
        for n in p[1:-1]:
            if n in thru:
                thru[n].add(name)
    return thru


def naive_topk(topo, routes, anomalies, k: int) -> list[str]:
    return [c.component for c in rank_candidates(topo, routes, anomalies)[:k]]


def greedy_setcover(topo, routes, anomalies, rng: random.Random, kmax: int = 6, prior: dict | None = None,
                    consistent: bool = False) -> list[str]:
    """consistent: encode 'an interface with no counter signal cannot cause LOSS' (a down/lossy link always raises a
    counter), so such links may only explain latency-only flows. A smarter hand-written rule.
    prior: optional component -> prior fault mass. If given, exact ties are broken toward the likelier component
    (a smarter hand-written rule: it needs to know the fault frequencies, exactly what a learned model absorbs)."""
    failing = {a.subject for a in anomalies if a.kind.startswith("flow_")}
    loss = {a.subject for a in anomalies if a.kind == "flow_loss"}
    chosen = sorted({a.subject for a in anomalies if a.kind.startswith("link_")})     # direct interface evidence
    thru = through_sets(topo, routes)
    switches = set(topo.switches())
    direct = set(chosen)
    late = {a.subject for a in anomalies if a.kind == "flow_latency"}
    unexplained = set(failing)
    for c in chosen:
        unexplained -= thru[c]
    while unexplained and len(chosen) < kmax:
        best, best_score = [], 0.0
        for c, T in thru.items():
            if c in chosen or not T:
                continue
            is_sw = c in switches                              # a switch can only explain LOSS (blackhole)
            if is_sw:
                F, U = loss, unexplained & loss
            elif consistent and c not in direct:
                F, U = late, unexplained & late
            else:
                F, U = failing, unexplained
            hit = len(T & U)
            if hit == 0:
                continue
            score = hit * (len(T & F) / len(T))
            if score > best_score + 1e-9:
                best, best_score = [c], score
            elif abs(score - best_score) <= 1e-9:
                best.append(c)
        if not best:
            break
        if prior:
            top = max(prior.get(c, 0.0) for c in best)
            best = [c for c in best if prior.get(c, 0.0) >= top - 1e-12]
        pick = rng.choice(best)
        chosen.append(pick)
        unexplained -= thru[pick]
    return chosen
