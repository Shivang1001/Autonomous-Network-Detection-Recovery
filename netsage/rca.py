"""Rule-based, topology-aware candidate scoring.

For each component c (link or switch):
    path_score = coverage * purity
        coverage = |failing flows through c| / |failing flows|
        purity   = |failing flows through c| / |monitored flows through c|
    direct_score = interface-level evidence on c (link down +1.0, util/drops +0.5)
    score = path_score + direct_score
Switches are only candidates when some flow shows loss (a pure latency symptom
cannot be a blackhole) and are scored on loss-flows only.

Ties are real: flow paths alone cannot tell a switch from the links around it, or
two links in series. Those ties are what the LLM investigator is for.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .models import Anomaly, Diagnosis
from .remediation import plan_action


@dataclass
class Candidate:
    component: str
    kind: str                # link | switch
    score: float
    path_score: float
    direct_score: float
    hint: str                # most likely fault type if this component is the cause
    failing_flows: list = field(default_factory=list)


def rank_candidates(topo, routes, anomalies: list[Anomaly]) -> list[Candidate]:
    failing, loss_flows, direct = set(), set(), {}
    for a in anomalies:
        if a.kind == "flow_loss":
            failing.add(a.subject); loss_flows.add(a.subject)
        elif a.kind == "flow_latency":
            failing.add(a.subject)
        else:
            direct.setdefault(a.subject, {})[a.kind] = a
    if not failing and not direct:
        return []

    thru_link = {lid: set() for lid in topo.links}
    thru_node = {n: set() for n in topo.switches()}
    for (s, d), path in routes.items():
        name = f"{s}>{d}"
        for lid in topo.path_links(path):
            thru_link[lid].add(name)
        for n in path[1:-1]:
            if n in thru_node:
                thru_node[n].add(name)

    def path_score(T, fail):
        if not T or not fail:
            return 0.0
        hit = len(T & fail)
        return (hit / len(fail)) * (hit / len(T))

    cands: list[Candidate] = []
    for lid, T in thru_link.items():
        ps, d = path_score(T, failing), direct.get(lid, {})
        ds, hint = 0.0, None
        if "link_down" in d:
            ds, hint = 1.0, "link_down"
        elif "link_util" in d:
            ds, hint = 0.5, "congestion"
        elif "link_drops" in d:
            ds, hint = 0.5, "packet_loss"
        if ps == 0 and ds == 0:
            continue
        hint = hint or ("packet_loss" if (T & loss_flows) else "high_latency")
        cands.append(Candidate(lid, "link", round(ps + ds, 4), round(ps, 4), ds, hint,
                               sorted(T & failing)))
    if loss_flows:
        for n, T in thru_node.items():
            ps = path_score(T, loss_flows)
            if ps > 0:
                cands.append(Candidate(n, "switch", round(ps, 4), round(ps, 4), 0.0, "blackhole",
                                       sorted(T & loss_flows)))
    cands.sort(key=lambda c: (-c.score, c.kind != "link", c.component))
    return cands


def ambiguity(cands: list[Candidate]) -> float:
    """Confidence that the top candidate stands alone (0.5 = two-way tie)."""
    if not cands:
        return 0.0
    top = cands[0].score
    second = cands[1].score if len(cands) > 1 else 0.0
    return round(top / (top + second), 2) if top + second > 0 else 0.0


def rules_diagnosis(cands: list[Candidate], rng: random.Random) -> Diagnosis | None:
    """Rules-only baseline. Exact ties are broken at random: the rules genuinely cannot separate them."""
    if not cands:
        return None
    tied = [c for c in cands if abs(c.score - cands[0].score) < 1e-6]
    top = rng.choice(tied)
    chain = [f"{len(top.failing_flows)} monitored flow(s) are failing: {', '.join(top.failing_flows) or 'none'}",
             f"{top.component} ({top.kind}) lies on those paths with score {top.score:.2f}",
             f"Most consistent fault type: {top.hint}"]
    return Diagnosis(top.component, top.hint, ambiguity(cands), chain,
                     [f"scorer:{c.component}={c.score}" for c in cands[:3]],
                     plan_action(top.hint, top.component), source="rules")
