"""Baseline policies. None of them reads ep.fault / ep.truth (ground truth is evaluator-only).

A policy is a function (ep, horizon, rng) -> ("probe" | "submit", component_index).
"""
from __future__ import annotations

import numpy as np


def _idx(ep, comp):
    return ep.comps.index(comp)


def rules_policy(ep, horizon, rng):
    """Scorer only, 0 probes. Exact ties are broken at random (the rules cannot separate them)."""
    top = ep.cands[0].score
    tied = [c for c in ep.cands if c.score >= top - 1e-6]
    return "submit", _idx(ep, rng.choice(tied).component)


def expert_policy(ep, horizon, rng):
    """The hand-written strategy an engineer (or our scripted LLM) would use: probe tied links, eliminate."""
    top = ep.cands[0].score
    tied = [c for c in ep.cands if c.score >= 0.9 * top]
    idx = {c.component: _idx(ep, c.component) for c in tied}
    bad = [c for c in tied if c.kind == "link" and ep.bad[idx[c.component]]]
    if bad:
        return "submit", idx[bad[0].component]
    remaining = [c for c in tied if not (c.kind == "link" and ep.probed[idx[c.component]])]
    if len(remaining) == 1 or ep.t >= horizon:
        return "submit", idx[(remaining or tied)[0].component]
    unprobed = [c for c in remaining if c.kind == "link"]
    if unprobed:
        return "probe", idx[unprobed[0].component]
    return "submit", idx[remaining[0].component]


def _ent(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def infogain_policy(ep, horizon, rng, tau=0.8, p_det=0.9, p_fp=0.02):
    """Classical active probing: Bayesian posterior over components + max expected information gain probe
    (in the spirit of Rish et al., 'Adaptive diagnosis in distributed systems'). The sensor model
    (p_det, p_fp) and the prior (scorer score^2) are hand-set assumptions, not learned."""
    n = ep.n
    prior = np.full(n, 1e-3)
    for c in ep.cands:
        prior[_idx(ep, c.component)] = (c.score + 1e-3) ** 2
    post = prior / prior.sum()
    for i in np.where(ep.probed)[0]:
        pb = np.full(n, p_fp)
        pb[i] = p_det
        post = post * (pb if ep.bad[i] else 1 - pb)
        post /= post.sum()
    best = int(np.argmax(post))
    if post[best] >= tau or ep.t >= horizon:
        return "submit", best
    gains = {}
    for i in np.where(ep.is_link & ~ep.probed)[0]:
        pb = np.full(n, p_fp)
        pb[i] = p_det
        gains[i] = _ent((post * pb).sum()) - float((post * _ent(pb)).sum())
    if not gains:
        return "submit", best
    i = max(gains, key=gains.get)
    return ("probe", int(i)) if gains[i] > 1e-3 else ("submit", best)
