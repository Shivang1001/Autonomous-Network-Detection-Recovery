from __future__ import annotations

import random
from collections import defaultdict

import numpy as np


def run_policy(policy, episodes, cost=0.05, horizon=6, seed=0):
    """Greedy rollout of `policy` on every episode. Returns one dict per episode."""
    rng, rows = random.Random(seed), []
    for k, ep in enumerate(episodes):
        ep.reset()
        ep.backend.rng = random.Random(seed * 1_000_003 + k)   # same probe noise for every policy
        probes = 0
        while True:
            kind, i = policy(ep, horizon, rng)
            if kind == "probe" and ep.t < horizon and ep.is_link[i] and not ep.probed[i]:
                ep.probe(i)
                probes += 1
                continue
            if kind == "probe":                      # invalid / over-budget probe: treat as submit of best candidate
                i = ep.comps.index(ep.cands[0].component)
            correct = i == ep.truth
            rows.append({"correct": correct, "probes": probes, "reward": float(correct) - cost * probes,
                         "kind": ep.fault.kind, "ambiguous": ep.ambiguous()})
            break
    return rows


def summarize(rows):
    def stat(rs):
        return (np.mean([r["correct"] for r in rs]) if rs else float("nan"),
                np.mean([r["probes"] for r in rs]) if rs else float("nan"),
                np.mean([r["reward"] for r in rs]) if rs else float("nan"))
    amb = [r for r in rows if r["ambiguous"]]
    acc, probes, reward = stat(rows)
    acc_amb, probes_amb, _ = stat(amb)
    return {"n": len(rows), "accuracy": acc, "probes": probes, "reward": reward,
            "acc_ambiguous": acc_amb, "probes_ambiguous": probes_amb, "n_ambiguous": len(amb)}


def by_kind(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["kind"]].append(r["correct"])
    return {k: float(np.mean(v)) for k, v in g.items()}


def paired_bootstrap(rows_a, rows_b, key="reward", n_boot=2000, seed=0):
    """Paired bootstrap over episodes: mean(a - b) and its 95% CI. rows_* must be aligned episode by episode."""
    d = np.array([a[key] - b[key] for a, b in zip(rows_a, rows_b)], float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def average_rows(list_of_rows):
    """Average per-episode results over several seeds (same episodes, different trained agents)."""
    out = []
    for rs in zip(*list_of_rows):
        out.append({"correct": float(np.mean([r["correct"] for r in rs])), "probes": float(np.mean([r["probes"] for r in rs])),
                    "reward": float(np.mean([r["reward"] for r in rs])), "kind": rs[0]["kind"], "ambiguous": rs[0]["ambiguous"]})
    return out
