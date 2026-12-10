"""Run many randomised single-fault incidents and score each diagnosis mode against ground truth."""
from __future__ import annotations

import csv
import os
import random
from collections import defaultdict

from .models import FAULT_KINDS, Fault
from .pipeline import IncidentRunner

LINK_TARGETS = ["h1-s1", "h2-s1", "s1-s2", "s2-s3", "h4-s3", "h3-s2"]   # links on primary paths
NODE_TARGETS = ["s1", "s2", "s3"]                                        # switches carrying traffic


def make_faults(n: int, seed: int) -> list[Fault]:
    rng = random.Random(seed)
    faults = []
    for i in range(n):
        kind = FAULT_KINDS[i % len(FAULT_KINDS)]          # balanced across fault types
        target = rng.choice(NODE_TARGETS if kind == "blackhole" else LINK_TARGETS)
        faults.append(Fault(kind, target))
    return faults


def run_eval(n: int, seed: int, modes: list[str], client, out_csv: str | None = None,
             backend_factory=None, warmup: int = 25, policy: str | None = None) -> list[dict]:
    rows = []
    faults = make_faults(n, seed)
    for mode in modes:
        if mode == "llm_noscorer" and getattr(client, "is_mock", False):
            print("  skipping llm_noscorer: needs a real model (set ANTHROPIC_API_KEY)")
            continue
        if mode == "rl" and not os.path.exists(policy or os.environ.get("NETSAGE_RL_POLICY", "rl_policy.npz")):
            print("  skipping rl: no policy file (train one: python -m netsage.rl train --out rl_policy.npz)")
            continue
        runner = IncidentRunner(client=client, backend_factory=backend_factory, warmup=warmup, policy=policy)
        for i, f in enumerate(faults):
            rows.append(runner.run(f, seed=seed * 1000 + i, mode=mode).row())
    if out_csv and rows:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return rows


def _pct(x, n):
    return f"{100 * x / n:5.1f}%" if n else "   n/a"


def summarize(rows: list[dict]) -> str:
    out = []
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    out.append(f"{'mode':14s} {'n':>4s} {'detected':>9s} {'root cause':>11s} {'fault type':>11s} "
               f"{'fixed':>7s} {'probes':>7s} {'ticks->dx':>10s}")
    for mode, rs in by_mode.items():
        n = len(rs)
        det = sum(r["detected"] for r in rs)
        dx = [r["ticks_to_diagnosis"] for r in rs if r["ticks_to_diagnosis"] is not None]
        out.append(f"{mode:14s} {n:4d} {_pct(det, n):>9s} {_pct(sum(r['correct_component'] for r in rs), n):>11s} "
                   f"{_pct(sum(r['correct_type'] for r in rs), n):>11s} {_pct(sum(r['recovered'] for r in rs), n):>7s} "
                   f"{sum(r['tool_calls'] for r in rs) / n:7.1f} {sum(dx) / len(dx) if dx else 0:10.1f}")
    out.append("\nRoot-cause accuracy by fault type:")
    kinds = list(FAULT_KINDS)
    out.append(f"{'mode':14s} " + " ".join(f"{k:>13s}" for k in kinds))
    for mode, rs in by_mode.items():
        cells = []
        for k in kinds:
            sub = [r for r in rs if r["fault_kind"] == k]
            cells.append(f"{_pct(sum(r['correct_component'] for r in sub), len(sub)):>13s}")
        out.append(f"{mode:14s} " + " ".join(cells))
    return "\n".join(out)
