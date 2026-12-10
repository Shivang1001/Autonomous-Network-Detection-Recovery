"""Figures from rl_results.json (matplotlib, optional dependency)."""
from __future__ import annotations

import json
import os

import numpy as np


def make_figures(results_path: str, out_dir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.load(open(results_path))
    os.makedirs(out_dir, exist_ok=True)
    splits = list(res["splits"])
    policies = list(res["splits"][splits[0]]["baselines"]) + list(res["splits"][splits[0]]["learned"])
    made = []

    # 1) cost-adjusted reward per policy per test split (mean +- std over seeds for learned policies)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.8 / len(policies)
    for j, p in enumerate(policies):
        means, errs = [], []
        for s in splits:
            e = res["splits"][s]
            vals = [e["baselines"][p]["reward"]] if p in e["baselines"] else [r["reward"] for r in e["learned"][p]]
            means.append(np.mean(vals)); errs.append(np.std(vals))
        ax.bar(np.arange(len(splits)) + j * w, means, w, yerr=errs, label=p, capsize=2)
    ax.set_xticks(np.arange(len(splits)) + 0.4 - w / 2)
    ax.set_xticklabels([s.replace(" (", "\n(") for s in splits], fontsize=8)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("reward = accuracy - cost x probes")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_title("Cost-adjusted reward by test split")
    fig.tight_layout(); f = os.path.join(out_dir, "fig_reward_by_split.png"); fig.savefig(f, dpi=140); plt.close(fig); made.append(f)

    # 2) accuracy / probes frontier on ID
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    idsplit = splits[0]
    e = res["splits"][idsplit]
    for n, s in e["baselines"].items():
        ax.scatter(s["probes"], s["accuracy"], marker="s", s=60, label=n)
    for n, runs in e["learned"].items():
        ax.scatter(np.mean([r["probes"] for r in runs]), np.mean([r["accuracy"] for r in runs]), marker="o", s=45, label=n)
    if "sweep" in res:
        pts = [(np.mean([r["probes"] for r in v]), np.mean([r["accuracy"] for r in v])) for k, v in res["sweep"].items() if k.startswith("cost")]
        if pts:
            pts.sort()
            ax.plot(*zip(*pts), "k--", lw=1, label="Imitate + RL, probe-cost sweep")
    ax.set_xlabel("mean probes per incident"); ax.set_ylabel("root-cause accuracy"); ax.set_title(f"Accuracy vs probe cost ({idsplit})")
    ax.legend(fontsize=6); fig.tight_layout()
    f = os.path.join(out_dir, "fig_frontier.png"); fig.savefig(f, dpi=140); plt.close(fig); made.append(f)

    # 3) accuracy by fault type on the shifted (blackhole-heavy) split, if present
    shift = next((s for s in splits if "blackhole" in s), splits[-1])
    kinds = list(next(iter(res["splits"][shift]["by_kind"].values())))
    names = [n for n in res["splits"][shift]["by_kind"]]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        ax.bar(np.arange(len(kinds)) + j * w, [res["splits"][shift]["by_kind"][n].get(k, 0) for k in kinds], w, label=n)
    ax.set_xticks(np.arange(len(kinds)) + 0.4 - w / 2); ax.set_xticklabels(kinds); ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("root-cause accuracy"); ax.set_title(f"Accuracy by fault type: {shift}")
    ax.legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(); f = os.path.join(out_dir, "fig_by_fault_type_shift.png"); fig.savefig(f, dpi=140); plt.close(fig); made.append(f)
    return made
