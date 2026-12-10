"""Narrated live demo for multi-fault network troubleshooting.

Usage:
    python -m netsage.rl demo-multi --k 3 --seed 42
"""
from __future__ import annotations

import argparse
import random

from .localiser import LearnedLocaliser
from .multifault import greedy_setcover, make_multifault_episode
from .probing import MFProbingEnv, policy_learned_belief_probing


def run_multi_demo(k: int = 3, seed: int = 42):
    print("=" * 80)
    print(f"NETSAGE MULTI-FAULT TROUBLESHOOTING DEMO (k={k} faults, seed={seed})")
    print("=" * 80)

    ep = None
    for s in range(seed, seed + 100):
        ep = make_multifault_episode(s, n_faults=k)
        if ep is not None:
            break

    if ep is None:
        print("Could not generate valid multi-fault episode with given seed.")
        return

    print(f"\n[1/5] Network Topology & Injected Ground Truth (Hidden from Diagnosers)")
    print(f"      Switches ({len(ep.topo.switches())}): {', '.join(ep.topo.switches())}")
    print(f"      Links ({len(ep.topo.links)}): {', '.join(ep.topo.links)}")
    print(f"      Monitored End-to-End Flows: {len(ep.routes)}")
    print(f"      INJECTED FAULTS ({len(ep.faults)}):")
    for f in ep.faults:
        print(f"        * {f.kind} on target [{f.target}]")

    print(f"\n[2/5] Telemetry & Monitoring Anomalies Detected")
    print(f"      Total anomalies observed: {len(ep.anomalies)}")
    for a in ep.anomalies[:8]:
        print(f"        - {a.kind:14s} | {a.subject:12s} | {a.detail}")
    if len(ep.anomalies) > 8:
        print(f"        ... and {len(ep.anomalies) - 8} more.")

    # Passive diagnosis
    rng = random.Random(seed)
    smart_preds = set(greedy_setcover(ep.topo, ep.routes, ep.anomalies, rng, consistent=True))
    print(f"\n[3/5] Passive Baseline Diagnosis (Zero Probes)")
    print(f"      SC+smart predicted set: {sorted(smart_preds)}")
    print(f"      Exact match with ground truth: {smart_preds == ep.truth}")

    # Active probing
    print(f"\n[4/5] Active Investigation with Learned Belief")
    loc = LearnedLocaliser(seed=seed)
    # Quick bootstrap train
    train_eps = [make_multifault_episode(s, n_faults=min(2, k)) for s in range(seed * 10, seed * 10 + 20)]
    train_eps = [e for e in train_eps if e is not None]
    if train_eps:
        loc.train_on_episodes(train_eps, epochs=4)

    env = MFProbingEnv(ep, loc)
    print("      Starting active probing sequence...")
    final_preds = policy_learned_belief_probing(env, loc, rng)

    print(f"      Probes executed ({len(env.probe_history)}):")
    for p in env.probe_history:
        status = "FAULTY (loss/down)" if p.is_faulty else "CLEAN"
        print(f"        -> Probe [{p.link}]: {status} (loss={p.loss_pct:.1f}%, rtt={p.rtt_ms:.1f}ms)")

    reward, acc, is_exact = env.submit(final_preds)

    print(f"\n[5/5] Final Root Cause Verdict & Outcome")
    print(f"      Predicted Set : {sorted(final_preds)}")
    print(f"      True Fault Set: {sorted(ep.truth)}")
    print(f"      Exact Match   : {'YES (SUCCESS)' if is_exact else 'PARTIAL / MISSED'}")
    print(f"      Probes Used   : {len(env.probed_links)} (probe budget: {env.max_probes})")
    print(f"      Net Reward    : {reward:.3f} (accuracy={acc:.1f} - 0.05 * {len(env.probed_links)})")
    print("=" * 80)


def main():
    p = argparse.ArgumentParser(description="Multi-fault live troubleshooting demo.")
    p.add_argument("--k", type=int, default=3, help="Number of simultaneous faults (default: 3)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    args = p.parse_args()
    run_multi_demo(k=args.k, seed=args.seed)


if __name__ == "__main__":
    main()
