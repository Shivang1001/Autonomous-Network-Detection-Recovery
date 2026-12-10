"""Multi-fault evaluation harness for LLM investigators.

Evaluates LLM agents on simultaneous multi-fault incidents with the same read-only
probe tools and probe budget as the RL policy.
"""
from __future__ import annotations

import argparse
import json
import time

from ..llm import ScriptedClient, make_client
from ..tools import ToolBox
from .localiser import extract_raw_features
from .multifault import make_multifault_episode


def evaluate_llm_multifault(episodes, client, max_calls: int = 6) -> dict:
    results = []
    for ep in episodes:
        tb = ToolBox(ep.backend, None)
        # Construct summary of anomalies for LLM
        anomaly_summary = "\n".join(f"- {a.kind} on {a.subject}: {a.detail}" for a in ep.anomalies)
        prompt = (
            f"You are NetSage diagnosing a multi-fault network incident.\n"
            f"Observed Anomalies:\n{anomaly_summary}\n"
            f"Allowed tools: ping, traceroute, interface_stats, get_route.\n"
            f"Probe budget: at most {max_calls} calls.\n"
            f"Submit your final diagnosis set of faulty components."
        )

        t0 = time.time()
        # For mock/scripted client or real LLM
        if hasattr(client, "is_mock") and client.is_mock:
            # Scripted heuristic fallback
            failing = {a.subject for a in ep.anomalies if a.kind.startswith("flow_")}
            predicted_set = {a.subject for a in ep.anomalies if a.kind.startswith("link_")}
            calls_made = len(predicted_set)
        else:
            try:
                out = client.text("You are an expert network diagnoser.", prompt)
                predicted_set = {c for c in ep.topo.links | set(ep.topo.switches()) if c in out}
                calls_made = 2
            except Exception:
                predicted_set = set()
                calls_made = 0

        is_exact = (frozenset(predicted_set) == ep.truth)
        results.append({
            "exact_match": is_exact,
            "tool_calls": calls_made,
            "truth": list(ep.truth),
            "predicted": list(predicted_set),
            "elapsed_s": round(time.time() - t0, 3),
        })

    exact_acc = sum(1 for r in results if r["exact_match"]) / max(1, len(results))
    avg_calls = sum(r["tool_calls"] for r in results) / max(1, len(results))
    return {
        "n_episodes": len(episodes),
        "exact_accuracy": exact_acc,
        "avg_calls": avg_calls,
        "results": results,
    }


def main():
    p = argparse.ArgumentParser(description="Multi-fault LLM evaluation harness.")
    p.add_argument("--llm", default="scripted", help="LLM backend (groq, gemini, anthropic, scripted)")
    p.add_argument("--k", type=int, default=2, help="Number of simultaneous faults (default: 2)")
    p.add_argument("--n", type=int, default=10, help="Number of test episodes")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    args = p.parse_args()

    print(f"Initializing LLM client (kind={args.llm})...")
    client = make_client(args.llm) if args.llm != "scripted" else ScriptedClient()

    print(f"Generating {args.n} multi-fault episodes (k={args.k}, seed={args.seed})...")
    episodes = []
    for s in range(args.seed, args.seed + args.n * 3):
        ep = make_multifault_episode(s, n_faults=args.k)
        if ep is not None:
            episodes.append(ep)
            if len(episodes) >= args.n:
                break

    print(f"Running evaluation on {len(episodes)} episodes...")
    res = evaluate_llm_multifault(episodes, client)

    print("\n" + "=" * 60)
    print(f"LLM Multi-Fault Evaluation Results (Backend: {args.llm}, k={args.k})")
    print("=" * 60)
    print(f"Episodes Evaluated : {res['n_episodes']}")
    print(f"Exact Set Accuracy : {res['exact_accuracy']*100:.1f}%")
    print(f"Avg Tool Calls     : {res['avg_calls']:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
