"""NetSage-RL command line.

    python -m netsage.rl data                      show the datasets (defined by seeds; nothing is downloaded)
    python -m netsage.rl train --out rl_policy.npz train ONE policy (recommended recipe by default)
    python -m netsage.rl eval  --policy rl_policy.npz   compare it with the baselines on every test split
    python -m netsage.rl study                     the full multi-seed experiment (what you report)
    python -m netsage.rl plot  --results rl_results.json   figures
    python -m netsage.rl ceiling                   Gate 1: passive ceiling vs hand-written rules as faults overlap
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from ..models import FAULT_KINDS
from .agent import Agent
from .data import build_tests, build_train, describe
from .env import N_FEATURES
from .evaluate import average_rows, by_kind, paired_bootstrap, run_policy, summarize
from .policies import expert_policy, infogain_policy, rules_policy

BASELINES = {"rules": rules_policy, "expert (hand-written)": expert_policy, "infogain (classical)": infogain_policy}
GRAPH_FEATURES = [15, 19, 20, 21]          # the hand-crafted neighbour-aggregation features


def make_agent(recipe, arch, seed, train, cost, iters, mask=None, log=None):
    """recipe 'bc'     : imitate the hand-written expert, then fine-tune with RL at the true probe cost (RECOMMENDED)
       recipe 'scratch': RL only (probe-biased init, cost ramped 0 -> cost, entropy bonus). Works, but not on every seed."""
    if recipe == "scratch":
        ag = Agent(seed=seed, arch=arch, mask=mask, probe_bias=3.0)
        ag.train(train, iters=iters, cost=cost, cost_anneal=0.7, ent=(0.05, 0.002), log=log, log_every=250)
    elif recipe == "bc":
        ag = Agent(seed=seed, arch=arch, mask=mask)
        ag.pretrain(train, expert_policy)
        ag.train(train, iters=iters // 2, cost=cost, cost_anneal=0, lr=1e-3, ent=(0.01, 0.002), log=log, log_every=250)
    else:
        raise ValueError(recipe)
    return ag


def _fmt(v):
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def _header():
    return f"{'policy':36s} {'accuracy':>13s} {'probes':>13s} {'reward':>13s} {'amb. acc':>13s} {'amb. probes':>13s}"


def _line(name, runs):
    f = lambda k: _fmt([r[k] for r in runs])
    return f"{name:36s} {f('accuracy'):>13s} {f('probes'):>13s} {f('reward'):>13s} {f('acc_ambiguous'):>13s} {f('probes_ambiguous'):>13s}"


def cmd_data(a):
    t = time.time()
    train = build_train(a.priors, a.n_train)
    print(f"TRAIN ({a.priors} priors, 50% ambiguous curriculum): {describe(train)}")
    for name, eps in build_tests(a.n_test, a.n_ood, a.n_shift).items():
        print(f"TEST  {name:32s}: {describe(eps)}")
    print(f"\n(generated in {time.time() - t:.0f}s; episodes are regenerated from seeds, nothing is stored)")


def cmd_train(a):
    t = time.time()
    train = build_train(a.priors, a.n_train)
    print(f"training data: {len(train)} episodes ({a.priors} priors) in {time.time() - t:.0f}s")
    mask = None
    if a.no_graph_features:
        mask = np.ones(N_FEATURES)
        mask[GRAPH_FEATURES] = 0
    ag = make_agent(a.recipe, a.arch, a.seed, train, a.cost, a.iters, mask,
                    log=lambda it, ret: print(f"  RL iter {it:5d}  mean return {ret:.3f}", flush=True))
    ag.save(a.out)
    print(f"saved {a.out}  ({a.recipe}, {a.arch}, probe cost {a.cost}, {time.time() - t:.0f}s)")
    if a.eval:
        tests = build_tests(a.n_test, 0, 0)
        name, eps = next(iter(tests.items()))
        print(f"\nquick check on {name}:\n{_header()}")
        for bn, pol in BASELINES.items():
            print(_line(bn, [summarize(run_policy(pol, eps, a.cost))]))
        print(_line("this policy", [summarize(run_policy(ag.policy(True), eps, a.cost))]))


def evaluate_splits(tests, learned, cost, out=print):
    """learned: {variant: [Agent, ...]}. Returns a JSON-able dict and prints the tables."""
    res = {}
    for split, eps in tests.items():
        base_rows = {n: run_policy(p, eps, cost) for n, p in BASELINES.items()}
        learned_rows = {v: [run_policy(ag.policy(True), eps, cost) for ag in ags] for v, ags in learned.items()}
        out(f"\n=== {split} | n={len(eps)} | probe cost {cost} ===\n{_header()}")
        entry = {"n": len(eps), "baselines": {}, "learned": {}, "vs_expert": {}, "by_kind": {}}
        for n, rows in base_rows.items():
            s = summarize(rows)
            entry["baselines"][n] = s
            out(_line(n, [s]))
            entry["by_kind"][n] = by_kind(rows)
        for v, runs in learned_rows.items():
            sums = [summarize(r) for r in runs]
            entry["learned"][v] = sums
            entry["by_kind"][v] = {k: float(np.mean([by_kind(r).get(k, np.nan) for r in runs])) for k in FAULT_KINDS}
            out(_line(v, sums))
            if len(sums) > 1:
                out(f"{'   per-seed reward':36s} " + " ".join(f"{s['reward']:.3f}" for s in sums))
            m, lo, hi = paired_bootstrap(average_rows(runs), base_rows["expert (hand-written)"])
            entry["vs_expert"][v] = [m, lo, hi]
        out("   reward difference vs expert, paired bootstrap 95% CI (CI excluding 0 => a real difference on this test set):")
        for v, (m, lo, hi) in entry["vs_expert"].items():
            out(f"   {v:34s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
        res[split] = entry
    return res


def cmd_eval(a):
    ag = Agent.load(a.policy)
    print(f"policy {a.policy}: arch={ag.arch}, hidden={ag.hidden}")
    tests = build_tests(a.n_test, a.n_ood, a.n_shift)
    evaluate_splits(tests, {"this policy": [ag]}, a.cost)


VARIANTS = {   # name -> (recipe, arch, priors, hand-crafted graph features removed?)
    "RL from scratch": ("scratch", "mlp", "uniform", False),
    "Imitate + RL (MLP)": ("bc", "mlp", "uniform", False),
    "Imitate + RL (GNN)": ("bc", "gnn", "uniform", False),
    "Imitate + RL (prior-randomized)": ("bc", "mlp", "randomized", False),
    "Imitate + RL (no graph features)": ("bc", "mlp", "uniform", True),
}


def cmd_study(a):
    t0 = time.time()
    names = a.variants.split(",") if a.variants else list(VARIANTS)
    tests = build_tests(a.n_test, a.n_ood, a.n_shift)
    train_sets = {}
    for pr in {VARIANTS[n][2] for n in names}:
        train_sets[pr] = build_train(pr, a.n_train)
    print(f"data ready in {time.time() - t0:.0f}s\n")
    for pr, ts in train_sets.items():
        print(f"TRAIN[{pr}]: {describe(ts)}")
    for k, v in tests.items():
        print(f"TEST[{k}]: {describe(v)}")
    nomask = np.ones(N_FEATURES)
    nomask[GRAPH_FEATURES] = 0
    learned = {}
    for n in names:
        rec, arch, pr, nog = VARIANTS[n]
        learned[n] = [make_agent(rec, arch, sd, train_sets[pr], a.cost, a.iters, nomask if nog else None)
                      for sd in range(a.seeds)]
        print(f"  trained {a.seeds} x [{n}]  ({time.time() - t0:.0f}s elapsed)", flush=True)
    main = next(n for n in names if n.startswith("Imitate"))
    learned[main][0].save(a.policy_out)
    res = {"config": vars(a), "describe": {k: describe(v) for k, v in tests.items()},
           "splits": evaluate_splits(tests, learned, a.cost)}
    if a.sweep:
        print("\n=== accuracy / probes frontier (ID): one agent per probe cost, 3 seeds, recipe 'bc' ===")
        eps = tests["ID (4-7 switches)"]
        res["sweep"] = {}
        for nm, pol in list(BASELINES.items())[1:]:
            s = summarize(run_policy(pol, eps, a.cost))
            res["sweep"][nm] = [s]
            print(f"{nm:34s} cost -    acc {s['accuracy']:.3f}  probes {s['probes']:.2f}")
        for c in [float(x) for x in a.sweep.split(",")]:
            ags = [make_agent("bc", "mlp", sd, train_sets["uniform"], c, a.iters) for sd in range(min(3, a.seeds))]
            sums = [summarize(run_policy(ag.policy(True), eps, c)) for ag in ags]
            res["sweep"][f"cost {c}"] = sums
            print(f"{'Imitate + RL (MLP)':34s} cost {c:<5} acc {_fmt([s['accuracy'] for s in sums])}  "
                  f"probes {_fmt([s['probes'] for s in sums])}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(f"\nresults -> {a.out}; weights of '{main}' (seed 0) -> {a.policy_out}   (total {time.time() - t0:.0f}s)")
    if a.figs:
        try:
            from .plot import make_figures
            print("figures:", ", ".join(make_figures(a.out, a.figs)))
        except ImportError:
            print("matplotlib not installed: skipping figures (pip install matplotlib, then: python -m netsage.rl plot)")


def cmd_ceiling(a):
    from .ceiling import run_gate1
    run_gate1(a.topologies, a.large, tuple(int(x) for x in a.k.split(",")), a.samples, a.validate, a.seed, a.out)


def cmd_plot(a):
    from .plot import make_figures
    print("figures:", ", ".join(make_figures(a.results, a.out)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="netsage.rl")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sizes(p, train=True):
        if train:
            p.add_argument("--n-train", type=int, default=6000, help="size of the raw pool before the 50%% ambiguous curriculum")
        p.add_argument("--n-test", type=int, default=1000)
        p.add_argument("--n-ood", type=int, default=600)
        p.add_argument("--n-shift", type=int, default=600)

    d = sub.add_parser("data"); sizes(d); d.add_argument("--priors", choices=["uniform", "randomized"], default="uniform")
    t = sub.add_parser("train"); sizes(t)
    t.add_argument("--recipe", choices=["bc", "scratch"], default="bc")
    t.add_argument("--arch", choices=["mlp", "gnn"], default="mlp")
    t.add_argument("--priors", choices=["uniform", "randomized"], default="uniform")
    t.add_argument("--cost", type=float, default=0.05, help="reward penalty per probe (higher = fewer probes)")
    t.add_argument("--iters", type=int, default=1500)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no-graph-features", action="store_true")
    t.add_argument("--eval", action="store_true", help="quick comparison with the baselines on the ID split")
    t.add_argument("--out", default="rl_policy.npz")
    e = sub.add_parser("eval"); sizes(e, False)
    e.add_argument("--policy", default="rl_policy.npz"); e.add_argument("--cost", type=float, default=0.05)
    s = sub.add_parser("study"); sizes(s)
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--iters", type=int, default=1500)
    s.add_argument("--cost", type=float, default=0.05)
    s.add_argument("--variants", default="", help="comma-separated subset of: " + " | ".join(VARIANTS))
    s.add_argument("--sweep", default="0.02,0.15,0.3", help="extra probe costs for the frontier ('' to skip)")
    s.add_argument("--out", default="rl_results.json"); s.add_argument("--policy-out", default="rl_policy.npz")
    s.add_argument("--figs", default="figs", help="figure directory ('' to skip)")
    c = sub.add_parser("ceiling", help="Gate 1: how much headroom does a passive learned localiser have over rules?")
    c.add_argument("--topologies", type=int, default=10, help="random small topologies (4-7 switches)")
    c.add_argument("--large", type=int, default=6, help="random large topologies (9-12 switches)")
    c.add_argument("--k", default="1,2,3", help="numbers of simultaneous faults (exact enumeration; 4+ is too slow)")
    c.add_argument("--samples", type=int, default=1500, help="fault combinations sampled per topology for the rule baselines")
    c.add_argument("--validate", type=int, default=200, help="episodes for checking the abstraction against the real simulator (0 = skip)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default="ceiling_results.json")
    loc = sub.add_parser("localiser", help="Gate 2: learned multi-fault localiser vs rules")
    loc.add_argument("--train-n", type=int, default=120)
    loc.add_argument("--test-n", type=int, default=80)
    loc.add_argument("--epochs", type=int, default=10)
    loc.add_argument("--seed", type=int, default=42)

    prb = sub.add_parser("probing", help="Multi-fault active probing on top of learned belief")
    prb.add_argument("--test-n", type=int, default=50)
    prb.add_argument("--seed", type=int, default=42)

    dem = sub.add_parser("demo-multi", help="Narrated multi-fault live demo")
    dem.add_argument("--k", type=int, default=3)
    dem.add_argument("--seed", type=int, default=42)

    llm_p = sub.add_parser("llm-eval", help="Multi-fault LLM evaluation harness")
    llm_p.add_argument("--llm", default="scripted")
    llm_p.add_argument("--k", type=int, default=2)
    llm_p.add_argument("--n", type=int, default=10)
    llm_p.add_argument("--seed", type=int, default=42)

    at = sub.add_parser("autotrain", help="Run continuous background retraining service")
    at.add_argument("--interval", type=float, default=25.0)
    at.add_argument("--policy", default="rl_policy.npz")
    at.add_argument("--ml-model", default="ml_localiser.npz")

    p = sub.add_parser("plot"); p.add_argument("--results", default="rl_results.json"); p.add_argument("--out", default="figs")
    a = ap.parse_args(argv)

    def cmd_localiser(args):
        from . import localiser
        sys.argv = [sys.argv[0]] + (["--train-n", str(args.train_n), "--test-n", str(args.test_n), "--epochs", str(args.epochs), "--seed", str(args.seed)])
        localiser.main()

    def cmd_probing(args):
        from . import probing
        sys.argv = [sys.argv[0]] + (["--test-n", str(args.test_n), "--seed", str(args.seed)])
        probing.main()

    def cmd_demo_multi(args):
        from . import demo_multi
        sys.argv = [sys.argv[0]] + (["--k", str(args.k), "--seed", str(args.seed)])
        demo_multi.main()

    def cmd_llm_eval(args):
        from . import multifault_eval
        sys.argv = [sys.argv[0]] + (["--llm", str(args.llm), "--k", str(args.k), "--n", str(args.n), "--seed", str(args.seed)])
        multifault_eval.main()

    def cmd_autotrain(args):
        from . import continuous_trainer
        continuous_trainer.run_standalone_autotrain(args.interval, args.policy, args.ml_model)

    dispatch = {
        "data": cmd_data, "train": cmd_train, "eval": cmd_eval, "study": cmd_study, "plot": cmd_plot, "ceiling": cmd_ceiling,
        "localiser": cmd_localiser, "probing": cmd_probing, "demo-multi": cmd_demo_multi, "llm-eval": cmd_llm_eval,
        "autotrain": cmd_autotrain,
    }
    dispatch[a.cmd](a)


if __name__ == "__main__":
    main()
