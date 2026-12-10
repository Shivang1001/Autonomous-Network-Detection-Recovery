"""Datasets are defined by SEEDS, not files: the same call always regenerates the same episodes.

An episode = random topology (sizes below) + one injected fault, simulated, detected and scored.
Splits use disjoint seed ranges, so train and test can never share a topology/fault.

    train (uniform)      seeds from 1        4-7 switches, fault kinds uniform
    train (randomized)   seeds from 1e6      4-7 switches, a different RANDOM fault mix per sub-pool (prior randomisation)
    test ID              seeds from 100000   4-7 switches, uniform           -> same distribution as training
    test UNSEEN LARGER   seeds from 200000   9-12 switches                   -> topology-size generalisation
    test SHIFT blackhole seeds from 300000   4-7 switches, 64% blackholes    -> fault-prior shift
    test SHIFT latency   seeds from 400000   4-7 switches, 64% high latency  -> fault-prior shift
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..models import FAULT_KINDS
from .env import make_dataset

TRAIN_SWITCHES, OOD_SWITCHES = (4, 7), (9, 12)
MIXES = {
    "uniform": FAULT_KINDS,
    "blackhole_heavy": FAULT_KINDS + ("blackhole",) * 6,
    "latency_heavy": FAULT_KINDS + ("high_latency",) * 6,
}


def weights_to_kinds(w) -> tuple:
    """Fault-kind weights -> a tuple to sample from (every kind keeps >= 1 slot so nothing vanishes)."""
    return tuple(k for k, wi in zip(FAULT_KINDS, w) for _ in range(max(1, round(float(wi) * 20))))


def curriculum(pool):
    """Training set that is 50% ambiguous (tied-candidate) episodes. Without this, probing is rarely useful in the
    data and RL collapses to 'never probe' (measured: 1 of 5 seeds discovered probing without it)."""
    amb = [e for e in pool if e.ambiguous()]
    rest = [e for e in pool if not e.ambiguous()][:len(amb)]
    return amb + rest


def build_train(priors: str = "uniform", n: int = 6000, curriculum_on: bool = True):
    if priors == "uniform":
        pool = make_dataset(n, 1, TRAIN_SWITCHES)
    elif priors == "randomized":
        rng, pool, per = np.random.default_rng(0), [], max(n // 12, 50)
        for m in range(12):                                   # 12 sub-pools, each with its own random fault mix
            pool += make_dataset(per, 1_000_000 + m * 5000, TRAIN_SWITCHES, weights_to_kinds(rng.dirichlet(np.ones(5))))
    else:
        raise ValueError(priors)
    return curriculum(pool) if curriculum_on else pool


def build_tests(n_test=1000, n_ood=600, n_shift=600) -> dict:
    return {
        "ID (4-7 switches)": make_dataset(n_test, 100_000, TRAIN_SWITCHES),
        "UNSEEN LARGER (9-12 switches)": make_dataset(n_ood, 200_000, OOD_SWITCHES),
        "SHIFT blackhole-heavy": make_dataset(n_shift, 300_000, TRAIN_SWITCHES, MIXES["blackhole_heavy"]),
        "SHIFT latency-heavy": make_dataset(n_shift, 400_000, TRAIN_SWITCHES, MIXES["latency_heavy"]),
    }


def describe(episodes) -> dict:
    kinds = Counter(e.fault.kind for e in episodes)
    n = len(episodes)
    return {"episodes": n, "avg_components": round(float(np.mean([e.n for e in episodes])), 1),
            "ambiguous_share": round(sum(e.ambiguous() for e in episodes) / n, 3),
            "rules_top1_accuracy": round(sum(e.cands[0].component == e.fault.target for e in episodes) / n, 3),
            "fault_mix": {k: round(kinds[k] / n, 3) for k in FAULT_KINDS}}
