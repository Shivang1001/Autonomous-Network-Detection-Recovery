"""Gate 1: how much headroom does a *passive* (no-probe) learned localiser have over hand-written rules?

Idea. Under a fixed observation model, different fault combinations can produce IDENTICAL symptoms. No passive method,
learned or hand-written, can tell those apart. For a given topology we enumerate every fault combination, group them by
the symptoms they produce (their "signature"), and compute the Bayes-optimal exact-set accuracy:

        ceiling = sum over signatures of  max over component-sets S of  P(S, signature)

(for each signature, always answer the most probable component-set). Hand-written rules can only be compared fairly
with this number if they see the same noise-free observation, so they are evaluated on the signature too.

Observation model (what the monitoring layer can see), per flow and per link:
    dead     flow is lost completely            <- link_down, blackhole (switch drops transit traffic)
    partial  flow shows partial loss            <- packet_loss
    lat      flow shows high RTT (if not dead)  <- high_latency, congestion
    link bits per link: down / drops / util      <- link_down; packet_loss, congestion (drops); congestion (util)
Prior over fault combinations: each fault draws a kind uniformly, then a target uniformly from that kind's pool
(carried links, or transit switches for blackholes), targets distinct. This matches the episode generator.

Limits (be explicit in the report): the ceiling is for THIS observation model. Richer observations (RTT magnitudes,
per-hop timing, onset order) could break ties it cannot, and probes break them by definition.
"""
from __future__ import annotations

import json
import math
import random
import time
from itertools import combinations

import numpy as np

from ..models import Anomaly, Fault
from .multifault import greedy_setcover, make_multifault_episode, naive_topk
from .topogen import random_topology

LINK_KINDS = ("link_down", "packet_loss", "high_latency", "congestion")
BIT_NAMES = ("link_down", "link_drops", "link_util")        # bit offsets 0,1,2 per link


class World:
    """Abstract observation model for one topology + routing."""

    def __init__(self, topo, routes):
        self.topo, self.routes = topo, routes
        self.flows = [f"{s}>{d}" for (s, d) in routes]
        fid = {f: i for i, f in enumerate(self.flows)}
        link_mask, sw_mask = {}, {}
        for (s, d), p in routes.items():
            bit = 1 << fid[f"{s}>{d}"]
            for l in topo.path_links(p):
                link_mask[l] = link_mask.get(l, 0) | bit
            for n in p[1:-1]:
                if topo.nodes[n] == "switch":
                    sw_mask[n] = sw_mask.get(n, 0) | bit
        self.links, self.switches = sorted(link_mask), sorted(sw_mask)
        self.link_bit = {l: 3 * i for i, l in enumerate(self.links)}
        # atom = (kind, target, dead, partial, lat, link_bits, prior_weight)
        atoms = []
        for kind in LINK_KINDS:
            for l in self.links:
                m, b = link_mask[l], self.link_bit[l]
                eff = {"link_down": (m, 0, 0, 1 << b), "packet_loss": (0, m, 0, 1 << (b + 1)),
                       "high_latency": (0, 0, m, 0), "congestion": (0, 0, m, (1 << (b + 1)) | (1 << (b + 2)))}[kind]
                atoms.append((kind, l, *eff, 1.0 / (5 * len(self.links))))
        for n in self.switches:
            atoms.append(("blackhole", n, sw_mask[n], 0, 0, 0, 1.0 / (5 * len(self.switches))))
        self.atoms = atoms
        self.component_prior = {}
        for a in atoms:
            self.component_prior[a[1]] = self.component_prior.get(a[1], 0.0) + a[6]
        self._index = {(a[0], a[1]): i for i, a in enumerate(atoms)}

    # -- signatures ------------------------------------------------------------
    @staticmethod
    def _sig(parts):
        dead = partial = lat = bits = 0
        for a in parts:
            dead |= a[2]; partial |= a[3]; lat |= a[4]; bits |= a[5]
        return (dead, partial & ~dead, lat & ~dead, bits)

    def signature_of_faults(self, faults) -> tuple:
        return self._sig([self.atoms[self._index[(f.kind, f.target)]] for f in faults])

    def to_anomalies(self, sig) -> list[Anomaly]:
        """What the real detector would report for this noise-free signature (input for the rule baselines)."""
        dead, partial, lat, bits = sig
        out = []
        for i, f in enumerate(self.flows):
            m = 1 << i
            if (dead | partial) & m:
                out.append(Anomaly(0, "flow_loss", f, 1.0))
            if lat & m:
                out.append(Anomaly(0, "flow_latency", f, 1.0))
        for l in self.links:
            for off, name in enumerate(BIT_NAMES):
                if (bits >> (self.link_bit[l] + off)) & 1:
                    out.append(Anomaly(0, name, l, 1.0))
        return out

    def abstract_observation(self, sig):
        """(loss flows, latency flows, link signals) as sets, for comparison with real detector output."""
        dead, partial, lat, bits = sig
        loss = {f for i, f in enumerate(self.flows) if (dead | partial) >> i & 1}
        late = {f for i, f in enumerate(self.flows) if lat >> i & 1}
        links = {(l, name) for l in self.links for off, name in enumerate(BIT_NAMES)
                 if (bits >> (self.link_bit[l] + off)) & 1}
        return loss, late, links


def ceiling(world: World, k: int, keep_configs: bool = False):
    """Exact Bayes-optimal exact-set accuracy for k simultaneous faults on this topology.
    Returns (ceiling, number_of_distinct_signatures, configs or None)."""
    atoms, groups, total = world.atoms, {}, 0.0
    configs = [] if keep_configs else None
    for idx in combinations(range(len(atoms)), k):
        targets = {atoms[i][1] for i in idx}
        if len(targets) < k:
            continue
        w = 1.0
        for i in idx:
            w *= atoms[i][6]
        sig = World._sig([atoms[i] for i in idx])
        S = frozenset(targets)
        g = groups.setdefault(sig, {})
        g[S] = g.get(S, 0.0) + w
        total += w
        if keep_configs:
            configs.append((w, idx, sig))
    best = sum(max(g.values()) for g in groups.values())
    return best / total, len(groups), configs


def evaluate_rules(world: World, configs, k: int, n_samples: int, rng: random.Random) -> dict:
    """Exact-set accuracy / recall of the two hand-written rules on configs sampled from the prior."""
    sample = rng.choices(configs, weights=[c[0] for c in configs], k=n_samples)
    acc = {"naive": [0, 0.0], "setcover": [0, 0.0], "setcover_prior": [0, 0.0], "setcover_smart": [0, 0.0]}
    for _, idx, sig in sample:
        truth = frozenset(world.atoms[i][1] for i in idx)
        an = world.to_anomalies(sig)
        preds = {"naive": set(naive_topk(world.topo, world.routes, an, k)),
                 "setcover": set(greedy_setcover(world.topo, world.routes, an, rng)),
                 "setcover_prior": set(greedy_setcover(world.topo, world.routes, an, rng, prior=world.component_prior)),
                 "setcover_smart": set(greedy_setcover(world.topo, world.routes, an, rng, consistent=True))}
        for name, p in preds.items():
            acc[name][0] += p == truth
            acc[name][1] += len(p & truth) / len(truth)
    return {name: (v[0] / n_samples, v[1] / n_samples) for name, v in acc.items()}


def _topology(seed, sizes):
    rng = random.Random(seed)
    topo = random_topology(rng, rng.randint(*sizes))
    return topo, {f: topo.shortest_path(*f) for f in topo.flows}


def validate_abstraction(n: int, k: int, seed0: int = 700000, sizes=(4, 7)) -> dict:
    """Does the abstract observation model match what the REAL simulator + detector produce?"""
    agree = {"loss flows": 0, "latency flows": 0, "link signals": 0, "all three": 0}
    cnt, s = 0, seed0
    while cnt < n:
        ep = make_multifault_episode(s, k, sizes)
        s += 1
        if ep is None:
            continue
        cnt += 1
        world = World(ep.topo, ep.routes)
        a_loss, a_lat, a_link = world.abstract_observation(world.signature_of_faults(ep.faults))
        r_loss = {a.subject for a in ep.anomalies if a.kind == "flow_loss"}
        r_lat = {a.subject for a in ep.anomalies if a.kind == "flow_latency"}
        r_link = {(a.subject, a.kind) for a in ep.anomalies if a.kind.startswith("link_")}
        ok = (a_loss == r_loss, a_lat == r_lat, a_link == r_link)
        for key, v in zip(("loss flows", "latency flows", "link signals"), ok):
            agree[key] += v
        agree["all three"] += all(ok)
    return {key: v / cnt for key, v in agree.items()}


def run_gate1(n_small=10, n_large=6, ks=(1, 2, 3), samples=1500, validate=200, seed0=0, out=None, log=print):
    rng = random.Random(seed0)
    rows = {}
    log(f"{'network':16s} {'faults':>6s} {'topos':>5s} | {'ceiling':>8s} {'set-cover':>10s} {'naive':>8s} | "
        f"{'gap (ceil - set-cover)':>24s} | {'SC recall':>9s} {'SC+prior*':>10s} {'gap vs SC+prior*':>17s} | signatures")
    for label, sizes, n_topo in (("small (4-7 sw)", (4, 7), n_small), ("large (9-12 sw)", (9, 12), n_large)):
        for k in ks:
            cs, sc, nv, scr, scp, scs, sigs, nconf, secs = [], [], [], [], [], [], [], [], []
            for t in range(n_topo):
                topo, routes = _topology(seed0 * 1000 + t + (0 if sizes[0] == 4 else 500), sizes)
                world = World(topo, routes)
                if len(world.atoms) < k + 1:
                    continue
                t0 = time.time()
                c, n_sig, configs = ceiling(world, k, keep_configs=True)
                secs.append(time.time() - t0); nconf.append(len(configs))
                r = evaluate_rules(world, configs, k, samples, rng)
                cs.append(c); sc.append(r["setcover"][0]); nv.append(r["naive"][0]); scr.append(r["setcover"][1]); scp.append(r["setcover_prior"][0]); scs.append(r["setcover_smart"][0])
                sigs.append(n_sig)
            gap = np.array(cs) - np.array(sc)
            se = gap.std(ddof=1) / math.sqrt(len(gap)) if len(gap) > 1 else float("nan")
            rows[f"{label}|k={k}"] = {"ceiling": float(np.mean(cs)), "setcover": float(np.mean(sc)), "naive": float(np.mean(nv)),
                                      "setcover_recall": float(np.mean(scr)), "setcover_prior": float(np.mean(scp)), "gap": float(gap.mean()), "gap_se": float(se),
                                      "gap_vs_prior_rule": float(np.mean(cs) - np.mean(scp)), "setcover_smart": float(np.mean(scs)),
                                      "gap_vs_smart_rule": float(np.mean(cs) - np.mean(scs)),
                                      "exact_inference_configs": float(np.mean(nconf)), "exact_inference_seconds": float(np.mean(secs)),
                                      "topologies": len(cs)}
            log(f"{label:16s} {k:6d} {len(cs):5d} | {np.mean(cs):8.1%} {np.mean(sc):10.1%} {np.mean(nv):8.1%} | "
                f"{gap.mean():+10.1%} ± {se:5.1%}{'':>6s} | {np.mean(scr):9.1%} {np.mean(scp):10.1%} {np.mean(cs) - np.mean(scp):+17.1%} | {np.mean(sigs):.0f}")
    verdict_gaps = [v["gap"] for key, v in rows.items() if not key.endswith("k=1") and not key.endswith("k=0")]
    mean_gap = float(np.mean(verdict_gaps)) if verdict_gaps else float("nan")
    log(f"\nPRE-REGISTERED RULE: proceed with a learned passive localiser only if mean headroom (ceiling - set-cover) "
        f"over k>=2 is >= 5 points.\nMeasured mean headroom over k>=2: {mean_gap:+.1%}  ->  "
        f"{'HEADROOM EXISTS: build the learned localiser' if mean_gap >= 0.05 else 'NO PASSIVE HEADROOM: drop the passive-ML claim, keep probing as the contribution'}")
    log("\nPOST-HOC: how much of the gap does a SMARTER hand-written rule close?   (SC+smart = set-cover that also knows a link without a counter signal cannot cause loss)")
    log(f"{'network':16s} {'faults':>6s} | {'ceiling':>8s} {'set-cover':>10s} {'SC+smart':>9s} | {'gap closed by smart rule':>26s} | {'gap still open':>14s}")
    for key, v in rows.items():
        label, k = key.split("|k=")
        closed = (v["setcover_smart"] - v["setcover"]) / max(v["ceiling"] - v["setcover"], 1e-9)
        log(f"{label:16s} {k:>6s} | {v['ceiling']:8.1%} {v['setcover']:10.1%} {v['setcover_smart']:9.1%} | {closed:26.0%} | {v['gap_vs_smart_rule']:+14.1%}")
    log("\nCOST OF EXACT BAYESIAN INFERENCE (enumerate every fault combination, per topology):")
    for key, v in rows.items():
        log(f"  {key:22s} {v['exact_inference_configs']:12,.0f} combinations   {v['exact_inference_seconds']:7.2f} s")
    log("\n* SC+prior = set-cover that breaks exact ties toward the likelier component using the true fault frequencies. "
        "POST-HOC diagnostic added after seeing the first result; it does not change the pre-registered verdict above.")
    val = {}
    if validate:
        log("\nDoes the abstract observation model match the real simulator + detector? (agreement, small networks)")
        for k in ks[:2]:
            val[k] = validate_abstraction(validate, k)
            log(f"  {k} fault(s), {validate} episodes: " + ", ".join(f"{key} {v:.0%}" for key, v in val[k].items()))
    result = {"rows": rows, "mean_gap_k>=2": mean_gap, "validation": val,
              "config": {"n_small": n_small, "n_large": n_large, "ks": list(ks), "samples": samples, "seed0": seed0}}
    if out:
        json.dump(result, open(out, "w"), indent=1, default=float)
        log(f"\nresults -> {out}")
    return result
