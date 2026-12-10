"""Tests for the learning-to-probe package (numpy only)."""
import json
import os
import random
import tempfile

import numpy as np

from netsage.models import Fault
from netsage.pipeline import IncidentSession
from netsage.rl.agent import Agent, GraphNet, action_probs
from netsage.rl.data import build_tests, weights_to_kinds
from netsage.rl.env import N_FEATURES, make_dataset
from netsage.rl.evaluate import average_rows, paired_bootstrap, run_policy, summarize
from netsage.rl.live import RLInvestigator
from netsage.rl.policies import expert_policy, infogain_policy, rules_policy
from netsage.rl.topogen import random_topology
from netsage.sim import SimBackend


def test_random_topologies_are_connected_with_flows():
    for seed in range(40):
        rng = random.Random(seed)
        topo = random_topology(rng, rng.randint(4, 12))
        assert 5 <= len(topo.flows) <= 9
        for s, d in topo.flows:
            assert topo.shortest_path(s, d) is not None, f"seed {seed}: {s}>{d} unreachable"


def test_datasets_are_reproducible_from_seeds():
    a, b = make_dataset(8, 4242), make_dataset(8, 4242)
    assert [(e.fault.kind, e.fault.target, e.comps) for e in a] == [(e.fault.kind, e.fault.target, e.comps) for e in b]
    assert [(e.fault.kind, e.fault.target) for e in a] != [(e.fault.kind, e.fault.target) for e in make_dataset(8, 9999)]


def test_features_have_fixed_width_for_any_topology_size():
    small, big = make_dataset(5, 1, (4, 5)), make_dataset(5, 50, (10, 12))
    assert {e.features(6).shape[1] for e in small + big} == {N_FEATURES}
    assert big[0].n > small[0].n


def test_gradients_match_finite_differences_for_mlp_and_gnn():
    rng = np.random.default_rng(0)
    for graph in (False, True):
        net = GraphNet([5, 7, 6, 3], rng, graph=graph)
        X, Wt = rng.normal(size=(6, 5)), rng.normal(size=(6, 3))
        A = rng.random((6, 6)); A /= A.sum(1, keepdims=True)
        loss = lambda: float((net.forward(X, A)[0] * Wt).sum())
        grads = net.backward(net.forward(X, A)[1], Wt)
        assert len(grads) == len(net.params) == (8 if graph else 6)
        for p, g in zip(net.params, grads):
            for k in range(min(8, p.size)):
                idx = np.unravel_index(k, p.shape)
                old = p[idx]
                p[idx] = old + 1e-6; up = loss()
                p[idx] = old - 1e-6; dn = loss()
                p[idx] = old
                assert abs((up - dn) / 2e-6 - g[idx]) < 1e-5, (graph, idx)


def test_entropy_gradient_formula():
    z = np.random.default_rng(1).normal(size=6)

    def H(z):
        p = np.exp(z - z.max()); p /= p.sum()
        return -(p * np.log(p)).sum()

    p = np.exp(z - z.max()); p /= p.sum()
    analytic = -p * (np.log(p) + H(z))
    for i in range(6):
        e = np.zeros(6); e[i] = 1e-6
        assert abs((H(z + e) - H(z - e)) / 2e-6 - analytic[i]) < 1e-6


def test_policies_never_read_ground_truth_and_act_validly():
    eps = make_dataset(60, 777)
    saved = [e.fault for e in eps]
    for e in eps:
        e.fault = None                                              # any access to ep.fault / ep.truth would raise
    rng = random.Random(0)
    for pol in (rules_policy, expert_policy, infogain_policy, Agent(seed=0).policy(True), Agent(seed=0, arch="gnn").policy(True)):
        for e in eps:
            e.reset()
            for _ in range(8):
                kind, i = pol(e, 6, rng)
                assert kind in ("probe", "submit") and 0 <= i < e.n
                if kind == "submit":
                    break
                assert e.is_link[i] and not e.probed[i]
                e.backend.rng = random.Random(0)
                e.probe(i)
    for e, f in zip(eps, saved):
        e.fault = f


def test_action_mask_blocks_invalid_probes():
    ep = make_dataset(1, 5)[0]
    out = np.zeros((ep.n, 2))
    p = action_probs(out, ep, allow_probe=True)
    assert p[:ep.n][~ep.is_link].sum() < 1e-12 and p[:ep.n].sum() > 0
    ep.probed[:] = True
    assert action_probs(out, ep, True)[:ep.n].sum() < 1e-12
    assert action_probs(out, ep, False)[:ep.n].sum() < 1e-12


def test_expert_beats_rules_and_imitation_learns_it_for_both_architectures():
    train, test = make_dataset(300, 1), make_dataset(200, 90000)
    rules = summarize(run_policy(rules_policy, test))
    assert summarize(run_policy(expert_policy, test))["accuracy"] > rules["accuracy"] + 0.03
    for arch in ("mlp", "gnn"):
        ag = Agent(seed=0, arch=arch)
        ag.pretrain(train, expert_policy, epochs=2)
        assert summarize(run_policy(ag.policy(True), test))["accuracy"] >= rules["accuracy"], arch


def test_save_load_roundtrip_preserves_behaviour():
    ag = Agent(seed=3, arch="gnn", probe_bias=1.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.npz")
        ag.save(path)
        ag2 = Agent.load(path)
    for ep in make_dataset(10, 31):
        assert ag.act(ep, 6) == ag2.act(ep, 6)
    assert ag2.arch == "gnn"


def test_run_policy_gives_every_policy_identical_probe_noise():
    eps = make_dataset(40, 555)
    assert run_policy(expert_policy, eps) == run_policy(expert_policy, eps)


def test_paired_bootstrap():
    rows = [{"reward": 0.9, "kind": "x", "correct": 1, "probes": 0, "ambiguous": False}] * 50
    better = [dict(r, reward=1.0) for r in rows]
    assert paired_bootstrap(rows, rows) == (0.0, 0.0, 0.0)
    m, lo, hi = paired_bootstrap(better, rows)
    assert abs(m - 0.1) < 1e-9 and lo > 0.09
    assert average_rows([rows, better])[0]["reward"] == 0.95


def test_prior_weights_and_test_splits():
    kinds = weights_to_kinds([0.0, 0.0, 0.0, 0.0, 1.0])
    assert set(kinds) == {"link_down", "high_latency", "packet_loss", "congestion", "blackhole"} and kinds.count("blackhole") > 15
    t = build_tests(30, 20, 30)
    assert len(t) == 4
    assert sum(e.fault.kind == "blackhole" for e in t["SHIFT blackhole-heavy"]) > sum(e.fault.kind == "blackhole" for e in t["ID (4-7 switches)"])


def test_live_investigator_on_a_running_incident_and_pipeline_mode():
    train = make_dataset(300, 1)
    ag = Agent(seed=0)
    ag.pretrain(train, expert_policy, epochs=2)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.npz")
        ag.save(path)
        s = IncidentSession(SimBackend(seed=1), None, "rl", 1, 25, policy=path)
        s.warm_up(); s.inject(Fault("link_down", "s2-s3")); s.detect()
        diag = s.diagnose()
        assert diag.source == "rl" and diag.component == "s2-s3" and diag.fault_type == "link_down"
        assert s.execute(True).recovered
        inv = RLInvestigator(path).diagnose(SimBackend(seed=2), [], [])
        assert inv is None                                          # no candidates -> no diagnosis, no crash
    s2 = IncidentSession(SimBackend(seed=1), None, "rl", 1, 25, policy="/nonexistent/p.npz")
    s2.warm_up(); s2.inject(Fault("link_down", "s2-s3")); s2.detect()
    d2 = s2.diagnose()
    assert d2.source == "rules-fallback" and "unavailable" in s2.llm_error


def test_study_cli_smoke_end_to_end():
    from netsage.rl.__main__ import main
    with tempfile.TemporaryDirectory() as d:
        out, pol, figs = (os.path.join(d, "r.json"), os.path.join(d, "p.npz"), os.path.join(d, "figs"))
        main(["study", "--seeds", "1", "--iters", "40", "--n-train", "300", "--n-test", "40", "--n-ood", "30",
              "--n-shift", "30", "--variants", "Imitate + RL (MLP),Imitate + RL (GNN)", "--sweep", "0.1",
              "--out", out, "--policy-out", pol, "--figs", figs])
        res = json.load(open(out))
        assert set(res["splits"]) == set(build_tests(1, 1, 1))
        e = res["splits"]["ID (4-7 switches)"]
        assert set(e["learned"]) == {"Imitate + RL (MLP)", "Imitate + RL (GNN)"} and len(e["vs_expert"]["Imitate + RL (MLP)"]) == 3
        assert os.path.exists(pol) and "cost 0.1" in res["sweep"]
        try:
            import matplotlib  # noqa: F401
            assert len(os.listdir(figs)) == 3
        except ImportError:
            pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")
