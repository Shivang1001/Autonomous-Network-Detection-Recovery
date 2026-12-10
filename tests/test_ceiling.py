"""Gate 1 tests: abstract observation model, exact Bayes-optimal ceiling, multi-fault episodes."""
import random

from netsage.rl import ceiling as C
from netsage.rl.multifault import greedy_setcover, make_multifault_episode, naive_topk
from netsage.topology import Link, Topology


def chain():
    """h1 - s1 - s2 - h2 with one monitored flow: three links in series, two transit switches."""
    nodes = {"h1": "host", "h2": "host", "s1": "switch", "s2": "switch"}
    links = [Link("h1", "s1"), Link("s1", "s2"), Link("h2", "s2")]
    topo = Topology(nodes, links, [("h1", "h2")])
    return topo, {f: topo.shortest_path(*f) for f in topo.flows}


def test_ceiling_matches_hand_computation_on_a_chain():
    """Single fault. link_down, packet_loss, congestion each leave a distinct per-link signal (3 links x 3 kinds = 9 fully
    identifiable cases of weight 1/15 each). high_latency on 3 links is one indistinguishable group (best single guess =
    1/15) and a blackhole at s1 vs s2 is another (best single guess = 1/10). Expected = 9/15 + 1/15 + 1/10 = 23/30."""
    w = C.World(*chain())
    c, n_sig, _ = C.ceiling(w, 1)
    assert abs(c - 23 / 30) < 1e-9, c
    assert n_sig == 9 + 1 + 1


def test_world_effects():
    w = C.World(*chain())
    by = {(a[0], a[1]): a for a in w.atoms}
    assert by[("link_down", "s1-s2")][2] == 1 and by[("link_down", "s1-s2")][5] != 0      # flow dead + 'down' bit
    assert by[("high_latency", "s1-s2")][4] == 1 and by[("high_latency", "s1-s2")][5] == 0   # latency, no link signal
    assert by[("blackhole", "s1")][2] == 1 and by[("blackhole", "s1")][5] == 0           # dead flow, healthy interfaces
    loss, late, links = w.abstract_observation(w.signature_of_faults(
        [type("F", (), {"kind": "packet_loss", "target": "s1-s2"})()]))
    assert loss == {"h1>h2"} and late == set() and links == {("s1-s2", "link_drops")}


def test_signature_roundtrip_to_anomalies():
    w = C.World(*chain())
    sig = w.signature_of_faults([type("F", (), {"kind": "congestion", "target": "h2-s2"})()])
    kinds = sorted((a.kind, a.subject) for a in w.to_anomalies(sig))
    assert kinds == [("flow_latency", "h1>h2"), ("link_drops", "h2-s2"), ("link_util", "h2-s2")]


def test_ceiling_is_an_upper_bound_for_the_rules():
    rng = random.Random(0)
    for seed in range(4):
        topo, routes = C._topology(seed, (4, 6))
        w = C.World(topo, routes)
        for k in (1, 2):
            c, _, configs = C.ceiling(w, k, keep_configs=True)
            r = C.evaluate_rules(w, configs, k, 1500, rng)
            for name, (acc, _) in r.items():
                assert acc <= c + 0.04, (seed, k, name, acc, c)         # sampling noise tolerance only
    assert 0 < c <= 1


def test_ceiling_falls_as_faults_overlap():
    topo, routes = C._topology(3, (5, 6))
    w = C.World(topo, routes)
    vals = [C.ceiling(w, k)[0] for k in (1, 2, 3)]
    assert vals[0] > vals[1] > vals[2], vals


def test_multifault_episodes_are_valid_and_reproducible():
    for k in (1, 2, 3):
        eps = [e for e in (make_multifault_episode(s, k) for s in range(40, 60)) if e]
        assert len(eps) >= 15
        for e in eps:
            assert len(e.truth) == k and e.anomalies
            assert set(e.truth) <= set(e.topo.links) | set(e.topo.switches())
    a, b = make_multifault_episode(123, 2), make_multifault_episode(123, 2)
    assert a.truth == b.truth


def test_passive_baselines_use_only_observations():
    e = make_multifault_episode(77, 2)
    assert e is not None
    truth, e.faults, e.backend = e.truth, None, None            # strip everything that could leak ground truth
    rng = random.Random(0)
    sc = greedy_setcover(e.topo, e.routes, e.anomalies, rng)
    nv = naive_topk(e.topo, e.routes, e.anomalies, 2)
    assert sc and len(nv) <= 2 and all(c in set(e.topo.links) | set(e.topo.switches()) for c in sc + nv)


def test_abstraction_matches_the_real_simulator_for_single_faults():
    agree = C.validate_abstraction(60, 1)
    assert agree["loss flows"] >= 0.85 and agree["link signals"] >= 0.85 and agree["latency flows"] >= 0.85, agree


def test_gate1_cli_smoke():
    from netsage.rl.__main__ import main
    import os, tempfile
    out = os.path.join(tempfile.mkdtemp(), "c.json")
    main(["ceiling", "--topologies", "2", "--large", "1", "--k", "1,2", "--samples", "60", "--validate", "15", "--out", out])
    assert os.path.exists(out)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")
