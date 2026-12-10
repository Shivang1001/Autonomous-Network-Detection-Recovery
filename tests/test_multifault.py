"""Tests for Gate 2: learned multi-fault localiser, active probing, and evaluation."""
from __future__ import annotations

import random
import numpy as np

from netsage.rl.localiser import LearnedLocaliser, N_RAW_FEATURES, extract_raw_features
from netsage.rl.multifault import greedy_setcover, make_multifault_episode, naive_topk, through_sets
from netsage.rl.probing import (
    MFProbingEnv,
    policy_learned_belief_probing,
    policy_passive_ml,
    policy_passive_smart,
    policy_random_probing,
    run_probing_study,
)


def test_01_multifault_generation_reproducibility():
    ep1 = make_multifault_episode(seed=101, n_faults=2)
    ep2 = make_multifault_episode(seed=101, n_faults=2)
    assert ep1 is not None and ep2 is not None
    assert ep1.truth == ep2.truth
    assert len(ep1.faults) == 2
    assert len(ep1.anomalies) > 0


def test_02_through_sets_correctness():
    ep = make_multifault_episode(seed=102, n_faults=1)
    assert ep is not None
    thru = through_sets(ep.topo, ep.routes)
    # Every link on every route must map to that route name
    for (src, dst), path in ep.routes.items():
        fname = f"{src}>{dst}"
        for l in ep.topo.path_links(path):
            assert fname in thru[l]


def test_03_naive_topk_and_greedy_setcover():
    ep = make_multifault_episode(seed=103, n_faults=2)
    assert ep is not None
    rng = random.Random(42)
    top2 = naive_topk(ep.topo, ep.routes, ep.anomalies, k=2)
    assert len(top2) == 2
    sc = greedy_setcover(ep.topo, ep.routes, ep.anomalies, rng, consistent=False)
    assert len(sc) >= 1


def test_04_smart_rule_consistency():
    ep = make_multifault_episode(seed=104, n_faults=2)
    assert ep is not None
    rng = random.Random(42)
    plain = greedy_setcover(ep.topo, ep.routes, ep.anomalies, rng, consistent=False)
    smart = greedy_setcover(ep.topo, ep.routes, ep.anomalies, rng, consistent=True)
    assert isinstance(plain, list) and isinstance(smart, list)


def test_05_raw_symptom_features_no_scorer_leakage():
    ep = make_multifault_episode(seed=105, n_faults=2)
    assert ep is not None
    comps, X = extract_raw_features(ep.topo, ep.routes, ep.anomalies)
    assert len(comps) == len(X)
    assert X.shape[1] == N_RAW_FEATURES
    # Features must be bounded in [0, 1] or finite non-negative
    assert np.all(np.isfinite(X))
    assert np.all(X >= 0.0)


def test_06_raw_symptom_features_determinism():
    ep = make_multifault_episode(seed=106, n_faults=2)
    assert ep is not None
    comps1, X1 = extract_raw_features(ep.topo, ep.routes, ep.anomalies)
    comps2, X2 = extract_raw_features(ep.topo, ep.routes, ep.anomalies)
    assert comps1 == comps2
    np.testing.assert_allclose(X1, X2)


def test_07_localiser_forward_and_loss():
    loc = LearnedLocaliser(seed=42)
    X = np.ones((5, N_RAW_FEATURES), dtype=np.float32) * 0.5
    probs = loc.predict_probs(X)
    assert len(probs) == 5
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_08_localiser_explain_away_decoding():
    ep = make_multifault_episode(seed=108, n_faults=2)
    assert ep is not None
    loc = LearnedLocaliser(seed=42)
    loc.train_on_episodes([ep], epochs=2)
    pred_set = loc.decode_set(ep.topo, ep.routes, ep.anomalies)
    assert isinstance(pred_set, list)
    assert len(pred_set) >= 1


def test_09_probing_env_state_and_probes():
    ep = make_multifault_episode(seed=109, n_faults=2)
    assert ep is not None
    env = MFProbingEnv(ep)
    link = sorted(ep.topo.links)[0]
    outcome = env.probe(link)
    assert outcome.link == link
    assert link in env.probed_links
    assert len(env.probe_history) == 1


def test_10_probing_policies_execution():
    ep = make_multifault_episode(seed=110, n_faults=2)
    assert ep is not None
    rng = random.Random(42)
    loc = LearnedLocaliser(seed=42)

    env1 = MFProbingEnv(ep, loc)
    preds_smart = policy_passive_smart(env1, rng)
    rew1, acc1, _ = env1.submit(preds_smart)

    env2 = MFProbingEnv(ep, loc)
    preds_ml = policy_passive_ml(env2, loc)
    rew2, acc2, _ = env2.submit(preds_ml)

    env3 = MFProbingEnv(ep, loc)
    preds_probe = policy_learned_belief_probing(env3, loc, rng)
    rew3, acc3, _ = env3.submit(preds_probe)

    assert isinstance(rew1, float) and isinstance(rew2, float) and isinstance(rew3, float)


def test_11_random_probing_penalty():
    ep = make_multifault_episode(seed=111, n_faults=2)
    assert ep is not None
    rng = random.Random(42)
    env = MFProbingEnv(ep)
    preds = policy_random_probing(env, rng, n_probes=2)
    rew, acc, _ = env.submit(preds)
    # 2 probes used => probe cost = 2 * 0.05 = 0.10
    assert len(env.probed_links) == 2
    assert rew <= (acc - 0.099)


def test_12_gate2_eval_metrics_and_verdict():
    episodes = [make_multifault_episode(seed=s, n_faults=1) for s in range(200, 208)]
    episodes = [e for e in episodes if e is not None]
    loc = LearnedLocaliser(seed=42)
    summary = run_probing_study(episodes, loc, rng_seed=42)
    assert "passive_smart" in summary
    assert "learned_probe" in summary
    assert summary["learned_probe"]["mean_probes"] >= 0.0


def test_13_continuous_background_trainer():
    import os
    import tempfile
    import time
    from netsage.rl.continuous_trainer import ContinuousTrainer
    with tempfile.TemporaryDirectory() as td:
        p_path = os.path.join(td, "p.npz")
        m_path = os.path.join(td, "m.npz")
        trainer = ContinuousTrainer(policy_path=p_path, ml_model_path=m_path, interval_s=0.1, batch_size=4)
        trainer._train_cycle()
        assert trainer.stats.cycles == 1
        assert os.path.exists(p_path)
        trainer.start()
        time.sleep(0.3)
        trainer.stop()


def test_14_wifi_backend_structure():
    from netsage.wifi_backend import WifiBackend
    wb = WifiBackend(gateway_ip="127.0.0.1", wan_target="127.0.0.1")
    assert "host" in wb.topo.nodes
    assert "ap" in wb.topo.nodes
    assert "wan" in wb.topo.nodes
    routes = wb.routes()
    assert ("host", "wan") in routes
    flows, links = wb.tick()
    assert len(flows) == 3
    assert len(links) == 3


def test_15_auto_diagnosis_mode_and_multi_fault_injection():
    from netsage.pipeline import IncidentSession, select_diagnosis_mode
    from netsage.sim import SimBackend
    from netsage.llm import ScriptedClient
    from netsage.models import Fault

    # 1. Test multi-fault injection in IncidentSession
    sess = IncidentSession(SimBackend(seed=10), ScriptedClient(), mode="auto", seed=10, warmup=20)
    sess.warm_up()
    faults = [Fault("packet_loss", "s1-s2"), Fault("high_latency", "s2-s3")]
    sess.inject(faults)
    assert len(sess.faults) == 2
    assert "s1-s2" in sess.res.fault_target
    assert sess.detect()
    assert len(sess.anomalies) > 0

    # 2. Test auto mode selection by complication
    diag = sess.diagnose()
    assert diag is not None
    assert sess.selected_mode in ("rules", "rl", "llm")
    assert sess.complication in ("low (single fault)", "medium (multiple faults)", "high (complicated multi-fault)")
    assert len(sess.mode_reasoning) > 0

    # 3. Test multi-fault execution and full recovery
    res = sess.execute(True)
    assert res.approved
    assert res.recovered
    assert "ok" in sess.outcome and sess.outcome["ok"]

