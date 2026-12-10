"""Plain-assert tests; run with `python -m tests.test_pipeline` (pytest also works)."""
from netsage.detector import Detector
from netsage.evaluate import LINK_TARGETS, NODE_TARGETS
from netsage.investigator import validate_submission
from netsage.models import FAULT_KINDS, Fault
from netsage.pipeline import IncidentRunner
from netsage.rca import rank_candidates
from netsage.sim import SimBackend
from netsage.topology import Topology


def test_routing_and_backup_path():
    t = Topology.default()
    assert t.shortest_path("h1", "h4") == ["h1", "s1", "s2", "s3", "h4"]
    assert t.shortest_path("h1", "h4", avoid_links=frozenset(["s2-s3"])) == ["h1", "s1", "s4", "s3", "h4"]
    assert t.shortest_path("h1", "h3", avoid_nodes=frozenset(["s2"])) is None  # h3 is single-homed


def test_no_false_alarms_on_healthy_network():
    for seed in range(10):
        b, d = SimBackend(seed=seed), Detector()
        fired = []
        for _ in range(200):
            fired += d.feed(*b.tick())
        assert not fired, f"seed {seed}: false alarms {fired[:3]}"


def test_every_fault_type_is_detected():
    for kind in FAULT_KINDS:
        target = "s3" if kind == "blackhole" else "s2-s3"
        b, d = SimBackend(seed=3), Detector()
        for _ in range(25):
            d.feed(*b.tick())
        b.inject(Fault(kind, target))
        fired = []
        for _ in range(15):
            fired += d.feed(*b.tick())
        assert fired, f"{kind} was never detected"


def test_scorer_ranks_link_down_first_and_keeps_blackhole_tie():
    for fault, expect_top in (("link_down", "s2-s3"),):
        b, d = SimBackend(seed=5), Detector()
        for _ in range(25):
            d.feed(*b.tick())
        b.inject(Fault(fault, "s2-s3"))
        for _ in range(8):
            d.feed(*b.tick())
        c = rank_candidates(b.topo, b.routes(), d.recent(8))
        assert c[0].component == expect_top and c[0].hint == "link_down"
    # blackhole at s3 must leave switch + both links tied (this is what probes resolve)
    b, d = SimBackend(seed=5), Detector()
    for _ in range(25):
        d.feed(*b.tick())
    b.inject(Fault("blackhole", "s3"))
    for _ in range(8):
        d.feed(*b.tick())
    c = rank_candidates(b.topo, b.routes(), d.recent(8))
    tied = {x.component for x in c if abs(x.score - c[0].score) < 1e-6}
    assert tied == {"s3", "s2-s3", "h4-s3"}, tied


def test_probe_semantics():
    b = SimBackend(seed=1)
    b.inject(Fault("blackhole", "s3"))
    assert b.ping("h1", "s3")["reachable"]          # addressed to the blackholed node: answers
    assert not b.ping("h1", "h4")["reachable"]      # transiting it: dropped
    assert b.ping("s3", "h4")["reachable"]          # sourced from it: fine


def test_llm_mode_resolves_every_fault_type_and_fixes_it():
    runner = IncidentRunner()
    for kind in FAULT_KINDS:
        for target in (NODE_TARGETS if kind == "blackhole" else LINK_TARGETS):
            r = runner.run(Fault(kind, target), seed=11, mode="llm")
            assert r.detected, (kind, target)
            assert r.correct_component and r.correct_type, (kind, target, r.component, r.fault_type)
            assert r.recovered, (kind, target)


def test_wrong_diagnosis_does_not_recover():
    from netsage.models import Diagnosis
    b, d = SimBackend(seed=2), Detector()
    for _ in range(25):
        d.feed(*b.tick())
    b.inject(Fault("link_down", "s2-s3"))
    b.apply_action({"type": "restore_link", "target": "s1-s2"})   # wrong link
    for _ in range(10):
        d.feed(*b.tick())
    assert d.active(), "fixing the wrong component must not clear the anomaly"


def test_validation_rejects_hallucinations():
    t = Topology.default()
    good = {"root_cause_component": "s2-s3", "fault_type": "link_down", "confidence": 0.9,
            "causal_chain": ["x"], "evidence": ["y"],
            "recommended_action": {"type": "restore_link", "target": "s2-s3"}}
    assert validate_submission(t, good) == []
    assert validate_submission(t, {**good, "root_cause_component": "s9-s10"})
    assert validate_submission(t, {**good, "fault_type": "blackhole"})              # blackhole needs a switch
    assert validate_submission(t, {**good, "recommended_action": {"type": "format_disk", "target": "s2-s3"}})
    assert validate_submission(t, {**good, "evidence": []})


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")
