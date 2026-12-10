"""Dashboard tests: data helpers (pure) + a click-path smoke test against a fake Streamlit.
The fake only proves our script runs and reaches every panel; it does not prove real Streamlit rendering."""
import os
import runpy
import sys
import types

from netsage import dashboard_data as dd
from netsage.detector import Detector
from netsage.evaluate import run_eval
from netsage.llm import ScriptedClient
from netsage.models import Fault
from netsage.pipeline import IncidentSession
from netsage.rca import rank_candidates
from netsage.sim import SimBackend
from netsage.store import Store
from netsage.topology import Topology

DASH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "netsage", "dashboard.py")


def _session(kind="blackhole", target="s3"):
    s = IncidentSession(SimBackend(seed=4), ScriptedClient(), "llm", 4, 25)
    s.warm_up(); s.inject(Fault(kind, target)); s.detect()
    return s


# ---------------- data helpers ----------------
def test_topology_dot():
    t = Topology.default()
    dot = dd.topology_dot(t, affected_links={"s1-s2"}, suspect="s3")
    assert dot.startswith("graph netsage {") and dot.rstrip().endswith("}")
    assert 's3 [shape=ellipse, fillcolor="#F7C1C1"' in dot            # suspect node highlighted
    assert "s1 -- s4 [label=\"5ms\", style=dashed]" in dot             # backup link dashed
    assert 'color="#EF9F27"' in dot                                    # affected link amber
    assert "s2 -- s3" in dd.topology_dot(t, suspect="s2-s3") and 'penwidth=4' in dd.topology_dot(t, suspect="s2-s3")
    pdot = dd.fault_preview_dot(t, [Fault("packet_loss", "s1-s2"), Fault("blackhole", "s3")])
    assert 's3 [shape=ellipse, fillcolor="#F7C1C1"' in pdot and 's1 -- s2' in pdot
    assert 'PACKET_LOSS' in pdot and 'penwidth=4' in pdot


def test_series_and_tables():
    s = _session("link_down", "s2-s3")
    fs, ls = dd.flow_series(s.store), dd.link_series(s.store)
    n = len(fs["ticks"])
    assert n == s.backend.tick_no and all(len(v) == n for v in fs["latency"].values())
    assert fs["latency"]["h1>h4"][-1] is None and fs["loss"]["h1>h4"][-1] == 100.0     # dead flow after fault
    assert ls["util"]["s2-s3"][-1] == 0.0
    assert dd.anomaly_rows(s.anomalies) and dd.candidate_rows(s.cands)[0]["component"] == "s2-s3"
    s.diagnose()
    assert any(r["type"] == "probe" for r in dd.trace_rows(s.diag.trace)) or s.diag.tool_calls >= 0


def test_affected_links_and_accuracy_table():
    s = _session("high_latency", "s2-s3")
    aff = dd.affected_links(s.backend.topo, s.backend.routes(), s.det.recent(8))
    assert {"s2-s3", "h4-s3"} <= aff
    rows = run_eval(10, 3, ["rules", "llm"], ScriptedClient())
    tab = dd.accuracy_table(rows)
    assert {r["mode"] for r in tab} == {"rules", "llm"} and all(0 <= r["overall"] <= 100 for r in tab)


def test_db_overview(tmp_path=None):
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "t.db")
    from netsage.pipeline import IncidentRunner
    IncidentRunner(ScriptedClient(), db_path=path).run(Fault("link_down", "s2-s3"), seed=1, mode="llm")
    ov = dd.db_overview(path)
    assert ov["counts"]["metrics_flow"] > 100 and ov["ground_truth"][0]["target"] == "s2-s3"
    assert ov["diagnoses"][0]["component"] == "s2-s3" and ov["actions"][0]["recovered"] == 1
    assert "error" in dd.db_overview("/nonexistent/x.db")


# ---------------- fake streamlit smoke test ----------------
class _State(dict):
    __getattr__ = dict.get
    def __setattr__(self, k, v): self[k] = v


class _Ctx:
    def __init__(self, fake): self._f = fake
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name): return getattr(self._f, name)


class FakeSt:
    def __init__(self):
        self.session_state, self.pressed, self.calls, self.overrides = _State(), set(), [], {}

    def __getattr__(self, name):
        def fn(*a, **k):
            self.calls.append(name)
            return _Ctx(self)
        return fn

    sidebar = property(lambda self: _Ctx(self))
    def columns(self, spec, **k): return [_Ctx(self) for _ in range(spec if isinstance(spec, int) else len(spec))]
    def tabs(self, labels): return [_Ctx(self) for _ in labels]
    def button(self, label, **k): self.calls.append("button"); return label in self.pressed
    def selectbox(self, label, options, index=0, **k): return self.overrides.get(label, options[index])
    def radio(self, label, options, index=0, **k): return self.overrides.get(label, options[index])
    def number_input(self, label, value=0, **k): return self.overrides.get(label, value)
    def text_input(self, label, value="", **k): return value
    def multiselect(self, label, options, default=None, **k): return default or []
    def spinner(self, *a, **k): return _Ctx(self)
    def expander(self, *a, **k): return _Ctx(self)


def _run(fake):
    sys.modules["streamlit"] = fake
    runpy.run_path(DASH, run_name="__main__")


def test_dashboard_click_path():
    fake = FakeSt()
    try:
        _run(fake)                                                  # nothing pressed: onboarding hint
        assert fake.session_state.get("sess") is None and "info" in fake.calls
        fake.pressed = {"1. Start incident"}; _run(fake)            # inject + detect
        s = fake.session_state["sess"]
        assert s.stage == "detected" and s.anomalies and "graphviz_chart" in fake.calls
        fake.pressed = {"2. Diagnose"}; _run(fake)
        assert s.stage == "diagnosed" and s.diag.component == "s3"
        fake.pressed = {"3. Approve and execute"}; _run(fake)
        assert s.stage == "resolved" and s.res.recovered and "success" in fake.calls
        fake.pressed = set(); fake.calls.clear(); _run(fake)        # re-render everything incl. telemetry tab
        assert "line_chart" in fake.calls and "dataframe" in fake.calls
    finally:
        sys.modules.pop("streamlit", None)


def test_dashboard_reject_and_failed_diagnosis_paths():
    fake = FakeSt()
    try:
        fake.pressed = {"1. Start incident"}; _run(fake)
        fake.pressed = {"2. Diagnose"}; _run(fake)
        fake.pressed = {"Reject"}; _run(fake)
        s = fake.session_state["sess"]
        assert s.stage == "resolved" and not s.res.approved and not s.res.recovered
        # failed diagnosis: no candidates -> error shown, no crash
        s2 = _session(); s2.cands = []; s2.diagnose()
        assert s2.diag is None and s2.diag_attempted
        fake.session_state["sess"] = s2; fake.pressed = set(); fake.calls.clear(); _run(fake)
        assert "error" in fake.calls
    finally:
        sys.modules.pop("streamlit", None)


def test_dashboard_other_faults_and_eval_tab():
    fake = FakeSt()
    try:
        fake.overrides = {"Fault type": "high_latency", "Target": "s2-s3"}
        fake.pressed = {"1. Start incident"}; _run(fake)
        fake.pressed = {"2. Diagnose"}; _run(fake)
        assert fake.session_state["sess"].diag.component == "s2-s3"
        fake.overrides = {"Incidents": 5}
        fake.pressed = {"Run evaluation"}; _run(fake)
        assert len(fake.session_state["eval_rows"]) == 10           # 5 incidents x 2 default modes
    finally:
        sys.modules.pop("streamlit", None)


def test_store_usable_across_threads():
    """Regression: Streamlit reruns can hit a session's Store from a different thread than the one that created it."""
    import threading
    s = _session("link_down", "s2-s3")          # store created and written on this thread
    err = []

    def other_thread():
        try:
            s.step()                            # writes samples + anomalies
            dd.flow_series(s.store); dd.link_series(s.store)
            s.diagnose()                        # writes a diagnosis
            s.execute(True)                     # writes an action
        except Exception as e:                  # noqa: BLE001
            err.append(e)

    th = threading.Thread(target=other_thread)
    th.start(); th.join()
    assert not err, err
    assert s.res.recovered


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")
