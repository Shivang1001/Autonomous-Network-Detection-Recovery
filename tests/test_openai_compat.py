"""OpenAI-compatible client (Groq / Gemini / Ollama / OpenRouter): conversion, full incident, retries. No network."""
import io
import json
import os
import urllib.error

from netsage import llm
from netsage.llm import OpenAICompatClient, make_client, to_openai_messages, to_openai_tools
from netsage.models import Fault
from netsage.pipeline import IncidentSession
from netsage.sim import SimBackend


def _tc(name, args, i):
    a = args if isinstance(args, str) else json.dumps(args)
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": a}}]}


SUBMIT = {"root_cause_component": "s3", "fault_type": "blackhole", "confidence": 0.9,
          "causal_chain": ["flows to h4 die after s3", "s3 answers probes from its neighbour"],
          "evidence": ["probe:traceroute", "probe:ping(s3,h4)"],
          "recommended_action": {"type": "restart_node", "target": "s3"}}


class FakeServer:
    """Plays a fixed list of assistant messages and checks every request is well-formed OpenAI chat JSON."""
    def __init__(self, script):
        self.script, self.requests = list(script), []

    def __call__(self, payload):
        self.requests.append(payload)
        msgs = payload["messages"]
        assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        assert all(t["type"] == "function" and "parameters" in t["function"] for t in payload["tools"])
        seen = set()
        for m in msgs:                                   # every tool result must answer an earlier tool_call
            for tc in m.get("tool_calls", []):
                seen.add(tc["id"])
            if m["role"] == "tool":
                assert m["tool_call_id"] in seen and isinstance(m["content"], str)
        return {"choices": [{"message": self.script.pop(0)}]}


def _incident(client, fault=("blackhole", "s3")):
    s = IncidentSession(SimBackend(seed=1), client, "llm", 1, 25)
    s.warm_up(); s.inject(Fault(*fault)); s.detect()
    return s


def test_conversion():
    tools = [{"name": "ping", "description": "d", "input_schema": {"type": "object", "properties": {}}}]
    assert to_openai_tools(tools)[0]["function"]["parameters"] == tools[0]["input_schema"]
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "checking"},
                                              {"type": "tool_use", "id": "t1", "name": "ping", "input": {"src": "a"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{\"ok\": 1}"}]}]
    out = to_openai_messages("SYS", msgs)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[2]["tool_calls"][0]["function"]["arguments"] == '{"src": "a"}' and out[2]["content"] == "checking"
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "{\"ok\": 1}"}


def test_full_incident_through_compat_client():
    server = FakeServer([_tc("get_route", {"src": "h1", "dst": "h4"}, 1), _tc("traceroute", {"src": "h1", "dst": "h4"}, 2),
                         _tc("ping", {"src": "s3", "dst": "h4"}, 3), _tc("submit_diagnosis", SUBMIT, 4)])
    s = _incident(OpenAICompatClient("http://x/v1", None, "m", "Test", post=server))
    d = s.diagnose()
    assert d.source == "llm" and d.component == "s3" and d.tool_calls == 3
    s.execute(True)
    assert s.res.correct_component and s.res.recovered


def test_malformed_arguments_are_rejected_then_recovered():
    server = FakeServer([_tc("submit_diagnosis", "{not json", 1), _tc("submit_diagnosis", SUBMIT, 2)])
    s = _incident(OpenAICompatClient("http://x/v1", None, "m", "Test", post=server))
    d = s.diagnose()
    assert d.source == "llm" and d.component == "s3"
    assert any("rejected" in t for t in d.trace)              # first attempt was bounced by validation


def test_http_retry_on_429_then_success():
    calls = {"n": 0}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b"slow down"))
        assert req.get_header("Authorization") == "Bearer KEY" and req.get_header("User-agent") == "netsage/0.1"
        return Resp(json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode())

    real_open, real_sleep = llm.urllib.request.urlopen, llm.time.sleep
    llm.urllib.request.urlopen, llm.time.sleep = fake_urlopen, lambda s: None
    try:
        c = OpenAICompatClient("http://x/v1/", "KEY", "m", "Test")
        assert c.text("sys", "ping?") == "pong" and calls["n"] == 2
    finally:
        llm.urllib.request.urlopen, llm.time.sleep = real_open, real_sleep


def test_make_client_presets():
    keep = {k: os.environ.pop(k, None) for k in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "NETSAGE_MODEL", "NETSAGE_BASE_URL")}
    try:
        assert make_client("auto").is_mock                                  # no keys -> scripted
        os.environ["GROQ_API_KEY"] = "gsk_x"
        c = make_client("auto")                                             # groq key -> groq
        assert c.label == "Groq" and c.base_url == "https://api.groq.com/openai/v1" and c.model == "llama-3.3-70b-versatile"
        os.environ["NETSAGE_MODEL"] = "llama-3.1-8b-instant"
        assert make_client("groq").model == "llama-3.1-8b-instant"
        o = make_client("ollama")                                           # no key needed
        assert o.api_key is None and o.base_url == "http://localhost:11434/v1"
        for bad, msg in (("gemini", "GEMINI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"), ("openai-compat", "LLM_API_KEY")):
            try:
                make_client(bad)
            except RuntimeError as e:
                assert msg in str(e)
            else:
                raise AssertionError(bad)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_llm_outage_falls_back_to_rules_instead_of_crashing():
    def down(payload):
        raise RuntimeError("Groq API error 429: daily token limit reached")
    # link_down is resolved by the rules alone (no tie), so the fallback must also fix it
    s = _incident(OpenAICompatClient("http://x/v1", None, "m", "Test", post=down), ("link_down", "s2-s3"))
    d = s.diagnose()
    assert d is not None and d.source == "rules-fallback" and d.component == "s2-s3" and "429" in s.llm_error
    assert s.execute(True, summarize=True).recovered          # the optional summary call must not crash the run


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")
