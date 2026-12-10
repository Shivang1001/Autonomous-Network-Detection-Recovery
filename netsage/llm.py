"""LLM clients. Both expose create(system, messages, tools) -> list of content-block dicts
and text(system, prompt) -> str, so the investigator loop is identical for either.

AnthropicClient : real model via the Anthropic API (needs `pip install anthropic` + ANTHROPIC_API_KEY).
ScriptedClient  : offline stand-in with a fixed investigation policy. It reads exactly the same
                  prompt text and tool results a real model would, and never sees ground truth.
                  It exists so the full pipeline can run and be tested without an API key.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .remediation import plan_action
from .topology import link_id


class AnthropicClient:
    is_mock = False
    label = "Anthropic API"

    def __init__(self, model: str | None = None, max_tokens: int = 1500):
        import anthropic  # imported lazily so the rest of the project has no dependency
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("NETSAGE_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

    def create(self, system, messages, tools):
        resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens,
                                           system=system, messages=messages, tools=tools)
        out = []
        for b in resp.content:
            if b.type == "text":
                out.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return out

    def text(self, system, prompt):
        resp = self.client.messages.create(model=self.model, max_tokens=400, system=system,
                                           messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in resp.content if b.type == "text")


LLM_KINDS = ["auto", "scripted", "groq", "gemini", "openrouter", "ollama", "anthropic", "openai-compat"]

# Free options. Model names change often: override with NETSAGE_MODEL (and NETSAGE_BASE_URL for openai-compat).
PRESETS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "llama-3.3-70b-versatile", "label": "Groq"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY",
               "model": "gemini-3.8-flash", "label": "Gemini"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "model": "google/gemini-2.0-flash-lite:free", "label": "OpenRouter"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None,
               "model": "llama3.1", "label": "Ollama (local)"},
    "openai-compat": {"base_url": None, "key_env": "LLM_API_KEY", "model": None, "label": "OpenAI-compatible"},
}


def to_openai_tools(tools):
    """Anthropic tool schemas -> OpenAI function-calling schemas."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def to_openai_messages(system, messages):
    """Anthropic-style content blocks -> OpenAI chat messages (tool_use -> tool_calls, tool_result -> role=tool)."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
        elif m["role"] == "assistant":
            text = "".join(b["text"] for b in c if b["type"] == "text")
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in c if b["type"] == "tool_use"]
            msg = {"role": "assistant", "content": text or (None if calls else "")}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in c:
                if b["type"] == "tool_result":
                    body = b["content"] if isinstance(b["content"], str) else json.dumps(b["content"])
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": body})
                elif b["type"] == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


class OpenAICompatClient:
    """Any OpenAI-compatible /chat/completions endpoint (Groq, Gemini, Ollama, OpenRouter, ...). Standard library only."""
    is_mock = False

    def __init__(self, base_url, api_key, model, label="OpenAI-compatible", max_tokens=1500, post=None, retries=5):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.label, self.max_tokens, self.retries = label, max_tokens, retries
        self._post = post or self._http_post

    def _http_post(self, payload):
        headers = {"Content-Type": "application/json", "User-Agent": "netsage/0.1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
                                     headers=headers, method="POST")
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                if e.code in (429, 500, 502, 503) and attempt < self.retries - 1:   # free tiers rate-limit: back off
                    try:
                        wait = float(e.headers.get("Retry-After") or 0)
                    except (TypeError, ValueError):
                        wait = 0.0
                    time.sleep(min(wait or min(2 ** attempt * 2, 30), 60))
                    continue
                raise RuntimeError(f"{self.label} API error {e.code}: {body[:300]}") from e
            except urllib.error.URLError as e:
                raise RuntimeError(f"cannot reach {self.base_url}: {e.reason}") from e

    def create(self, system, messages, tools):
        payload = {"model": self.model, "messages": to_openai_messages(system, messages),
                   "tools": to_openai_tools(tools), "tool_choice": "auto",
                   "max_tokens": self.max_tokens, "temperature": 0}
        msg = self._post(payload)["choices"][0]["message"]
        out = []
        if msg.get("content"):
            out.append({"type": "text", "text": msg["content"]})
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {}          # malformed arguments: validation will reject and the model can retry
            out.append({"type": "tool_use", "id": tc.get("id") or f"call_{i}", "name": fn.get("name", ""),
                        "input": args})
        return out

    def text(self, system, prompt):
        payload = {"model": self.model, "max_tokens": 400, "temperature": 0,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        return self._post(payload)["choices"][0]["message"].get("content") or ""


_CAND = re.compile(r"^CANDIDATE rank=(\d+) component=(\S+) kind=(\w+) score=([\d.]+) hint=(\w+)", re.M)
_ANOM = re.compile(r"^ANOMALY kind=(\w+) subject=(\S+)", re.M)


class ScriptedClient:
    is_mock = True
    label = "scripted stand-in"

    def __init__(self):
        self._n = 0

    # -- helpers --------------------------------------------------------
    def _id(self):
        self._n += 1
        return f"toolu_scripted_{self._n}"

    def _call(self, name, **inp):
        return [{"type": "tool_use", "id": self._id(), "name": name, "input": inp}]

    @staticmethod
    def _history(messages):
        uses, hist = {}, []
        for m in messages[1:]:
            if not isinstance(m["content"], list):
                continue
            for b in m["content"]:
                if b.get("type") == "tool_use":
                    uses[b["id"]] = (b["name"], b["input"])
                elif b.get("type") == "tool_result" and b["tool_use_id"] in uses:
                    name, inp = uses[b["tool_use_id"]]
                    hist.append((name, inp, json.loads(b["content"])))
        return hist

    def _submit(self, comp, ftype, conf, chain, evidence):
        return self._call("submit_diagnosis", root_cause_component=comp, fault_type=ftype,
                          confidence=conf, causal_chain=chain, evidence=evidence,
                          recommended_action=plan_action(ftype, comp))

    # -- policy ---------------------------------------------------------
    def create(self, system, messages, tools):
        prompt = messages[0]["content"]
        cands = [(c, k, float(s), h) for _, c, k, s, h in _CAND.findall(prompt)]
        anoms = _ANOM.findall(prompt)
        hist = self._history(messages)
        done = lambda n: [h for h in hist if h[0] == n]

        if not cands:
            return self._submit("unknown", "link_down", 0.0, ["no candidates"], ["none"])
        top = cands[0]
        tied = [c for c in cands if c[2] >= 0.9 * top[2]]
        symptoms = sorted({a[1] for a in anoms if a[0].startswith("flow_")})

        if len(tied) == 1:
            if top[1] == "link" and not done("get_link_stats"):
                return self._call("get_link_stats", link=top[0])
            ev = [f"scorer top candidate {top[0]} score={top[2]}"] + [
                f"probe:{n}({json.dumps(i)})" for n, i, _ in hist]
            return self._submit(top[0], top[3], 0.9,
                                [f"{top[0]} is the only component consistent with all symptoms ({', '.join(symptoms)})",
                                 f"It matches a '{top[3]}' fault"], ev)

        if any(c[1] == "switch" for c in tied):
            loss = [a[1] for a in anoms if a[0] == "flow_loss"]
            src, dst = loss[0].split(">")
            if not done("get_route"):
                return self._call("get_route", src=src, dst=dst)
            if not done("traceroute"):
                return self._call("traceroute", src=src, dst=dst)
            path = done("get_route")[0][2]["path"]
            hops = done("traceroute")[0][2]["hops"]
            responding = [h["node"] for h in hops if h["node"]]
            x = responding[-1] if responding else src
            y = path[path.index(x) + 1]
            if not done("ping"):
                return self._call("ping", src=x, dst=y)
            reachable = done("ping")[0][2].get("reachable", False)
            ev = [f"probe:traceroute {src}>{dst} last responding hop {x}",
                  f"probe:ping({x},{y}) reachable={reachable}"]
            if reachable:
                return self._submit(x, "blackhole", 0.85,
                                    [f"Flows {', '.join(symptoms)} die after {x}",
                                     f"The {x}-{y} link works when probed directly from {x}",
                                     f"So {x} drops transit traffic while links stay healthy: blackhole at {x}"], ev)
            lid = link_id(x, y)
            hint = next((c[3] for c in cands if c[0] == lid), "link_down")
            return self._submit(lid, hint, 0.85,
                                [f"Flows {', '.join(symptoms)} die between {x} and {y}",
                                 f"Direct probe {x}->{y} also fails, so the {lid} link is the fault"], ev)

        # tied links (latency faults in series): measure each hop directly
        pending = [c for c in tied[:3]
                   if not any(h[1] == dict(zip(("src", "dst"), c[0].split("-"))) for h in done("ping"))]
        if pending:
            a, b = pending[0][0].split("-")
            return self._call("ping", src=a, dst=b)
        scored = [(h[2].get("rtt_ms") or 1e9, h[1]) for h in done("ping")]
        worst = max(scored, key=lambda s: s[0])
        lid = link_id(worst[1]["src"], worst[1]["dst"])
        hint = next((c[3] for c in cands if c[0] == lid), top[3])
        rtts = ", ".join(f"{link_id(i['src'], i['dst'])}={r}ms" for r, i in scored)
        return self._submit(lid, hint, 0.8,
                            [f"Several in-series links explain the symptoms equally ({', '.join(symptoms)})",
                             f"Per-hop RTTs: {rtts}", f"{lid} has the highest RTT, so the fault is on it"],
                            [f"probe:ping per-hop {rtts}"])

    def text(self, system, prompt):
        m = re.search(r"RESULT recovered=(\w+) active_anomalies=(\d+)", prompt)
        if m and m.group(1) == "True":
            return "Scripted verifier: monitoring shows all anomalies cleared after the fix; service restored."
        return "Scripted verifier: anomalies persist after the fix; escalate to a human operator."


def make_client(kind: str = "auto", api_key: str | None = None, model: str | None = None, base_url: str | None = None):
    if kind == "scripted":
        return ScriptedClient()
    if kind == "auto":      # first provider with a key wins; otherwise the scripted stand-in
        for k, env in (("anthropic", "ANTHROPIC_API_KEY"), ("groq", "GROQ_API_KEY"),
                       ("gemini", "GEMINI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY")):
            if api_key or os.environ.get(env):
                try:
                    return make_client(k, api_key=api_key, model=model, base_url=base_url)
                except (ImportError, RuntimeError):
                    continue
        return ScriptedClient()
    if kind == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return AnthropicClient(model=model)
    if kind in PRESETS:
        pr = PRESETS[kind]
        key = api_key or (os.environ.get(pr["key_env"]) if pr["key_env"] else None)
        if pr["key_env"] and not key:
            raise RuntimeError(f"{pr['key_env']} is not set")
        base = base_url or os.environ.get("NETSAGE_BASE_URL") or pr["base_url"]
        mdl = model or os.environ.get("NETSAGE_MODEL") or pr["model"]
        if not base or not mdl:
            raise RuntimeError(f"{kind} needs base_url and model")
        return OpenAICompatClient(base, key, mdl, pr["label"])
    raise ValueError(f"unknown llm kind '{kind}'")

