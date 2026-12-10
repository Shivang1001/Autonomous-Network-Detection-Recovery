"""LLM investigator: reasons over scorer candidates, calls read-only probes, submits a validated diagnosis."""
from __future__ import annotations

import json
import os

from .models import FAULT_KINDS, Diagnosis
from .remediation import ACTIONS

SYSTEM_PROMPT = """You are NetSage, an on-call network engineer assistant diagnosing a live incident.

You receive the topology, anomalies raised by monitoring, ranked candidate causes from a rule-based
scorer (when provided), and runbook excerpts.

Rules:
1. The scorer ranks components by how well their flow paths explain the failing flows. When the top
   candidates have near-equal scores, path data alone cannot separate them. Use probe tools to
   discriminate before deciding.
2. Use at most {max_calls} probe calls. Probes are read-only.
3. Only name components that exist in the topology (a link id or a switch name).
4. Every step of your causal chain must be backed by an anomaly or probe result; list them in `evidence`.
5. Finish by calling submit_diagnosis exactly once. Never answer in prose only.
6. Recommend exactly one action from the allowed set."""

SUBMIT_TOOL = {
    "name": "submit_diagnosis",
    "description": "Submit the final root-cause diagnosis. Call exactly once when you are done investigating.",
    "input_schema": {
        "type": "object",
        "properties": {
            "root_cause_component": {"type": "string", "description": "Link id (e.g. s2-s3) or switch name"},
            "fault_type": {"type": "string", "enum": list(FAULT_KINDS)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "causal_chain": {"type": "array", "items": {"type": "string"},
                             "description": "Ordered steps from root cause to observed symptoms"},
            "evidence": {"type": "array", "items": {"type": "string"},
                         "description": "Anomalies / probe results supporting the chain"},
            "recommended_action": {
                "type": "object",
                "properties": {"type": {"type": "string", "enum": list(ACTIONS)},
                               "target": {"type": "string"}},
                "required": ["type", "target"]},
        },
        "required": ["root_cause_component", "fault_type", "confidence", "causal_chain",
                     "evidence", "recommended_action"],
    },
}


def validate_submission(topo, a: dict) -> list[str]:
    """Code-side guardrail: a hallucinated component or action fails here, not on the network."""
    errs = []
    comp, ftype = a.get("root_cause_component"), a.get("fault_type")
    is_link, is_switch = comp in topo.links, comp in topo.switches()
    if not (is_link or is_switch):
        errs.append(f"component '{comp}' does not exist; use a link id or switch name from the topology")
    if ftype not in FAULT_KINDS:
        errs.append(f"fault_type must be one of {list(FAULT_KINDS)}")
    elif ftype == "blackhole" and not is_switch:
        errs.append("a blackhole fault must target a switch")
    elif ftype != "blackhole" and is_switch:
        errs.append(f"{ftype} must target a link, not a switch")
    act = a.get("recommended_action") or {}
    tgt = act.get("target")
    if act.get("type") not in ACTIONS:
        errs.append(f"action type must be one of {list(ACTIONS)}")
    if tgt not in topo.links and tgt not in topo.switches():
        errs.append(f"action target '{tgt}' does not exist")
    if not a.get("causal_chain"):
        errs.append("causal_chain must be non-empty")
    if not a.get("evidence"):
        errs.append("evidence must be non-empty")
    c = a.get("confidence")
    if not isinstance(c, (int, float)) or not 0 <= c <= 1:
        errs.append("confidence must be a number in [0, 1]")
    return errs


def load_runbooks(directory: str, hints: list[str], ambiguous: bool) -> str:
    names = list(dict.fromkeys(hints)) + (["ambiguity"] if ambiguous else [])
    parts = []
    for n in names:
        p = os.path.join(directory, f"{n}.md")
        if os.path.exists(p):
            with open(p) as fh:
                parts.append(f"--- runbook: {n} ---\n{fh.read().strip()}")
    return "\n\n".join(parts)


class Investigator:
    def __init__(self, client, toolbox, topo, runbook_dir, max_tool_calls=6, max_turns=12):
        self.client, self.toolbox, self.topo = client, toolbox, topo
        self.runbook_dir, self.max_tool_calls, self.max_turns = runbook_dir, max_tool_calls, max_turns

    def incident_text(self, anomalies, cands, use_candidates=True) -> str:
        lines = [self.topo.describe(), "", "ACTIVE ANOMALIES"]
        for a in anomalies:
            lines.append(f"ANOMALY kind={a.kind} subject={a.subject} severity={a.severity} detail={a.detail}")
        if use_candidates:
            lines += ["", "SCORER CANDIDATES (higher score = better explains failing flows)"]
            for i, c in enumerate(cands[:6], 1):
                lines.append(f"CANDIDATE rank={i} component={c.component} kind={c.kind} "
                             f"score={c.score:.2f} hint={c.hint}")
            top = cands[0].score if cands else 0
            ambiguous = sum(1 for c in cands if c.score >= 0.9 * top) > 1
            lines += ["", load_runbooks(self.runbook_dir, [c.hint for c in cands[:3]], ambiguous)]
        else:
            lines += ["", load_runbooks(self.runbook_dir, ["ambiguity"], False)]
        lines += ["", "Investigate with the probe tools if needed, then call submit_diagnosis."]
        return "\n".join(lines)

    def diagnose(self, anomalies, cands, use_candidates=True) -> Diagnosis | None:
        system = SYSTEM_PROMPT.format(max_calls=self.max_tool_calls)
        messages = [{"role": "user", "content": self.incident_text(anomalies, cands, use_candidates)}]
        tools = self.toolbox.schemas + [SUBMIT_TOOL]
        used, trace, rejected = 0, [], 0
        for _ in range(self.max_turns):
            blocks = self.client.create(system, messages, tools)
            messages.append({"role": "assistant", "content": blocks})
            for b in blocks:
                if b["type"] == "text" and b["text"].strip():
                    trace.append({"say": b["text"].strip()})
            uses = [b for b in blocks if b["type"] == "tool_use"]
            if not uses:
                messages.append({"role": "user", "content": "Call a probe tool or submit_diagnosis."})
                continue
            results = []
            for u in uses:
                if u["name"] == "submit_diagnosis":
                    errs = validate_submission(self.topo, u["input"])
                    if not errs:
                        return self._to_diagnosis(u["input"], used, trace)
                    rejected += 1
                    trace.append({"rejected": errs})
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                    "content": json.dumps({"errors": errs})})
                elif used >= self.max_tool_calls:
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                    "content": json.dumps({"error": "probe budget exhausted; call submit_diagnosis now"})})
                else:
                    out = self.toolbox.call(u["name"], u["input"])
                    used += 1
                    trace.append({"tool": u["name"], "input": u["input"], "output": out})
                    results.append({"type": "tool_result", "tool_use_id": u["id"],
                                    "content": json.dumps(out)})
            if rejected > 2:
                break
            messages.append({"role": "user", "content": results})
        return None

    @staticmethod
    def _to_diagnosis(a, used, trace) -> Diagnosis:
        return Diagnosis(a["root_cause_component"], a["fault_type"], float(a["confidence"]),
                         list(a["causal_chain"]), list(a["evidence"]),
                         dict(a["recommended_action"]), source="llm", tool_calls=used, trace=trace)
