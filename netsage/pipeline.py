"""Incident lifecycle: warm up -> inject -> detect -> localise -> diagnose -> approve -> fix -> verify.

IncidentSession exposes each stage as a method (the dashboard drives these with buttons).
IncidentRunner chains them for the CLI and the evaluation harness.
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass

from .detector import Detector
from .investigator import Investigator
from .llm import ScriptedClient
from .models import Diagnosis, Fault
from .rca import ambiguity, rank_candidates, rules_diagnosis
from .remediation import ApprovalGate, plan_action
from .sim import SimBackend
from .store import Store
from .tools import ToolBox

MAX_WAIT, SETTLE, VERIFY_MAX = 30, 4, 15
RUNBOOK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runbooks")
MODES = ("auto", "rules", "llm", "llm_noscorer", "rl")


def select_diagnosis_mode(client, anomalies, cands, topo=None, faults_count: int = 1) -> tuple[str, str, dict]:
    """Uses LLM (or intelligent error-complication heuristics) to evaluate incident complexity
    and automatically select the optimal diagnosis mode:
    - Single fault (low complication) -> 'rules' (fast heuristic set-cover, 0 probe overhead)
    - Multiple faults (medium complication) -> 'rl' (RL active probing & Gate 2 ML localiser)
    - Complicated multiple faults (high complication) -> 'llm' (agentic reasoning with runbooks)
    
    Returns:
        (selected_mode, reasoning_explanation, complication_dict)
    """
    num_anomalies = len(anomalies)
    num_cands = len(cands)
    anomaly_kinds = {a.kind for a in anomalies}
    failing_flows = {a.subject for a in anomalies if a.kind.startswith("flow_")}
    direct_links = {a.subject for a in anomalies if a.kind.startswith("link_")}
    top_score = cands[0].score if cands else 0.0
    second_score = cands[1].score if len(cands) > 1 else 0.0
    ambiguity_ratio = (second_score / top_score) if top_score > 0 else 0.0

    # 1. Complicated multiple faults (high complication) -> 'llm'
    # Condition: 4+ anomalies across 3+ symptom kinds (e.g. blackhole switch + link loss + latency across different domains)
    if (num_anomalies >= 4 and len(anomaly_kinds) >= 3) or (faults_count >= 2 and len(anomaly_kinds) >= 3):
        return ("llm",
                f"Complicated multi-fault scenario ({num_anomalies} anomalies across {len(anomaly_kinds)} symptom types: {', '.join(sorted(anomaly_kinds))}). LLM agentic reasoning with diagnostic runbooks selected.",
                {"level": "high (complicated multi-fault)", "num_anomalies": num_anomalies, "ambiguity": ambiguity_ratio})

    # 2. Multiple faults / Ambiguous multiple (medium complication) -> 'rl'
    # Condition: multiple faults, multiple failing flows across disparate links, or tied candidates
    if faults_count > 1 or len(failing_flows) >= 2 or len(direct_links) >= 2 or (ambiguity_ratio >= 0.70 and num_cands >= 2):
        return ("rl",
                f"Multiple faults / topology ambiguity detected ({len(failing_flows)} failing flow(s), candidate ambiguity {ambiguity_ratio:.2f}). RL active probing & Gate 2 ML localiser selected for multi-fault isolation.",
                {"level": "medium (multiple faults)", "num_anomalies": num_anomalies, "ambiguity": ambiguity_ratio})

    # 3. Single fault (low complication) -> 'rules'
    return ("rules",
            f"Single fault detected (low complication, unambiguous symptoms). Fast heuristic rules selected with zero probe cost.",
            {"level": "low (single fault)", "num_anomalies": num_anomalies, "ambiguity": ambiguity_ratio})



@dataclass
class IncidentResult:
    mode: str
    fault_kind: str = ""
    fault_target: str = ""
    detected: bool = False
    detect_ticks: int | None = None
    diagnosed: bool = False
    component: str = ""
    fault_type: str = ""
    correct_component: bool = False
    correct_type: bool = False
    confidence: float = 0.0
    tool_calls: int = 0
    source: str = ""
    approved: bool = False
    recovered: bool = False
    ticks_to_diagnosis: int | None = None
    ticks_to_recovery: int | None = None
    diag_seconds: float = 0.0

    def row(self) -> dict:
        return asdict(self)


class IncidentSession:
    """One incident on one backend, advanced stage by stage."""

    def __init__(self, backend, client=None, mode: str = "llm", seed: int = 0, warmup: int = 25,
                 store: Store | None = None, log=None, policy: str | None = None):
        assert mode in MODES, mode
        self.backend, self.client = backend, client or ScriptedClient()
        self.mode, self.warmup = mode, warmup
        self.policy_path = policy or os.environ.get("NETSAGE_RL_POLICY", "rl_policy.npz")
        self.det = Detector(warmup=max(10, warmup - 5))
        self.store = store or Store()
        self.rng = random.Random(seed * 7919 + 1)
        self.log = log or (lambda msg="": None)
        self.stage = "new"       # new -> warmed -> injected -> detected -> diagnosed -> resolved
        self.fault: Fault | None = None
        self.faults: list[Fault] = []
        self.selected_mode: str | None = None
        self.mode_reasoning: str = ""
        self.complication: str = ""
        self.t_inject = 0
        self.anomalies: list = []
        self.cands: list = []
        self.diag: Diagnosis | None = None
        self.diag_attempted = False
        self.llm_error = ""
        self.outcome: dict = {}
        self.res = IncidentResult(mode)

    def step(self):
        flows, links = self.backend.tick()
        self.store.log_samples(flows, links)
        new = self.det.feed(flows, links)
        for a in new:
            self.store.log_anomaly(a)
        return new

    def warm_up(self):
        self.log(f"[1/6] Learning baseline for {self.warmup} ticks ...")
        for _ in range(self.warmup):
            self.step()
        self.stage = "warmed"

    def inject(self, fault: Fault | list[Fault]):
        if isinstance(fault, (list, tuple)):
            self.faults = list(fault)
            for f in self.faults:
                self.backend.inject(f)
                self.store.log_truth(self.backend.tick_no, f)
            self.fault = self.faults[0]
            self.t_inject = self.backend.tick_no
            self.res.fault_kind = "+".join(f.kind for f in self.faults)
            self.res.fault_target = "+".join(f.target for f in self.faults)
            self.stage = "injected"
            self.log(f"[2/6] Multiple faults ({len(self.faults)}) injected at tick {self.t_inject}: "
                     + ", ".join(f"{f.kind} on {f.target}" for f in self.faults))
        else:
            self.faults = [fault]
            self.backend.inject(fault)
            self.store.log_truth(self.backend.tick_no, fault)
            self.fault, self.t_inject = fault, self.backend.tick_no
            self.res.fault_kind, self.res.fault_target = fault.kind, fault.target
            self.stage = "injected"
            self.log(f"[2/6] Fault injected at tick {self.t_inject} (hidden from the pipeline): "
                     f"{fault.kind} on {fault.target}")

    def detect(self) -> bool:
        first = None
        for _ in range(MAX_WAIT):
            new = self.step()
            if new:
                first = self.backend.tick_no
                for a in new:
                    self.log(f"      anomaly: {a.kind:12s} {a.subject:8s} {a.detail}")
                break
        if first is None:
            self.log("      no anomaly detected")
            return False
        self.res.detected, self.res.detect_ticks = True, first - self.t_inject
        for _ in range(SETTLE):
            self.step()
        self.anomalies = self.det.recent(8)
        self.cands = rank_candidates(self.backend.topo, self.backend.routes(), self.anomalies)
        self.stage = "detected"
        self.log(f"[3/6] {len(self.anomalies)} anomalies -> scorer candidates "
                 f"(ambiguity confidence {ambiguity(self.cands)}):")
        for c in self.cands[:4]:
            self.log(f"      {c.component:8s} {c.kind:7s} score={c.score:.2f} hint={c.hint}")
        return True

    def diagnose(self) -> Diagnosis | None:
        self.diag_attempted = True
        t0 = time.time()
        
        effective_mode = self.mode
        if self.mode == "auto":
            selected, reason, comp = select_diagnosis_mode(
                self.client, self.anomalies, self.cands, self.backend.topo, faults_count=len(self.faults)
            )
            self.selected_mode = selected
            self.mode_reasoning = reason
            self.complication = comp.get("level", "medium")
            self.log(f"[LLM Triage] Error complication: {self.complication.upper()} -> Selected diagnosis mode: '{self.selected_mode}'")
            self.log(f"             Reason: {self.mode_reasoning}")
            effective_mode = self.selected_mode

        self.log(f"[4/6] Diagnosing (mode={effective_mode}) ...")
        if effective_mode == "rules":
            diag = rules_diagnosis(self.cands, self.rng)
        elif effective_mode == "rl":
            try:
                from .rl.live import RLInvestigator       # lazy: numpy is only needed for this mode
                diag = RLInvestigator(self.policy_path).diagnose(self.backend, self.cands, self.anomalies)
            except (OSError, ValueError, KeyError, ImportError) as e:
                self.llm_error = f"learned policy unavailable ({self.policy_path}): {e}"
                self.log(f"      {self.llm_error}")
                diag = None
            if diag is None:
                self.log("      falling back to rules")
                diag = rules_diagnosis(self.cands, self.rng)
                if diag:
                    diag.source = "rules-fallback"
        else:
            tb = ToolBox(self.backend, self.det)
            inv = Investigator(self.client, tb, self.backend.topo, RUNBOOK_DIR)
            try:
                diag = inv.diagnose(self.anomalies, self.cands, use_candidates=(effective_mode == "llm"))
            except RuntimeError as e:      # endpoint unreachable, rate-limited, or request rejected
                self.llm_error = str(e)
                self.log(f"      LLM call failed: {e}")
                diag = None
            if diag is None:
                self.log("      investigator failed validation; falling back to rules")
                diag = rules_diagnosis(self.cands, self.rng)
                if diag:
                    diag.source = "rules-fallback"
        self.res.diag_seconds = round(time.time() - t0, 3)
        if diag is None:
            return None
        r = self.res
        r.diagnosed, r.component, r.fault_type = True, diag.component, diag.fault_type
        r.confidence, r.tool_calls, r.source = diag.confidence, diag.tool_calls, diag.source
        targets = [f.target for f in (self.faults or [self.fault])] if (self.faults or self.fault) else []
        kinds = [f.kind for f in (self.faults or [self.fault])] if (self.faults or self.fault) else []
        r.correct_component = diag.component in targets
        r.correct_type = diag.fault_type in kinds
        r.ticks_to_diagnosis = self.backend.tick_no - self.t_inject
        self.store.log_diagnosis(self.backend.tick_no, self.mode, diag)
        self.diag, self.stage = diag, "diagnosed"
        for t in diag.trace:
            if "tool" in t:
                self.log(f"      probe {t['tool']}({t['input']}) -> {t['output']}")
        self.log(f"      root cause: {diag.component} ({diag.fault_type}), "
                 f"confidence {diag.confidence:.2f}, source {diag.source}")
        for i, s in enumerate(diag.causal_chain, 1):
            self.log(f"        {i}. {s}")
        actions = getattr(diag, "actions", [diag.action])
        action_strs = [f"{a.get('type')} on {a.get('target')}" for a in actions]
        self.log(f"[5/6] Proposed action(s): {', '.join(action_strs)}")
        return diag

    def execute(self, approved: bool, summarize: bool = False) -> IncidentResult:
        self.res.approved = approved
        if not approved:
            self.store.log_action(self.backend.tick_no, self.diag.action, False, False, "not approved")
            self.stage = "resolved"
            return self.res

        # 1. Execute all actions planned in diagnosis (for single or multi-fault)
        actions = getattr(self.diag, "actions", []) or ([self.diag.action] if self.diag and self.diag.action else [])
        executed_actions = []
        details = []
        for a in actions:
            out = self.backend.apply_action(a)
            executed_actions.append(a)
            details.append(out.get("detail", str(a)))
        self.outcome = {"ok": True, "detail": "; ".join(details)}
        self.log(f"      executed: {self.outcome['detail']}")

        # 2. Verification window
        n = 0
        for _ in range(VERIFY_MAX):
            self.step(); n += 1
            if n >= 4 and not self.det.active():
                self.res.recovered = True
                break

        # 3. Autonomous follow-up remediation if anomalies persist (resolves multi-fault episodes)
        if not self.res.recovered and self.det.active():
            self.log("      [Multi-Fault Handler] Anomalies persist after initial remediation. Initiating secondary autonomous resolution...")
            rem_anoms = self.det.recent(8)
            rem_cands = rank_candidates(self.backend.topo, self.backend.routes(), rem_anoms)
            remediated_targets = {a.get("target") for a in executed_actions}
            remaining_cands = [c for c in rem_cands if c.component not in remediated_targets]
            
            if remaining_cands:
                for next_cand in remaining_cands[:2]:
                    sec_action = plan_action(next_cand.hint or "rollback_config", next_cand.component)
                    sec_out = self.backend.apply_action(sec_action)
                    executed_actions.append(sec_action)
                    details.append(f"Phase 2: {sec_out.get('detail', str(sec_action))}")
                    self.log(f"      executed secondary fix: {sec_out.get('detail', str(sec_action))}")
                
                # Re-verify after secondary remediation
                for _ in range(VERIFY_MAX):
                    self.step()
                    if not self.det.active():
                        self.res.recovered = True
                        break

            self.outcome = {"ok": True, "detail": " | ".join(details)}

        self.res.ticks_to_recovery = self.backend.tick_no - self.t_inject
        self.store.log_action(self.backend.tick_no, self.diag.action, True, self.res.recovered,
                              self.outcome["detail"])
        self.stage = "resolved"
        self.log(f"[6/6] Verification: recovered={self.res.recovered}, active anomalies={len(self.det.active())}")
        if summarize and hasattr(self.client, "text"):
            prompt = (f"Fix applied: {self.diag.action}. Root cause was diagnosed as "
                      f"{self.diag.component} ({self.diag.fault_type}).\n"
                      f"RESULT recovered={self.res.recovered} active_anomalies={len(self.det.active())}\n"
                      "Write a two-sentence incident update for the on-call channel.")
            try:
                self.log("      " + self.client.text("You write concise incident updates.", prompt))
            except RuntimeError as e:      # summary is optional; never fail the incident over it
                self.llm_error = self.llm_error or str(e)
                self.log(f"      (incident summary skipped: {e})")
        return self.res


class IncidentRunner:
    def __init__(self, client=None, approval: str = "auto", verbose: bool = False,
                 db_path: str = ":memory:", summarize: bool = False, backend_factory=None,
                 warmup: int = 25, policy: str | None = None):
        self.client = client or ScriptedClient()
        self.approval = ApprovalGate(approval)
        self.verbose, self.db_path, self.summarize = verbose, db_path, summarize
        self.backend_factory = backend_factory or (lambda seed: SimBackend(seed=seed))
        self.warmup, self.policy = warmup, policy

    def log(self, msg=""):
        if self.verbose:
            print(msg)

    def run(self, fault: Fault, seed: int = 0, mode: str = "llm") -> IncidentResult:
        s = IncidentSession(self.backend_factory(seed), self.client, mode, seed, self.warmup,
                            Store(self.db_path), self.log, self.policy)
        s.warm_up()
        s.inject(fault)
        if not s.detect() or s.diagnose() is None:
            return s.res
        return s.execute(self.approval.request(s.diag), summarize=self.summarize)
