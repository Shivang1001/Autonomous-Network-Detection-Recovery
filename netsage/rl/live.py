"""Run a trained policy on a LIVE incident (simulator or Mininet) inside the normal NetSage pipeline."""
from __future__ import annotations

import os
import random

from ..models import Diagnosis
from ..remediation import plan_action
from .agent import Agent
from .env import build_live_episode


class RLInvestigator:
    def __init__(self, policy_path: str, horizon: int = 6):
        self.policy_path = policy_path
        self.horizon = horizon
        self.agent = Agent.load(policy_path)
        self._mtime = os.path.getmtime(policy_path) if os.path.exists(policy_path) else 0.0

    def _maybe_reload(self):
        if os.path.exists(self.policy_path):
            current_mtime = os.path.getmtime(self.policy_path)
            if current_mtime > self._mtime:
                try:
                    self.agent = Agent.load(self.policy_path)
                    self._mtime = current_mtime
                except Exception:
                    pass

    def diagnose(self, backend, cands, anomalies) -> Diagnosis | None:
        self._maybe_reload()
        if not cands:
            return None
        ep = build_live_episode(backend.topo, backend, cands, anomalies, backend.routes())
        trace, evidence = [], []
        while True:
            kind, i, prob = self.agent.act(ep, self.horizon, greedy=True)
            if kind == "probe" and ep.t < self.horizon and ep.is_link[i] and not ep.probed[i]:
                bad = ep.probe(i)
                trace.append({"tool": "probe_link", "input": {"link": ep.comps[i]}, "output": {"bad": bad}})
                evidence.append(f"probe_link({ep.comps[i]}) -> {'BAD' if bad else 'ok'}")
                continue
            if kind == "probe":                                   # invalid / over-budget: fall back to best candidate
                i, prob = ep.comps.index(cands[0].component), 0.0
            break
        comp = ep.comps[i]
        hint = next((c.hint for c in cands if c.component == comp), None)
        ftype = hint or ("blackhole" if comp not in backend.topo.links else "high_latency")
        top = cands[0]

        # Multi-fault root cause isolation using Gate 2 ML Localiser
        multi_comps = [comp]
        ml_path = os.path.join(os.path.dirname(self.policy_path), "ml_localiser.npz")
        if not os.path.exists(ml_path):
            ml_path = "ml_localiser.npz"
        if os.path.exists(ml_path):
            try:
                from .localiser import LearnedLocaliser
                loc = LearnedLocaliser()
                loc.load(ml_path)
                decoded = loc.decode_set(backend.topo, backend.routes(), anomalies, kmax=3)
                if len(decoded) > 1:
                    multi_comps = decoded
                    if comp not in multi_comps:
                        multi_comps.insert(0, comp)
            except Exception:
                pass

        actions = []
        for c in multi_comps:
            h = next((cand.hint for cand in cands if cand.component == c), None)
            t = h or ("blackhole" if c not in backend.topo.links else "rollback_config")
            actions.append(plan_action(t, c))

        chain = [f"{len(ep.failing)} monitored flow(s) failing: {', '.join(sorted(ep.failing)) or 'none'}",
                 f"Scorer's top candidate: {top.component} (score {top.score:.2f}); "
                 f"{sum(1 for c in cands if c.score >= top.score - 1e-6)} candidate(s) tied",
                 f"Learned policy ({self.agent.arch}) used {len(trace)} probe(s): " + ("; ".join(evidence) or "none"),
                 f"Isolated {len(multi_comps)} fault component(s): {', '.join(multi_comps)}"]
        
        return Diagnosis(comp, ftype, round(prob, 3), chain, evidence or [f"scorer:{top.component}={top.score}"],
                         actions[0], source="rl", tool_calls=len(trace), trace=trace,
                         components=multi_comps, actions=actions)

