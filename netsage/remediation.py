from __future__ import annotations

ACTIONS = ("restore_link", "rollback_config", "restart_node", "reroute_around")


def plan_action(fault_type: str, component: str) -> dict:
    if fault_type == "link_down":
        return {"type": "restore_link", "target": component}
    if fault_type == "blackhole":
        return {"type": "restart_node", "target": component}
    return {"type": "rollback_config", "target": component}


class ApprovalGate:
    """Nothing executes without passing through here. The LLM can never bypass it."""

    def __init__(self, mode: str = "auto"):
        self.mode = mode  # auto (evaluation) | ask (human at the CLI) | deny

    def request(self, diagnosis) -> bool:
        if self.mode == "auto":
            return True
        if self.mode == "deny":
            return False
        a = diagnosis.action
        reply = input(f"\nApply {a['type']} on {a['target']}? [y/N] ").strip().lower()
        return reply in ("y", "yes")
