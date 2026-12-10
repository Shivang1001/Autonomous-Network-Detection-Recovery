from __future__ import annotations

from dataclasses import dataclass, field

FAULT_KINDS = ("link_down", "high_latency", "packet_loss", "congestion", "blackhole")
LINK_FAULTS = ("link_down", "high_latency", "packet_loss", "congestion")


@dataclass
class Fault:
    kind: str
    target: str              # link id (e.g. "s2-s3") or switch name (blackhole)
    magnitude: float = 0.0   # ms for high_latency, % for packet_loss; 0 = default


@dataclass
class FlowSample:
    ts: int
    src: str
    dst: str
    latency_ms: float | None   # None = every probe lost
    loss_pct: float

    @property
    def flow(self) -> str:
        return f"{self.src}>{self.dst}"


@dataclass
class LinkSample:
    ts: int
    link: str
    up: int
    util_pct: float
    drops_per_s: float


@dataclass
class Anomaly:
    ts: int
    kind: str       # flow_loss | flow_latency | link_down | link_util | link_drops
    subject: str    # "h1>h4" for flows, "s2-s3" for links
    severity: float
    detail: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.kind, self.subject)


@dataclass
class Diagnosis:
    component: str
    fault_type: str
    confidence: float
    causal_chain: list[str]
    evidence: list[str]
    action: dict
    source: str = "rules"          # rules | llm | rules-fallback
    tool_calls: int = 0
    trace: list = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if not self.components and self.component:
            self.components = [self.component]
        if not self.actions and self.action:
            self.actions = [self.action]
