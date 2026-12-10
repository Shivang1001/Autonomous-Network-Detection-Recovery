"""Read-only probe tools the LLM investigator can call. None of them change the network."""
from __future__ import annotations


def _schema(name, desc, props, required):
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "properties": props, "required": required}}


_NODE = {"type": "string", "description": "Node name, e.g. h1 or s2"}


class ToolBox:
    def __init__(self, backend, detector):
        self.backend, self.detector = backend, detector
        self.calls: list[tuple[str, dict]] = []
        self.schemas = [
            _schema("get_route", "Intended path (control-plane routing table) from src to dst.",
                    {"src": _NODE, "dst": _NODE}, ["src", "dst"]),
            _schema("ping", "Send probes from src to dst. Returns reachability, RTT and loss. "
                            "Intermediate nodes forward the probes; endpoints only answer them.",
                    {"src": _NODE, "dst": _NODE}, ["src", "dst"]),
            _schema("traceroute", "Per-hop responses from src towards dst. A null node means "
                                  "no response at that hop (probe died before or at it).",
                    {"src": _NODE, "dst": _NODE}, ["src", "dst"]),
            _schema("get_link_stats", "Latest interface state of a link: up/down, utilisation %, drops/s.",
                    {"link": {"type": "string", "description": "Link id, e.g. s2-s3 (alphabetical)"}},
                    ["link"]),
            _schema("get_recent_anomalies", "Anomalies the monitoring system raised recently.", {}, []),
        ]

    def call(self, name: str, args: dict) -> dict:
        self.calls.append((name, dict(args)))
        try:
            if name == "get_route":
                return {"path": self.backend.route(args["src"], args["dst"])}
            if name == "ping":
                return self.backend.ping(args["src"], args["dst"])
            if name == "traceroute":
                return self.backend.traceroute(args["src"], args["dst"])
            if name == "get_link_stats":
                return self.backend.link_stats(args["link"])
            if name == "get_recent_anomalies":
                return {"anomalies": [{"kind": a.kind, "subject": a.subject, "detail": a.detail}
                                      for a in self.detector.recent(8)]}
            return {"error": f"unknown tool '{name}'"}
        except (KeyError, ValueError) as e:
            return {"error": str(e)}
