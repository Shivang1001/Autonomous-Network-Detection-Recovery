"""Parsers and command builders for Linux tooling output (ping, ip, tc). Pure functions, unit-tested."""
from __future__ import annotations

import json
import re

_PKTS = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")
_LOSS = re.compile(r"([\d.]+)% packet loss")
_RTT = re.compile(r"= ([\d.]+)/([\d.]+)/([\d.]+)/")
_TTL = re.compile(r"From (\d+\.\d+\.\d+\.\d+).*Time to live exceeded")
_UNREACH = re.compile(r"From (\d+\.\d+\.\d+\.\d+).*Unreachable", re.I)
_DROPPED = re.compile(r"dropped (\d+)")


def parse_ping(out: str) -> dict:
    """-> {sent, received, loss_pct, rtt_ms (avg or None)}. Missing stats (e.g. 'Network is unreachable') = 100% loss."""
    m = _PKTS.search(out)
    if not m:
        return {"sent": 0, "received": 0, "loss_pct": 100.0, "rtt_ms": None}
    sent, received = int(m.group(1)), int(m.group(2))
    lm, rm = _LOSS.search(out), _RTT.search(out)
    loss = float(lm.group(1)) if lm else (100.0 * (sent - received) / sent if sent else 100.0)
    return {"sent": sent, "received": received, "loss_pct": loss,
            "rtt_ms": float(rm.group(2)) if (rm and received) else None}


def parse_ttl_probe(out: str, ip_to_node: dict) -> dict:
    """Result of a single `ping -c1 -t TTL` probe.
    kind: ttl_exceeded (a router answered) | reply (destination answered) | unreachable | none."""
    m = _TTL.search(out)
    if m:
        return {"kind": "ttl_exceeded", "node": ip_to_node.get(m.group(1))}
    p = parse_ping(out)
    if p["received"] > 0:
        return {"kind": "reply", "node": None}
    m = _UNREACH.search(out)
    if m:
        return {"kind": "unreachable", "node": ip_to_node.get(m.group(1))}
    return {"kind": "none", "node": None}


def parse_iface(out: str) -> dict:
    """Parse `ip -j -s link show dev X; echo ---; tc -s qdisc show dev X` -> {up, tx_bytes, drops}.
    up = administratively up AND carrier present (a down peer clears LOWER_UP)."""
    ip_part, _, tc_part = out.partition("---")
    data = json.loads(ip_part)[0]
    flags = data.get("flags", [])
    stats = data.get("stats64", {}).get("tx", {})
    m = _DROPPED.search(tc_part)
    return {"up": "UP" in flags and "LOWER_UP" in flags,
            "tx_bytes": int(stats.get("bytes", 0)),
            "drops": int(m.group(1)) if m else 0}


def netem_cmd(iface: str, delay_ms: float, jitter_ms: float = 0.2, loss_pct: float = 0.0,
              rate_mbit: float | None = None, limit: int | None = None) -> str:
    parts = [f"tc qdisc replace dev {iface} root netem delay {delay_ms:.1f}ms {jitter_ms:.1f}ms"]
    if loss_pct:
        parts.append(f"loss {loss_pct:g}%")
    if rate_mbit:
        parts.append(f"rate {rate_mbit:g}mbit")
    if limit:
        parts.append(f"limit {limit}")
    return " ".join(parts)
