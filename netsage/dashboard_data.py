"""Pure-Python helpers behind the dashboard (no Streamlit import, so they are unit-tested)."""
from __future__ import annotations

import json
import os
import sqlite3
from typing import Collection

from .models import FAULT_KINDS


def _canonical_target(target: str, topo) -> str:
    """Canonicalize link targets (e.g. 's3-h4' -> 'h4-s3') or return as-is for node targets."""
    if not target or not isinstance(target, str):
        return str(target)
    if "-" in target:
        parts = target.split("-", 1)
        canon = f"{min(parts[0], parts[1])}-{max(parts[0], parts[1])}"
        if canon in topo.links:
            return canon
        if target in topo.links:
            return target
    return target


def topology_dot(topo, affected_links=(), suspect: str | Collection[str] | None = None,
                 recovered_links=()) -> str:
    """Graphviz DOT:
    - recovered in green (#16A34A) with [RECOVERED] label
    - suspects in red (#E24B4A)
    - links carrying failing flows in amber (#EF9F27)
    - backup links dashed
    """
    # Canonicalize suspect set
    if suspect is None:
        suspects: set[str] = set()
    elif isinstance(suspect, str):
        suspects = {_canonical_target(suspect, topo)}
    else:
        suspects = {_canonical_target(s, topo) for s in suspect if s}

    # Canonicalize affected and recovered sets
    affected = {_canonical_target(a, topo) for a in affected_links if a}
    recovered = {_canonical_target(r, topo) for r in recovered_links if r}

    lines = ["graph netsage {", '  rankdir=LR; bgcolor="transparent";',
             '  node [fontname="Helvetica", style=filled, fillcolor="#F1EFE8", color="#888780"];',
             '  edge [fontname="Helvetica", fontsize=10, color="#888780"];']

    for n, kind in sorted(topo.nodes.items()):
        shape = "box" if kind == "host" else "ellipse"
        if n in recovered:
            extra = ', fillcolor="#DCFCE7", color="#16A34A", penwidth=3, fontcolor="#16A34A", xlabel="[RECOVERED]"'
        elif n in suspects:
            extra = ', fillcolor="#F7C1C1", color="#E24B4A", penwidth=3'
        else:
            extra = ""
        lines.append(f'  {n} [shape={shape}{extra}];')

    for lid, l in sorted(topo.links.items()):
        if lid in recovered:
            attrs = [f'label="{l.latency_ms:g}ms [RECOVERED]"', 'color="#16A34A"', "penwidth=4", 'fontcolor="#16A34A"']
        elif lid in suspects:
            attrs = [f'label="{l.latency_ms:g}ms"', 'color="#E24B4A"', "penwidth=4"]
            if l.cost > 1:
                attrs.append("style=dashed")
        elif lid in affected:
            attrs = [f'label="{l.latency_ms:g}ms"', 'color="#EF9F27"', "penwidth=2.5"]
            if l.cost > 1:
                attrs.append("style=dashed")
        else:
            attrs = [f'label="{l.latency_ms:g}ms"']
            if l.cost > 1:
                attrs.append("style=dashed")
        lines.append(f"  {l.a} -- {l.b} [{', '.join(attrs)}];")

    lines.append("}")
    return "\n".join(lines)


def fault_preview_dot(topo, faults=()) -> str:
    """Graphviz DOT preview showing topology with staged faults visually highlighted as they are created."""
    fault_links = {}
    fault_nodes = {}
    for f in (faults or ()):
        if not f:
            continue
        raw_target = getattr(f, "target", str(f))
        target = _canonical_target(raw_target, topo)
        kind = getattr(f, "kind", "fault")
        if target in topo.links:
            fault_links[target] = kind
        elif target in topo.nodes:
            fault_nodes[target] = kind

    lines = ["graph netsage {", '  rankdir=LR; bgcolor="transparent";',
             '  node [fontname="Helvetica", style=filled, fillcolor="#F1EFE8", color="#888780"];',
             '  edge [fontname="Helvetica", fontsize=10, color="#888780"];']
    for n, kind in sorted(topo.nodes.items()):
        shape = "box" if kind == "host" else "ellipse"
        if n in fault_nodes:
            fkind = fault_nodes[n]
            extra = f', fillcolor="#F7C1C1", color="#D83B01", penwidth=3, xlabel="[FAULT: {fkind.upper()}]"'
        else:
            extra = ""
        lines.append(f'  {n} [shape={shape}{extra}];')
    for lid, l in sorted(topo.links.items()):
        if lid in fault_links:
            fkind = fault_links[lid]
            attrs = [f'label="{l.latency_ms:g}ms [{fkind.upper()}]"', 'color="#D83B01"', "penwidth=4", 'fontcolor="#D83B01"']
        else:
            attrs = [f'label="{l.latency_ms:g}ms"']
            if l.cost > 1:
                attrs.append("style=dashed")
        lines.append(f"  {l.a} -- {l.b} [{', '.join(attrs)}];")
    lines.append("}")
    return "\n".join(lines)


def affected_links(topo, routes, anomalies) -> set[str]:
    """Links on the routes of flows that currently show a flow-level anomaly."""
    failing = {a.subject for a in anomalies if a.kind.startswith("flow_")}
    out = set()
    for (s, d), path in routes.items():
        if f"{s}>{d}" in failing and path:
            out.update(topo.path_links(path))
    out.update(a.subject for a in anomalies if a.kind.startswith("link_"))
    return out


def flow_series(store) -> dict:
    """{'ticks': [...], 'latency': {flow: [...]}, 'loss': {flow: [...]}}, aligned by tick (None = no reply)."""
    rows = store.db.execute("SELECT ts, src, dst, latency_ms, loss_pct FROM metrics_flow ORDER BY ts").fetchall()
    ticks = sorted({r[0] for r in rows})
    pos = {t: i for i, t in enumerate(ticks)}
    lat: dict[str, list] = {}
    loss: dict[str, list] = {}
    for ts, s, d, l, p in rows:
        k = f"{s}>{d}"
        lat.setdefault(k, [None] * len(ticks))[pos[ts]] = l
        loss.setdefault(k, [None] * len(ticks))[pos[ts]] = p
    return {"ticks": ticks, "latency": lat, "loss": loss}


def link_series(store) -> dict:
    rows = store.db.execute("SELECT ts, link, up, util_pct, drops_per_s FROM metrics_link ORDER BY ts").fetchall()
    ticks = sorted({r[0] for r in rows})
    pos = {t: i for i, t in enumerate(ticks)}
    util: dict[str, list] = {}
    drops: dict[str, list] = {}
    for ts, lk, up, u, d in rows:
        util.setdefault(lk, [None] * len(ticks))[pos[ts]] = u
        drops.setdefault(lk, [None] * len(ticks))[pos[ts]] = d
    return {"ticks": ticks, "util": util, "drops": drops}


def anomaly_rows(anoms) -> list[dict]:
    return [{"tick": a.ts, "kind": a.kind, "subject": a.subject, "detail": a.detail} for a in anoms]


def candidate_rows(cands) -> list[dict]:
    return [{"component": c.component, "kind": c.kind, "score": round(c.score, 2),
             "path score": round(c.path_score, 2), "direct evidence": c.direct_score,
             "if cause, fault is": c.hint, "failing flows explained": ", ".join(c.failing_flows)} for c in cands]


def trace_rows(trace) -> list[dict]:
    rows = []
    for i, t in enumerate(trace, 1):
        if "tool" in t:
            rows.append({"step": i, "type": "probe", "detail": f"{t['tool']}({json.dumps(t['input'])}) -> {json.dumps(t['output'])}"})
        elif "say" in t:
            rows.append({"step": i, "type": "model note", "detail": t["say"]})
        elif "rejected" in t:
            rows.append({"step": i, "type": "validation rejected", "detail": "; ".join(t["rejected"])})
    return rows


def accuracy_table(rows: list[dict]) -> list[dict]:
    """Per-mode root-cause accuracy overall and by fault type (percent)."""
    out = []
    for mode in dict.fromkeys(r["mode"] for r in rows):
        rs = [r for r in rows if r["mode"] == mode]
        rec = {"mode": mode, "n": len(rs),
               "overall": round(100 * sum(r["correct_component"] for r in rs) / len(rs), 1),
               "fixed": round(100 * sum(r["recovered"] for r in rs) / len(rs), 1)}
        for k in FAULT_KINDS:
            sub = [r for r in rs if r["fault_kind"] == k]
            rec[k] = round(100 * sum(r["correct_component"] for r in sub) / len(sub), 1) if sub else None
        out.append(rec)
    return out


def db_overview(path: str, limit: int = 200) -> dict:
    """Read a NetSage SQLite file produced by `--db`. Returns {'error': ...} if unreadable."""
    if not path or not os.path.exists(path):
        return {"error": f"'{path}' not found. Create one with: python -m netsage demo --db netsage.db"}
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        out = {}
        for t in ("anomalies", "diagnoses", "actions", "ground_truth"):
            cur = db.execute(f"SELECT * FROM {t} ORDER BY ts DESC LIMIT {int(limit)}")
            cols = [c[0] for c in cur.description]
            out[t] = [dict(zip(cols, r)) for r in cur.fetchall()]
        out["counts"] = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                         for t in ("metrics_flow", "metrics_link", "anomalies", "diagnoses", "actions", "ground_truth")}
        out["flow_series"] = None
        db.close()
        return out
    except sqlite3.Error as e:
        return {"error": f"could not read database: {e}"}
