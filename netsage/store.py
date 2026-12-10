"""SQLite store: the shared backbone between pipeline stages."""
from __future__ import annotations

import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS metrics_flow (ts INT, src TEXT, dst TEXT, latency_ms REAL, loss_pct REAL);
CREATE TABLE IF NOT EXISTS metrics_link (ts INT, link TEXT, up INT, util_pct REAL, drops_per_s REAL);
CREATE TABLE IF NOT EXISTS anomalies (ts INT, kind TEXT, subject TEXT, severity REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS diagnoses (ts INT, mode TEXT, source TEXT, component TEXT, fault_type TEXT,
                                      confidence REAL, causal_chain TEXT, evidence TEXT, action TEXT, tool_calls INT, trace TEXT);
CREATE TABLE IF NOT EXISTS actions (ts INT, action TEXT, approved INT, recovered INT, detail TEXT);
CREATE TABLE IF NOT EXISTS ground_truth (ts INT, kind TEXT, target TEXT);
"""


class Store:
    def __init__(self, path: str = ":memory:"):
        # Streamlit may run successive reruns on different threads while the session (and this connection)
        # lives in st.session_state, so the connection must be usable across threads. Reruns of one
        # session are sequential, so there is no concurrent access.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    def log_samples(self, flows, links):
        self.db.executemany("INSERT INTO metrics_flow VALUES (?,?,?,?,?)",
                            [(f.ts, f.src, f.dst, f.latency_ms, f.loss_pct) for f in flows])
        self.db.executemany("INSERT INTO metrics_link VALUES (?,?,?,?,?)",
                            [(l.ts, l.link, l.up, l.util_pct, l.drops_per_s) for l in links])
        self.db.commit()

    def log_anomaly(self, a):
        self.db.execute("INSERT INTO anomalies VALUES (?,?,?,?,?)",
                        (a.ts, a.kind, a.subject, a.severity, a.detail))
        self.db.commit()

    def log_truth(self, ts, fault):
        self.db.execute("INSERT INTO ground_truth VALUES (?,?,?)", (ts, fault.kind, fault.target))
        self.db.commit()

    def log_diagnosis(self, ts, mode, d):
        self.db.execute("INSERT INTO diagnoses VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (ts, mode, d.source, d.component, d.fault_type, d.confidence,
                         json.dumps(d.causal_chain), json.dumps(d.evidence),
                         json.dumps(d.action), d.tool_calls, json.dumps(d.trace, default=str)))
        self.db.commit()

    def log_action(self, ts, action, approved, recovered, detail):
        self.db.execute("INSERT INTO actions VALUES (?,?,?,?,?)",
                        (ts, json.dumps(action), int(approved), int(recovered), detail))
        self.db.commit()

    def rows(self, table: str):
        return self.db.execute(f"SELECT * FROM {table}").fetchall()
