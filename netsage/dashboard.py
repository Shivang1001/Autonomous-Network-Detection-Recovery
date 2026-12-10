"""NetSage dashboard.   python -m netsage dashboard     (or: streamlit run netsage/dashboard.py)

Incident tab : drive one incident stage by stage (simulator), with a real approve / reject step.
Telemetry tab: live charts from the incident's SQLite store.
Database tab : browse a SQLite file written by the CLI (`--db netsage.db`), e.g. from a Mininet run.
Evaluation   : score diagnosis modes over many random faults.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from netsage import dashboard_data as dd  # noqa: E402
from netsage.evaluate import LINK_TARGETS, NODE_TARGETS, run_eval, summarize  # noqa: E402
from netsage.llm import LLM_KINDS, PRESETS, make_client  # noqa: E402
from netsage.models import FAULT_KINDS, Fault  # noqa: E402
from netsage.pipeline import MODES, IncidentSession  # noqa: E402
from netsage.sim import SimBackend  # noqa: E402
from netsage.topology import Topology  # noqa: E402

DEFAULT_TARGET = {"link_down": "s2-s3", "high_latency": "s2-s3", "packet_loss": "s1-s2",
                  "congestion": "h3-s2", "blackhole": "s3"}


def get_client(kind):
    try:
        return make_client(kind)
    except (RuntimeError, ImportError, ValueError) as e:
        st.error(f"LLM setup failed ({e}). Using the scripted stand-in instead.")
        return make_client("scripted")


st.set_page_config(page_title="NetSage", layout="wide")
ss = st.session_state

# Auto-start RL & ML background continuous training on dashboard open; stops on exit
if "bg_trainer" not in ss:
    try:
        import atexit
        from netsage.rl.continuous_trainer import ContinuousTrainer
        trainer = ContinuousTrainer(
            policy_path="rl_policy.npz",
            ml_model_path="ml_localiser.npz",
            interval_s=15.0,
            batch_size=16
        )
        trainer.start()
        atexit.register(trainer.stop)
        ss["bg_trainer"] = trainer
    except Exception:
        ss["bg_trainer"] = None

bg_trainer = ss.get("bg_trainer")

st.title("NetSage")
st.caption("Observe, detect, localise, explain and fix: LLM-assisted network troubleshooting")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Scenario Configuration")

    LLM_LABELS = {
        "auto": "auto (first API key found in env, or free scripted)",
        "scripted": "Scripted Stand-in (Free, Offline, No Key)",
        "groq": "Groq Cloud (Free Tier - Llama 3.3 70B)",
        "gemini": "Google Gemini (Free Tier - Gemini 2.5 Flash)",
        "openrouter": "OpenRouter (Free Tier Models)",
        "ollama": "Ollama (Free Local, No Key)",
        "anthropic": "Anthropic Claude (Paid API Key)",
        "openai-compat": "Custom OpenAI-compatible",
    }
    llm_kind = st.selectbox("LLM backend", LLM_KINDS,
                            format_func=lambda k: LLM_LABELS.get(k, k),
                            help="Free options: Scripted (offline), Ollama (local), Groq/Gemini/OpenRouter (free cloud tiers).")

    if llm_kind in ("groq", "gemini", "openrouter", "anthropic", "openai-compat"):
        key_env = PRESETS.get(llm_kind, {}).get("key_env", "API_KEY")
        if key_env:
            u_key = st.text_input(f"{llm_kind.title()} API Key (optional if in env)", type="password")
            if u_key:
                os.environ[key_env] = u_key.strip()
    elif llm_kind in ("scripted", "ollama"):
        st.caption("✅ 100% Free & Offline — No API key needed")

    MODE_LABELS = {
        "auto": "auto (LLM selects mode based on error complication)",
        "rules": "rules (fast heuristic set-cover, 0 probe overhead)",
        "rl": "rl (learned active probing policy)",
        "llm": "llm (agentic reasoning with runbooks)",
        "llm_noscorer": "llm_noscorer (raw prompt, no scorer)",
    }
    mode = st.selectbox("Diagnosis mode", list(MODES), index=0,
                        format_func=lambda m: MODE_LABELS.get(m, m),
                        help="In 'auto' mode, the error complication is triaged to dynamically choose rules, rl, or llm.")

    fault_mode = st.radio("Fault Injection Mode", ["Single fault", "Multiple faults (concurrent)"], horizontal=True)

    staged_faults = []
    if fault_mode == "Single fault":
        kind = st.selectbox("Fault type", list(FAULT_KINDS), index=FAULT_KINDS.index("blackhole"))
        targets = NODE_TARGETS if kind == "blackhole" else LINK_TARGETS
        default = DEFAULT_TARGET.get(kind, targets[0])
        target = st.selectbox("Target", targets, index=targets.index(default) if default in targets else 0)
        staged_faults.append(Fault(kind, target))
    else:
        mf_preset = st.selectbox("Multi-fault scenario", [
            "Dual link degradation (packet loss + latency)",
            "Blackhole switch + flapping link",
            "Congestion + link degradation",
            "Custom multi-fault selection",
        ])
        if mf_preset == "Dual link degradation (packet loss + latency)":
            staged_faults = [Fault("packet_loss", "s1-s2"), Fault("high_latency", "s2-s3")]
        elif mf_preset == "Blackhole switch + flapping link":
            staged_faults = [Fault("blackhole", "s3"), Fault("packet_loss", "s1-s4")]
        elif mf_preset == "Congestion + link degradation":
            staged_faults = [Fault("congestion", "h3-s2"), Fault("high_latency", "s2-s3")]
        else:
            st.markdown("**Fault #1:**")
            k1 = st.selectbox("Fault 1 type", list(FAULT_KINDS), index=2, key="mf_k1")
            t1_targets = NODE_TARGETS if k1 == "blackhole" else LINK_TARGETS
            t1 = st.selectbox("Fault 1 target", t1_targets, index=0, key="mf_t1")
            staged_faults.append(Fault(k1, t1))

            st.markdown("**Fault #2:**")
            k2 = st.selectbox("Fault 2 type", list(FAULT_KINDS), index=1, key="mf_k2")
            t2_targets = NODE_TARGETS if k2 == "blackhole" else LINK_TARGETS
            t2 = st.selectbox("Fault 2 target", t2_targets, index=min(1, len(t2_targets)-1), key="mf_t2")
            staged_faults.append(Fault(k2, t2))

    seed = int(st.number_input("Seed", value=1, step=1))
    warmup = int(st.number_input("Baseline ticks", value=25, min_value=15, max_value=60, step=5))
    policy = "rl_policy.npz"

    with st.expander("Topology & Staged Error Visual", expanded=True):
        st.graphviz_chart(dd.fault_preview_dot(Topology.default(), staged_faults))
        st.caption("🔴 Red = Target component to inject. Updates live as you select!")

    if bg_trainer and getattr(bg_trainer, "stats", None):
        with st.expander("⚡ RL & ML Background Retraining", expanded=False):
            st.markdown(f"**Status:** `{'🟢 ACTIVE (continuous background training)' if bg_trainer.stats.is_running else '⚪ Stopped'}`")
            st.write(f"Training cycles: `{bg_trainer.stats.cycles}`")
            st.write(f"Episodes trained: `{bg_trainer.stats.episodes_trained}`")
            if bg_trainer.stats.last_updated_at > 0:
                import time
                st.caption(f"Last updated: {round(time.time() - bg_trainer.stats.last_updated_at, 1)}s ago")

    st.caption("The dashboard runs on the simulator. For Mininet, run the CLI with --backend mininet "
               "--db netsage.db and open that file in the Database tab.")

sess = ss.get("sess")
stage = sess.stage if sess else "none"

tab_inc, tab_tel, tab_wifi, tab_db, tab_eval = st.tabs(["Incident", "Telemetry", "Live Wi-Fi Health", "Database", "Evaluation"])

# ---------------------------------------------------------------- incident
with tab_inc:
    c1, c2, c3, c4 = st.columns(4)
    start = c1.button("1. Start incident", type="primary")
    do_diag = c2.button("2. Diagnose", disabled=stage != "detected")
    approve = c3.button("3. Approve and execute", disabled=stage != "diagnosed")
    reject = c4.button("Reject", disabled=stage != "diagnosed")

    if start:
        client = get_client(llm_kind)
        sess = IncidentSession(SimBackend(seed=seed), client, mode, seed, warmup, policy=policy)
        with st.spinner("Learning baseline, injecting fault, waiting for detection..."):
            sess.warm_up()
            sess.inject(staged_faults if len(staged_faults) > 1 else staged_faults[0])
            sess.detect()
        ss["sess"] = sess
        if hasattr(st, "rerun"):
            st.rerun()
    elif do_diag and sess:
        with st.spinner("Investigating..."):
            sess.diagnose()
        if hasattr(st, "rerun"):
            st.rerun()
    elif approve and sess:
        with st.spinner("Executing fix and verifying recovery..."):
            sess.execute(True, summarize=True)
        if hasattr(st, "rerun"):
            st.rerun()
    elif reject and sess:
        sess.execute(False)
        if hasattr(st, "rerun"):
            st.rerun()

    sess = ss.get("sess")
    if sess is None:
        st.info("Choose a scenario in the sidebar and press **1. Start incident**. The network preview below displays the staged error target(s) in real time.")
        st.subheader("Staged Network & Fault Preview")
        st.graphviz_chart(dd.fault_preview_dot(Topology.default(), staged_faults))
        st.caption("Staged: " + ", ".join(f"`{f.kind}` on `{f.target}`" for f in staged_faults))
    else:
        st.markdown(f"**Stage:** `{sess.stage}`  |  **Mode:** `{sess.mode}`  |  "
                    f"**LLM:** `{getattr(sess.client, 'label', 'LLM API')}`")
        if getattr(sess, "selected_mode", None):
            st.info(f"🤖 **Diagnosis Mode Triage:** The LLM assessed incident complication as **{sess.complication.upper()}** and selected **`{sess.selected_mode}`** mode.\n\n*Reason:* {sess.mode_reasoning}")
        if len(getattr(sess, "faults", [])) > 1:
            st.markdown(f"**Multi-Faults Injected:** " + ", ".join(f"`{f.kind}` on `{f.target}`" for f in sess.faults))
        if sess.stage == "injected":
            st.warning("The fault was injected but no anomaly was detected within the wait window.")

        # Determine suspects / recovered components
        is_recovered = (sess.stage == "resolved" and getattr(sess.res, "recovered", False))
        if is_recovered:
            recovered_components = {f.target for f in getattr(sess, "faults", [])}
            if sess.diag:
                recovered_components.update(getattr(sess.diag, "components", [sess.diag.component]))
            aff = set()
            suspects = set()
        else:
            recovered_components = set()
            if sess.diag:
                suspects = set(getattr(sess.diag, "components", [sess.diag.component]))
            elif getattr(sess, "faults", None):
                suspects = {f.target for f in sess.faults}
            elif sess.cands:
                suspects = {sess.cands[0].component}
            else:
                suspects = set()
            aff = dd.affected_links(sess.backend.topo, sess.backend.routes(), sess.det.recent(8))

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Network")
            st.graphviz_chart(dd.topology_dot(sess.backend.topo, affected_links=aff, suspect=suspects, recovered_links=recovered_components))
            if is_recovered:
                st.caption("🟢 Green [RECOVERED] = Remediated components. All network flows operational.")
            else:
                st.caption("🔴 Red = suspected root cause, 🟠 amber = links on failing paths, dashed = backup path.")
        with right:
            st.subheader("Timeline")
            m1, m2 = st.columns(2)
            m1.metric("Detected after", "-" if sess.res.detect_ticks is None else f"{sess.res.detect_ticks} ticks")
            m2.metric("Diagnosed after", "-" if sess.res.ticks_to_diagnosis is None else f"{sess.res.ticks_to_diagnosis} ticks")
            m3, m4 = st.columns(2)
            m3.metric("Probes used", sess.res.tool_calls if sess.diag else "-")
            executed = sess.stage == "resolved" and sess.res.approved
            m4.metric("Recovery", ("verified" if sess.res.recovered else "not verified") if executed else "-")

        if sess.anomalies:
            st.subheader("Detected anomalies")
            st.dataframe(dd.anomaly_rows(sess.anomalies), use_container_width=True)
        if sess.cands:
            st.subheader("Rule-scorer candidates")
            st.dataframe(dd.candidate_rows(sess.cands[:6]), use_container_width=True)
            top = sess.cands[0].score
            if sum(1 for c in sess.cands if c.score >= 0.9 * top) > 1:
                st.caption("Several candidates tie: flow paths alone cannot separate them, so the investigator must probe.")

        if sess.stage == "detected" and not sess.diag_attempted:
            st.info("Press **2. Diagnose** to run the investigator.")
        if sess.llm_error:
            st.warning(f"LLM call failed, so the rules diagnosis was used instead: {sess.llm_error}")
        if sess.diag_attempted and sess.diag is None:
            st.error("No diagnosis could be produced (no candidate components). Escalate to a human.")

        d = sess.diag
        if d:
            st.subheader("Diagnosis")
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Root cause", d.component)
            a2.metric("Fault type", d.fault_type)
            a3.metric("Confidence", f"{d.confidence:.2f}")
            a4.metric("Source", d.source)
            st.markdown("**Causal chain**")
            for i, step in enumerate(d.causal_chain, 1):
                st.markdown(f"{i}. {step}")
            with st.expander("Evidence and investigation trace"):
                st.write(d.evidence)
                if d.trace:
                    st.dataframe(dd.trace_rows(d.trace), use_container_width=True)
            actions = getattr(d, "actions", [d.action])
            if len(actions) > 1:
                st.markdown(f"**Proposed remediation actions ({len(actions)} root causes):**")
                for a in actions:
                    st.markdown(f"- `{a.get('type')}` on `{a.get('target')}`")
            else:
                st.markdown(f"**Proposed action:** `{d.action.get('type')}` on `{d.action.get('target')}`")

            if sess.stage == "diagnosed":
                st.warning("Nothing has been executed. Approve or reject above.")

        if sess.stage == "resolved":
            if not sess.res.approved:
                st.info("Action rejected. Nothing was executed.")
            elif sess.res.recovered:
                st.success(f"Fix executed ({sess.outcome.get('detail', '')}). Monitoring confirms full recovery across all network paths.")
            else:
                st.warning(f"Fix executed ({sess.outcome.get('detail', '')}). Anomalies remain active; secondary diagnostic triage recommended.")

        with st.expander("Reveal ground truth"):
            r = sess.res
            st.write({"injected": f"{r.fault_kind} on {r.fault_target}",
                      "diagnosed": f"{r.fault_type} on {r.component}" if r.diagnosed else None,
                      "root cause correct": r.correct_component if r.diagnosed else None})

# ---------------------------------------------------------------- telemetry
with tab_tel:
    if not ss.get("sess"):
        st.info("Start an incident to see live telemetry.")
    else:
        import pandas as pd
        s = ss["sess"]
        fs, ls = dd.flow_series(s.store), dd.link_series(s.store)
        st.caption(f"{len(fs['ticks'])} ticks recorded. The fault was injected at tick {s.t_inject}.")
        st.subheader("Flow RTT (ms)")
        st.line_chart(pd.DataFrame(fs["latency"], index=fs["ticks"]))
        st.subheader("Flow loss (%)")
        st.line_chart(pd.DataFrame(fs["loss"], index=fs["ticks"]))
        st.subheader("Link utilisation (%)")
        st.line_chart(pd.DataFrame(ls["util"], index=ls["ticks"]))
        st.subheader("Link interface drops (per second)")
        st.line_chart(pd.DataFrame(ls["drops"], index=ls["ticks"]))

# ---------------------------------------------------------------- live wi-fi
with tab_wifi:
    st.subheader("Live Host Wi-Fi Health & Fault Monitor")
    st.caption("Inspects your real Wi-Fi network interface, gateway, DNS, and WAN in real time.")

    col_btn, col_info = st.columns([1, 3])
    refresh = col_btn.button("Refresh Wi-Fi Telemetry")

    from netsage.wifi_backend import WifiBackend
    from netsage.live_wifi_monitor import compute_health_score
    wb = ss.get("wifi_backend")
    if wb is None or refresh:
        wb = WifiBackend()
        ss["wifi_backend"] = wb
        try:
            ss["wifi_flows"], ss["wifi_links"] = wb.tick()
            ss["wifi_info"] = wb.wifi_info()
        except Exception as e:
            st.error(f"Could not read Wi-Fi interface: {e}")

    wifi = ss.get("wifi_info", {})
    flows = ss.get("wifi_flows", [])

    ap_flow = next((f for f in flows if f.dst == "ap"), None)
    dns_flow = next((f for f in flows if f.dst == "dns"), None)
    wan_flow = next((f for f in flows if f.dst == "wan"), None)

    ap_rtt = ap_flow.latency_ms if ap_flow else None
    ap_loss = ap_flow.loss_pct if ap_flow else 0.0
    dns_rtt = dns_flow.latency_ms if dns_flow else None
    wan_rtt = wan_flow.latency_ms if wan_flow else None
    wan_loss = wan_flow.loss_pct if wan_flow else 0.0

    score = compute_health_score(wifi, ap_rtt, ap_loss, dns_rtt, wan_rtt, wan_loss)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Wi-Fi Health Score", f"{score}%", "Normal" if score >= 80 else "-Degraded")
    m2.metric("Gateway Latency (Router)", f"{ap_rtt:.1f} ms" if ap_rtt else "Timeout", f"{ap_loss:.0f}% loss")
    m3.metric("DNS Latency", f"{dns_rtt:.1f} ms" if dns_rtt else "Fail")
    m4.metric("Internet WAN (1.1.1.1)", f"{wan_rtt:.1f} ms" if wan_rtt else "Timeout", f"{wan_loss:.0f}% loss")

    w1, w2 = st.columns(2)
    with w1:
        st.subheader("Wi-Fi Radio Details")
        st.write({
            "SSID": wifi.get("ssid"),
            "Adapter": wifi.get("adapter"),
            "Signal": f"{wifi.get('signal_pct')}% ({wifi.get('rssi_dbm')} dBm)",
            "Band": wifi.get("band"),
            "Channel": wifi.get("channel"),
            "Link Speed": f"{wifi.get('rx_rate_mbps')} Mbps (Rx) / {wifi.get('tx_rate_mbps')} Mbps (Tx)",
        })
    with w2:
        st.subheader("Diagnostics & Suggestions")
        if score >= 85:
            st.success("All network segments operating normally. No faults detected.")
        elif ap_loss > 0 or (ap_rtt and ap_rtt > 30.0):
            st.warning("Local Wi-Fi link experiencing high latency or packet loss. Try moving closer to the router or switching to 5GHz.")
        elif wan_loss > 0:
            st.error("Local Wi-Fi is healthy, but the upstream Internet connection is failing. Check your ISP modem.")
        elif dns_rtt is None or dns_rtt > 200.0:
            st.warning("DNS resolution is slow or failing. Consider flushing DNS cache or using Cloudflare (1.1.1.1).")

        st.subheader("Quick Remediation Actions")
        r1, r2, r3 = st.columns(3)
        if r1.button("Flush DNS Cache"):
            res = wb.apply_action({"type": "flush_dns"})
            st.info(res["detail"])
        if r2.button("Renew IP (DHCP)"):
            res = wb.apply_action({"type": "renew_ip"})
            st.info(res["detail"])
        if r3.button("Reconnect Wi-Fi"):
            res = wb.apply_action({"type": "reconnect_wifi"})
            st.info(res["detail"])

# ---------------------------------------------------------------- database
with tab_db:
    path = st.text_input("SQLite file", value="netsage.db")
    ov = dd.db_overview(path)
    if "error" in ov:
        st.info(ov["error"])
    else:
        st.write(ov["counts"])
        for title, key in (("Ground truth", "ground_truth"), ("Anomalies", "anomalies"),
                           ("Diagnoses", "diagnoses"), ("Actions", "actions")):
            st.subheader(title)
            st.dataframe(ov[key], use_container_width=True)

# ---------------------------------------------------------------- evaluation
with tab_eval:
    st.write("Inject random single faults and score each diagnosis mode against ground truth.")
    e1, e2 = st.columns(2)
    n = int(e1.number_input("Incidents", value=20, min_value=5, max_value=200, step=5))
    eseed = int(e2.number_input("Seed ", value=1, step=1))
    modes = st.multiselect("Modes", list(MODES), default=["rules", "llm"])
    if st.button("Run evaluation"):
        with st.spinner("Running incidents..."):
            ss["eval_rows"] = run_eval(n, eseed, modes, get_client(llm_kind), policy=policy)
    rows = ss.get("eval_rows")
    if rows:
        st.code(summarize(rows))
        table = dd.accuracy_table(rows)
        st.subheader("Root-cause accuracy (%) by fault type")
        st.dataframe(table, use_container_width=True)
        try:
            import pandas as pd
            chart = pd.DataFrame(table).set_index("mode")[list(FAULT_KINDS)].T
            st.bar_chart(chart)
        except ImportError:
            pass
        if getattr(get_client(llm_kind), "is_mock", False):
            st.caption("These numbers use the scripted stand-in, not a real model. They validate the pipeline only.")
