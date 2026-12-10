# NetSage: LLM + learned probing for network troubleshooting

NetSage observes a network, detects abnormal behaviour, localises the root cause, explains the causal chain, and proposes (then,
after human approval, executes) a fix. It has two layers:

1. **The system**: simulator or Mininet network -> anomaly detector -> topology-aware rule scorer -> **diagnosis** -> approval gate -> fix -> verification.
2. **The research track (new): learning to probe.** When the scorer's candidates tie, something has to decide *which links to probe*. We compare four
   diagnosers on the same ground-truth benchmark: `rules`, an `llm` investigator (Claude / free Groq, Gemini, Ollama / offline stand-in), a
   hand-written expert + classical information-gain baseline, and a **learned policy** (`rl`) trained by behaviour cloning + RL, which generalises to
   unseen, larger topologies. See **GUIDE.md** for training, data and evaluation.

    Backend (Sim | Mininet) -> Detector -> Rule scorer -> Diagnosis mode: rules | llm | llm_noscorer | rl
        -> validation -> Approval gate -> Action -> Verify recovery        (everything logged to SQLite)

## 1. Quickstart (Windows / Linux / macOS, no sudo, no API key)

    pip install numpy matplotlib streamlit             # install dependencies
    python -m tests                                    # 73 tests, expect ALL PASSED
    python -m netsage monitor                          # live continuous Wi-Fi health check & fault detector
    python -m netsage demo --fault blackhole --target s3                       # rules + scripted LLM
    python -m netsage demo --mode rl --policy rl_policy.npz --fault blackhole --target s3   # the learned policy (shipped)
    python -m netsage eval --n 100 --modes rules,llm,rl --policy rl_policy.npz
    python -m netsage dashboard                        # Launch interactive web UI (http://localhost:8501)

Learned policies & Autonomous Retraining (details in GUIDE.md):

    python -m netsage.rl data                          # inspect the seed-defined datasets
    python -m netsage.rl train --out rl_policy.npz --eval   # train active probe policy (~20 s)
    python -m netsage.rl eval --policy rl_policy.npz   # vs baselines on 4 test splits, with bootstrap CIs
    python -m netsage.rl study                         # full 5-variant x 5-seed experiment -> rl_results.json + figs/

*(Note: When you open the NetSage dashboard, a continuous background trainer automatically launches in a lightweight daemon thread to continuously update the RL policy and ML localizer as new telemetry arrives).*

## 2. Headline results (simulator; full tables and caveats in GUIDE.md section 10)

Reward = accuracy - 0.05 x probes, mean over 5 seeds, paired-bootstrap CI vs the hand-written expert:

| | rules | expert | Imitate+RL (MLP) | probes: expert -> learned |
|---|---|---|---|---|
| ID (4-7 switches) | 0.890 | 0.975 | **0.982** (+0.008 [+0.0005, +0.015]) | 0.27 -> 0.15 |
| Unseen larger (9-12 switches) | 0.813 | 0.957 | **0.967** (+0.010 [+0.002, +0.020]) | 0.47 -> 0.22 |
| Shift: blackhole-heavy | 0.770 | 0.928 | 0.962 (+0.034) | 0.64 -> 0.06 |
| Shift: latency-heavy (adverse) | 0.865 | 0.979 | 0.974 (**-0.004 [-0.007, -0.002]**) | 0.32 -> 0.41 |

Honest reading: a small gain through **fewer probes**, not higher accuracy (the in-distribution gain is borderline: its CI lower bound is only +0.0005; the unseen-larger gain is clearer); RL from scratch is unreliable (1 of 5 seeds failed); learned
message passing (GNN) did not clearly help; part of the saving is a fault-frequency prior, which hurts slightly under an adverse shift; **simulator only**.

## 2b. Complexity study & Multi-fault active probing: when do rules stop being enough?

    python -m netsage.rl ceiling          # passive ceiling vs hand-written rules for 1, 2, 3 simultaneous faults (~3 min)
    python -m netsage.rl localiser        # Gate 2: learned multi-fault localiser (matches best rule +2.6 pts, CI [-0.2, +5.3])
    python -m netsage.rl probing          # multi-fault active probing: beats passive diagnosis by +0.02, +0.05, +0.10
    python -m netsage.rl demo-multi --k 3 # narrated live multi-fault demo
    python -m netsage.rl llm-eval --llm groq # multi-fault evaluation harness for LLMs

Single faults: a rule with one extra line of domain knowledge reaches the passive ceiling (gap +0.1 points). With 2 and 3 simultaneous
faults the best rule trails the ceiling by about 6 and 15-17 points. Passive ML matches the smart rule but cannot bridge this gap due to
observational ambiguity. Active probing breaks this ambiguity, providing growing reward gains (+0.02 at 1 fault -> +0.10 at 3 faults).
Details in GUIDE.md sections 11 and 12.

## 3. Diagnosis & LLM Options (Free & Live)

NetSage supports autonomous diagnosis mode triage (LLM evaluates the anomaly complication and automatically routes between rules, RL, and LLM active probing) as well as direct provider integrations:

| Provider / Model | Cost | Environment Variable / In-UI Key | Notes |
|---|---|---|---|
| **OpenRouter** (`meta-llama/llama-3.3-70b-instruct:free`) | **Free** | `OPENROUTER_API_KEY` | Zero setup cost; powerful open-weights reasoning |
| **Groq** (`llama-3.3-70b-versatile`) | **Free tier** | `GROQ_API_KEY` | Ultra-fast token generation for real-time investigation |
| **Google Gemini** (`gemini-2.0-flash`) | **Free tier** | `GEMINI_API_KEY` | High rate limits via Google AI Studio |
| **Ollama** (`llama3`) | **100% Free / Local** | None (`http://localhost:11434`) | Completely private, runs on local GPU/CPU |
| **Anthropic Claude** (`claude-3-5-sonnet`) | Paid | `ANTHROPIC_API_KEY` | Benchmark reference model |
| **Scripted Stand-in** | Offline / Built-in | None | Fully reproducible offline testing & smoke tests |

Quick command line examples:
```powershell
# Windows PowerShell
$env:OPENROUTER_API_KEY="sk-or-v1-..."
python -m netsage demo --llm openrouter --fault blackhole --target s3

# Or with Groq
$env:GROQ_API_KEY="gsk_..."
python -m netsage demo --llm groq --fault high_latency --target s2-s3
```

In the interactive web dashboard (`python -m netsage dashboard`), you can also select the provider from the sidebar dropdown and paste your API key directly into the secure password field without setting environment variables.

## 4. Real Linux Network Emulation (Mininet)

For realistic, production-like demonstrations, NetSage runs on real Linux kernel network stacks (Linux or WSL2 on Windows):

1. **Install requirements in Ubuntu / WSL2**:
   ```bash
   sudo apt-get update
   sudo apt-get install -y mininet iproute2 iptables iperf traceroute python3-pip python3-venv
   ```

2. **Verify Mininet kernel features (Self-Test)**:
   ```bash
   sudo -E python3 -m netsage selftest --backend mininet
   ```
   *Validates `tc netem` link loss and delay, iptables forward drop, and routing configuration on your actual Linux kernel.*

3. **Run a realistic incident with telemetry recording**:
   ```bash
   sudo -E python3 -m netsage demo --backend mininet --fault link_down --target s2-s3 --llm openrouter --db netsage.db
   ```

4. **Multi-fault Linux scenario**:
   ```bash
   sudo -E python3 -m netsage demo --backend mininet --fault congestion --target h3-s2 --llm groq --db netsage.db
   ```

5. **Browse telemetry & diagnosis in the Dashboard**:
   Start the dashboard and navigate to the **Database** tab, then point to `netsage.db` to inspect recorded flow graphs, kernel interface drops, and the full investigation trace.

## 4b. Live Wi-Fi Network Backend & Continuous Monitor (Real Host Network)

NetSage can directly connect to your real host Wi-Fi network interface (e.g., Windows Realtek, Intel Wi-Fi, or Linux wlan0):

    python -m netsage monitor                  # continuous live terminal health check & fault detector
    python -m netsage monitor --interval 1.5   # live check every 1.5 seconds
    python -m netsage demo --backend wifi      # run full incident diagnosis on your live Wi-Fi
    python -m netsage dashboard                # open browser, select "Live Wi-Fi Health" tab

Telemetry collected in real time:
* **Wi-Fi Radio Metrics**: SSID, BSSID, Signal %, RSSI (dBm), Band (2.4/5 GHz), Channel, Rx/Tx link rates.
* **Multi-Hop Latency & Loss**: Local PC -> Wi-Fi Router Gateway (192.168.0.1) -> DNS -> Internet WAN (1.1.1.1).
* **Fault Detection & RCA**: Weak Wi-Fi signal, RF congestion/jitter, gateway packet loss, DNS resolution failures, ISP WAN blackholes.
* **Live Remediation**: Reconnect Wi-Fi profile, flush Windows DNS cache (`ipconfig /flushdns`), renew DHCP lease (`ipconfig /renew`).

## 5. Layout

    netsage/      sim.py mininet_backend.py netplan.py parsers.py detector.py rca.py tools.py llm.py investigator.py
                  remediation.py pipeline.py evaluate.py selftest.py store.py dashboard.py dashboard_data.py __main__.py
    netsage/rl/   topogen.py env.py data.py policies.py agent.py evaluate.py live.py plot.py __main__.py   (the research track)
    runbooks/     notes retrieved into the LLM prompt          tests/   49 tests          GUIDE.md   training / data / evaluation guide
    rl_policy.npz  trained policy shipped with the project     rl_results.json + figs/   results of the reference study

## 6. What is verified, and what is not

| Part | Status |
|---|---|
| Simulator, detector, scorer, LLM loop + validation, pipeline, evaluation, free-LLM client, multi-fault localiser & probing | 70 tests (`python -m tests`) |
| RL: hand-derived MLP/GNN gradients (checked against finite differences), no ground-truth leakage in policies, seed reproducibility, live mode, CLI smoke test | tested |
| Reference study (5 variants x 5 seeds, 4 test splits, bootstrap CIs) | run once, results in GUIDE.md and `rl_results.json` |
| Mininet command generation, routing, parsers, `probe_link` | tested against a fake runner |
| **Mininet kernel behaviour** (netem loss counted as drops, iperf congestion, iptables blackhole, `ping -I` addresses) | **not run** (no Mininet in the build environment); use `selftest --backend mininet` |
| **Real-network performance of the learned policy** | **not tested.** It exploits simulator regularities (GUIDE.md section 7) |
| Real LLM accuracy (Claude/Groq/Gemini/Ollama) | not measured; the 100% "llm" numbers come from the scripted stand-in written against the simulator |
| Real Streamlit rendering | run by the user once; otherwise tested against a fake Streamlit |
