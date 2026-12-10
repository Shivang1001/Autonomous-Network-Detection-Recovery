# NetSage v4 — Complete Teammate Setup & Run Guide
**Autonomous Network Observability, Multi-Fault Active Probing (RL), and Live Wi-Fi Health Monitor**

---

## 1. Project Overview

**NetSage** is an intelligent network Root Cause Analysis (RCA) and active probing system. It addresses silent packet drops, link degradation, multi-fault scenarios, and live Wi-Fi adapter health issues.

Key capabilities included in this package:
1. **Free & Offline LLM Support**:
   - Zero-cost options available out-of-the-box: Scripted Stand-in (100% offline), Ollama (local free), Groq Cloud, Google Gemini, and OpenRouter free tiers.
   - Enter API keys directly in the web UI without configuring environment variables.
2. **AI Diagnosis Mode Selection Based on Error Complication**:
   - In `auto` mode, the triage engine analyzes anomaly complexity (anomaly counts, symptom types, topology ambiguity) and automatically delegates to `rules` (low complication), `rl` (medium-high topology ambiguity), or `llm` (complex multi-faults), providing clear explainability.
3. **Multi-Fault Injection & Live Visual Topology**:
   - Inject multiple concurrent faults (e.g. packet loss + latency + blackhole) simultaneously.
   - Real-time interactive network diagram highlights staged error targets in red as you configure them.
4. **Pre-Trained Deep Learning & RL Models Shipped Inside**:
   - `ml_localiser.npz` — Gate 2 multi-fault passive localiser neural network.
   - `rl_policy.npz` — Multi-fault active probing RL policy network (loaded automatically without UI clutter).
5. **Background Auto-Retraining**: Daemon thread continuously collects episode data, retrains both ML localiser and RL policy in the background, and hot-reloads them dynamically with zero downtime.
6. **Live Wi-Fi Adapter Health Monitoring**: Direct Windows (`netsh wlan`) / Linux adapter integration with 0–100% health scores and 1-click remediation.
7. **Multi-Platform & Lightweight**: Pure CPU execution with NumPy. No GPU or PyTorch required!

---

## 2. Prerequisites & System Requirements

- **Operating System**: 
  - **Windows 10/11** (Fully supported out-of-the-box, including Live Wi-Fi monitoring)
  - **macOS** (Simulator, RL, ML, Dashboard)
  - **Linux / WSL2** (Simulator, RL, ML, Dashboard, plus optional Mininet kernel emulation)
- **Python Version**: Python 3.10, 3.11, or 3.12
- **Hardware**: Standard laptop CPU is sufficient (NumPy vectorized math). No GPU needed.

---

## 3. Step-by-Step Setup Guide

### Step 1: Unzip the Codebase
Extract `netsage_v4.zip` into a directory of your choice:
```bash
# Example extraction directory:
# netsage/
# ├── netsage/
# ├── tests/
# ├── runbooks/
# ├── ml_localiser.npz
# ├── rl_policy.npz
# ├── requirements.txt
# └── ...
```

### Step 2: Open Terminal / PowerShell and Navigate to the Directory
```powershell
# Windows PowerShell
cd path\to\netsage

# Linux / macOS
cd path/to/netsage
```

### Step 3: Create & Activate a Virtual Environment
```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```
*(If PowerShell restricts script execution, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```
*Dependencies installed: `numpy`, `matplotlib`, `streamlit`, and optional `anthropic`.*

### Step 5: Verify Everything is Working (Run Test Suite)
Run all 72 automated unit and integration tests:
```bash
python -m tests
```
**Expected Output:**
```
Ran 72 tests in ~12s
OK
```

---

## 4. How to Run Each Feature

### Feature A: Live Wi-Fi Adapter Monitor (Terminal UI)
Continuously monitors your actual connected Wi-Fi network, performs concurrent gateway/DNS/WAN latency tests, and prints live health cards.
```bash
python -m netsage monitor
```
*Press `Ctrl+C` to stop.*

---

### Feature B: Interactive Web Dashboard (Streamlit)
Launches the browser UI with 5 tabs:
1. **Topology & Health**: Live graph visualization
2. **Metrics & Telemetry**: Traffic, latency, packet drop graphs
3. **Alerts & Incidents**: Anomaly triage
4. **RCA Engine**: Diagnostic runbooks & RL recommendations
5. **Live Wi-Fi Health**: Live signal %, gateway ping, DNS latency, channel info, and remediation buttons.

```bash
streamlit run -m netsage.dashboard
```
*The browser opens automatically at `http://localhost:8501`.*

---

### Feature C: Multi-Fault RL Active Probing Demo
Runs an end-to-end narrated simulation of the RL agent diagnosing multiple simultaneous network faults with minimal probe overhead:
```bash
python -m netsage.rl demo-multi
```
*Walks through 5 stages: baseline passive localization, multi-fault injection, RL active probing, iterative belief refinement, and isolation report.*

---

### Feature D: Run with Background Auto-Retraining
Deploys NetSage while running background thread auto-retraining for both ML localiser and RL policy models:
```bash
python -m netsage --autotrain
```
Or run the dedicated auto-trainer directly to observe training metrics:
```bash
python -m netsage.rl autotrain
```

---

### Feature E: Benchmark Multi-Fault Probing Policies
Compares 4 diagnostic policies (`passive_smart`, `passive_ml`, `random_probing`, and `learned_belief_probing`):
```bash
python -m netsage.rl probing
```

---

### Feature F: Benchmark Passive ML Localiser (Gate 2)
Evaluates the neural localiser against heuristic baselines across single and multi-fault scenarios:
```bash
python -m netsage.rl localiser
```

---

### Feature G: LLM Diagnostic Agent Comparison Harness
Compares LLM diagnostic capability against the RL agent on multi-fault network episodes:
```bash
python -m netsage.rl llm-eval
```

---

### Feature H: Mininet Emulation (Linux / WSL2 Only)
If you are running on Linux or WSL2 with kernel network privileges:
```bash
# Install Mininet tools first:
sudo apt install mininet iperf traceroute iproute2 iptables

# Run NetSage with the Mininet backend:
sudo python3 -m netsage --backend mininet
```

---

## 5. Project Directory Structure

```
netsage/
├── ml_localiser.npz               # Pre-trained multi-fault ML localiser neural network
├── rl_policy.npz                  # Pre-trained RL active probing policy network
├── requirements.txt               # Dependencies (numpy, streamlit, matplotlib)
├── README.md                      # Primary project overview
├── GUIDE.md                       # Comprehensive design doc and experimental findings
├── TEAMMATE_README.md             # This setup and execution guide
├── netsage/
│   ├── __init__.py
│   ├── __main__.py                # Main NetSage CLI dispatcher
│   ├── wifi_backend.py            # Live Wi-Fi interface, pings, diagnostics, fixes
│   ├── live_wifi_monitor.py       # Continuous Wi-Fi terminal health monitor
│   ├── dashboard.py               # Streamlit web UI (including 5th Live Wi-Fi tab)
│   ├── sim_backend.py             # High-speed discrete-event network simulator
│   ├── topology.py                # Graph definitions (fat-tree, mesh, wifi-star)
│   ├── fault_injector.py          # Fault injection (drops, congestion, delay)
│   └── rl/
│       ├── continuous_trainer.py  # Background daemon thread auto-retraining
│       ├── localiser.py           # Neural multi-fault localiser (Gate 2)
│       ├── probing.py             # Multi-fault active probing environment
│       ├── demo_multi.py          # Narrated 5-stage multi-fault demo
│       ├── multifault_eval.py     # Multi-fault LLM comparison harness
│       ├── live.py                # Real-time RL investigator with model hot-reloading
│       ├── env.py                 # Single-fault RL environment
│       └── policy.py              # Policy network architecture
└── tests/                         # Full automated test suite (72 tests)
    ├── test_multifault.py         # Tests for ML localiser, probing, Wi-Fi, auto-trainer
    ├── test_rl.py                 # Tests for RL policy, environment, rewards
    ├── test_sim.py                # Tests for simulator and telemetry
    └── ...
```

---

## 6. Troubleshooting & FAQs

- **Q: Do I need an OpenAI / Anthropic API Key?**
  - **A: No.** All core features, RL probing, ML localization, Wi-Fi monitoring, tests, and dashboards run 100% locally with zero external APIs or costs.
- **Q: Does Wi-Fi monitoring modify any settings without asking?**
  - **A: No.** Wi-Fi monitoring is strictly read-only diagnostics (pings and wireless stats). The remediation actions (DNS flush, IP release/renew) are only triggered if you click their buttons in the dashboard or invoke them explicitly.
- **Q: Can this run on CPU only?**
  - **A: Yes.** The neural networks use pure vectorized NumPy forward/backward passes optimized for instant CPU execution.
