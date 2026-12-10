# NetSage Project Setup & Team Quickstart Guide

This document contains everything your teammates need to set up, understand, and run the NetSage Autonomous Troubleshooting platform.

---

## 🚀 1. What is NetSage?
NetSage is an autonomous AI network troubleshooting platform that observes telemetry, detects anomalies, localizes complex root causes (single & multi-fault), and executes verified remediation.

It features:
1. **Interactive Dashboard**: Real-time topology visualization, staged fault previews, one-click diagnosis, and verified recovery.
2. **Autonomous Triage**: An LLM assesses error complication (`low`, `medium`, `high`) and automatically selects between heuristic rules, learned RL probing, or deep LLM reasoning.
3. **Multi-Fault Resolution**: Capable of detecting and simultaneously fixing compound degradation (e.g., dual link down, packet loss + latency).
4. **Live Wi-Fi Health Monitor**: Directly inspects the host's actual wireless radio (SSID, signal dBm, channel, gateway RTT, DNS health) and triggers remediation (DNS flush, DHCP renew, Wi-Fi reconnect).
5. **Real Linux Kernel Network (Mininet)**: Runs on real Linux kernel namespaces with `tc netem`, `iptables`, and `iperf`.
6. **Continuous Background Learning**: An active daemon continually retrains the RL probe policy and Graph Neural Network (GNN) localizer in the background.

---

## 💻 2. Setup Instructions

### Prerequisites
- Python 3.10+ (Windows, macOS, or Linux)
- (Optional for Mininet): Ubuntu 22.04+ or Windows WSL2 with Ubuntu.

### Installation
1. Unzip the project folder `netsage_v4.zip`.
2. Open a terminal inside the project folder:
   ```bash
   cd netsage_v4
   pip install -r requirements.txt
   ```
3. Run the automated test suite to ensure everything is operational:
   ```bash
   python -m tests
   ```
   *(All 73 unit tests should pass).*

---

## 🖥️ 3. How to Run the Interactive Web Dashboard

Launch the Streamlit dashboard:
```bash
python -m netsage dashboard
```
Open **http://localhost:8501** in your web browser.

### Using the Dashboard:
1. **Sidebar - LLM Selection**:
   - Choose your LLM: **Scripted (Offline)**, **OpenRouter (Free)**, **Groq (Free Tier)**, **Gemini (Free Tier)**, or **Ollama (Local)**.
   - If using OpenRouter or Groq, paste your API key directly into the sidebar input field.
2. **Sidebar - Scenario Selection**:
   - Choose **Single fault** or **Multi-fault** (e.g., *Dual link degradation*, *Blackhole switch + flapping link*).
   - As you change targets, the **Staged Error Preview** live-updates to show the target links/nodes in red!
3. **Incident Execution**:
   - Click **`1. Start incident`** (initiates baseline learning and fault injection).
   - Click **`2. Diagnose`** (the LLM triages the complication and computes the root cause).
   - Click **`3. Approve and execute`** (applies the remediation).
   - The network topology immediately updates to show the remediated components in **Green `[RECOVERED]`**!
4. **Live Wi-Fi Health Tab**:
   - Click the **Live Wi-Fi Health** tab to view your physical Wi-Fi connection, router latency, and DNS status.
5. **Continuous Learning**:
   - Notice the **RL & ML Background Retraining** widget in the sidebar: it continuously trains in the background while the dashboard is running.

---

## 🌐 4. How to Run on Real Linux Network (Mininet)

For presentations and papers demonstrating real-world Linux kernel testing:

1. **Install Mininet in Ubuntu or WSL2**:
   ```bash
   sudo apt-get update
   sudo apt-get install -y mininet iproute2 iptables iperf traceroute python3-pip python3-venv
   ```
2. **Verify Kernel Capabilities**:
   ```bash
   sudo -E python3 -m netsage selftest --backend mininet
   ```
3. **Run an Incident on Mininet with Live LLM**:
   ```bash
   # Export free Groq or OpenRouter key:
   export GROQ_API_KEY="gsk_..."

   # Run Mininet incident and log telemetry to SQLite:
   sudo -E python3 -m netsage demo --backend mininet --fault link_down --target s2-s3 --llm groq --db netsage.db
   ```
4. **Inspect Mininet Telemetry in Dashboard**:
   - Launch the dashboard (`python -m netsage dashboard`).
   - Open the **Database** tab and enter `netsage.db`.
   - Inspect the real kernel ping latency, packet drops, interface statistics, and LLM diagnostic trace.

---

## 📡 5. How to Run Continuous Wi-Fi Monitoring (Terminal)

Monitor your physical host's Wi-Fi connection in real time:
```bash
python -m netsage monitor --interval 2.0
```
This runs continuous health loops tracking Signal %, Gateway RTT, and DNS latency with automatic fault detection.

---

## 👥 6. Team Presentation Tips
- **Key Highlight 1 (Visual Fidelity)**: Show how multi-fault selections highlight both targets in red on the preview, and switch to green `[RECOVERED]` upon automated remediation.
- **Key Highlight 2 (Autonomous Triage)**: Explain how NetSage doesn't waste expensive LLM calls on simple single faults (handled by fast rules), but escalates complex multi-faults to the LLM.
- **Key Highlight 3 (Background Adaptation)**: Point out that the system retrains itself continuously in the background without blocking the UI.
