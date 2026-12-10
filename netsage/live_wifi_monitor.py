"""Continuous Live Wi-Fi Health Monitor & Fault Diagnoser.

Continuously tracks your real Wi-Fi connection, runs multi-hop latency/loss telemetry,
detects live anomalies, scores health, and diagnoses network faults in real time.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from .detector import Detector
from .rca import rank_candidates
from .wifi_backend import WifiBackend


def format_health_badge(score: int) -> str:
    if score >= 90:
        return f"\033[92m[{score}% EXCELLENT]\033[0m" if sys.stdout.isatty() else f"[{score}% EXCELLENT]"
    if score >= 70:
        return f"\033[93m[{score}% GOOD]\033[0m" if sys.stdout.isatty() else f"[{score}% GOOD]"
    if score >= 40:
        return f"\033[91m[{score}% DEGRADED]\033[0m" if sys.stdout.isatty() else f"[{score}% DEGRADED]"
    return f"\033[41m\033[97m[{score}% CRITICAL]\033[0m" if sys.stdout.isatty() else f"[{score}% CRITICAL]"


def compute_health_score(wifi: dict, ap_rtt: float | None, ap_loss: float, dns_rtt: float | None, wan_rtt: float | None, wan_loss: float) -> int:
    score = 100
    if not wifi.get("connected", False):
        return 0

    # Signal penalty
    sig = wifi.get("signal_pct", 100)
    if sig < 40:
        score -= 25
    elif sig < 70:
        score -= 10

    # Local Wi-Fi Hop penalty
    if ap_loss > 0:
        score -= int(ap_loss * 0.8)
    if ap_rtt is not None and ap_rtt > 25.0:
        score -= min(25, int((ap_rtt - 25.0) * 0.8))

    # WAN Hop penalty
    if wan_loss > 0:
        score -= int(wan_loss * 0.5)
    if wan_rtt is not None and wan_rtt > 80.0:
        score -= min(15, int((wan_rtt - 80.0) * 0.3))

    # DNS penalty
    if dns_rtt is None or dns_rtt > 200.0:
        score -= 15

    return max(0, min(100, score))


def run_continuous_monitor(interval_s: float = 2.0, max_ticks: int | None = None):
    backend = WifiBackend()
    detector = Detector(warmup=5, min_delta_ms=10.0, loss_thresh=5.0)

    print("=" * 75)
    print("NETSAGE LIVE WI-FI HEALTH MONITOR & REAL-TIME FAULT DIAGNOSER")
    print(f"Interface: Wi-Fi | Gateway: {backend.gateway_ip} | WAN: {backend.wan_target}")
    print("Press Ctrl+C to stop monitoring.")
    print("=" * 75)

    ticks = 0
    try:
        while max_ticks is None or ticks < max_ticks:
            ticks += 1
            t_start = time.time()
            flows, links = backend.tick()
            anomalies = detector.feed(flows, links)
            wifi = backend.wifi_info()

            # Extract metrics
            ap_flow = next((f for f in flows if f.dst == "ap"), None)
            dns_flow = next((f for f in flows if f.dst == "dns"), None)
            wan_flow = next((f for f in flows if f.dst == "wan"), None)

            ap_rtt = ap_flow.latency_ms if ap_flow else None
            ap_loss = ap_flow.loss_pct if ap_flow else 0.0
            dns_rtt = dns_flow.latency_ms if dns_flow else None
            wan_rtt = wan_flow.latency_ms if wan_flow else None
            wan_loss = wan_flow.loss_pct if wan_flow else 0.0

            health = compute_health_score(wifi, ap_rtt, ap_loss, dns_rtt, wan_rtt, wan_loss)
            badge = format_health_badge(health)

            # Clear console screen if desired or print timestamped card
            ts_str = time.strftime("%H:%M:%S")
            ap_str = f"{ap_rtt:.1f}ms" if ap_rtt is not None else "TIMEOUT"
            dns_str = f"{dns_rtt:.1f}ms" if dns_rtt is not None else "FAIL"
            wan_str = f"{wan_rtt:.1f}ms" if wan_rtt is not None else "TIMEOUT"

            print(f"\n[{ts_str}] TICK #{ticks:<3d} | HEALTH: {badge}")
            print(f"  Wi-Fi Radio : SSID: {wifi['ssid']} | Signal: {wifi['signal_pct']}% ({wifi['rssi_dbm']} dBm) | "
                  f"Band: {wifi['band']} (Ch {wifi['channel']}) | Rate: {wifi['rx_rate_mbps']} Mbps")
            print(f"  Hop Latency : Local Gateway ({backend.gateway_ip}): {ap_str} ({ap_loss:.0f}% loss) | "
                  f"DNS: {dns_str} | WAN ({backend.wan_target}): {wan_str} ({wan_loss:.0f}% loss)")

            # Anomaly & Root Cause Diagnosis
            active_anomalies = detector.active()
            if not active_anomalies and health >= 80:
                print("  Status      : [OK] All network segments operating normally.")
            else:
                cands = rank_candidates(backend.topo, backend.routes(), active_anomalies)
                print(f"  Status      : [ALERT] {len(active_anomalies)} active anomaly signal(s) detected:")
                for a in active_anomalies:
                    print(f"                * {a.kind:14s} on {a.subject}: {a.detail}")

                if cands:
                    top = cands[0]
                    print(f"  Root Cause  : Most probable root cause -> [{top.component}] ({top.hint}, score={top.score:.2f})")

                # Actionable suggestions
                print("  Fix Advice  : ", end="")
                if ap_loss > 0 or (ap_rtt and ap_rtt > 30.0):
                    print("Local Wi-Fi congestion or interference. Reconnect Wi-Fi or move closer to router.")
                elif wan_loss > 0:
                    print("Router is healthy, but WAN link is failing. Check ISP connection or modem.")
                elif dns_rtt is None or dns_rtt > 200.0:
                    print("DNS resolution issue. Flush DNS cache ('ipconfig /flushdns') or switch to 1.1.1.1.")
                else:
                    print("Monitor segment performance.")

            # Sleep remaining time
            elapsed = time.time() - t_start
            time.sleep(max(0.1, interval_s - elapsed))

    except KeyboardInterrupt:
        print("\n\nStopped live Wi-Fi health monitor.")


def main():
    p = argparse.ArgumentParser(description="Live continuous Wi-Fi health monitor & fault detector.")
    p.add_argument("--interval", type=float, default=2.5, help="Seconds between telemetry ticks (default: 2.5s)")
    p.add_argument("--count", type=int, default=None, help="Stop after N ticks (default: continuous)")
    args = p.parse_args()
    run_continuous_monitor(interval_s=args.interval, max_ticks=args.count)


if __name__ == "__main__":
    main()
