"""Live Wi-Fi Network Backend for NetSage.

Inspects your real host Wi-Fi adapter (e.g., Realtek RTL8822CE / Intel Wi-Fi on Windows),
monitors the wireless link to your access point/router, tracks DNS and WAN latency,
and detects live physical/RF and upstream network faults.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import re
import socket
import subprocess
import time
from typing import Any

from .models import FlowSample, LinkSample
from .topology import Link, Topology, link_id


def get_wifi_details() -> dict[str, Any]:
    """Inspects the host Wi-Fi interface (Windows netsh, with fallback)."""
    info = {
        "connected": False,
        "ssid": "Unknown",
        "bssid": "",
        "signal_pct": 0,
        "rssi_dbm": -100,
        "channel": 0,
        "band": "Unknown",
        "rx_rate_mbps": 0.0,
        "tx_rate_mbps": 0.0,
        "adapter": "Wi-Fi",
    }
    if platform.system() == "Windows":
        try:
            res = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            raw = res.stdout
            for line in raw.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k, v = k.strip(), v.strip()
                    if k == "State":
                        info["connected"] = (v.lower() == "connected")
                    elif k == "SSID":
                        info["ssid"] = v
                    elif k == "AP BSSID":
                        info["bssid"] = v
                    elif k == "Signal":
                        m = re.search(r"(\d+)%", v)
                        if m:
                            info["signal_pct"] = int(m.group(1))
                    elif k == "Rssi":
                        try:
                            info["rssi_dbm"] = int(v)
                        except ValueError:
                            pass
                    elif k == "Channel":
                        try:
                            info["channel"] = int(v)
                        except ValueError:
                            pass
                    elif k == "Band":
                        info["band"] = v
                    elif k == "Receive rate (Mbps)":
                        try:
                            info["rx_rate_mbps"] = float(v)
                        except ValueError:
                            pass
                    elif k == "Transmit rate (Mbps)":
                        try:
                            info["tx_rate_mbps"] = float(v)
                        except ValueError:
                            pass
                    elif k == "Description":
                        info["adapter"] = v
        except Exception:
            pass
    return info


def get_gateway_and_dns() -> tuple[str, str]:
    """Finds the local default gateway IP (Wi-Fi router) and active DNS server."""
    gw, dns = "192.168.0.1", "1.1.1.1"
    if platform.system() == "Windows":
        try:
            cmd = '(Get-NetIPConfiguration | Where-Object { $_.InterfaceAlias -eq "Wi-Fi" }).IPv4DefaultGateway.NextHop'
            res = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=4)
            val = res.stdout.strip().splitlines()
            if val and val[0].count(".") == 3:
                gw = val[0].strip()
        except Exception:
            pass

        try:
            cmd = '(Get-NetIPConfiguration | Where-Object { $_.InterfaceAlias -eq "Wi-Fi" }).DnsServer.ServerAddresses[0]'
            res = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=4)
            val = res.stdout.strip().splitlines()
            if val and val[0].count(".") == 3:
                dns = val[0].strip()
        except Exception:
            pass
    return gw, dns


def ping_target(host: str, count: int = 2, timeout_ms: int = 1000) -> tuple[float | None, float]:
    """Pings a target host. Returns (avg_rtt_ms, loss_pct)."""
    if not host:
        return None, 100.0
    if platform.system() == "Windows":
        cmd = ["ping", "-n", str(count), "-w", str(timeout_ms), host]
    else:
        cmd = ["ping", "-c", str(count), "-W", str(max(1, timeout_ms // 1000)), host]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=(timeout_ms * count / 1000.0) + 2.0)
        out = res.stdout

        # Windows ping output parser
        loss_m = re.search(r"\((\d+)%\s+loss\)", out)
        loss = float(loss_m.group(1)) if loss_m else 100.0

        rtt_m = re.search(r"Average\s*=\s*(\d+)ms", out) or re.search(r"= (\d+)/(\d+)/(\d+)", out)
        if rtt_m:
            rtt = float(rtt_m.group(1))
        else:
            # Fallback for individual reply lines
            replies = re.findall(r"time[=<](\d+)ms", out)
            rtt = float(sum(int(x) for x in replies) / len(replies)) if replies else None

        if loss >= 100.0:
            rtt = None
        return rtt, loss
    except Exception:
        return None, 100.0


def check_dns_latency(target_domain: str = "google.com") -> tuple[float | None, float]:
    """Measures DNS resolution latency in ms and success."""
    t0 = time.time()
    try:
        socket.gethostbyname(target_domain)
        elapsed_ms = (time.time() - t0) * 1000.0
        return elapsed_ms, 0.0
    except Exception:
        return None, 100.0


class WifiBackend:
    """Live network backend monitoring host Wi-Fi, Router, DNS, and Internet WAN."""

    def __init__(self, gateway_ip: str | None = None, dns_ip: str | None = None, wan_target: str = "1.1.1.1"):
        auto_gw, auto_dns = get_gateway_and_dns()
        self.gateway_ip = gateway_ip or auto_gw
        self.dns_ip = dns_ip or auto_dns
        self.wan_target = wan_target
        self.tick_no = 0

        # Construct topological graph: host (PC) <-> ap (Router) <-> dns / wan
        nodes = {"host": "host", "ap": "switch", "dns": "host", "wan": "host"}
        links = [
            Link("host", "ap", latency_ms=1.5),
            Link("ap", "dns", latency_ms=10.0),
            Link("ap", "wan", latency_ms=15.0),
        ]
        flows = [("host", "ap"), ("host", "dns"), ("host", "wan")]
        self.topo = Topology(nodes, links, flows)
        self._cached_wifi_info = get_wifi_details()

    def routes(self) -> dict[tuple[str, str], list[str]]:
        return {
            ("host", "ap"): ["host", "ap"],
            ("host", "dns"): ["host", "ap", "dns"],
            ("host", "wan"): ["host", "ap", "wan"],
        }

    def wifi_info(self) -> dict[str, Any]:
        """Returns the latest parsed Wi-Fi hardware and RF signal info."""
        return self._cached_wifi_info

    def tick(self) -> tuple[list[FlowSample], list[LinkSample]]:
        """Collects real-time live telemetry across Wi-Fi and WAN segments."""
        self.tick_no += 1
        ts = int(time.time())
        self._cached_wifi_info = get_wifi_details()
        wifi = self._cached_wifi_info

        # Run latency and loss probes concurrently to maintain low tick latency
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f_ap = pool.submit(ping_target, self.gateway_ip, count=2, timeout_ms=800)
            f_dns = pool.submit(check_dns_latency, "google.com")
            f_wan = pool.submit(ping_target, self.wan_target, count=2, timeout_ms=1000)

            ap_rtt, ap_loss = f_ap.result()
            dns_rtt, dns_loss = f_dns.result()
            wan_rtt, wan_loss = f_wan.result()

        flows = [
            FlowSample(ts, "host", "ap", ap_rtt, ap_loss),
            FlowSample(ts, "host", "dns", dns_rtt, dns_loss),
            FlowSample(ts, "host", "wan", wan_rtt, wan_loss),
        ]

        # Infer link status
        wifi_up = 1 if wifi["connected"] and ap_loss < 100.0 else 0
        # Util estimate: inverse of signal and proportional to latency
        signal_factor = max(0, 100 - wifi.get("signal_pct", 100))
        rtt_factor = min(100, int((ap_rtt or 10.0) * 2))
        wifi_util = float(min(100.0, (signal_factor * 0.5) + (rtt_factor * 0.5)))
        wifi_drops = float(ap_loss)

        wan_up = 1 if wan_loss < 100.0 else 0
        wan_drops = float(wan_loss)

        links = [
            LinkSample(ts, link_id("host", "ap"), wifi_up, wifi_util, wifi_drops),
            LinkSample(ts, link_id("ap", "dns"), 1 if dns_loss < 100.0 else 0, 10.0, float(dns_loss)),
            LinkSample(ts, link_id("ap", "wan"), wan_up, 20.0, wan_drops),
        ]

        return flows, links

    def probe_link(self, a: str, b: str, count: int = 3) -> dict:
        """Issues an active targeted probe on a specific link segment."""
        lid = link_id(a, b)
        if lid == link_id("host", "ap"):
            rtt, loss = ping_target(self.gateway_ip, count=count, timeout_ms=800)
        elif lid == link_id("ap", "dns"):
            rtt, loss = check_dns_latency("google.com")
        elif lid == link_id("ap", "wan"):
            rtt, loss = ping_target(self.wan_target, count=count, timeout_ms=1000)
        else:
            rtt, loss = 1.0, 0.0

        return {
            "reachable": loss < 100.0,
            "rtt_ms": rtt,
            "loss_pct": loss,
        }

    def apply_action(self, action: dict) -> dict:
        """Executes real-world host remediation action."""
        act_type = action.get("type", "")
        detail = f"Action {act_type} executed on {action.get('target', '')}"

        if act_type == "reconnect_wifi":
            ssid = self._cached_wifi_info.get("ssid", "")
            if ssid and platform.system() == "Windows":
                subprocess.run(["netsh", "wlan", "disconnect"], capture_output=True)
                time.sleep(1)
                subprocess.run(["netsh", "wlan", "connect", f"name={ssid}"], capture_output=True)
                detail = f"Disconnected and reconnected Wi-Fi profile: {ssid}"
        elif act_type == "flush_dns":
            if platform.system() == "Windows":
                subprocess.run(["ipconfig", "/flushdns"], capture_output=True)
                detail = "Flushed Windows DNS resolver cache (ipconfig /flushdns)"
        elif act_type == "renew_ip":
            if platform.system() == "Windows":
                subprocess.run(["ipconfig", "/renew"], capture_output=True)
                detail = "Renewed DHCP lease via ipconfig /renew"

        return {"status": "applied", "detail": detail}
