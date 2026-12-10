"""Backend self-test: does each fault type produce the signals the detector, scorer and runbooks assume?

Works on any backend. On Mininet it checks the REAL kernel behaviour (tc netem, iptables, ip link, iperf), so run
    sudo -E env PATH=$PATH python3 -m netsage selftest --backend mininet
before trusting results, and use failures to tune thresholds in detector.py.
"""
from __future__ import annotations

from statistics import fmean

from .models import Fault
from .remediation import plan_action

SCENARIOS = [("link_down", "s2-s3"), ("high_latency", "s2-s3"), ("packet_loss", "s1-s2"),
             ("congestion", "h3-s2"), ("blackhole", "s3")]
DROPS_THRESH, UTIL_THRESH = 8.0, 85.0       # keep in sync with Detector defaults


def _collect(backend, n):
    return [backend.tick() for _ in range(n)]


def _means(samples):
    lat, loss = {}, {}
    for flows, _ in samples:
        for f in flows:
            loss.setdefault(f.flow, []).append(f.loss_pct)
            if f.latency_ms is not None:
                lat.setdefault(f.flow, []).append(f.latency_ms)
    return {k: fmean(v) for k, v in lat.items()}, {k: fmean(v) for k, v in loss.items()}


def run_selftest(backend, log=print, settle: int = 4) -> list[tuple[str, bool, str]]:
    topo, results = backend.topo, []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        log(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))

    log("Baseline")
    backend.reset()
    base_lat, base_loss = _means(_collect(backend, 5))
    routes = backend.routes()
    for (s, d), path in routes.items():
        key = f"{s}>{d}"
        exp = 2 * sum(topo.links[l].latency_ms for l in topo.path_links(path))
        got = base_lat.get(key)
        check(f"baseline {key} healthy", got is not None and base_loss[key] == 0 and abs(got - exp) <= max(8, 0.5 * exp),
              f"rtt={'none' if got is None else f'{got:.1f}'}ms expected~{exp:.0f}ms loss={base_loss[key]:.0f}%")

    for kind, target in SCENARIOS:
        log(f"\n{kind} on {target}")
        backend.reset()
        _collect(backend, 2)
        through = [f"{s}>{d}" for (s, d), p in routes.items()
                   if target in topo.path_links(p) or target in p[1:-1]]
        backend.inject(Fault(kind, target))
        obs = _collect(backend, settle)
        lat, loss = _means(obs)
        links = {l.link: l for l in obs[-1][1]}
        dlat = fmean([lat[f] - base_lat[f] for f in through if f in lat and f in base_lat] or [0.0])
        dloss = fmean([loss[f] for f in through] or [0.0])
        max_drops = max((l.drops_per_s for _, ls in obs for l in ls if l.link == target), default=0.0)
        max_util = max((l.util_pct for _, ls in obs for l in ls if l.link == target), default=0.0)

        if kind == "link_down":
            check("interface reports down", links[target].up == 0)
            check("flows through it lose traffic", dloss >= 90, f"loss={dloss:.0f}%")
        elif kind == "high_latency":
            check("RTT rises on flows through it", dlat >= 50, f"+{dlat:.0f}ms")
            check("interface looks healthy (no counter signal)", links[target].up == 1 and max_drops < DROPS_THRESH,
                  f"drops={max_drops:.1f}/s")
        elif kind == "packet_loss":
            check("flows through it show partial loss", dloss >= 5, f"loss={dloss:.0f}%")
            check(f"interface drops reach detector threshold ({DROPS_THRESH:g}/s)", max_drops >= DROPS_THRESH,
                  f"max drops={max_drops:.1f}/s")
        elif kind == "congestion":
            check(f"utilisation reaches detector threshold ({UTIL_THRESH:g}%)", max_util >= UTIL_THRESH,
                  f"max util={max_util:.0f}%  (needs iperf installed)")
            check("interface drops rise", max_drops >= DROPS_THRESH, f"max drops={max_drops:.1f}/s")
            check("flows through it degrade", dlat >= 15 or dloss >= 5, f"+{dlat:.0f}ms, loss={dloss:.0f}%")
        elif kind == "blackhole":
            flow = next(f for f in through)
            src, dst = flow.split(">")
            check("node still answers probes addressed to it", backend.ping(src, target)["reachable"])
            check("traffic transiting it is dropped", not backend.ping(src, dst)["reachable"])
            check("links stay healthy", all(l.up == 1 for l in links.values()))
            tr = backend.traceroute(src, dst)
            seen = [h["node"] for h in tr["hops"] if h["node"]]
            check("traceroute's last responding hop is the node", bool(seen) and seen[-1] == target, f"hops={seen}")

        outcome = backend.apply_action(plan_action(kind, target))
        rec_lat, rec_loss = _means(_collect(backend, settle + 1)[-3:])
        rloss = fmean([rec_loss[f] for f in through] or [100.0])
        rlat = fmean([rec_lat[f] - base_lat[f] for f in through if f in rec_lat and f in base_lat] or [999.0])
        check(f"fix '{plan_action(kind, target)['type']}' restores service", outcome["ok"] and rloss < 2 and rlat <= 12,
              f"loss={rloss:.0f}%, rtt delta={rlat:+.0f}ms")

    backend.reset()
    failed = [r for r in results if not r[1]]
    log(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return results
