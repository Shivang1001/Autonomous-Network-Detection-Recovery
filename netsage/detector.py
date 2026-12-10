"""Anomaly detector: rolling baseline + thresholds, with debounce.

Flow latency : robust z-score vs a rolling baseline AND an absolute minimum delta.
Flow loss    : absolute threshold.
Link signals : link_down, utilisation, interface drops.
An anomaly fires after `confirm` consecutive bad ticks and clears after `clear` good ones.
Baselines are frozen while a signal is anomalous so a fault never becomes the new normal.
"""
from __future__ import annotations

import statistics
from collections import deque

from .models import Anomaly


class Detector:
    def __init__(self, warmup=20, window=40, z=4.0, min_delta_ms=15.0, loss_thresh=10.0,
                 util_thresh=85.0, drops_thresh=8.0, confirm=2, clear=2):
        self.warmup, self.window, self.z = warmup, window, z
        self.min_delta_ms, self.loss_thresh = min_delta_ms, loss_thresh
        self.util_thresh, self.drops_thresh = util_thresh, drops_thresh
        self.confirm, self.clear = confirm, clear
        self.tick = 0
        self._n = 0   # ticks fed to this detector (warmup counts these, not absolute timestamps)
        self._base: dict[str, deque] = {}
        self._bad_run: dict = {}
        self._good_run: dict = {}
        self._active: dict = {}
        self._last: dict = {}
        self._last_bad: dict = {}
        self._fired: set = set()

    def _update(self, key, bad: bool, anomaly: Anomaly):
        if bad:
            self._bad_run[key] = self._bad_run.get(key, 0) + 1
            self._good_run[key] = 0
            self._last[key], self._last_bad[key] = anomaly, self.tick
            if key not in self._active and self._bad_run[key] >= self.confirm:
                self._active[key] = anomaly
                self._fired.add(key)
                return anomaly
        else:
            self._bad_run[key] = 0
            self._good_run[key] = self._good_run.get(key, 0) + 1
            if key in self._active and self._good_run[key] >= self.clear:
                del self._active[key]
        return None

    def feed(self, flows, links) -> list[Anomaly]:
        """Consume one tick of samples; return anomalies that newly fired."""
        self.tick = flows[0].ts if flows else self.tick + 1
        self._n += 1
        warm = self._n <= self.warmup
        new: list[Anomaly] = []

        def emit(a):
            if a is not None:
                new.append(a)

        for f in flows:
            name = f.flow
            loss_bad = (not warm) and f.loss_pct >= self.loss_thresh
            emit(self._update(("flow_loss", name), loss_bad,
                              Anomaly(self.tick, "flow_loss", name, round(f.loss_pct / 100, 2),
                                      f"loss={f.loss_pct:.0f}%")))
            if f.latency_ms is None:
                continue  # fully lost: covered by flow_loss
            base = self._base.setdefault(name, deque(maxlen=self.window))
            bad, delta, mean = False, 0.0, f.latency_ms
            if not warm and len(base) >= 10:
                mean = statistics.fmean(base)
                std = statistics.pstdev(base)
                delta = f.latency_ms - mean
                bad = delta >= self.min_delta_ms and delta / max(std, 1.0) >= self.z
            key = ("flow_latency", name)
            emit(self._update(key, bad,
                              Anomaly(self.tick, "flow_latency", name, round(delta, 1),
                                      f"rtt={f.latency_ms:.0f}ms baseline={mean:.0f}ms")))
            if not bad and key not in self._active:
                base.append(f.latency_ms)

        for l in links:
            if warm:
                continue
            emit(self._update(("link_down", l.link), l.up == 0,
                              Anomaly(self.tick, "link_down", l.link, 1.0, "interface state down")))
            emit(self._update(("link_util", l.link), l.util_pct >= self.util_thresh,
                              Anomaly(self.tick, "link_util", l.link, l.util_pct / 100,
                                      f"util={l.util_pct:.0f}%")))
            emit(self._update(("link_drops", l.link), l.drops_per_s >= self.drops_thresh,
                              Anomaly(self.tick, "link_drops", l.link, l.drops_per_s,
                                      f"drops={l.drops_per_s:.0f}/s")))
        return new

    def active(self) -> list[Anomaly]:
        return list(self._active.values())

    def recent(self, window: int = 8) -> list[Anomaly]:
        """Anomalies that fired and were still bad within the last `window` ticks.
        Tolerates flapping signals (e.g. partial packet loss)."""
        return [self._last[k] for k in self._fired
                if self._last_bad.get(k, -1) >= self.tick - window]
