"""CLI:  python -m netsage demo | eval | selftest | dashboard      (learned policies: python -m netsage.rl ...)"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from .evaluate import run_eval, summarize
from .llm import LLM_KINDS, make_client
from .models import FAULT_KINDS, Fault
from .pipeline import IncidentRunner, MODES
from .sim import SimBackend

DEFAULT_TARGET = {"link_down": "s2-s3", "high_latency": "s2-s3", "packet_loss": "s1-s2",
                  "congestion": "h3-s2", "blackhole": "s3"}


def open_backend(a):
    """-> (backend_factory(seed), close(), backend_or_None)."""
    if a.backend == "sim":
        return (lambda seed: SimBackend(seed=seed)), (lambda: None), None
    if a.backend == "wifi":
        from .wifi_backend import WifiBackend
        wb = WifiBackend()
        return (lambda seed: wb), (lambda: None), wb
    from .mininet_backend import MininetSession
    sess = MininetSession(interval_s=a.interval)
    backend = sess.start()

    def factory(seed):
        backend.reset()
        return backend
    return factory, sess.stop, backend


def add_backend_args(p):
    p.add_argument("--backend", choices=["sim", "mininet", "wifi"], default="sim")
    p.add_argument("--interval", type=float, default=1.0, help="seconds per tick")
    p.add_argument("--warmup", type=int, help="baseline ticks (default 25 sim, 15 mininet, 5 wifi)")


def main():
    p = argparse.ArgumentParser(prog="netsage")
    sub = p.add_subparsers(dest="cmd", required=True)

    mon = sub.add_parser("monitor", help="run continuous live Wi-Fi health monitor & fault detector")
    mon.add_argument("--interval", type=float, default=2.5, help="seconds between ticks")
    mon.add_argument("--count", type=int, default=None, help="stop after N ticks")

    d = sub.add_parser("demo", help="inject one fault and watch the pipeline handle it")
    d.add_argument("--fault", choices=FAULT_KINDS, default="blackhole")
    d.add_argument("--target", help="link id or switch name (default depends on fault)")
    d.add_argument("--mode", choices=MODES, default="llm")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--llm", choices=LLM_KINDS, default="auto")
    d.add_argument("--policy", default=None, help="trained RL policy file for --mode rl (default rl_policy.npz)")
    d.add_argument("--ask", action="store_true", help="require y/N approval before executing the fix")
    d.add_argument("--db", default=":memory:", help="SQLite file to keep telemetry and results (browse it in the dashboard)")
    d.add_argument("--autotrain", action="store_true", help="run continuous background retraining daemon while processing incidents")
    add_backend_args(d)

    e = sub.add_parser("eval", help="score diagnosis modes over many injected faults")
    e.add_argument("--n", type=int, default=50)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--modes", default="rules,llm")
    e.add_argument("--llm", choices=LLM_KINDS, default="auto")
    e.add_argument("--policy", default=None, help="trained RL policy file for the rl mode (default rl_policy.npz)")
    e.add_argument("--out", default="results.csv")
    e.add_argument("--autotrain", action="store_true", help="run continuous background retraining daemon while running eval")
    add_backend_args(e)

    s = sub.add_parser("selftest", help="check that a backend produces the signals the pipeline relies on")
    add_backend_args(s)

    dash = sub.add_parser("dashboard", help="launch the Streamlit dashboard")
    dash.add_argument("--port", default="8501")

    a = p.parse_args()

    if a.cmd == "monitor":
        from .live_wifi_monitor import run_continuous_monitor
        run_continuous_monitor(interval_s=a.interval, max_ticks=a.count)
        return

    if a.cmd == "dashboard":
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.py")
        raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", path,
                                          "--server.port", str(a.port)]))

    try:
        factory, close, backend = open_backend(a)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
    try:
        if a.cmd == "selftest":
            from .selftest import run_selftest
            print(f"Self-test on backend: {a.backend}\n")
            results = run_selftest(backend or factory(0))
            raise SystemExit(0 if all(ok for _, ok, _ in results) else 1)

        try:
            client = make_client(a.llm)
        except (RuntimeError, ImportError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            raise SystemExit(2)
        label = "scripted stand-in (no API key)" if getattr(client, "is_mock", False) else f"{client.label} ({client.model})"
        print(f"Backend: {a.backend} | LLM: {label}\n")
        warmup = a.warmup or (25 if a.backend == "sim" else 15)
        trainer = None
        if getattr(a, "autotrain", False):
            from .rl.continuous_trainer import ContinuousTrainer
            print("Starting background continuous retraining worker...")
            trainer = ContinuousTrainer(interval_s=10.0, log_fn=lambda m: print(f"      {m}"))
            trainer.start()

        try:
            if a.cmd == "demo":
                fault = Fault(a.fault, a.target or DEFAULT_TARGET[a.fault])
                runner = IncidentRunner(client, approval="ask" if a.ask else "auto", verbose=True, db_path=a.db,
                                        summarize=True, backend_factory=factory, warmup=warmup, policy=a.policy)
                r = runner.run(fault, seed=a.seed, mode=a.mode)
                print(f"\nGround truth: {fault.kind} on {fault.target}  |  diagnosed: {r.fault_type} on {r.component}  "
                      f"|  root cause {'CORRECT' if r.correct_component else 'WRONG'}  |  recovered: {r.recovered}")
            else:
                rows = run_eval(a.n, a.seed, a.modes.split(","), client, a.out, backend_factory=factory, warmup=warmup,
                               policy=a.policy)
                print(summarize(rows))
                print(f"\nPer-incident results written to {a.out}")
        finally:
            if trainer is not None:
                trainer.stop()
    finally:
        close()


if __name__ == "__main__":
    main()
