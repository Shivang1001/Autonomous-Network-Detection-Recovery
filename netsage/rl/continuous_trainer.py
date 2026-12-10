"""Background continuous retraining service for deployed NetSage instances.

Continuously runs in the background (as a daemon thread or standalone service),
retraining both the RL probing policy and the ML localiser using verified
incidents and exploratory background rollouts, and hot-updating weight checkpoints.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .agent import Agent
from .data import build_train
from .localiser import LearnedLocaliser
from .multifault import make_multifault_episode
from .policies import expert_policy


@dataclass
class TrainingStats:
    cycles: int = 0
    episodes_trained: int = 0
    last_rl_return: float = 0.0
    last_ml_loss: float = 0.0
    last_updated_at: float = 0.0
    is_running: bool = False
    log_history: list[dict] = field(default_factory=list)


def _atomic_save_npz(path: str, save_fn: Callable[[str], None]):
    """Atomically saves an .npz file via a temporary file to avoid read/write race conditions."""
    dir_name = os.path.dirname(os.path.abspath(path))
    os.makedirs(dir_name, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dir_name, delete=False, suffix=".tmp.npz") as tf:
        tmp_name = tf.name
    try:
        save_fn(tmp_name)
        # On Windows, os.replace replaces existing file atomically
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise


class ContinuousTrainer:
    """Daemon thread that continuously refines RL and ML models in the background."""

    def __init__(
        self,
        policy_path: str = "rl_policy.npz",
        ml_model_path: str = "ml_localiser.npz",
        interval_s: float = 20.0,
        batch_size: int = 32,
        store=None,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.policy_path = policy_path
        self.ml_model_path = ml_model_path
        self.interval_s = interval_s
        self.batch_size = batch_size
        self.store = store
        self.log_fn = log_fn or (lambda msg: None)

        self.stats = TrainingStats()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._replay_buffer: list = []

        # Load or initialize models
        self.rl_agent = Agent(seed=42)
        if os.path.exists(self.policy_path):
            try:
                self.rl_agent = Agent.load(self.policy_path)
            except Exception as e:
                self.log_fn(f"Could not load {self.policy_path}: {e}")

        self.ml_localiser = LearnedLocaliser(seed=42)
        if os.path.exists(self.ml_model_path):
            try:
                self.ml_localiser.load(self.ml_model_path)
            except Exception as e:
                self.log_fn(f"Could not load {self.ml_model_path}: {e}")

    def record_episode(self, ep):
        """Add a ground-truth verified incident to the continuous replay buffer."""
        with self._lock:
            self._replay_buffer.append(ep)
            if len(self._replay_buffer) > 200:
                self._replay_buffer.pop(0)

    def start(self):
        """Starts background training loop in a daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.stats.is_running = True
        self._thread = threading.Thread(target=self._run_loop, name="NetSage-ContinuousTrainer", daemon=True)
        self._thread.start()
        self.log_fn(f"[AutoTrain] Background trainer started (interval={self.interval_s}s)")

    def stop(self, timeout: float = 5.0):
        """Stops background training loop."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self.stats.is_running = False
        self.log_fn("[AutoTrain] Background trainer stopped")

    def _train_cycle(self):
        t0 = time.time()
        # 1. Collect multi-fault episodes for ML localiser (from buffer + synthetic generation)
        with self._lock:
            buffer_copy = list(self._replay_buffer)

        ml_episodes = list(buffer_copy)
        # Synthesize exploratory rollouts to maintain diverse coverage
        seed_base = int(time.time() * 1000) % 1_000_000
        for s in range(seed_base, seed_base + max(8, self.batch_size // 2)):
            k = 1 if s % 2 == 0 else 2
            ep = make_multifault_episode(s, n_faults=k)
            if ep is not None:
                ml_episodes.append(ep)

        # Train ML Localiser for 2 incremental epochs
        if ml_episodes:
            self.ml_localiser.train_on_episodes(ml_episodes, epochs=2, lr=0.002)
            _atomic_save_npz(self.ml_model_path, lambda p: self.ml_localiser.save(p))

        # 2. Collect single-fault episodes for RL probing agent
        rl_episodes = build_train("uniform", n=max(10, self.batch_size * 2), curriculum_on=False)
        # Incremental REINFORCE fine-tuning
        self.rl_agent.train(
            rl_episodes,
            iters=30,
            batch=min(16, len(rl_episodes)),
            cost=0.05,
            lr=1e-3,
            cost_anneal=0.0,
            ent=(0.01, 0.002),
        )
        _atomic_save_npz(self.policy_path, lambda p: self.rl_agent.save(p))

        elapsed = round(time.time() - t0, 2)
        with self._lock:
            self.stats.cycles += 1
            self.stats.episodes_trained += len(ml_episodes) + len(rl_episodes)
            self.stats.last_updated_at = time.time()
            log_entry = {
                "cycle": self.stats.cycles,
                "episodes": len(ml_episodes) + len(rl_episodes),
                "duration_s": elapsed,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self.stats.log_history.append(log_entry)
            if len(self.stats.log_history) > 50:
                self.stats.log_history.pop(0)

        # Log into SQLite store if available
        if self.store is not None:
            try:
                self.store.db.execute(
                    "CREATE TABLE IF NOT EXISTS training_logs (ts INT, cycle INT, episodes INT, duration_s REAL)"
                )
                self.store.db.execute(
                    "INSERT INTO training_logs VALUES (?,?,?,?)",
                    (int(time.time()), self.stats.cycles, len(ml_episodes), elapsed),
                )
                self.store.db.commit()
            except Exception:
                pass

        self.log_fn(
            f"[AutoTrain] Cycle {self.stats.cycles} completed: {len(ml_episodes)} ML eps, "
            f"{len(rl_episodes)} RL eps in {elapsed}s -> checkpoints updated."
        )

    def _run_loop(self):
        while not self._stop_event.is_set():
            try:
                self._train_cycle()
            except Exception as e:
                self.log_fn(f"[AutoTrain] Error in background training cycle: {e}")

            # Sleep in small increments for quick cancellation
            t_slept = 0.0
            while t_slept < self.interval_s and not self._stop_event.is_set():
                time.sleep(0.5)
                t_slept += 0.5


def run_standalone_autotrain(interval: float = 30.0, policy_out: str = "rl_policy.npz", ml_out: str = "ml_localiser.npz"):
    print("=" * 70)
    print("NETSAGE BACKGROUND CONTINUOUS RETRAINING SERVICE")
    print(f"Interval: {interval}s | RL Policy: {policy_out} | ML Localiser: {ml_out}")
    print("Press Ctrl+C to terminate.")
    print("=" * 70)

    trainer = ContinuousTrainer(
        policy_path=policy_out,
        ml_model_path=ml_out,
        interval_s=interval,
        log_fn=print,
    )
    trainer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down continuous training service...")
        trainer.stop()
        print("Shutdown complete.")


def main():
    p = argparse.ArgumentParser(description="NetSage Continuous Background Retraining Service")
    p.add_argument("--interval", type=float, default=25.0, help="Seconds between training cycles")
    p.add_argument("--policy", default="rl_policy.npz", help="RL policy checkpoint destination")
    p.add_argument("--ml-model", default="ml_localiser.npz", help="ML localiser checkpoint destination")
    args = p.parse_args()
    run_standalone_autotrain(interval=args.interval, policy_out=args.policy, ml_out=args.ml_model)


if __name__ == "__main__":
    main()
