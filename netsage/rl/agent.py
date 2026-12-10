"""Per-component policy network + REINFORCE / behaviour-cloning trainer. numpy only (gradients derived by hand
and verified against finite differences in tests/test_rl.py).

Architecture (one set of weights for ANY topology size):
    mlp : h' = relu(h W + b)                                  every component scored independently
    gnn : h' = relu(h W + (A h) Wn + b)                       learned mean-aggregation message passing
                                                              (GraphSAGE-style); A = row-normalised neighbour matrix
The last layer is linear and outputs two logits per component: [probe, submit].
The action distribution is a softmax over (valid probes) + (all submits).
"""
from __future__ import annotations

import random as _random

import numpy as np

from .env import N_FEATURES


class GraphNet:
    def __init__(self, sizes, rng, graph=False):
        self.graph, self.L = graph, len(sizes) - 1
        self.names, self.params = [], []

        def add(name, arr):
            self.names.append(name)
            self.params.append(arr)

        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            add(f"W{i}", rng.normal(0, np.sqrt(2.0 / a), (a, b)))
            if graph and i < self.L - 1:                   # hidden layers aggregate neighbours; output layer does not
                add(f"Wn{i}", rng.normal(0, np.sqrt(1.0 / a), (a, b)))
            add(f"b{i}", np.zeros(b))
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def p(self, name):
        return self.params[self.names.index(name)]

    def forward(self, X, A=None):
        acts, aggs, pre = [X], [], []
        a = X
        for i in range(self.L):
            z = a @ self.p(f"W{i}") + self.p(f"b{i}")
            agg = None
            if self.graph and i < self.L - 1:
                agg = A @ a
                z = z + agg @ self.p(f"Wn{i}")
            aggs.append(agg)
            pre.append(z)
            a = np.maximum(z, 0) if i < self.L - 1 else z
            acts.append(a)
        return a, (acts, aggs, pre, A)

    def backward(self, cache, dout):
        acts, aggs, pre, A = cache
        g = {}
        d = dout
        for i in reversed(range(self.L)):
            if i < self.L - 1:
                d = d * (pre[i] > 0)
            g[f"W{i}"], g[f"b{i}"] = acts[i].T @ d, d.sum(0)
            d_in = d @ self.p(f"W{i}").T
            if aggs[i] is not None:
                g[f"Wn{i}"] = aggs[i].T @ d
                d_in = d_in + A.T @ (d @ self.p(f"Wn{i}").T)
            d = d_in
        return [g[n] for n in self.names]

    def adam(self, grads, lr, clip=5.0):
        norm = np.sqrt(sum((x ** 2).sum() for x in grads))
        scale = min(1.0, clip / (norm + 1e-9))
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g * scale
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            p -= lr * (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)


def action_probs(out, ep, allow_probe):
    """Softmax over [probe logits (unprobed links only) | submit logits]."""
    z = np.concatenate([np.where(ep.is_link & ~ep.probed & allow_probe, out[:, 0], -1e9), out[:, 1]])
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


class Agent:
    def __init__(self, hidden=(64, 64), seed=0, mask=None, probe_bias=0.0, arch="mlp"):
        assert arch in ("mlp", "gnn")
        self.arch, self.hidden = arch, tuple(hidden)
        self.rng = np.random.default_rng(seed)
        self.net = GraphNet([N_FEATURES, *hidden, 2], self.rng, graph=(arch == "gnn"))
        self.net.p(f"b{self.net.L - 1}")[0] = probe_bias      # >0 makes the untrained policy explore probing
        self.mask = np.ones(N_FEATURES) if mask is None else np.asarray(mask, float)

    # ---------------------------------------------------------------- acting
    def _forward(self, ep, horizon):
        return self.net.forward(ep.features(horizon) * self.mask, ep.A)

    def act(self, ep, horizon, greedy=True):
        """-> (kind, component_index, probability_of_that_action)"""
        out, _ = self._forward(ep, horizon)
        p = action_probs(out, ep, ep.t < horizon)
        a = int(np.argmax(p)) if greedy else int(self.rng.choice(len(p), p=p))
        return ("probe", a, float(p[a])) if a < ep.n else ("submit", a - ep.n, float(p[a]))

    def policy(self, greedy=True):
        """Adapter to the (ep, horizon, rng) -> (kind, idx) interface used by the evaluator and baselines."""
        def act(ep, horizon, rng):
            kind, i, _ = self.act(ep, horizon, greedy)
            return kind, i
        return act

    # ---------------------------------------------------------------- persistence
    def save(self, path):
        np.savez(path, arch=self.arch, hidden=np.array(self.hidden), mask=self.mask,
                 **dict(zip(self.net.names, self.net.params)))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        ag = cls(hidden=tuple(int(x) for x in d["hidden"]), arch=str(d["arch"]), mask=d["mask"])
        for name, p in zip(ag.net.names, ag.net.params):
            p[...] = d[name]
        return ag

    # ---------------------------------------------------------------- training
    def pretrain(self, episodes, expert, epochs=3, lr=1e-3, horizon=6, mini=16):
        """Behaviour cloning: imitate `expert` (cross-entropy on its actions). Then fine-tune with train()."""
        erng = _random.Random(0)
        for _ in range(epochs):
            order = self.rng.permutation(len(episodes))
            for s in range(0, len(order), mini):
                grads, steps = None, 0
                for k in order[s:s + mini]:
                    ep = episodes[k]
                    ep.reset()
                    while True:
                        kind, i = expert(ep, horizon, erng)
                        a = i if kind == "probe" else ep.n + i
                        out, cache = self._forward(ep, horizon)
                        p = action_probs(out, ep, ep.t < horizon)
                        dz = p.copy()
                        dz[a] -= 1.0
                        g = self.net.backward(cache, np.column_stack([dz[:ep.n], dz[ep.n:]]))
                        grads = g if grads is None else [x + y for x, y in zip(grads, g)]
                        steps += 1
                        if kind == "submit":
                            break
                        ep.probe(i)
                self.net.adam([g / steps for g in grads], lr)

    def train(self, episodes, iters=600, batch=64, cost=0.05, horizon=6, lr=3e-3, ent=(0.02, 0.002),
              cost_anneal=0.5, log=None, log_every=50):
        """REINFORCE with a per-step baseline and an entropy bonus.
        Reward: +1 for a correct submit, -cost per probe. cost_anneal = fraction of training over which the probe
        cost ramps 0 -> cost (free probes first lets the agent discover that probing helps; then it learns to economise)."""
        for it in range(iters):
            beta = ent[0] + (ent[1] - ent[0]) * it / max(iters - 1, 1)
            cost_now = cost * min(1.0, it / max(cost_anneal * iters, 1.0)) if cost_anneal > 0 else cost
            trajs, returns_t = [], []
            for ep in [episodes[i] for i in self.rng.integers(0, len(episodes), batch)]:
                ep.reset()
                steps, rewards = [], []
                for _ in range(horizon + 1):
                    out, cache = self._forward(ep, horizon)
                    p = action_probs(out, ep, ep.t < horizon)
                    a = int(self.rng.choice(len(p), p=p))
                    steps.append((cache, p, a, ep.n))
                    if a < ep.n:
                        ep.probe(a)
                        rewards.append(-cost_now)
                    else:
                        rewards.append(1.0 if a - ep.n == ep.truth else 0.0)
                        break
                trajs.append(steps)
                returns_t.append(np.cumsum(rewards[::-1])[::-1])          # undiscounted return-to-go
            maxlen = max(len(g) for g in returns_t)
            base = [np.mean([g[t] for g in returns_t if len(g) > t]) for t in range(maxlen)]
            adv = [g - np.array(base[:len(g)]) for g in returns_t]
            std = np.concatenate(adv).std() + 1e-6
            grads = None
            for steps, a_vec in zip(trajs, adv):
                for (cache, p, a, n), A_t in zip(steps, a_vec / std):
                    onehot = np.zeros_like(p)
                    onehot[a] = 1.0
                    logp = np.log(np.clip(p, 1e-12, 1.0))
                    H = -(p * logp).sum()
                    dz = -A_t * (onehot - p) + beta * p * (logp + H)
                    g = self.net.backward(cache, np.column_stack([dz[:n], dz[n:]]))
                    grads = g if grads is None else [x + y for x, y in zip(grads, g)]
            self.net.adam([g / len(trajs) for g in grads], lr)
            if log and (it + 1) % log_every == 0:
                log(it + 1, float(np.mean([g[0] for g in returns_t])))
