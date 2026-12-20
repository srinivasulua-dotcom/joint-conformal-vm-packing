"""Per-VM forecasters of next-hour peak CPU and memory.

Every forecaster returns, for each VM and resource, a central forecast m and an
upper forecast u (absolute units). Point forecasters set u = m and expose a
homoscedastic residual scale estimated on training data, used by the Gaussian
chance-constraint baseline.
Targets are modelled as a fraction of the VM's request and scaled back.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def stack(epochs, req):
    X = np.concatenate([e.x for e in epochs])
    Yf = np.concatenate([e.peak / req[e.idx] for e in epochs])
    return X, Yf


class LastPeak:
    """Peak of the last hour, carried forward (common reactive heuristic)."""
    name = "last-peak"

    def fit(self, epochs, req):
        r = np.concatenate([(e.peak - e.hist_peak) / req[e.idx] for e in epochs])
        self.sigma = r.std(axis=0)
        return self

    def predict(self, e, req):
        m = e.hist_peak
        return m, m, self.sigma * req[e.idx]


class RidgePeak:
    name = "ridge"

    def fit(self, epochs, req):
        X, Y = stack(epochs, req)
        self.models = [make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, Y[:, r]) for r in range(2)]
        res = np.stack([Y[:, r] - self.models[r].predict(X) for r in range(2)], 1)
        self.sigma = res.std(axis=0)
        return self

    def predict(self, e, req):
        m = np.stack([self.models[r].predict(e.x) for r in range(2)], 1) * req[e.idx]
        return m, m, self.sigma * req[e.idx]


class HGBQuantile:
    """Gradient-boosted quantile regression, one model per resource and quantile."""
    name = "hgb-q"

    def __init__(self, taus=(0.5, 0.9), seed=0, max_rows=200_000):
        self.taus, self.seed, self.max_rows = taus, seed, max_rows

    def fit(self, epochs, req):
        X, Y = stack(epochs, req)
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_rows:
            sel = rng.choice(len(X), self.max_rows, replace=False)
            X, Y = X[sel], Y[sel]
        self.models = {(r, t): HistGradientBoostingRegressor(loss="quantile", quantile=t, max_iter=200,
                                                             learning_rate=0.05, random_state=self.seed).fit(X, Y[:, r])
                       for r in range(2) for t in self.taus}
        return self

    def predict(self, e, req):
        m = np.stack([self.models[(r, self.taus[0])].predict(e.x) for r in range(2)], 1)
        u = np.stack([self.models[(r, self.taus[1])].predict(e.x) for r in range(2)], 1)
        u = np.maximum(u, m)
        s = req[e.idx]
        return m * s, u * s, (u - m) * s


class _MQNet(torch.nn.Module):
    def __init__(self, d_in, hidden=128, n_out=4):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
            torch.nn.Linear(hidden, n_out))

    def forward(self, x):
        o = self.net(x)
        m = o[:, :2]
        u = m + torch.nn.functional.softplus(o[:, 2:])  # non-crossing upper quantile
        return m, u


class MQMLP:
    """Multi-output quantile MLP: CPU and memory median and upper quantile from one shared trunk."""
    name = "mq-mlp"

    def __init__(self, tau=0.9, seed=0, epochs=8, batch=2048, lr=2e-3):
        self.tau, self.seed, self.n_ep, self.batch, self.lr = tau, seed, epochs, batch, lr

    @staticmethod
    def _pinball(y, q, tau):
        d = y - q
        return torch.maximum(tau * d, (tau - 1) * d).mean()

    def fit(self, epochs, req):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        X, Y = stack(epochs, req)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        Yt = torch.tensor(Y, dtype=torch.float32)
        self.net = _MQNet(X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(Xt)
        for _ in range(self.n_ep):
            perm = torch.randperm(n)
            self.net.train()
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                m, u = self.net(Xt[b])
                loss = self._pinball(Yt[b], m, 0.5) + self._pinball(Yt[b], u, self.tau)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, e, req):
        with torch.no_grad():
            m, u = self.net(torch.tensor((e.x - self.mu) / self.sd, dtype=torch.float32))
        s = req[e.idx]
        m, u = m.numpy() * s, u.numpy() * s
        return m, u, u - m
