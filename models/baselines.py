"""Baseline detectors. Every detector exposes fit(train_feats, train_trials), step_scores(F, trial),
and is thresholded with the same split-conformal rule as ours (fair, same false-alarm budget)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.svm import OneClassSVM
from torch import nn

from models.features import DT, RAW_KEYS, WARMUP

G = 9.81


class EKFInnovationGate:
    """Loosely-coupled GNSS/odometry EKF (state x, y, psi; gyro + wheel-speed propagation) with a
    chi-square normalised-innovation-squared gate averaged over 1 s. No road geometry."""
    name = "EKF innovation gate"

    def __init__(self, q_pos=0.05, q_psi=0.003, r_pos=0.65, avg=10):
        self.q = np.diag([q_pos ** 2, q_pos ** 2, q_psi ** 2])
        self.r = np.eye(2) * r_pos ** 2
        self.avg = avg

    def fit(self, feats, trials):
        return self

    def step_scores(self, F, tr):
        z = tr["gnss"]
        n = len(z)
        h0 = np.arctan2(z[10, 1] - z[0, 1], z[10, 0] - z[0, 0])
        x = np.array([z[0, 0], z[0, 1], h0])
        P = np.diag([1.0, 1.0, 0.1])
        H = np.array([[1, 0, 0], [0, 1, 0]], float)
        nis = np.zeros(n)
        for k in range(1, n):
            v, w = tr["wheel"][k - 1], tr["gyro"][k - 1]
            c, s = np.cos(x[2]), np.sin(x[2])
            x = x + DT * np.array([v * c, v * s, w])
            Fj = np.array([[1, 0, -DT * v * s], [0, 1, DT * v * c], [0, 0, 1]])
            P = Fj @ P @ Fj.T + self.q
            y = z[k] - x[:2]
            S = P[:2, :2] + self.r
            Si = np.linalg.inv(S)
            nis[k] = y @ Si @ y
            K = P @ H.T @ Si
            x = x + K @ y
            P = (np.eye(3) - K @ H) @ P
        sc = np.convolve(nis, np.ones(self.avg) / self.avg, mode="full")[:n]
        sc[:WARMUP] = -np.inf
        return sc


class FlatRoadChecker:
    """Kinematic consistency on a flat, map-free plane: reported lateral acceleration vs IMU and
    reported yaw rate vs gyro, standardised by clean training spread."""
    name = "Flat-road kinematic"

    def fit(self, feats, trials):
        A = np.concatenate([F["r_a_flat"][WARMUP:] for F in feats])
        W = np.concatenate([F["r_w"][WARMUP:] for F in feats])
        V = np.concatenate([F["r_v"][WARMUP:] for F in feats])
        self.sa, self.sw, self.sv = A.std(), W.std(), V.std()
        return self

    def step_scores(self, F, tr):
        s = np.maximum.reduce([np.abs(F["r_a_flat"]) / self.sa, np.abs(F["r_w"]) / self.sw,
                               np.abs(F["r_v"]) / self.sv])
        s[:WARMUP] = -np.inf
        return s


def _raw(F):
    return np.stack([F[k] for k in RAW_KEYS], 1)


class OCSVMDetector:
    name = "One-class SVM"

    def __init__(self, nu=0.01, n_fit=15000, seed=0):
        self.nu, self.n_fit, self.seed = nu, n_fit, seed

    def fit(self, feats, trials):
        X = np.concatenate([_raw(F)[WARMUP:] for F in feats])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), min(self.n_fit, len(X)), replace=False)
        self.m = OneClassSVM(nu=self.nu, gamma="scale").fit((X[idx] - self.mu) / self.sd)
        return self

    def step_scores(self, F, tr):
        s = -self.m.decision_function((_raw(F) - self.mu) / self.sd)
        s[:WARMUP] = -np.inf
        return s


class _LSTMAE(nn.Module):
    def __init__(self, c, h=32):
        super().__init__()
        self.enc = nn.LSTM(c, h, batch_first=True)
        self.dec = nn.LSTM(h, h, batch_first=True)
        self.out = nn.Linear(h, c)

    def forward(self, x):
        _, (hn, _) = self.enc(x)
        z = hn[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(z)
        return self.out(y)


class LSTMAutoencoder:
    name = "LSTM autoencoder"

    def __init__(self, seq=20, epochs=6, seed=0):
        self.seq, self.epochs, self.seed = seq, epochs, seed

    def _win(self, F):
        X = (_raw(F) - self.mu) / self.sd
        Xp = np.concatenate([np.repeat(X[:1], self.seq - 1, 0), X], 0)
        return np.lib.stride_tricks.sliding_window_view(Xp, self.seq, axis=0).transpose(0, 2, 1)

    def fit(self, feats, trials):
        torch.manual_seed(self.seed)
        X = np.concatenate([_raw(F)[WARMUP:] for F in feats])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xw = np.concatenate([self._win(F)[WARMUP::2] for F in feats]).astype(np.float32)
        Xt = torch.tensor(Xw)
        self.net = _LSTMAE(Xw.shape[2])
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), 512):
                b = Xt[perm[i:i + 512]]
                opt.zero_grad()
                loss = torch.mean((self.net(b) - b) ** 2)
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def step_scores(self, F, tr):
        Xw = torch.tensor(self._win(F).astype(np.float32))
        with torch.no_grad():
            s = torch.mean((self.net(Xw) - Xw) ** 2, dim=(1, 2)).numpy()
        s[:WARMUP] = -np.inf
        return s
