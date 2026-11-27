"""ConformalAASHTOVerifier: AASHTO bicycle-model CBFs + TCN quantile regression + split conformal.

No physics-informed neural network is used. The neural component is a small causal temporal
convolutional network (TCN) that predicts conditional quantiles of the kinematic-arm residuals
from *trusted context only* (IMU, wheel speed, and the map attributes kappa, e, G) so an attacker
who controls GNSS/BSM positions cannot move the predicted band. Nonconformity is the CQR score
(Romano et al., 2019), normalised by band width; the per-trial score is the maximum over time of
the arm nonconformities and the normalised CBF violations. The alarm threshold is the split-
conformal quantile over clean calibration trials, which yields P(false flag) <= alpha for any
exchangeable clean trial (Vovk et al., 2005; Lei et al., 2018).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from models.features import ARM_KEYS, CTX_KEYS, WARMUP

SEQ = 50


class CausalTCN(nn.Module):
    def __init__(self, c_in: int, n_out: int, ch: int = 32, k: int = 3, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        c = c_in
        self.pads = []
        self.convs = nn.ModuleList()
        self.res = nn.ModuleList()
        for d in dilations:
            self.convs.append(nn.Conv1d(c, ch, k, dilation=d))
            self.res.append(nn.Conv1d(c, ch, 1) if c != ch else nn.Identity())
            self.pads.append((k - 1) * d)
            c = ch
        self.head = nn.Linear(ch, n_out)

    def forward(self, x):  # x: (B, C, T)
        for conv, res, p in zip(self.convs, self.res, self.pads):
            x = torch.relu(conv(nn.functional.pad(x, (p, 0)))) + res(x)
        return self.head(x[:, :, -1])


def pinball(pred, y, qs):
    loss = 0.0
    for j, q in enumerate(qs):
        e = y - pred[:, j::len(qs)]
        loss = loss + torch.mean(torch.maximum(q * e, (q - 1) * e))
    return loss


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest calibration score."""
    n = len(cal_scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.sort(cal_scores)[k - 1])


class ConformalAASHTOVerifier:
    name = "Conformal AASHTO (ours)"

    def __init__(self, q_lo: float = 0.02, q_hi: float = 0.98, epochs: int = 8, seed: int = 0,
                 use_cbf: bool = True, use_tcn: bool = True):
        self.qs = (q_lo, q_hi)
        self.epochs, self.seed = epochs, seed
        self.use_cbf, self.use_tcn = use_cbf, use_tcn
        self.threshold = None

    # ------------------------------------------------------------------ data
    def _ctx(self, F):
        X = np.stack([F[k] for k in CTX_KEYS], 0).astype(np.float32)
        return (X - self.mu[:, None]) / self.sd[:, None]

    def _windows(self, F):
        X = self._ctx(F)
        Xp = np.concatenate([np.repeat(X[:, :1], SEQ - 1, 1), X], 1)
        return np.lib.stride_tricks.sliding_window_view(Xp, SEQ, axis=1).transpose(1, 0, 2)

    def fit(self, feats_all: list[dict]):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        # 70 % of training trials fit the quantile model, 30 % (held out) set the arm-fusion scales
        idx = np.random.default_rng(self.seed).permutation(len(feats_all))
        n_fit = int(0.7 * len(feats_all))
        feats = [feats_all[i] for i in idx[:n_fit]]
        held = [feats_all[i] for i in idx[n_fit:]]
        allctx = np.concatenate([np.stack([F[k] for k in CTX_KEYS], 0) for F in feats], 1)
        self.mu, self.sd = allctx.mean(1), allctx.std(1) + 1e-6
        Y = np.concatenate([np.stack([F[k] for k in ARM_KEYS], 1)[WARMUP:] for F in feats], 0)
        self.y_sd = Y.std(0) + 1e-6
        cb = np.concatenate([np.stack([F["cbf_fric"], F["cbf_reach"]], 1)[WARMUP:] for F in feats], 0)
        self.cbf_scale = np.quantile(cb, 0.99, axis=0) + 1e-6
        self._fitted_scales = False
        if self.use_tcn:
            Xw = np.concatenate([self._windows(F)[WARMUP:] for F in feats], 0)
            Xt = torch.tensor(Xw, dtype=torch.float32)
            Yt = torch.tensor(Y / self.y_sd, dtype=torch.float32)
            self.net = CausalTCN(len(CTX_KEYS), len(ARM_KEYS) * 2)
            opt = torch.optim.Adam(self.net.parameters(), lr=2e-3)
            g = torch.Generator().manual_seed(self.seed)
            for _ in range(self.epochs):
                perm = torch.randperm(len(Xt), generator=g)
                for i in range(0, len(Xt), 1024):
                    b = perm[i:i + 1024]
                    opt.zero_grad()
                    loss = pinball(self.net(Xt[b]), Yt[b], self.qs)
                    loss.backward()
                    opt.step()
            self.net.eval()
        else:  # static empirical quantiles (ablation)
            self.static_q = np.quantile(Y / self.y_sd, self.qs, axis=0)
        # common scale for arm fusion: 95th percentile of each arm's trial-level maximum on the
        # held-out training trials (calibration data stay untouched for the conformal step)
        M = np.stack([self._arm_scores(F).max(0) for F in held], 0)
        self.arm_scale = np.quantile(M, 0.95, axis=0) + 1e-6
        self._fitted_scales = True
        return self

    def _arm_scores(self, F: dict) -> np.ndarray:
        """(T, n_arms[+2 CBF]) per-arm nonconformity, -inf during warm-up."""
        Y = np.stack([F[k] for k in ARM_KEYS], 1) / self.y_sd
        if self.use_tcn:
            with torch.no_grad():
                out = self.net(torch.tensor(self._windows(F), dtype=torch.float32)).numpy()
            lo, hi = out[:, 0::2], out[:, 1::2]
        else:
            lo = np.broadcast_to(self.static_q[0], Y.shape)
            hi = np.broadcast_to(self.static_q[1], Y.shape)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        width = np.maximum(hi - lo, 1e-2)
        E = np.maximum(lo - Y, Y - hi) / width          # normalised CQR nonconformity per arm
        if self.use_cbf:
            c = np.stack([F["cbf_fric"], F["cbf_reach"]], 1) / self.cbf_scale
            E = np.concatenate([E, c], 1)
        E[:WARMUP] = -np.inf
        return E

    def step_scores(self, F: dict) -> np.ndarray:
        return (self._arm_scores(F) / self.arm_scale).max(1)

    def calibrate(self, cal_feats: list[dict], alpha: float):
        cal = np.array([self.step_scores(F).max() for F in cal_feats])
        self.threshold = conformal_threshold(cal, alpha)
        return self.threshold
