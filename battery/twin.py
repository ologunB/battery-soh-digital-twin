"""A minimal battery digital twin: physics prior + data-driven correction, updated online.

    SOH(n) = s0 - a * g(n) - b * n/100

    g(n)   physics-based capacity-loss shape from PyBaMM (SEI growth, ~sqrt(n))
    b*n    data-driven linear correction for everything the physics model leaves out
           (other ageing mechanisms, a different cell, test conditions ...)

theta = [s0, a, b] is tracked by a Kalman filter (random-walk parameters). Every
time a capacity check-up arrives, the twin updates theta and can forecast SOH
and the end-of-life (EOL) cycle. Dropping the g-term gives a pure linear trend;
dropping the n-term gives a physics-only model -- run.py compares all three.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VARIANTS = {"linear trend (data only)": (True, False, True),
            "physics shape only": (True, True, False),
            "hybrid twin (physics + correction)": (True, True, True)}


@dataclass
class KalmanTwin:
    g: callable
    use: tuple = (True, True, True)       # which of [s0, a, b] are active
    meas_std: float = 0.01                # capacity check-up noise (SOH units)
    q_std: tuple = (1e-4, 2e-3, 2e-3)     # random-walk std per update (lets theta drift slowly)
    prior_mean: tuple = (0.95, 0.10, 0.10)
    prior_std: tuple = (0.05, 0.20, 0.20)

    def __post_init__(self):
        self.idx = [i for i, u in enumerate(self.use) if u]
        self.x = np.array(self.prior_mean, float)[self.idx]
        self.P = np.diag(np.array(self.prior_std, float)[self.idx] ** 2)
        self.Q = np.diag(np.array(self.q_std, float)[self.idx] ** 2)

    def phi(self, n):
        full = np.array([1.0, -float(self.g(n)), -n / 100.0])
        return full[self.idx]

    def update(self, n: int, soh_meas: float):
        self.P = self.P + self.Q
        H = self.phi(n)
        S = H @ self.P @ H + self.meas_std ** 2
        K = self.P @ H / S
        self.x = self.x + K * (soh_meas - H @ self.x)
        self.P = self.P - np.outer(K, H) @ self.P

    def predict(self, n):
        n = np.atleast_1d(n)
        mean = np.array([self.phi(k) @ self.x for k in n])
        std = np.array([np.sqrt(self.phi(k) @ self.P @ self.phi(k) + self.meas_std ** 2) for k in n])
        return mean, std

    def eol_cycle(self, threshold=0.7, n_max=600):
        n = np.arange(1, n_max + 1)
        m, _ = self.predict(n)
        below = np.nonzero(m < threshold)[0]
        return int(n[below[0]]) if below.size else None


def run_twin(cycles, soh, g, use, every=5, horizon=20, eol_at=60):
    """Feed check-ups every `every` cycles; return h-step forecast errors and the EOL guess made at `eol_at`."""
    tw = KalmanTwin(g, use)
    errs, eol_guess = [], None
    lookup = dict(zip(cycles, soh))
    for n in cycles:
        if n % every:
            continue
        tw.update(n, lookup[n])
        if n >= 20 and (n + horizon) in lookup:
            errs.append(tw.predict(n + horizon)[0][0] - lookup[n + horizon])
        if eol_guess is None and n >= eol_at:
            eol_guess = tw.eol_cycle()
    return tw, np.array(errs), eol_guess
