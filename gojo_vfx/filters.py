"""One-Euro filter (Casiez et al. 2012), vectorised for arrays of points."""
from __future__ import annotations

import math

import numpy as np


class OneEuro:
    """Low-jitter at rest, low-lag in motion.  Works on arrays of any shape (..., 2)."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=4.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self):
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    @property
    def velocity(self):
        return self.dx

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx
        speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x
        self.x, self.dx, self.t = x_hat, dx_hat, t
        return x_hat.copy()


def approach(cur: float, target: float, dt: float, tau_up: float, tau_down: float) -> float:
    """Exponential approach with separate attack / release time constants."""
    tau = tau_up if target > cur else tau_down
    return cur + (target - cur) * (1.0 - math.exp(-dt / max(tau, 1e-4)))


def smoothstep(a: float, b: float, x: float) -> float:
    if a == b:
        return 0.0 if x < a else 1.0
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)
