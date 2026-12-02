"""Temporal smoothing filters for keypoint sequences (reduce jitter).

- NoFilter : identity (baseline)
- EMAFilter: exponential moving average, x_hat = a*x + (1-a)*x_hat_prev
- OneEuroFilter: Casiez et al., CHI 2012. Adaptive cut-off: strong smoothing when the
  joint is slow (removes jitter), weak smoothing when it moves fast (low lag).
  This is the filter used in the official RTMPose real-time pipeline.

All filters work on arrays of any shape (e.g. (17, 2)); NaN inputs keep the previous value.
"""
from __future__ import annotations

import math

import numpy as np


class NoFilter:
    def __call__(self, x, t=None):
        return np.asarray(x, dtype=np.float32).copy()

    def reset(self):
        pass


class EMAFilter:
    def __init__(self, alpha: float = 0.5):
        assert 0 < alpha <= 1
        self.alpha = alpha
        self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, x, t=None):
        x = np.asarray(x, dtype=np.float32)
        if self.prev is None:
            self.prev = x.copy()
            return x.copy()
        out = self.alpha * x + (1 - self.alpha) * self.prev
        nan = ~np.isfinite(x)
        out[nan] = self.prev[nan]
        # re-initialise joints that were missing before
        fresh = ~np.isfinite(self.prev) & np.isfinite(x)
        out[fresh] = x[fresh]
        self.prev = out
        return out.copy()


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0,
                 fps: float = 30.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.default_dt = 1.0 / fps
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def __call__(self, x, t=None):
        x = np.asarray(x, dtype=np.float32)
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x.copy()
        dt = self.default_dt
        if t is not None and self.t_prev is not None and t > self.t_prev:
            dt = t - self.t_prev
        self.t_prev = t

        valid = np.isfinite(x) & np.isfinite(self.x_prev)
        dx = np.zeros_like(x)
        dx[valid] = (x[valid] - self.x_prev[valid]) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        out = a * x + (1 - a) * self.x_prev

        missing = ~np.isfinite(x)
        out[missing] = self.x_prev[missing]
        fresh = ~np.isfinite(self.x_prev) & np.isfinite(x)
        out[fresh] = x[fresh]
        dx_hat[~valid] = 0.0

        self.x_prev, self.dx_prev = out, dx_hat
        return out.copy()


def build_filter(name: str, fps: float = 30.0, **kw):
    name = (name or "none").lower()
    if name == "none":
        return NoFilter()
    if name == "ema":
        return EMAFilter(alpha=kw.get("alpha", 0.5))
    if name in ("oneeuro", "one_euro", "1euro"):
        return OneEuroFilter(min_cutoff=kw.get("min_cutoff", 1.0), beta=kw.get("beta", 0.05),
                             fps=fps)
    raise ValueError(f"unknown filter {name}")


def filter_sequence(seq: np.ndarray, name: str, fps: float = 30.0, **kw) -> np.ndarray:
    """Apply a filter offline to a (T, ...) sequence."""
    f = build_filter(name, fps=fps, **kw)
    return np.stack([f(seq[i], i / fps) for i in range(len(seq))]) if len(seq) else seq


def jitter(seq: np.ndarray, scale: np.ndarray | float = 1.0) -> float:
    """Mean norm of the 2nd temporal difference (acceleration) of keypoints, divided by scale.

    seq: (T, 17, 2). On a clip where the person stands still, lower = more stable.
    """
    if len(seq) < 3:
        return float("nan")
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]
    mag = np.linalg.norm(acc, axis=-1)  # (T-2, 17)
    if np.ndim(scale):
        mag = mag / np.asarray(scale)[1:-1, None]
    else:
        mag = mag / scale
    return float(np.nanmean(mag))
