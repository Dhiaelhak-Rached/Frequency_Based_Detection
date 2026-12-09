#!/usr/bin/env python3
"""Real-time bearing tracking of a moving source (drone).

A drone crossing the field moves its bearing by tens of degrees per second (15 m/s at 20 m is
43 deg/s), so any smoothing that averages past frames (median, covariance averaging) shows it behind
by (rate x delay). A constant-angular-velocity Kalman filter smooths the measurement noise without
that lag on a steady turn, estimates the angular rate, and predicts the bearing to the present
instant, which compensates the latency of the processing (audio window + computing time).

All its settings come from the source's physics (`tracking` section of rig_config.json):

  max_speed_mps      top speed of the drone            -> initial angular-rate uncertainty
  max_accel_mps2     its manoeuvring acceleration      -> process noise (angular acceleration)
  near_range_m       closest range of interest         -> converts m/s and m/s^2 to angles
  bearing_sigma_deg  noise of one frame's bearing      -> measurement noise
  gate_sigmas        an innovation beyond this many standard deviations is not used; if such
                     bearings keep agreeing with each other for `confirm_s`, the filter restarts
                     there (the source jumped, or the previous lock was a mirror image)
  predict_to_now     report the bearing predicted to the present instant
"""

from typing import Optional, Tuple

import numpy as np


def wrap180(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


class BearingKalman:
    """State [bearing (deg), rate (deg/s)] with a white-noise angular acceleration."""

    def __init__(self, accel_deg_s2: float, bearing_sigma_deg: float, max_rate_deg_s: float,
                 gate_sigmas: float = 4.0, confirm_s: float = 0.4):
        self.q = float(accel_deg_s2) ** 2
        self.r = float(bearing_sigma_deg) ** 2
        self.max_rate = float(max_rate_deg_s)
        self.gate = float(gate_sigmas)
        self.confirm_s = float(confirm_s)
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict, confirm_s: Optional[float] = None) -> Optional["BearingKalman"]:
        """Tracker from the `tracking` section, or None when the section is absent or disabled."""
        t = cfg.get("tracking")
        if not t or not t.get("enabled", True):
            return None
        near = float(t["near_range_m"])
        return cls(
            accel_deg_s2=float(np.rad2deg(float(t["max_accel_mps2"]) / near)),
            bearing_sigma_deg=float(t["bearing_sigma_deg"]),
            max_rate_deg_s=float(np.rad2deg(float(t["max_speed_mps"]) / near)),
            gate_sigmas=float(t.get("gate_sigmas", 4.0)),
            confirm_s=float(t.get("confirm_s", confirm_s if confirm_s is not None else 0.4)),
        )

    def reset(self):
        self.x = None  # [bearing, rate]
        self.P = None
        self.t = None
        self.pending = []  # rejected (t, bearing) that may be a real jump

    def _start(self, t, z):
        self.x = np.array([z % 360.0, 0.0])
        # rate unknown but within +-max_rate: variance of a uniform prior on that interval
        self.P = np.diag([self.r, self.max_rate ** 2 / 3.0])
        self.t = t
        self.t_used = t  # time of the last bearing used
        self.pending = []

    def _predict(self, t):
        dt = t - self.t
        if dt <= 0.0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]])
        self.x = F @ self.x
        self.x[0] %= 360.0
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, t: float, bearing_deg: float) -> Tuple[float, float, bool]:
        """Add the bearing measured for audio time t. Returns (filtered bearing, rate deg/s,
        measurement used)."""
        if self.x is None or t < self.t:
            self._start(t, bearing_deg)
            return float(self.x[0]), 0.0, True
        self._predict(t)
        nu = float(wrap180(bearing_deg - self.x[0]))
        S = self.P[0, 0] + self.r
        # Accepted if statistically plausible AND physically reachable: since the last bearing used
        # the source cannot have turned faster than max_rate (plus the measurement noise)
        reach = self.max_rate * (t - self.t_used) + self.gate * np.sqrt(self.r)
        if abs(nu) > min(self.gate * np.sqrt(S), reach):
            # Not used; restart there only if such bearings agree among themselves long enough
            self.pending = [(tp, zp) for tp, zp in self.pending
                            if abs(wrap180(zp - bearing_deg)) <= self.gate * np.sqrt(self.r)]
            self.pending.append((t, bearing_deg))
            if len(self.pending) >= 2 and self.pending[-1][0] - self.pending[0][0] >= self.confirm_s:
                self._start(t, bearing_deg)
                return float(self.x[0]), 0.0, True
            return float(self.x[0]), float(self.x[1]), False
        self.pending = []
        self.t_used = t
        K = self.P[:, 0] / S
        self.x = self.x + K * nu
        self.x[0] %= 360.0
        self.x[1] = float(np.clip(self.x[1], -self.max_rate, self.max_rate))
        self.P = self.P - np.outer(K, self.P[0, :])
        return float(self.x[0]), float(self.x[1]), True

    def predict(self, t: float) -> Optional[float]:
        """Bearing extrapolated to time t (e.g. the present instant), without changing the state."""
        if self.x is None:
            return None
        return float((self.x[0] + self.x[1] * max(0.0, t - self.t)) % 360.0)
