#!/usr/bin/env python3
"""Hardware-like simulation of the rig for the geometry calibration (tests and demo mode).

The impairments follow what was measured on the real UMA-8 / UMA-16 pair (see test_sync.py):
independent sample clocks tens of ppm apart, unknown start offsets, ADC timestamps with ~0.5 ms
jitter plus a slow wander. Claps are broadband pulses with a floor reflection. The "true"
geometry is the configured one with a known error added, so a calibration can be checked
against the truth.
"""

import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from geometry import RigGeometry
from geometry_calibration import apply_params, geometry_params

# Size of the simulated geometry error per parameter group (m, m, deg, deg)
DEFAULT_ERROR_RANGE = {"position": (0.008, 0.02), "height": (0.02, 0.05), "orientation": (1.0, 3.0),
                       "roll": (2.0, 5.0)}


def clap_waveform(t: np.ndarray) -> np.ndarray:
    """Broadband impulsive sound (Gaussian-modulated carriers), zero away from t = 0."""
    out = np.zeros_like(t)
    near = np.abs(t) < 2e-3
    tt = t[near]
    env = np.exp(-0.5 * (tt / 0.2e-3) ** 2)
    out[near] = env * (np.cos(2 * np.pi * 1200 * tt) + np.cos(2 * np.pi * 2600 * tt) + np.cos(2 * np.pi * 4700 * tt))
    return out


def perturbed_config(cfg: dict, groups=("position", "height", "orientation", "roll"), seed: int = 0,
                     error_range: Optional[dict] = None) -> Tuple[dict, list, np.ndarray]:
    """(true config, parameters, true values): the configured geometry plus a random error."""
    rng = np.random.default_rng(seed)
    error_range = error_range or DEFAULT_ERROR_RANGE
    geo = RigGeometry(cfg=cfg)
    specs = geometry_params(cfg, geo, next(iter(geo.arrays)), groups)
    truth = np.array([p.value + rng.choice([-1.0, 1.0]) * rng.uniform(*error_range[p.group]) for p in specs])
    return apply_params(cfg, specs, truth), specs, truth


class SyntheticRig:
    """Streams blocks as the audio callbacks would deliver them, claps scheduled in physical time."""

    def __init__(self, true_cfg: dict, block: int, seed: int = 0, noise: float = 0.002,
                 jitter_s: float = 0.5e-3, wander_s: float = 0.3e-3, floor_reflection: float = 0.3,
                 rate_ppm: Optional[Dict[str, float]] = None, start_s: Optional[Dict[str, float]] = None):
        self.rng = np.random.default_rng(seed)
        self.geo = RigGeometry(cfg=true_cfg)
        self.fs0 = self.geo.sample_rate
        self.c = self.geo.sound_speed
        self.block = block
        ids = list(self.geo.arrays)
        self.rate = rate_ppm or {a: float(self.rng.uniform(-25.0, 25.0)) for a in ids}
        self.start = start_s or {a: float(self.rng.uniform(0.0, 0.05)) for a in ids}
        self.fs = {a: self.fs0 * (1.0 + self.rate[a] * 1e-6) for a in ids}
        self.n_ch = {a: 8 if arr.array_type == "uma8" else 16 for a, arr in self.geo.arrays.items()}
        self.mics = {a: [(ch, self.geo.mic_position_3d(a, ch)) for ch in sorted(arr.mic_positions)]
                     for a, arr in self.geo.arrays.items()}
        self.noise, self.jitter, self.wander, self.refl = noise, jitter_s, wander_s, floor_reflection
        self.wander_phase = {a: float(self.rng.uniform(0, 2 * np.pi)) for a in ids}
        self.next_block = {a: 0 for a in ids}
        self.claps: List[Tuple[float, np.ndarray]] = []
        self._lock = threading.Lock()  # claps are added by the GUI while a thread streams blocks

    def add_clap(self, t_s: float, position) -> None:
        with self._lock:
            self.claps.append((float(t_s), np.asarray(position, dtype=float)))

    def _block(self, arr_id: str, k: int) -> np.ndarray:
        t = self.start[arr_id] + (k * self.block + np.arange(self.block)) / self.fs[arr_id]
        x = self.rng.normal(0.0, self.noise, (self.block, self.n_ch[arr_id]))
        with self._lock:
            claps = list(self.claps)
        for t_c, pos in claps:
            if t_c > t[-1] or t_c < t[0] - 0.1:
                continue
            image = pos * np.array([1.0, 1.0, -1.0])  # floor at z = 0
            for ch, mic in self.mics[arr_id]:
                d, d_img = np.linalg.norm(pos - mic), np.linalg.norm(image - mic)
                x[:, ch] += 0.15 / max(d, 0.2) * clap_waveform(t - t_c - d / self.c)
                x[:, ch] += self.refl * 0.15 / max(d_img, 0.2) * clap_waveform(t - t_c - d_img / self.c)
        return x.astype(np.float32)

    def blocks_until(self, t_s: float) -> List[Tuple[float, str, np.ndarray, float, float]]:
        """Every block completed before physical time t_s, in capture order:
        (time of first sample, array id, block, ADC timestamp, host timestamp)."""
        out = []
        for a in self.next_block:
            while True:
                k = self.next_block[a]
                t_first = self.start[a] + k * self.block / self.fs[a]
                if t_first + self.block / self.fs[a] > t_s:
                    break
                wander = self.wander * np.sin(2 * np.pi * t_first / 60.0 + self.wander_phase[a])
                adc = t_first + self.rng.normal(0.0, self.jitter) + wander
                out.append((t_first, a, self._block(a, k), adc, adc + self.block / self.fs0))
                self.next_block[a] = k + 1
        return sorted(out, key=lambda item: item[0])

    def feed(self, mgr, t_s: float) -> None:
        for _, a, block, adc, host in self.blocks_until(t_s):
            mgr._on_audio(a, block, adc, host)
