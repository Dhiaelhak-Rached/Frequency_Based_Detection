#!/usr/bin/env python3
"""Noise-relative (CFAR) target-frequency detector over every microphone, with frequency lock.

The absolute dBFS threshold of `FrequencyDetector` depends on the microphone gain and on the
distance: a tone 35 dB above the room noise can still sit below -65 dBFS. This detector instead
compares the peak with the noise measured around it, in the same spectrum:

  * power spectra of every active microphone are averaged (all arrays), then averaged over time,
    which lowers the variance of the noise estimate and lets a weaker tone stand out;
  * the noise level of each bin is the median of the bins around it (outside a guard band);
  * detection needs SNR >= threshold for `lock_frames` frames; the lock is released after
    `release_frames` frames below it (hysteresis);
  * once locked, only a narrow window around the tracked frequency is searched, so other tones
    in the band are ignored while a moving source (Doppler) or an unstable emitter is followed.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TargetDetection:
    detected: bool
    peak_freq: Optional[float]
    peak_db: Optional[float]  # level of the peak in the averaged spectrum (dBFS)
    threshold_db: float  # level the peak had to reach at that frequency (dBFS), for display
    band: Tuple[float, float]
    freqs: np.ndarray
    mags: np.ndarray  # averaged spectrum (dBFS)
    snr_db: Optional[float] = None
    locked: bool = False


class TargetDetector:
    def __init__(
        self,
        sample_rate: int,
        snr_threshold_db: float = 12.0,
        guard_hz: float = 4.0,
        noise_hz: float = 60.0,
        track_hz: float = 10.0,
        lock_frames: int = 2,
        release_frames: int = 5,
        average_frames: int = 3,
    ):
        self.sample_rate = sample_rate
        self.snr_threshold_db = snr_threshold_db
        self.guard_hz = guard_hz
        self.noise_hz = noise_hz
        self.track_hz = track_hz
        self.lock_frames = lock_frames
        self.release_frames = release_frames
        self.average_frames = max(1, average_frames)
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict, sample_rate: int) -> "TargetDetector":
        """Detector set up from the `target_detection` section of rig_config.json."""
        section = cfg.get("target_detection", {})
        return cls(
            sample_rate,
            snr_threshold_db=float(section.get("snr_threshold_db", 12.0)),
            track_hz=float(section.get("track_hz", 10.0)),
            average_frames=int(section.get("average_frames", 3)),
        )

    def reset(self):
        self._power = None
        self._hits = 0
        self._misses = 0
        self.locked_freq: Optional[float] = None

    def _noise_floor(self, power: np.ndarray, freqs: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Median power of the bins around each bin of idx, excluding a guard band."""
        df = freqs[1] - freqs[0]
        guard = max(1, int(np.ceil(self.guard_hz / df)))
        reach = max(guard + 2, int(np.ceil(self.noise_hz / df)))
        floor = np.empty(len(idx))
        for k, i in enumerate(idx):
            lo = power[max(0, i - reach): max(0, i - guard)]
            hi = power[i + guard + 1: i + reach + 1]
            floor[k] = np.median(np.concatenate([lo, hi])) + 1e-30
        return floor

    def process(
        self,
        blocks: Dict[str, np.ndarray],
        channels: Dict[str, List[int]],
        low_hz: float,
        high_hz: float,
    ) -> TargetDetection:
        n = min(len(b) for b in blocks.values())
        window = np.hanning(n)
        scale = 2.0 / window.sum()
        freqs = np.fft.rfftfreq(n, 1.0 / self.sample_rate)

        # Mean power spectrum over every microphone of every array (dBFS-scaled amplitude^2)
        spectra = []
        for arr_id, block in blocks.items():
            x = block[-n:, channels[arr_id]]
            X = np.fft.rfft(x * window[:, None], axis=0)
            spectra.append(np.mean((scale * np.abs(X)) ** 2, axis=1))
        power = np.mean(spectra, axis=0)
        if self._power is None or self._power.shape != power.shape:
            self._power = power
        else:
            alpha = 1.0 / self.average_frames
            self._power = (1.0 - alpha) * self._power + alpha * power
        power = self._power
        mags = 10.0 * np.log10(power + 1e-30)

        search = (freqs >= low_hz) & (freqs <= high_hz)
        if self.locked_freq is not None:
            search &= np.abs(freqs - self.locked_freq) <= self.track_hz
        idx = np.flatnonzero(search)
        if len(idx) == 0:
            return TargetDetection(False, None, None, 0.0, (low_hz, high_hz), freqs, mags)

        floor = self._noise_floor(power, freqs, idx)
        snr = power[idx] / floor
        k = int(np.argmax(snr))
        i = idx[k]
        offset = 0.0
        if 0 < i < len(mags) - 1:
            a, b, c = mags[i - 1], mags[i], mags[i + 1]
            denom = a - 2.0 * b + c
            if denom < 0:
                offset = float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))
        peak_freq = float(freqs[i] + offset * (freqs[1] - freqs[0]))
        snr_db = float(10.0 * np.log10(snr[k]))
        threshold_db = float(10.0 * np.log10(floor[k]) + self.snr_threshold_db)

        if snr_db >= self.snr_threshold_db:
            self._hits += 1
            self._misses = 0
            if self._hits >= self.lock_frames:
                prev = self.locked_freq
                self.locked_freq = peak_freq if prev is None else 0.5 * (prev + peak_freq)
        else:
            self._misses += 1
            if self._misses >= self.release_frames:
                self._hits = 0
                self.locked_freq = None
        locked = self.locked_freq is not None
        detected = locked and snr_db >= self.snr_threshold_db

        return TargetDetection(
            detected=detected,
            peak_freq=peak_freq,
            peak_db=float(mags[i]),
            threshold_db=threshold_db,
            band=(low_hz, high_hz),
            freqs=freqs,
            mags=mags,
            snr_db=snr_db,
            locked=locked,
        )
