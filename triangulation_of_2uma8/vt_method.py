#!/usr/bin/env python3
"""Acoustic localisation chain of the Virginia Tech thesis, reproduced to compare it with ours.

J. C. Keller, "An Exploration of the Acoustic Detection and Localization of Small Uncrewed Aerial
Systems", MS thesis, Virginia Tech, 2022 (chapters 3.2 and 4). Their array was a 4-mic ReSpeaker on a
Holybro X500; this module applies their processing to any array of the rig (here: a flat UMA-16).

Their chain, one function per step:
  1. highpass      4th-order Butterworth, 100 Hz (wind)
  2. bandstop      4th-order Butterworth around the blade-pass frequency (BPF) of each of OUR motors
                   and its first harmonics, from the motor speeds: +-margin around each motor's mean
                   ("mean", their second test) or the whole observed range ("range", their first test)
  3. welch_psd     Welch spectrum (Hann window), averaged over the microphones
  4. find_peaks    peaks with prominence >= 3 standard deviations and height >= mean of the spectrum,
                   at least 60 Hz apart; detected = at least one peak
  5. bandpass      4th-order Butterworth, 2 Hz wide, around one peak: the lowest (their default) or the
                   highest below the aliasing limit (their recommendation in conclusion)
  6. das_bearings  time-domain delay-and-sum (their Algorithm 1): plane wave, elevation 0, delays
                   rounded to whole samples, score = maximum of the summed signal; the record is cut
                   into 100 segments, one bearing each; result = circular mean and spread.

Their defaults are in VT_DEFAULTS; every step takes its settings as arguments.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

VT_DEFAULTS = {
    "highpass_hz": 100.0,
    "filter_order": 4,
    "own_harmonics": 5,  # BPF and its first harmonics notched (thesis 4.2.1: "first five harmonics")
    "notch_margin_hz": 10.0,  # "mean" mode: +-10 Hz around each motor's mean BPF (and h x that)
    "welch_resolution_hz": 5.0,
    "search_band_hz": (100.0, 5000.0),  # where target peaks are looked for
    "peak_prominence_sigmas": 3.0,
    "peak_min_spacing_hz": 60.0,
    "peak_choice": "lowest",  # thesis default; "highest" = below the aliasing limit (their recommendation)
    "bandpass_width_hz": 2.0,
    "segments": 100,
    "heading_step_deg": 1.0,
}


@dataclass
class VTResult:
    detected: bool
    peaks_hz: List[float]
    chosen_hz: Optional[float]
    bearing_deg: Optional[float]  # circular mean of the segment bearings
    spread_deg: Optional[float]  # circular standard deviation of the segment bearings
    segment_bearings: np.ndarray = field(default_factory=lambda: np.zeros(0))
    distinct_beams: int = 0  # headings that integer-sample delays can tell apart
    compute_s: float = 0.0


def _sos(kind, freqs, fs, order):
    return signal.butter(order, freqs, kind, fs=fs, output="sos")


def highpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int) -> np.ndarray:
    return signal.sosfiltfilt(_sos("highpass", cutoff_hz, fs, order), x, axis=0)


def own_noise_bands(bpf_tracks: np.ndarray, harmonics: int, mode: str, margin_hz: float) -> List[Tuple[float, float]]:
    """Stop bands for OUR motors. bpf_tracks: (motors, time) BPF in Hz during the record."""
    tracks = np.atleast_2d(np.asarray(bpf_tracks, dtype=float))
    bands = []
    for h in range(1, harmonics + 1):
        if mode == "range":
            bands.append((h * tracks.min(), h * tracks.max()))
        elif mode == "mean":
            bands.extend((h * m - margin_hz, h * m + margin_hz) for m in tracks.mean(axis=1))
        else:
            raise ValueError(f"unknown notch mode {mode!r}")
    bands.sort()
    merged = []
    for lo, hi in bands:  # overlapping bands become one
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def bandstop(x: np.ndarray, fs: float, bands: Sequence[Tuple[float, float]], order: int) -> np.ndarray:
    for lo, hi in bands:
        lo, hi = max(lo, 1.0), min(hi, fs / 2.0 - 1.0)
        if hi - lo > 0.1:
            x = signal.sosfiltfilt(_sos("bandstop", [lo, hi], fs, order), x, axis=0)
    return x


def bandpass(x: np.ndarray, fs: float, centre_hz: float, width_hz: float, order: int) -> np.ndarray:
    lo, hi = centre_hz - width_hz / 2.0, centre_hz + width_hz / 2.0
    return signal.sosfiltfilt(_sos("bandpass", [max(lo, 1.0), min(hi, fs / 2.0 - 1.0)], fs, order), x, axis=0)


def welch_psd(x: np.ndarray, fs: float, resolution_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    nperseg = min(len(x), int(round(fs / resolution_hz)))
    f, p = signal.welch(x, fs, window="hann", nperseg=nperseg, axis=0)
    return f, p.mean(axis=1) if p.ndim > 1 else p


def find_target_peaks(f: np.ndarray, p: np.ndarray, band: Tuple[float, float], prominence_sigmas: float,
                      min_spacing_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    sel = (f >= band[0]) & (f <= band[1])
    fs_, ps = f[sel], p[sel]
    if len(ps) < 3:
        return np.zeros(0), np.zeros(0)
    df = fs_[1] - fs_[0]
    idx, _ = signal.find_peaks(ps, height=ps.mean(), prominence=prominence_sigmas * ps.std(),
                               distance=max(1, int(round(min_spacing_hz / df))))
    return fs_[idx], ps[idx]


def choose_peak(peaks_hz: Sequence[float], choice: str, max_hz: float) -> Optional[float]:
    peaks = sorted(float(p) for p in peaks_hz)
    if not peaks:
        return None
    if choice == "lowest":
        return peaks[0]
    if choice == "highest":
        below = [p for p in peaks if p <= max_hz]
        return below[-1] if below else None
    raise ValueError(f"unknown peak choice {choice!r}")


def das_bearings(x: np.ndarray, mic_xy: np.ndarray, fs: float, c: float, step_deg: float,
                 segments: int) -> Tuple[np.ndarray, int]:
    """Their Algorithm 1 on each segment: per heading, every channel is shifted by its whole-sample
    delay relative to the reference microphone and summed; the heading whose summed signal reaches the
    highest value wins (the first one on a tie, as in their loop). Returns (bearing per segment, number
    of distinct beams the rounded delays allow)."""
    angles = np.arange(0.0, 360.0, step_deg)
    u = np.stack([np.sin(np.deg2rad(angles)), np.cos(np.deg2rad(angles))], axis=1)
    rel = mic_xy - mic_xy[0]
    tau = -(rel @ u.T) / c  # arrival delay of each mic vs the reference for a wave from each heading
    shifts = np.round(tau * fs).astype(int)  # (M, K)
    beams, inverse = np.unique(shifts.T, axis=0, return_inverse=True)
    seg_len = len(x) // segments
    n_used = seg_len * segments
    best = np.empty((len(beams), segments))
    for b, col in enumerate(beams):
        s = np.zeros(len(x))
        for m, n in enumerate(col):
            s += np.roll(x[:, m], -n)  # advance the channel by its delay
        best[b] = s[:n_used].reshape(segments, seg_len).max(axis=1)
    scores = best[np.asarray(inverse).ravel()]  # (K, segments)
    return angles[np.argmax(scores, axis=0)], len(beams)


def circular_stats(angles_deg: np.ndarray) -> Tuple[float, float]:
    z = np.mean(np.exp(1j * np.deg2rad(angles_deg)))
    r = max(min(abs(z), 1.0), 1e-12)
    return float(np.rad2deg(np.angle(z)) % 360.0), float(np.rad2deg(np.sqrt(-2.0 * np.log(r))))


def vt_locate(x: np.ndarray, fs: float, mic_xy: np.ndarray, c: float, max_direction_hz: float,
              own_bpf_tracks: Optional[np.ndarray] = None, notch_mode: Optional[str] = None,
              settings: Optional[Dict] = None) -> VTResult:
    """The whole chain on one record x (samples, mics)."""
    s = dict(VT_DEFAULTS)
    s.update(settings or {})
    t0 = time.perf_counter()
    order = int(s["filter_order"])
    y = highpass(x, fs, float(s["highpass_hz"]), order)
    if notch_mode and own_bpf_tracks is not None:
        y = bandstop(y, fs, own_noise_bands(own_bpf_tracks, int(s["own_harmonics"]), notch_mode,
                                            float(s["notch_margin_hz"])), order)
    f, p = welch_psd(y, fs, float(s["welch_resolution_hz"]))
    peaks, _ = find_target_peaks(f, p, tuple(s["search_band_hz"]), float(s["peak_prominence_sigmas"]),
                                 float(s["peak_min_spacing_hz"]))
    chosen = choose_peak(peaks, s["peak_choice"], max_direction_hz)
    if chosen is None:
        return VTResult(len(peaks) > 0, [float(v) for v in peaks], None, None, None,
                        compute_s=time.perf_counter() - t0)
    z = bandpass(y, fs, chosen, float(s["bandpass_width_hz"]), order)
    bearings, n_beams = das_bearings(z, mic_xy, fs, c, float(s["heading_step_deg"]), int(s["segments"]))
    mean, spread = circular_stats(bearings)
    return VTResult(True, [float(v) for v in peaks], chosen, mean, spread, bearings, n_beams,
                    time.perf_counter() - t0)
