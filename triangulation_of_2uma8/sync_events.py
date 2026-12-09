#!/usr/bin/env python3
"""Acoustic sync events: a broadband sound (hand clap) that ties the device clocks together.

For one short window containing a clap:
  1. GCC-PHAT gives the delay of every microphone pair (broadband, so not ambiguous).
  2. The clap is located from the intra-array pairs only. They need no synchronisation, and
     with two arrays seen from different places they fix the position. No calibration point
     has to be measured.
  3. For every UMA-8 <-> UMA-16 pair, measured delay - geometric TDOA of that position = the
     residual alignment error of the device clocks. Its median over the 112 cross pairs is
     the correction; its spread tells whether the event is clean (reflections, wrong geometry).

Clean events are fed to `ClockSync.add_event`, which turns them into a sample-exact clock mapping.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from geometry import RigGeometry


def _gcc_lags(A: np.ndarray, I: np.ndarray, J: np.ndarray, n_up: int, max_lag: int, chunk: int = 32):
    """Lag (in upsampled samples) of column J relative to column I for each pair, and peak ratio."""
    lags = np.empty(len(I))
    ratios = np.empty(len(I))
    for start in range(0, len(I), chunk):
        sl = slice(start, start + chunk)
        cc = np.fft.irfft(A[:, J[sl]] * A[:, I[sl]].conj(), n_up, axis=0)
        cc = np.concatenate([cc[-max_lag:], cc[:max_lag + 1]], axis=0)  # lags -max..+max
        k = np.argmax(cc, axis=0)
        cols = np.arange(cc.shape[1])
        frac = np.zeros(len(k))
        inner = (k > 0) & (k < cc.shape[0] - 1)
        y0 = cc[np.clip(k - 1, 0, None), cols]
        y1 = cc[k, cols]
        y2 = cc[np.clip(k + 1, None, cc.shape[0] - 1), cols]
        denom = y0 - 2.0 * y1 + y2
        ok = inner & (denom < 0)
        frac[ok] = 0.5 * (y0[ok] - y2[ok]) / denom[ok]
        lags[sl] = k - max_lag + frac
        ratios[sl] = y1 / (np.median(np.abs(cc), axis=0) + 1e-12)
    return lags, ratios


def measure_sync_event(
    blocks: Dict[str, np.ndarray],
    residual_delays_s: Optional[Dict[str, float]],
    geometry: RigGeometry,
    reference_id: str,
    search_center,
    search_radius_m: float = 0.3,
    band_hz: Tuple[float, float] = (300.0, 8000.0),
    max_lag_s: float = 0.02,
    upsample: int = 8,
    min_peak_ratio: float = 6.0,
    lag_floor_s: float = 1e-6,
    clap_height_m: float = 0.0,
    clap_height_range_m: Optional[Tuple[float, float]] = None,
    height_step_m: float = 0.1,
) -> Optional[dict]:
    """Locate a broadband event and measure each device's residual alignment error.

    Returns None when the window holds no clear broadband arrival, else
    {"source_xy", "source_z", "intra_spread_s", "devices": {arr_id: {"delay_s", "spread_s", "pairs", "position_sigma_s"}}}
    where delay_s > 0 means that device's samples arrive late against the current alignment.

    Some clap positions are poorly fixed by the intra pairs (e.g. along an array's axis). The
    position covariance sigma^2 (H^T H)^-1 (H: intra TDOA sensitivity to position, sigma: robust
    spread of the intra residuals) is projected onto the delay and returned as position_sigma_s,
    so an ill-placed clap reports a large uncertainty instead of a wrong correction. With
    search_radius_m <= 0 the position is taken as given exactly.

    The clap is searched in the plane z = clap_height_m, or, with clap_height_range_m, its height is
    searched too (the vertical boards see elevation): a clap made higher or lower than assumed
    would otherwise be located at a wrong place and give a wrong device delay, or be rejected.
    """
    fs = geometry.sample_rate
    c = geometry.sound_speed
    ids = [reference_id] + [a for a in blocks if a != reference_id]
    n = min(len(blocks[a]) for a in ids)
    window = np.hanning(n)[:, None]
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    in_band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])

    mics = geometry.all_mics(ids)
    owner = np.array([a for a, _, _ in mics])
    # 3D mic positions (vertical boards); the clap is searched in the plane z = clap_height_m,
    # or over clap_height_range_m
    positions = np.stack([geometry.mic_position_3d(a, ch) for a, ch, _ in mics])
    height = {"z": float(clap_height_m)}

    def lift(xy):
        xy = np.atleast_2d(xy)
        return np.column_stack([xy, np.full(len(xy), height["z"])])
    parts = []
    for arr_id in ids:
        chs = [ch for a, ch, _ in mics if a == arr_id]
        X = np.fft.rfft(blocks[arr_id][-n:, chs] * window, axis=0)
        delay = (residual_delays_s or {}).get(arr_id, 0.0)
        if delay:
            X = X * np.exp(2j * np.pi * freqs * delay)[:, None]
        parts.append(X)
    X = np.concatenate(parts, axis=1)
    A = np.where(in_band[:, None], X / (np.abs(X) + 1e-12), 0.0)

    I, J = np.triu_indices(len(mics), 1)
    n_up = n * upsample
    lags, ratios = _gcc_lags(A, I, J, n_up, int(max_lag_s * fs * upsample))
    lags /= fs * upsample  # seconds: delay of mic J relative to mic I
    intra = owner[I] == owner[J]
    if np.median(ratios[~intra]) < min_peak_ratio:
        return None

    def intra_cost(points):
        tau = np.linalg.norm(lift(points)[None, :, :] - positions[:, None, :], axis=2) / c
        err = np.abs(lags[intra][:, None] - (tau[J[intra]] - tau[I[intra]]))
        keep = int(0.8 * err.shape[0])  # trimmed mean: some pairs are hit by reflections
        return np.mean(np.sort(err, axis=0)[:keep], axis=0)

    # Coarse then fine grid around the search centre
    def grid(center_xy, radius, step):
        axis = np.arange(-radius, radius + step / 2, step)
        gx, gy = np.meshgrid(center_xy[0] + axis, center_xy[1] + axis)
        return np.stack([gx.ravel(), gy.ravel()], axis=1)

    def locate_xy():
        """Best horizontal position at the current height, and its intra cost."""
        # The intra cost can form a long narrow valley that a coarse grid samples poorly, so
        # several well separated coarse minima are refined and the best refined one is kept.
        points = grid(np.asarray(search_center, dtype=float), search_radius_m, 0.02)
        cost = intra_cost(points)
        starts = []
        for i in np.argsort(cost):
            if all(np.linalg.norm(points[i] - s) > 0.05 for s in starts):
                starts.append(points[i])
            if len(starts) == 8:
                break
        refined = []
        for start in starts:
            p = start
            for radius, step in ((0.04, 0.002), (0.004, 0.0002)):
                pts = grid(p, radius, step)
                p = pts[int(np.argmin(intra_cost(pts)))]
            refined.append(p)
        refined = np.array(refined)
        costs = intra_cost(refined)
        return refined[int(np.argmin(costs))], float(np.min(costs))

    best = np.asarray(search_center, dtype=float)
    if search_radius_m > 0.0:
        if clap_height_range_m is not None:
            # Height: coarse scan over the range, then finer around the best (xy re-fitted each time)
            lo, hi = clap_height_range_m
            candidates = np.arange(lo, hi + height_step_m / 2, height_step_m)
            for _ in range(3):
                found = []
                for z in candidates:
                    height["z"] = float(z)
                    found.append((locate_xy()[1], float(z)))
                z_best = min(found)[1]
                step = (candidates[1] - candidates[0]) if len(candidates) > 1 else height_step_m
                candidates = np.clip(z_best + np.linspace(-step, step, 9), lo, hi)
            height["z"] = z_best
        best, _ = locate_xy()
        if np.max(np.abs(best - np.asarray(search_center, dtype=float))) > search_radius_m - 0.02:
            return {"rejected": "clap too far from the marked point"}
    intra_resid = intra_cost(best[None, :])[0]

    # d tau_m / d p = unit vector from the source to the mic, over c (horizontal components)
    diff = positions - lift(best)[0]
    dist = np.linalg.norm(diff, axis=1)
    tau = dist / c
    dims = 3 if clap_height_range_m is not None else 2  # the height is unknown too when it is searched
    grad = -diff[:, :dims] / (dist[:, None] * c)
    pos_cov = None
    if search_radius_m > 0.0:
        H = grad[J[intra]] - grad[I[intra]]
        r_intra = lags[intra] - (tau[J[intra]] - tau[I[intra]])
        # GCC lags also carry a systematic error (interpolation, residual reflections) that the
        # spread between pairs does not show; lag_floor_s bounds it from below.
        sigma_lag = np.hypot(1.4826 * np.median(np.abs(r_intra - np.median(r_intra))), lag_floor_s)
        try:
            pos_cov = sigma_lag ** 2 * np.linalg.inv(H.T @ H)
        except np.linalg.LinAlgError:
            pos_cov = np.full((dims, dims), np.inf)

    devices = {}
    for arr_id in ids[1:]:
        sel = (owner[I] == reference_id) & (owner[J] == arr_id)
        resid = lags[sel] - (tau[J[sel]] - tau[I[sel]])
        delay = float(np.median(resid))
        position_sigma = 0.0
        if pos_cov is not None:
            g = np.mean(grad[J[sel]] - grad[I[sel]], axis=0)  # delay change per metre of position
            position_sigma = float(np.sqrt(max(g @ pos_cov @ g, 0.0)))
        devices[arr_id] = {
            "delay_s": delay,
            "spread_s": float(1.4826 * np.median(np.abs(resid - delay))),
            "pairs": int(sel.sum()),
            "position_sigma_s": position_sigma,
        }
    return {"source_xy": best, "source_z": height["z"], "intra_spread_s": float(intra_resid), "devices": devices}


class SyncEventDetector:
    """Watches the live stream for claps and turns clean ones into ClockSync events."""

    def __init__(
        self,
        geometry: RigGeometry,
        reference_id: str,
        search_center=None,
        search_radius_m: float = 0.3,
        window_s: float = 0.2,
        jump_db: float = 10.0,
        band_hz: Tuple[float, float] = (300.0, 8000.0),
        max_lag_s: float = 0.02,
        max_spread_s: float = 50e-6,
        event_floor_s: float = 3e-6,
        refractory_s: float = 0.5,
        outlier_sigmas: float = 5.0,
        lag_floor_s: float = 1e-6,
        clap_height_m: float = 0.0,
        clap_height_range_m: Optional[Tuple[float, float]] = None,
    ):
        from cross_array import default_calibration_point

        self.geo = geometry
        self.reference_id = reference_id
        self.search_center = (np.asarray(search_center, dtype=float) if search_center is not None
                              else default_calibration_point(geometry, reference_id))
        self.search_radius_m = search_radius_m
        self.window = int(window_s * geometry.sample_rate)
        self.jump = 10.0 ** (jump_db / 10.0)
        self.band_hz = tuple(band_hz)
        self.max_lag_s = max_lag_s
        self.max_spread_s = max_spread_s
        self.event_floor_s = event_floor_s
        self.outlier_sigmas = outlier_sigmas
        self.lag_floor_s = lag_floor_s
        self.clap_height_m = clap_height_m
        self.clap_height_range_m = tuple(clap_height_range_m) if clap_height_range_m is not None else None
        self.refractory = int(refractory_s * geometry.sample_rate)
        self.reset()

    @classmethod
    def from_config(cls, geometry: RigGeometry, reference_id: str) -> "SyncEventDetector":
        cfg = geometry.cfg.get("cross_array", {}).get("sync", {})
        center = cfg.get("search_center_xy_m")
        return cls(
            geometry,
            reference_id,
            search_center=center,
            search_radius_m=float(cfg.get("search_radius_m", 0.3)),
            window_s=float(cfg.get("event_window_s", 0.2)),
            jump_db=float(cfg.get("event_jump_db", 10.0)),
            band_hz=tuple(cfg.get("event_band_hz", (300.0, 8000.0))),
            max_lag_s=float(cfg.get("max_lag_ms", 20.0)) * 1e-3,
            max_spread_s=float(cfg.get("event_max_spread_us", 50.0)) * 1e-6,
            event_floor_s=float(cfg.get("event_floor_us", 3.0)) * 1e-6,
            outlier_sigmas=float(cfg.get("outlier_sigmas", 5.0)),
            lag_floor_s=float(cfg.get("lag_floor_us", 1.0)) * 1e-6,
            clap_height_m=float(cfg.get("clap_height_m", 0.0)),
            # optional [low, high] (m): the clap height is searched instead of assumed
            clap_height_range_m=cfg.get("clap_height_range_m"),
        )

    def reset(self):
        self._last_event = None

    def _envelope(self, x: np.ndarray, hop: int):
        """Broadband short-time energy: median power over the band, so tones do not count."""
        frame = 2 * hop
        n_frames = (len(x) - frame) // hop + 1
        if n_frames < 3:
            return None
        idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
        X = np.fft.rfft(x[idx] * np.hanning(frame)[None, :], axis=1)
        f = np.fft.rfftfreq(frame, 1.0 / self.geo.sample_rate)
        band = (f >= self.band_hz[0]) & (f <= self.band_hz[1])
        return np.median(np.abs(X[:, band]) ** 2, axis=1)

    def process(self, blocks: Dict[str, np.ndarray], residual: Dict[str, float], info: dict, sync) -> Optional[dict]:
        """Look for a clap in the aligned blocks; returns None if none, else a report.

        The clap is found in time (broadband envelope), then measured on a window centred on it,
        so the analysis window never cuts it. The device mapping is evaluated exactly at the centre
        of that sub-window (the clocks differ by tens of ppm, so the window ends do not line up).
        """
        n_ref_end = info.get("n_ref_end")
        if n_ref_end is None or len(blocks) < 2:
            return None
        fs = self.geo.sample_rate
        length = min(len(b) for b in blocks.values())
        if length < self.window + 2:
            return None
        x = blocks[self.reference_id][-length:, 0].astype(float)
        hop = max(32, int(0.0025 * fs))
        env = self._envelope(x, hop)
        if env is None:
            return None
        k = int(np.argmax(env))
        if env[k] < np.median(env) * self.jump:
            return None
        centre = k * hop + hop  # sample of the clap inside the block
        n_clap = n_ref_end - (length - 1 - centre)  # reference sample of the clap
        if self._last_event is not None and n_clap - self._last_event < self.refractory:
            return None
        half = self.window // 2
        if centre - half < 0:
            return None  # clap too old for a centred window; it was handled before or is lost
        if centre + half > length - 1:
            return None  # wait: the next frame holds the full window around the clap
        back = length - 1 - (centre + half)  # samples between the sub-window end and the block end
        sub = {a: b[-length:][length - back - self.window: length - back] for a, b in blocks.items()}
        to_centre = back + (self.window - 1) / 2.0  # from the block's last sample to the sub-window centre
        sub_ref_center = n_ref_end - to_centre
        sub_residual, mapped = {}, {}
        for arr_id in blocks:
            m = sync.map(arr_id, sub_ref_center)
            if m is None:
                return None
            mapped[arr_id] = m[0]
            dev_center = info["dev_last_sample"][arr_id] - to_centre
            sub_residual[arr_id] = (m[0] - dev_center) / fs

        self._last_event = n_clap
        event = measure_sync_event(
            sub, sub_residual, self.geo, self.reference_id, self.search_center,
            self.search_radius_m, self.band_hz, self.max_lag_s,
            lag_floor_s=self.lag_floor_s, clap_height_m=self.clap_height_m,
            clap_height_range_m=self.clap_height_range_m,
        )
        if event is None:
            return {"accepted": False, "reason": "no clear broadband arrival"}
        if "rejected" in event:
            return {"accepted": False, "reason": event["rejected"]}
        report = {"accepted": False, "source_xy": event["source_xy"], "source_z": event.get("source_z"),
                  "intra_spread_s": event["intra_spread_s"], "devices": {}}
        for arr_id, dev in event["devices"].items():
            entry = dict(dev)
            sigma = float(np.sqrt((dev["spread_s"] / np.sqrt(dev["pairs"])) ** 2
                                  + dev["position_sigma_s"] ** 2 + self.event_floor_s ** 2))
            entry["sigma_s"] = sigma
            # delay_s is the error of the current alignment; once synced it must be small
            predicted_sigma = sync.map(arr_id, sub_ref_center)[1]
            entry["prediction_error_s"] = dev["delay_s"]
            if dev["spread_s"] > self.max_spread_s:
                entry["accepted"], entry["reason"] = False, "pairs disagree"
            elif (np.isfinite(predicted_sigma) and predicted_sigma <= sync.max_uncertainty_s
                  and abs(dev["delay_s"]) > self.outlier_sigmas * np.hypot(predicted_sigma, sigma)):
                entry["accepted"], entry["reason"] = False, "inconsistent with the current sync"
            else:
                entry["accepted"] = True
                sync.add_event(arr_id, sub_ref_center, mapped[arr_id] + dev["delay_s"] * fs, sigma)
            report["devices"][arr_id] = entry
        report["accepted"] = any(d["accepted"] for d in report["devices"].values())
        if not report["accepted"]:
            report["reason"] = "; ".join(d.get("reason", "") for d in report["devices"].values())
        return report


def describe_sync(info: dict, sync, detector: "SyncEventDetector") -> str:
    """One-line sync status for the CLI and the GUI."""
    if info.get("source") == "simulation":
        return "SYNC: simulated devices (ideal)"
    sigmas = {a: s for a, s in info.get("sync_sigma_s", {}).items() if a != sync.reference_id}
    worst = max(sigmas.values()) if sigmas else np.inf
    x, y = detector.search_center
    if info.get("synced"):
        drift = "  ".join(f"drift {v:+.1f} ppm" for v in info.get("drift_ppm", {}).values() if v is not None)
        return f"SYNC OK ±{worst * 1e6:.1f} us  {drift}"
    n_events = min((len(sync.events.get(a, ())) for a in sigmas), default=0)
    need = "clap twice, a few seconds apart," if n_events == 0 else "clap again"
    return f"SYNC NEEDED: {need} at X={x:+.2f} m Y={y:+.2f} m"


def describe_event(report: dict) -> str:
    if "devices" not in report or not report["devices"]:
        return f"clap rejected: {report.get('reason', '')}"
    parts = []
    for arr_id, d in report["devices"].items():
        state = "accepted" if d["accepted"] else f"rejected ({d.get('reason', '')})"
        parts.append(f"{arr_id}: {state}, clock error {d['delay_s'] * 1e6:+.1f} us, "
                     f"pairs spread {d['spread_s'] * 1e6:.1f} us, uncertainty {d.get('sigma_s', 0) * 1e6:.1f} us")
    x, y = report["source_xy"]
    z = report.get("source_z")
    return f"clap at X={x:+.2f} Y={y:+.2f}" + (f" Z={z:+.2f}" if z is not None else "") + " m | " + " | ".join(parts)
