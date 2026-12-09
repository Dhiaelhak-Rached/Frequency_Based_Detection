#!/usr/bin/env python3
"""Narrowband SRP-PHAT Direction of Arrival (DOA) engine with frequency-gated steering.

Steers phase transforms exclusively on target frequency bins, rejecting all
out-of-band acoustic energy (speech, wind, ambient room noise). Includes circular
temporal tracking with jump detection.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

SOUND_SPEED = 343.0  # m/s


def harmonic_lines(freqs, energy, target_freq, half_width_hz, max_freq, max_harmonics, min_snr_db):
    """Yield (centre frequency, bin mask) for each harmonic that stands clear of the noise."""
    for h in range(2, max_harmonics + 1):
        fc = h * target_freq
        if fc + half_width_hz > max_freq:
            break
        offset = np.abs(freqs - fc)
        window = offset <= half_width_hz
        surround = (offset > 2.0 * half_width_hz) & (offset <= 10.0 * half_width_hz)
        if not np.any(window) or not np.any(surround):
            continue
        noise = float(np.median(energy[surround])) + 1e-30
        peak = float(energy[window].max())
        if 10.0 * np.log10(peak / noise) < min_snr_db:
            continue
        yield fc, window & (energy >= peak * 0.05)


@dataclass
class DOAResult:
    array_id: str
    local_angle_deg: Optional[float]
    global_angle_deg: Optional[float]
    prominence: float
    confidence: float
    spectrum: Optional[np.ndarray]
    error: Optional[str] = None
    stable: bool = False
    # Vertical board with known mic heights: elevation of the source seen from this array (deg, up
    # positive). With elevation_correction the angles above are the azimuth scanned under that
    # elevation, else the horizontal-model bearing, which an elevated source pulls towards the
    # face normal.
    elevation_deg: Optional[float] = None


class CircularTracker:
    """Wrap-around safe temporal smoothing using circular statistics."""

    def __init__(
        self,
        window: int = 5,
        min_prominence: float = 2.0,
        decay: float = 0.75,
        jump_deg: float = 40.0,
        min_samples: int = 2,
    ):
        self.window = window
        self.min_prominence = min_prominence
        self.decay = decay
        self.jump_deg = jump_deg
        self.min_samples = min_samples
        self.estimates = deque(maxlen=window)

    def _circular_diff(self, a_deg: float, b_deg: float) -> float:
        return abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0)

    def add(self, angle_deg: Optional[float], prominence: float):
        if angle_deg is None or prominence < self.min_prominence:
            return
        cur = self.angle
        if cur is not None and self._circular_diff(angle_deg, cur) > self.jump_deg:
            self.estimates.clear()  # Jump detected: flush stale history
        self.estimates.append(np.deg2rad(angle_deg))

    def _weighted_vector(self) -> complex:
        th = np.array(self.estimates)
        n = len(th)
        weights = self.decay ** np.arange(n - 1, -1, -1)
        z = (weights * np.exp(1j * th)).sum() / weights.sum()
        return z

    @property
    def ready(self) -> bool:
        return len(self.estimates) >= min(self.window, max(1, self.min_samples))

    @property
    def angle(self) -> Optional[float]:
        if not self.estimates:
            return None
        return float(np.rad2deg(np.angle(self._weighted_vector())) % 360.0)

    @property
    def confidence(self) -> float:
        if not self.estimates:
            return 0.0
        return float(min(abs(self._weighted_vector()), 1.0))

    def reset(self):
        self.estimates.clear()


class ArrayDOA:
    """SRP-PHAT DOA estimator for an individual array with frequency-bin gating."""

    def __init__(
        self,
        array_id: str,
        mic_positions_local: Dict[int, np.ndarray],
        orientation_deg: float,
        sample_rate: int = 44100,
        grid_deg: float = 1.0,
        freq_lo: float = 200.0,
        freq_hi: float = 16000.0,
        channel_delays: Optional[Dict[int, float]] = None,
        mount: str = "flat",
        max_harmonics: int = 8,
        harmonic_min_snr_db: float = 15.0,
        mic_heights: Optional[Dict[int, float]] = None,
        elevation_range_deg: Tuple[float, float] = (-60.0, 80.0),
        elevation_step_deg: float = 1.0,
        elevation_correction: bool = True,
    ):
        self.array_id = array_id
        self.mic_positions = mic_positions_local
        self.orientation_deg = orientation_deg
        self.sample_rate = sample_rate
        self.grid_deg = grid_deg
        self.freq_lo = freq_lo
        self.freq_hi = freq_hi
        self.mount = mount
        self.max_harmonics = max_harmonics
        self.last_votes = []
        self.harmonic_min_snr_db = harmonic_min_snr_db
        if self.mount not in ("flat", "vertical"):
            raise ValueError(f"Unsupported array mount: {self.mount!r}")

        self.channels = sorted(self.mic_positions.keys())
        positions = np.stack([self.mic_positions[ch] for ch in self.channels])
        self._positions = positions
        # A vertical board's rows sit at different heights: with those heights the elevation is
        # observable. Only height differences matter (a common delay does not change the SRP).
        self.heights = None
        self.elevation_correction = elevation_correction
        if self.mount == "vertical" and mic_heights:
            h = np.array([float(mic_heights.get(ch, 0.0)) for ch in self.channels])
            if np.ptp(h) > 1e-6:
                self.heights = h - h.mean()
                # Elevation is measured across the board plane (horizontal and vertical offsets),
                # so it aliases above c / (2 x the closest mic spacing in that plane), lower than
                # the horizontal-only bearing limit of a rotated circular board.
                plane = np.column_stack([positions, self.heights])
                gaps = np.linalg.norm(plane[:, None, :] - plane[None, :, :], axis=2)
                spacing = float(np.min(gaps[gaps > 1e-6]))
                # One beamwidth clear of the grating lobe, as for the harmonic votes of the bearing
                # (N = mics across the aperture)
                n_across = float(gaps.max()) / spacing + 1.0
                # Grating-lobe limit of the whole board plane: above it, a search over azimuth AND
                # elevation (cross-array intra maps) finds lobes as strong as the source
                self.plane_alias_freq_hz = SOUND_SPEED / (2.0 * spacing)
                self.max_elevation_freq_hz = self.plane_alias_freq_hz * (1.0 - 1.0 / n_across)
                lo_el, hi_el = elevation_range_deg
                self.elevation_step_deg = float(elevation_step_deg)
                self.elevations = np.arange(lo_el, hi_el + self.elevation_step_deg / 2, self.elevation_step_deg)
        if self.mount == "vertical":
            horizontal_positions = np.unique(np.round(positions[:, 1], decimals=9))
            if len(horizontal_positions) < 2:
                raise ValueError("A vertical array needs at least two horizontal positions")
            self.nominal_spacing_m = float(np.max(np.diff(horizontal_positions)))
            n_positions = len(horizontal_positions)
        else:
            n_positions = None
            distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
            np.fill_diagonal(distances, np.inf)
            nearest_spacings = distances.min(axis=1)
            self.nominal_spacing_m = float(np.median(nearest_spacings[np.isfinite(nearest_spacings)]))
        self.max_direction_freq_hz = SOUND_SPEED / (2.0 * self.nominal_spacing_m)
        # Just below the aliasing limit the grating lobe of an edge-on source still overlaps the
        # scan range by one beamwidth, so that source can flip to the opposite side. Harmonic
        # votes stay one beamwidth (1/N of the limit, N = horizontal positions) clear of it.
        self.max_harmonic_freq_hz = self.max_direction_freq_hz
        if n_positions is not None:
            self.max_harmonic_freq_hz *= 1.0 - 1.0 / n_positions
        if self.mount == "vertical":
            self.angles = np.arange(-90.0, 90.0 + grid_deg, grid_deg) % 360.0
        else:
            self.angles = np.arange(0, 360, grid_deg)
        self.n_angles = len(self.angles)

        self.delays = None
        if channel_delays:
            self.delays = np.array([channel_delays.get(ch, 0.0) for ch in self.channels])

        # Propagation delay of every channel for every scan angle, shape (M, T).
        # Local mic positions: pos[:, 0] = long axis / face normal, pos[:, 1] = short axis.
        ang_rad = np.deg2rad(self.angles)
        self._tau = -(
            positions[:, 0:1] * np.cos(ang_rad)[None, :]
            + positions[:, 1:2] * np.sin(ang_rad)[None, :]
        ) / SOUND_SPEED

        if self.mount == "vertical":
            self.tracker = CircularTracker(window=5, min_prominence=0.45, min_samples=3)
        else:
            self.tracker = CircularTracker(window=5, min_prominence=2.0)

    @staticmethod
    def _circular_diff(a_deg, b_deg):
        return np.abs(((np.asarray(a_deg) - b_deg + 180.0) % 360.0) - 180.0)

    def _line_power(self, X_sel: np.ndarray, f_sel: np.ndarray, energy_sel: np.ndarray, tau: np.ndarray):
        """SRP-PHAT of one spectral line for every column of tau (M, T); 1.0 = coherent plane wave."""
        if self.delays is not None:
            X_sel = X_sel * np.exp(
                +2j * np.pi * f_sel[:, None] * self.delays[None, :] / self.sample_rate
            )
        w = energy_sel / energy_sel.sum()

        # Phase Transform (PHAT): keep inter-channel phase, drop magnitude
        A = X_sel / (np.abs(X_sel) + 1e-12)
        steer = np.exp(+2j * np.pi * f_sel[:, None, None] * tau[None, :, :])  # (K, M, T)
        s = np.einsum("km,kmt->kt", A, steer)
        return (w[:, None] * (np.abs(s) ** 2)).sum(axis=0) / (len(self.channels) ** 2)

    def _locate_line(self, X_sel: np.ndarray, f_sel: np.ndarray, energy_sel: np.ndarray, tau=None):
        """Steer one spectral line: returns (pattern, peak angle, coherence, prominence).
        tau: delays (M, n_angles) of the scan, default the horizontal model (elevation 0)."""
        p = self._line_power(X_sel, f_sel, energy_sel, self._tau if tau is None else tau)

        peak_idx = int(np.argmax(p))
        # Flat grids wrap; a vertical half-plane grid must not interpolate across its endpoints.
        frac = 0.0
        can_interpolate = self.mount != "vertical" or 0 < peak_idx < self.n_angles - 1
        if can_interpolate:
            y0 = p[(peak_idx - 1) % self.n_angles]
            y1 = p[peak_idx]
            y2 = p[(peak_idx + 1) % self.n_angles]
            denom = y0 - 2 * y1 + y2
            if denom < 0:
                frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

        angle = float((self.angles[peak_idx] + frac * self.grid_deg) % 360.0)
        prominence = float((p.max() - np.median(p)) / (np.std(p) + 1e-12))
        return p, angle, float(p.max()), prominence

    def _elevation(self, X, freqs, energy, lines, weights, local_angle) -> Optional[float]:
        """Elevation (deg) of the source whose horizontal-model bearing is local_angle.

        Along its rows a vertical board measures u = sin(azimuth) cos(elevation), which is what
        the horizontal scan finds; between its rows it measures sin(elevation). So the elevation
        is scanned with u held fixed, every spectral line below the in-plane aliasing limit voting
        with its weight."""
        usable = [i for i, (fc, _) in enumerate(lines) if fc <= self.max_elevation_freq_hz]
        if not usable:
            return None
        lines, weights = [lines[i] for i in usable], np.asarray(weights)[usable]
        u = float(np.sin(np.deg2rad(local_angle)))
        el = np.deg2rad(self.elevations)
        el = el[np.abs(u) <= np.cos(el)]
        if len(el) == 0:
            return None
        cos_e = np.cos(el)
        cos_a = np.sqrt(np.clip(1.0 - (u / cos_e) ** 2, 0.0, 1.0))
        pos = self._positions
        tau = -(pos[:, 0:1] * (cos_a * cos_e)[None, :] + pos[:, 1:2] * u
                + self.heights[:, None] * np.sin(el)[None, :]) / SOUND_SPEED
        p = sum(w * self._line_power(X[mask], freqs[mask], energy[mask], tau)
                for (_, mask), w in zip(lines, weights))
        i = int(np.argmax(p))
        frac = 0.0
        if 0 < i < len(el) - 1:
            denom = p[i - 1] - 2 * p[i] + p[i + 1]
            if denom < 0:
                frac = float(np.clip(0.5 * (p[i - 1] - p[i + 1]) / denom, -0.5, 0.5))
        return float(np.rad2deg(el[i]) + frac * self.elevation_step_deg)

    def _tau_at_elevation(self, elevation_deg: float) -> np.ndarray:
        """Delays (M, n_angles) of the azimuth scan for a source seen under elevation_deg."""
        e = np.deg2rad(elevation_deg)
        a = np.deg2rad(self.angles)
        pos = self._positions
        return -(np.cos(e) * (pos[:, 0:1] * np.cos(a)[None, :] + pos[:, 1:2] * np.sin(a)[None, :])
                 + self.heights[:, None] * np.sin(e)) / SOUND_SPEED

    def _vote(self, X, freqs, energy, lines, base_freq, tau=None):
        """Locate every spectral line, then the weighted circular median of their bearings.
        Returns (mean pattern, local angle, its prominence, line angles, line weights)."""
        patterns, line_angles, weights, prominences = [], [], [], []
        for fc, mask in lines:
            p, angle, coherence, line_prominence = self._locate_line(X[mask], freqs[mask], energy[mask], tau)
            patterns.append(p)
            line_angles.append(angle)
            # Angular resolution grows with frequency; coherence scores the plane-wave fit.
            weights.append((fc / base_freq) * coherence)
            prominences.append(line_prominence)

        # Weighted circular median: the vote with the least weighted distance to all others.
        weights = np.array(weights)
        # (frequency Hz, local angle deg, weight) of every vote, kept for diagnostics
        self.last_votes = [(fc, a, float(w)) for (fc, _), a, w in zip(lines, line_angles, weights)]
        costs = [float((weights * self._circular_diff(line_angles, a)).sum()) for a in line_angles]
        best = int(np.argmin(costs))
        p = (weights[:, None] * np.stack(patterns)).sum(axis=0) / max(weights.sum(), 1e-12)
        return p, line_angles[best], prominences[best], line_angles, weights

    def _harmonic_lines(self, freqs, energy, target_freq, half_width_hz, max_freq):
        """Yield (centre frequency, bin mask) for each harmonic that stands clear of the noise."""
        return harmonic_lines(
            freqs, energy, target_freq, half_width_hz, max_freq,
            self.max_harmonics, self.harmonic_min_snr_db,
        )

    def estimate(
        self,
        block: np.ndarray,
        target_freq: Optional[float] = None,
        target_bandwidth_hz: float = 60.0,
        band: Optional[Tuple[float, float]] = None,
    ) -> DOAResult:
        """Estimate DOA. Fully controlled by GUI band [low, high] or specific target_freq.

        A steady tone near the ground or indoors is a standing-wave pattern, so the phase of
        that one frequency can point far away from the source. Reflections interfere differently
        at every frequency, so each harmonic of the detected tone that is clear of the noise and
        below the spatial-aliasing limit is located on its own, and the bearing is the weighted
        median of those votes. A tone without usable harmonics is located from its fundamental.
        """
        if target_freq is not None and target_freq > self.max_direction_freq_hz:
            self.tracker.reset()
            return DOAResult(self.array_id, None, None, 0.0, 0.0, None, "spatial_aliasing")
        if target_freq is None and band is not None and band[0] > self.max_direction_freq_hz:
            self.tracker.reset()
            return DOAResult(self.array_id, None, None, 0.0, 0.0, None, "spatial_aliasing")

        n = block.shape[0]
        # Extract only relevant channels (N, M)
        x = np.stack([block[:, ch] for ch in self.channels], axis=1)
        X = np.fft.rfft(x * np.hanning(n)[:, None], axis=0)  # (N_freq, M)
        freqs = np.fft.rfftfreq(n, 1.0 / self.sample_rate)
        energy = np.mean(np.abs(X) ** 2, axis=1)
        max_freq = min(self.max_direction_freq_hz, self.sample_rate / 2.0 - 50.0)

        # Frequency-gating: isolate target tone bins
        keep = freqs <= max_freq
        if target_freq is not None:
            keep &= np.abs(freqs - target_freq) <= target_bandwidth_hz / 2.0
        elif band is not None:
            keep &= (freqs >= band[0]) & (freqs <= band[1])
        else:
            keep &= (freqs >= self.freq_lo) & (freqs <= self.freq_hi)

        if not np.any(keep):
            return DOAResult(self.array_id, None, None, 0.0, 0.0, None)

        # Reject bins below energy floor within the target band (-13 dB from band peak)
        keep &= energy >= energy[keep].max() * 0.05
        if target_freq is not None:
            base_freq = float(target_freq)
        else:
            base_freq = float(freqs[keep][np.argmax(energy[keep])])

        lines = [(base_freq, keep)]
        if target_freq is not None:
            lines.extend(
                self._harmonic_lines(
                    freqs, energy, base_freq, target_bandwidth_hz / 2.0,
                    min(max_freq, self.max_harmonic_freq_hz),
                )
            )

        if self.heights is not None and self.elevation_correction:
            # Elevation-aware board: above the in-plane aliasing limit, an elevated source's
            # vertical phase across the board scrambles the horizontal scan too, so only the lines
            # below it are used (all of them when even the fundamental is above it)
            below = [line for line in lines if line[0] <= self.max_elevation_freq_hz]
            lines = below or lines
        p, local_angle, prominence, line_angles, weights = self._vote(X, freqs, energy, lines, base_freq)

        # Votes scattered across the scan mean the field is dominated by reflections (typical
        # for a source edge-on to the array). Without a weighted majority near the chosen
        # bearing there is no trustworthy direction: report it as unreliable and keep it out
        # of the temporal track.
        agreeing = self._circular_diff(line_angles, local_angle) <= self.tracker.jump_deg
        reliable = weights[agreeing].sum() > 0.5 * weights.sum()
        if self.mount == "vertical":
            # A vertical board scans its front half-plane only: a maximum on the scan's edge (+-90 deg)
            # is where the pattern was cut, not a peak (source edge-on, or a mirror/echo)
            edge = self._circular_diff(local_angle, self.angles[[0, -1]]).min() < 0.5 * self.grid_deg
            reliable = reliable and not edge
        if not reliable:
            return DOAResult(
                array_id=self.array_id,
                local_angle_deg=float(local_angle),
                global_angle_deg=float((local_angle + self.orientation_deg) % 360.0),
                prominence=0.0,
                confidence=0.0,
                spectrum=p,
            )

        # Vertical board with known mic heights: elevation from the height differences between
        # its rows, then the azimuth scanned again under that elevation. An elevated source makes
        # the horizontal-model bearing drift towards the face normal and lowers its contrast.
        elevation = None
        if self.heights is not None:
            elevation = self._elevation(X, freqs, energy, lines, weights, local_angle)
            if elevation is not None and self.elevation_correction:
                p, local_angle, prominence, _, _ = self._vote(
                    X, freqs, energy, lines, base_freq, self._tau_at_elevation(elevation))

        # Add to circular tracker
        self.tracker.add(local_angle, prominence)
        smooth_local = self.tracker.angle if self.tracker.ready else local_angle
        confidence = self.tracker.confidence if self.tracker.ready else 0.5
        stable = self.mount == "vertical" and self.tracker.ready and confidence >= 0.85

        # Global bearing (relative to rig nose / +Y)
        global_angle = (smooth_local + self.orientation_deg) % 360.0

        return DOAResult(
            array_id=self.array_id,
            local_angle_deg=float(smooth_local),
            global_angle_deg=float(global_angle),
            prominence=prominence,
            confidence=confidence,
            spectrum=p,
            stable=stable,
            elevation_deg=elevation,
        )

    def reset(self):
        self.tracker.reset()

    @classmethod
    def from_geometry(cls, geometry, array_id: str, **kwargs) -> "ArrayDOA":
        """Engine for one array of the rig, with its mic heights, so a vertical board also gives
        the elevation. Settings come from the optional `doa` section of rig_config.json:
        elevation_correction (default true), elevation_step_deg (1), elevation_range_deg
        (default: cross_array.elevation_range_deg, else -60..80)."""
        arr = geometry.arrays[array_id]
        cfg = geometry.cfg.get("doa", {})
        el_range = cfg.get("elevation_range_deg", geometry.cfg.get("cross_array", {}).get("elevation_range_deg", (-60.0, 80.0)))
        options = dict(
            mount=arr.mount,
            mic_heights=arr.mic_heights,
            elevation_range_deg=tuple(el_range),
            elevation_step_deg=float(cfg.get("elevation_step_deg", 1.0)),
            elevation_correction=bool(cfg.get("elevation_correction", True)),
        )
        options.update(kwargs)
        return cls(array_id, arr.local_mics, arr.orientation_deg, geometry.sample_rate, **options)
