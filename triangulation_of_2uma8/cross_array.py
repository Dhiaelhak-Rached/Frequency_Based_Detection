#!/usr/bin/env python3
"""Cross-array localisation: the UMA-8 and the UMA-16 used as one 23-microphone array.

Instead of one bearing per array followed by ray intersection, every microphone pair takes
part in a single steered-response-power (SRP-PHAT) map over candidate source positions:

  * pairs="intra": the 141 pairs inside each array (21 UMA-8 + 120 UMA-16). Needs no
    synchronisation between the two USB devices.
  * pairs="all":   all 253 pairs, adding the 112 UMA-8 <-> UMA-16 pairs whose 36.5 cm baseline
    sharpens bearing and range. The two devices run on different clocks, so their blocks must be
    software-synchronised: `MultiDeviceAudioManager.get_aligned_blocks` maps every device onto
    one sample clock (`clock_sync.ClockSync`), refined by acoustic sync events (a hand clap,
    `measure_sync_event`). The cross pairs are used only while that alignment is certain to the
    configured uncertainty; otherwise the frame falls back to the intra pairs.

For each candidate point the map scores how well the measured phase of every pair matches the
TDOA that point predicts (spherical wavefront, so range is observable). A narrowband TDOA is
only known modulo one period, and the cross pairs are longer than a wavelength; testing every
point of the grid resolves those wraps, which per-pair TDOA estimation cannot.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from doa_engine import ArrayDOA, harmonic_lines
from geometry import RigGeometry, vector_to_bearing
from tracking import BearingKalman


@dataclass
class CrossArrayResult:
    success: bool
    x: Optional[float]  # meters
    y: Optional[float]  # meters
    range_m: Optional[float]  # distance from rig origin (m)
    bearing_deg: Optional[float]  # global bearing from rig origin (deg)
    range_interval_m: Optional[Tuple[float, float]]  # ranges scoring almost as well as the peak
    coherence: float  # map peak: 1.0 when every pair agrees perfectly
    sharpness: float  # (peak - median) / std of the map
    n_pairs: int
    pair_phase_rms_deg: Dict[str, float]  # phase residual of "intra" / "cross" pairs at the peak
    map: Optional[np.ndarray]  # coarse map: (n_bearings, n_ranges), or (n_bearings,) direction profile
    error: Optional[str] = None
    elevation_deg: Optional[float] = None
    direction_only: bool = False  # intra pairs: direction (azimuth, elevation), no range
    # Height of the source on the same reference as height_m (the ground when height_m is measured
    # from it). All pairs: from the 3D position. Intra pairs: the arrays' azimuths cross at a
    # horizontal point (or known_range_m sets its distance), and the height where every array's
    # elevation agrees is searched above it.
    z_m: Optional[float] = None
    elevation_by_array: Optional[Dict[str, float]] = None
    z_by_array: Optional[Dict[str, float]] = None  # intra pairs: the height each array alone points to
    z_source: Optional[str] = None  # "known range" or "triangulated" (intra pairs); "rays" set by the GUI
    ray_xy: Optional[Tuple[float, float]] = None  # horizontal point from the arrays' own rays (GUI)
    bearing_rate_deg_s: Optional[float] = None  # angular rate of the source (bearing tracker)
    bearing_measured_deg: Optional[float] = None  # this frame's bearing before tracking


class CrossArrayLocator:
    """Joint SRP-PHAT over every microphone pair of the rig on a polar position grid."""

    def __init__(
        self,
        geometry: RigGeometry,
        array_ids: Optional[List[str]] = None,
        pairs: str = "all",
        device_delays_s: Optional[Dict[str, float]] = None,
        sample_rate: Optional[int] = None,
        bearing_step_deg: float = 2.0,
        range_min_m: float = 0.5,
        range_max_m: float = 15.0,
        n_ranges: int = 40,
        target_bandwidth_hz: float = 60.0,
        max_harmonics: int = 8,
        harmonic_min_snr_db: float = 15.0,
        min_coherence: float = 0.3,
        range_level: float = 0.01,
        smoothing: int = 5,
        cov_average_frames: int = 1,
        cov_reset_hz: float = 20.0,
        elevation_range_deg: Tuple[float, float] = (-60.0, 80.0),
        elevation_step_deg: float = 5.0,
        joint_elevation_step_deg: float = 10.0,
        joint_n_ranges: int = 24,
        intra_n_ranges: int = 16,
        intra_range_m: Optional[Tuple[float, float]] = None,
        intra_elevation_step_deg: float = 10.0,
        jump_deg: float = 30.0,
        jump_confirm_frames: int = 3,
        z_scan_points: int = 201,
        cov_average_s: Optional[float] = None,
        track_window_s: Optional[float] = None,
        jump_confirm_s: Optional[float] = None,
        tracker: Optional[BearingKalman] = None,
        array_weighting: str = "pairs",
    ):
        if pairs not in ("intra", "all"):
            raise ValueError(f"Unsupported pair set: {pairs!r}")
        self.geo = geometry
        self.array_ids = list(geometry.arrays) if array_ids is None else list(array_ids)
        # The intra pairs work array by array: one array is enough (e.g. a lone UMA-16 on a drone).
        # The cross pairs need two.
        if len(self.array_ids) < (1 if pairs == "intra" else 2):
            raise ValueError("Cross-array mode with all pairs needs at least two arrays")
        self.pairs = pairs
        self.device_delays_s = dict(device_delays_s or {})
        self.sample_rate = sample_rate or geometry.sample_rate
        self.sound_speed = geometry.sound_speed  # from rig_config.json
        self.target_bandwidth_hz = target_bandwidth_hz
        self.max_harmonics = max_harmonics
        self.harmonic_min_snr_db = harmonic_min_snr_db
        self.min_coherence = min_coherence
        self.range_level = range_level
        # Pair covariances are averaged over frames: reflections change from one frame to the
        # next (moving people, Doppler, an unstable emitter) while the direct path does not.
        self.cov_average_frames = max(1, int(cov_average_frames))
        # The same settings in seconds of audio, so the delay does not depend on how fast this
        # PC computes a frame. When given (and the caller passes frame_time_s), they replace the
        # frame counts: covariance time constant, median track length, time a jump must last.
        self.cov_average_s = cov_average_s
        self.track_window_s = track_window_s
        self.jump_confirm_s = jump_confirm_s
        self._last_frame_time: Optional[float] = None
        self._frame_time: Optional[float] = None
        # Moving source: constant-rate Kalman filter on the bearing instead of the median track
        # (used when frames carry their audio time)
        self.tracker = tracker
        # How the arrays' maps are combined: "pairs" (by pair count: the UMA-16's 120 pairs outweigh
        # the UMA-8's 21) or "equal" (each array has the same say, so the board that is not
        # ambiguous for this direction can outvote the other board's mirror image)
        if array_weighting not in ("pairs", "equal"):
            raise ValueError(f"Unsupported array weighting: {array_weighting!r}")
        self.array_weighting = array_weighting
        self.frame_period_s: Optional[float] = None  # measured (smoothed) time between frames
        self.cov_reset_hz = cov_reset_hz
        self._cov_state: Dict = {}  # harmonic number -> averaged covariance, "freq" -> its tone
        self._height_state: Dict[tuple, Dict] = {}  # same, for height_above, per set of arrays

        mics = geometry.all_mics(self.array_ids)
        self.mic_array = np.array([arr_id for arr_id, _, _ in mics])
        self.mic_channels = [ch for _, ch, _ in mics]
        self.positions = np.stack([pos for _, _, pos in mics])
        # The boards are vertical: their mics sit at different heights, and a source above or
        # below them (or the floor reflection) gives phase differences between rows that a
        # horizontal-only model misreads as a direction. Every model below is 3D.
        self.positions3 = np.stack([geometry.mic_position_3d(a, ch) for a, ch, _ in mics])
        self.n_mics = len(mics)
        self.channels = {
            arr_id: [ch for a, ch, _ in mics if a == arr_id] for arr_id in self.array_ids
        }

        same_array = self.mic_array[:, None] == self.mic_array[None, :]
        off_diagonal = ~np.eye(self.n_mics, dtype=bool)
        self.intra_mask = same_array & off_diagonal
        self.cross_mask = ~same_array
        self.pair_mask = self.intra_mask if pairs == "intra" else off_diagonal
        self.n_pairs = int(self.pair_mask.sum() // 2)

        # The cross pairs alias at every frequency used here; the intra pairs pick the right lobe.
        # So the usable band is set by each array on its own, exactly as in single-array DOA.
        engines = [
            ArrayDOA(arr_id, geometry.arrays[arr_id].local_mics, geometry.arrays[arr_id].orientation_deg,
                     self.sample_rate, mount=geometry.arrays[arr_id].mount,
                     mic_heights=geometry.arrays[arr_id].mic_heights)
            for arr_id in self.array_ids
        ]
        # A vertical board's map is searched over its own elevation too, so its grating lobes come
        # from the closest mic spacing in the board plane, not only from the horizontal projection
        # (a vertical UMA-8: ~4 kHz instead of ~10 kHz). Harmonic lines keep one beamwidth clear of
        # it, as for the bearing.
        self.max_direction_freq_hz = min(min(e.max_direction_freq_hz, getattr(e, "plane_alias_freq_hz", np.inf))
                                         for e in engines)
        self.max_harmonic_freq_hz = min(min(e.max_harmonic_freq_hz, getattr(e, "max_elevation_freq_hz", np.inf))
                                        for e in engines)

        self.bearing_step_deg = bearing_step_deg
        self.bearings = np.arange(0.0, 360.0, bearing_step_deg)
        self.elevation_range_deg = tuple(elevation_range_deg)
        lo_el, hi_el = self.elevation_range_deg
        # Intra-pair grid: horizontal position (bearing x range) and, for each array separately,
        # the elevation under which it sees that position. The per-array elevation absorbs
        # reflections that look like elevation and an unknown board up/down convention; the
        # horizontal position keeps the parallax between the arrays exact at every range.
        self.elevations = np.arange(lo_el, hi_el + elevation_step_deg / 2, elevation_step_deg)
        self.array_index = {a: np.flatnonzero(self.mic_array == a) for a in self.array_ids}
        self.array_pairs = {a: len(i) * (len(i) - 1) // 2 for a, i in self.array_index.items()}
        # Only an array whose microphones sit at different heights measures elevation. A flat board
        # gives the same intra delays for a source above or below it, so it takes no part in the
        # height z (it would otherwise mirror z through its own plane); it gives the azimuth over
        # 360 deg without the front/back mirror of a vertical board.
        self.height_arrays = [a for a, i in self.array_index.items() if np.ptp(self.positions3[i, 2]) > 1e-6]
        # The intra pairs cannot measure range through reflections, but a wrong range biases the
        # direction through the parallax between the arrays: the expected range span is a setting.
        lo_r, hi_r = intra_range_m if intra_range_m is not None else (range_min_m, range_max_m)
        self.intra_ranges = np.geomspace(lo_r, hi_r, intra_n_ranges)
        self.intra_elevations = np.arange(lo_el, hi_el + intra_elevation_step_deg / 2, intra_elevation_step_deg)
        self._tau_intra = self._intra_delays(self.bearings, self.intra_ranges, self.intra_elevations)
        # Position grid (near field, common elevation) for all pairs once synchronised
        self.ranges = np.geomspace(range_min_m, range_max_m, joint_n_ranges)
        self.joint_elevations = np.arange(lo_el, hi_el + joint_elevation_step_deg / 2, joint_elevation_step_deg)
        self._tau = self._delays(self._grid_points(self.bearings, self.joint_elevations, self.ranges))

        self.z_scan_points = max(11, int(z_scan_points))
        self.smoothing = max(1, int(smoothing))
        self.history = deque(maxlen=self.smoothing)
        self._sync_epoch = None
        # Horizontal distance to the source when it is known from elsewhere (tape, camera, GUI);
        # the intra pairs cannot measure it, so the height z is only given when this is set.
        self.known_range_m: Optional[float] = None
        # A jump of the direction is accepted only once it repeats: a single echo is ignored
        self.jump_deg = jump_deg
        self.jump_confirm_frames = max(1, int(jump_confirm_frames))
        self._pending = []

    @classmethod
    def from_config(cls, geometry: RigGeometry, pairs: Optional[str] = None, **kwargs) -> "CrossArrayLocator":
        """Locator set up from the `cross_array` section of rig_config.json."""
        cfg = geometry.cfg.get("cross_array", {})
        options = dict(
            pairs=pairs or cfg.get("pairs", "all"),
            range_min_m=float(cfg.get("range_min_m", 0.5)),
            range_max_m=float(cfg.get("range_max_m", 15.0)),
            elevation_range_deg=tuple(cfg.get("elevation_range_deg", (-60.0, 80.0))),
            elevation_step_deg=float(cfg.get("elevation_step_deg", 5.0)),
            jump_deg=float(cfg.get("jump_deg", 30.0)),
            joint_n_ranges=int(cfg.get("joint_n_ranges", 32)),
            intra_n_ranges=int(cfg.get("intra_n_ranges", 16)),
            intra_range_m=tuple(cfg["intra_range_m"]) if "intra_range_m" in cfg else None,
            intra_elevation_step_deg=float(cfg.get("intra_elevation_step_deg", 10.0)),
            jump_confirm_frames=int(cfg.get("jump_confirm_frames", 3)),
            z_scan_points=int(cfg.get("z_scan_points", 201)),
            cov_average_frames=int(cfg.get("cov_average_frames", 1)),
            cov_average_s=cfg.get("cov_average_s"),
            track_window_s=cfg.get("track_window_s"),
            jump_confirm_s=cfg.get("jump_confirm_s"),
            tracker=BearingKalman.from_config(geometry.cfg, confirm_s=cfg.get("jump_confirm_s")),
            array_weighting=cfg.get("array_weighting", "pairs"),
        )
        options.update(kwargs)  # the caller's arguments win over the config
        return cls(geometry, **options)

    @staticmethod
    def _unit(bearings_deg, elevations_deg) -> np.ndarray:
        """Unit vectors (bearing clockwise from +Y, elevation up), shape (B, E, 3)."""
        b = np.deg2rad(np.asarray(bearings_deg, dtype=float))[:, None]
        e = np.deg2rad(np.asarray(elevations_deg, dtype=float))[None, :]
        return np.stack([np.cos(e) * np.sin(b), np.cos(e) * np.cos(b), np.sin(e) + 0.0 * b], axis=-1)

    @classmethod
    def _grid_points(cls, bearings_deg, elevations_deg, ranges_m) -> np.ndarray:
        """Points r * unit(bearing, elevation), shape (B * E * R, 3)."""
        u = cls._unit(bearings_deg, elevations_deg)[:, :, None, :]
        r = np.asarray(ranges_m, dtype=float)[None, None, :, None]
        return (u * r).reshape(-1, 3)

    def _delays(self, points: np.ndarray) -> np.ndarray:
        """Propagation delay from every point to every microphone, shape (M, P)."""
        return np.linalg.norm(points[None, :, :] - self.positions3[:, None, :], axis=2) / self.sound_speed

    def _intra_delays(self, bearings_deg, ranges_m, elevations_deg) -> Dict[str, np.ndarray]:
        """Per array: delay of its mics to each horizontal point seen under each elevation,
        shape (M_array, B * R * E)."""
        b = np.deg2rad(np.asarray(bearings_deg, dtype=float))[:, None]
        r = np.asarray(ranges_m, dtype=float)[None, :]
        horiz = np.stack([r * np.sin(b), r * np.cos(b)], axis=-1)  # (B, R, 2)
        tan_e = np.tan(np.deg2rad(np.asarray(elevations_deg, dtype=float)))
        out = {}
        for a, idx in self.array_index.items():
            centre = self.positions3[idx].mean(axis=0)
            dist = np.linalg.norm(horiz - centre[:2], axis=-1)  # (B, R)
            z = centre[2] + dist[..., None] * tan_e  # (B, R, E)
            xy = np.broadcast_to(horiz[:, :, None, :], z.shape + (2,))
            pts = np.concatenate([xy, z[..., None]], axis=-1).reshape(-1, 3)
            out[a] = np.linalg.norm(pts[None, :, :] - self.positions3[idx][:, None, :], axis=2) / self.sound_speed
        return out

    def _direction_delays(self, bearings_deg, elevations_deg) -> np.ndarray:
        """Far-field delay of every mic for every direction, shape (M, B * E)."""
        u = self._unit(bearings_deg, elevations_deg).reshape(-1, 3)
        return -(self.positions3 @ u.T) / self.sound_speed

    @staticmethod
    def _srp(fc: float, cov: np.ndarray, tau: np.ndarray, n_pairs: int) -> np.ndarray:
        """Mean over pairs of Re(measured cross-phase * predicted conjugate), 1.0 = coherent."""
        steer = np.exp(2j * np.pi * fc * tau)
        return np.real(np.sum(steer * (cov @ steer.conj()), axis=0)) / (2.0 * n_pairs)

    def _spectra(self, blocks: Dict[str, np.ndarray], residual_delays_s: Optional[Dict[str, float]]):
        """Windowed spectra of all microphones, each device's delay compensated, shape (F, M)."""
        n = min(len(blocks[arr_id]) for arr_id in self.array_ids)
        window = np.hanning(n)[:, None]
        freqs = np.fft.rfftfreq(n, 1.0 / self.sample_rate)
        parts = []
        for arr_id in self.array_ids:
            x = blocks[arr_id][-n:, self.channels[arr_id]]
            X = np.fft.rfft(x * window, axis=0)
            delay = self.device_delays_s.get(arr_id, 0.0)
            if residual_delays_s:
                delay += residual_delays_s.get(arr_id, 0.0)
            if delay:
                X = X * np.exp(2j * np.pi * freqs * delay)[:, None]
            parts.append(X)
        return freqs, np.concatenate(parts, axis=1)

    def _fail(self, error: Optional[str], coherence=0.0, sharpness=0.0, grid_map=None) -> CrossArrayResult:
        return CrossArrayResult(False, None, None, None, None, None, coherence, sharpness,
                                self.n_pairs, {}, grid_map, error)

    def estimate(
        self,
        blocks: Dict[str, np.ndarray],
        target_freq: Optional[float],
        residual_delays_s: Optional[Dict[str, float]] = None,
        cross_enabled: bool = True,
        sync_epoch: Optional[int] = None,
        frame_time_s: Optional[float] = None,
        track: bool = True,
    ) -> CrossArrayResult:
        """Locate the detected tone from synchronised blocks of every array.

        cross_enabled=False restricts this frame to the intra pairs (alignment not certain).
        A new sync_epoch means the device alignment was corrected: cross-pair averages restart.
        frame_time_s: time of this frame's audio (s); with it the averaging and the track follow the
        settings in seconds (cov_average_s, track_window_s, jump_confirm_s).
        track=False: the bearing tracker is left to the caller (`track_bearing`), e.g. to feed it a
        better measurement of this frame.
        """
        self._track_here = track
        alpha = self._frame_timing(frame_time_s)
        if sync_epoch != self._sync_epoch:
            self._sync_epoch = sync_epoch
            self._cov_state.clear()
        use_cross = self.pairs == "all" and cross_enabled
        active = self.pair_mask if use_cross else self.intra_mask
        n_active = int(active.sum() // 2)
        if target_freq is None:
            return self._fail("no_target")
        if target_freq > self.max_direction_freq_hz:
            self.history.clear()
            return self._fail("spatial_aliasing")
        if any(arr_id not in blocks for arr_id in self.array_ids):
            return self._fail("missing_array")

        freqs, X = self._spectra(blocks, residual_delays_s)
        lines, line_covs = self._line_covariances(freqs, X, float(target_freq), self._cov_state, alpha=alpha)
        if not lines:
            return self._fail("no_bins")
        full_cov = line_covs[0][1]
        covs = [(fc, cov * active) for fc, cov in line_covs]
        if use_cross:
            return self._locate_joint(covs, lines, full_cov, float(target_freq), n_active)
        return self._locate_direction(covs, lines, full_cov, float(target_freq), n_active)

    def track_bearing(self, bearing_deg: float, frame_time_s: float, from_grid: bool = True):
        """Feed one bearing to the tracker: (tracked bearing, rate deg/s). A bearing from this
        locator's averaged covariance describes the source as it was cov_average_s earlier on
        average; a bearing measured on this frame alone (from_grid=False) is dated at the frame."""
        t = frame_time_s - ((self.cov_average_s or 0.0) if from_grid else 0.0)
        shown, rate, _ = self.tracker.update(t, bearing_deg)
        return shown, rate

    def set_tracking(self, enabled: bool) -> bool:
        """Switch the bearing Kalman filter on or off while running. Its settings come from the
        `tracking` section of the config, whose `enabled` flag is updated; off, the direction is the
        median track with confirmed jumps. Both tracks restart from the next frame. Returns whether
        the Kalman filter is now on (False when the config has no `tracking` settings)."""
        cfg = self.geo.cfg
        if "tracking" in cfg:
            cfg["tracking"]["enabled"] = bool(enabled)
        self.tracker = BearingKalman.from_config(cfg, confirm_s=cfg.get("cross_array", {}).get("jump_confirm_s"))
        self.history.clear()
        self._pending = []
        return self.tracker is not None

    def _frame_timing(self, frame_time_s: Optional[float]) -> Optional[float]:
        """Measure the frame period; return the covariance averaging weight of this frame (None:
        use cov_average_frames) and size the median track and the jump confirmation in frames."""
        self._frame_time = frame_time_s
        if frame_time_s is None:
            return None
        dt = None if self._last_frame_time is None else frame_time_s - self._last_frame_time
        self._last_frame_time = frame_time_s
        if dt is None or dt <= 0.0:
            return None if self.cov_average_s is None else 1.0
        self.frame_period_s = dt if self.frame_period_s is None else 0.8 * self.frame_period_s + 0.2 * dt
        if self.track_window_s is not None:
            frames = max(1, int(round(self.track_window_s / self.frame_period_s)))
            if frames != self.history.maxlen:
                self.history = deque(self.history, maxlen=frames)
        if self.jump_confirm_s is not None:
            # confirming a jump takes two agreeing frames at least: one frame alone (an echo, the
            # mirror side of a board) must never replace the track
            self.jump_confirm_frames = max(2, int(round(self.jump_confirm_s / self.frame_period_s)))
        if self.cov_average_s is None:
            return None
        return 1.0 if self.cov_average_s <= 0.0 else float(1.0 - np.exp(-dt / self.cov_average_s))

    def _line_covariances(self, freqs, X, target_freq, state, average_frames=None, alpha=None):
        """Spectral lines of the tone (fundamental + clear harmonics) and one spatial covariance per
        line (PHAT-whitened, energy-weighted bins), averaged over frames per harmonic number in
        `state`; a large frequency jump is a new target. Microphones of an absent array are zero
        columns of X. Returns ([(fc, bin mask)], [(fc, covariance)]), empty when no bin is usable."""
        power = np.abs(X) ** 2
        present = power.sum(axis=0) > 0
        # Per-microphone normalisation: the two devices do not share the same gain
        energy = np.mean(power[:, present] / (power[:, present].sum(axis=0, keepdims=True) + 1e-30), axis=1)

        half_width = self.target_bandwidth_hz / 2.0
        keep = (np.abs(freqs - target_freq) <= half_width) & (freqs <= self.max_direction_freq_hz)
        if not np.any(keep):
            return [], []
        keep &= energy >= energy[keep].max() * 0.05
        lines = [(target_freq, keep)]
        lines.extend(harmonic_lines(
            freqs, energy, target_freq, half_width, self.max_harmonic_freq_hz,
            self.max_harmonics, self.harmonic_min_snr_db,
        ))

        if state.get("freq") is not None and abs(target_freq - state["freq"]) > self.cov_reset_hz:
            state.clear()
        state["freq"] = target_freq
        if alpha is None:
            alpha = 1.0 / max(1, int(average_frames or self.cov_average_frames))
        covs = []
        for fc, mask in lines:
            A = X[mask] / (np.abs(X[mask]) + 1e-12)
            w = energy[mask] / energy[mask].sum()
            cov = (A * w[:, None]).T @ A.conj()
            h = int(round(fc / target_freq))
            prev = state.get(h)
            if prev is not None and prev.shape == cov.shape:
                cov = (1.0 - alpha) * prev + alpha * cov
            state[h] = cov
            covs.append((fc, cov))
        return lines, covs

    def height_above(self, blocks: Dict[str, np.ndarray], target_freq: Optional[float], xy,
                     average_frames: Optional[int] = None) -> Optional[dict]:
        """Height of the source above a horizontal point found elsewhere (the dual-mode ray crossing,
        or a single array's azimuth at a known distance), from the elevation the arrays in `blocks`
        measure with their own (intra) pairs. Each device is used on its own clock, so no
        synchronisation is needed. The covariances are averaged over `average_frames` frames
        (default: cov_average_frames). Returns {"z": height where the arrays agree, "z_by_array",
        "elevation_by_array"} (same height reference as height_m), or None."""
        arrays = [a for a in self.array_ids if a in blocks]
        if (target_freq is None or not any(a in self.height_arrays for a in arrays)
                or target_freq > self.max_direction_freq_hz):
            return None
        n = min(len(blocks[a]) for a in arrays)
        freqs = np.fft.rfftfreq(n, 1.0 / self.sample_rate)
        X = np.zeros((len(freqs), self.n_mics), dtype=complex)
        window = np.hanning(n)[:, None]
        for a in arrays:
            X[:, self.array_index[a]] = np.fft.rfft(blocks[a][-n:, self.channels[a]] * window, axis=0)
        state = self._height_state.setdefault(tuple(arrays), {})
        lines, covs = self._line_covariances(freqs, X, float(target_freq), state, average_frames)
        if not lines:
            return None
        # Angular resolution grows with frequency, as for the harmonic votes of the bearing
        weights = np.array([fc for fc, _ in covs]) / float(target_freq)
        weights /= weights.sum()
        xy = np.asarray(xy, dtype=float)
        z, z_arr = self._height_at(covs, weights, xy, arrays)
        if z is None:
            return None
        el_arr = {}
        for a in z_arr:
            c = self.positions3[self.array_index[a]].mean(axis=0)
            el_arr[a] = float(np.rad2deg(np.arctan2(z_arr[a] - c[2], np.hypot(*(xy - c[:2])))))
        return {"z": z, "z_by_array": z_arr, "elevation_by_array": el_arr}

    def _phase_rms(self, full_cov, fc, tau_per_mic):
        steer = np.exp(2j * np.pi * fc * tau_per_mic)
        residual = np.angle(full_cov * steer[:, None] * steer[None, :].conj())
        upper = np.triu(np.ones_like(self.intra_mask), 1)
        out = {}
        for name, mask in (("intra", self.intra_mask), ("cross", self.cross_mask)):
            sel = mask & upper
            if np.any(sel):
                out[name] = float(np.rad2deg(np.sqrt(np.mean(residual[sel] ** 2))))
        return out

    @staticmethod
    def _harmonic_steering(covs, tau):
        """Steering vectors exp(2 pi i fc tau) of every line, in single precision. The lines are
        harmonics of the first one (fc = h f0), so exp(2 pi i h f0 tau) is the h-th power of the
        fundamental's: one complex exponential per point, then products, instead of one
        exponential per line (the map's main cost)."""
        f0 = covs[0][0]
        base = np.exp(1j * ((2.0 * np.pi * f0) * tau).astype(np.float32))
        current, h_current = base, 1
        for fc, _ in covs:
            h = int(round(fc / f0))
            if h < h_current or abs(fc - h * f0) > 1e-6 * fc:  # not a harmonic of f0: exact exponential
                yield np.exp((2j * np.pi * fc) * tau).astype(np.complex64)
                continue
            while h_current < h:
                current = current * base
                h_current += 1
            yield current

    def _intra_maps(self, covs, tau_intra, shape):
        """Per line: pair-weighted sum over arrays of each array's best-elevation map, (B, R);
        also the best elevation index of each array, (B, R)."""
        weight = ({a: 1.0 for a in self.array_index} if self.array_weighting == "equal" else dict(self.array_pairs))
        total = sum(weight.values())
        maps = [0.0 for _ in covs]
        best_el = [{} for _ in covs]
        for a, idx in self.array_index.items():
            for k, ((fc, cov), steer) in enumerate(zip(covs, self._harmonic_steering(covs, tau_intra[a]))):
                c = cov[np.ix_(idx, idx)].astype(np.complex64)
                m = (np.real(np.sum(steer * (c @ steer.conj()), axis=0)) / (2.0 * self.array_pairs[a])).reshape(shape)
                maps[k] = maps[k] + weight[a] * m.max(axis=2)
                best_el[k][a] = m.argmax(axis=2)
        return [m / total for m in maps], best_el

    def _height_scores(self, covs, weights, xy, zs, arrays) -> Dict[str, np.ndarray]:
        """For each array: intra-pair SRP of a source at (xy, z) for every height z in zs."""
        pts = np.column_stack([np.repeat(np.asarray(xy, dtype=float)[None], len(zs), axis=0), zs])
        out = {}
        for a in arrays:
            idx = self.array_index[a]
            tau = np.linalg.norm(pts[None, :, :] - self.positions3[idx][:, None, :], axis=2) / self.sound_speed
            out[a] = sum(w * self._srp(fc, cov[np.ix_(idx, idx)], tau, self.array_pairs[a])
                         for w, (fc, cov) in zip(weights, covs))
        return out

    def _height_at(self, covs, weights, xy, arrays=None) -> Tuple[Optional[float], Dict[str, float]]:
        """Height of the source above the horizontal point xy, from the elevation each vertical
        array measures (its microphones sit at different heights; flat arrays are left out).

        The arrays sit at different heights and distances, so they see one source under different
        elevations: the height itself is scanned (within the elevation range of the config, seen
        from every array), coarse then finer. Returns (height where all arrays agree, pair-weighted;
        {array: height that array alone points to}), or (None, {}) without a vertical array."""
        arrays = [a for a in (self.array_ids if arrays is None else arrays) if a in self.height_arrays]
        if not arrays:
            return None, {}
        lo_el, hi_el = np.deg2rad(self.elevation_range_deg)
        z_lo, z_hi = np.inf, -np.inf
        for a in arrays:
            centre = self.positions3[self.array_index[a]].mean(axis=0)
            d = max(float(np.hypot(*(np.asarray(xy) - centre[:2]))), 1e-3)
            z_lo, z_hi = min(z_lo, centre[2] + d * np.tan(lo_el)), max(z_hi, centre[2] + d * np.tan(hi_el))
        zs = np.linspace(z_lo, z_hi, self.z_scan_points)
        coarse = self._height_scores(covs, weights, xy, zs, arrays)
        coarse["all"] = sum(self.array_pairs[a] * coarse[a] for a in arrays)
        step = float(zs[1] - zs[0])
        best = {}
        for key, score in coarse.items():
            z, span = float(zs[int(np.argmax(score))]), 2.0 * step
            for _ in range(3):  # zoom: +-2 steps, 41 points, each pass 10x finer
                fine = np.linspace(z - span, z + span, 41)
                sc = self._height_scores(covs, weights, xy, fine, arrays)
                score = sum(self.array_pairs[a] * sc[a] for a in arrays) if key == "all" else sc[key]
                z, span = float(fine[int(np.argmax(score))]), span / 10.0
            best[key] = z
        return best.pop("all"), best

    def _locate_direction(self, covs, lines, full_cov, target_freq, n_active) -> CrossArrayResult:
        """Intra pairs only: horizontal position with a per-array elevation; reports the direction."""
        shape = (len(self.bearings), len(self.intra_ranges), len(self.intra_elevations))
        maps, _ = self._intra_maps(covs, self._tau_intra, shape)
        weights = np.array([max(float(m.max()), 0.0) * fc / target_freq for (fc, _), m in zip(covs, maps)])
        if weights.sum() <= 0.0:
            return self._fail("incoherent")
        weights /= weights.sum()
        grid = np.tensordot(weights, np.stack(maps), axes=1)  # (B, R)
        b_idx, r_idx = np.unravel_index(int(np.argmax(grid)), grid.shape)
        median = float(np.median(grid))
        sharpness = float((grid.max() - median) / (np.std(grid) + 1e-12))
        profile = grid.max(axis=1)

        # Refine bearing and range by successive zooms, with the finer elevation grid
        bearing, rng = float(self.bearings[b_idx]), float(self.intra_ranges[r_idx])
        span_b = self.bearing_step_deg
        span_r = 2.0 * np.log(self.intra_ranges[1] / self.intra_ranges[0])
        for _ in range(3):
            fb = bearing + np.linspace(-span_b, span_b, 11)
            fr = np.clip(rng * np.exp(np.linspace(-span_r, span_r, 7)), self.intra_ranges[0], self.intra_ranges[-1])
            tau_f = self._intra_delays(fb, fr, self.elevations)
            fmaps, _ = self._intra_maps(covs, tau_f, (len(fb), len(fr), len(self.elevations)))
            fine = np.tensordot(weights, np.stack(fmaps), axes=1)
            ib, ir = np.unravel_index(int(np.argmax(fine)), fine.shape)
            bearing, rng = float(fb[ib] % 360.0), float(fr[ir])
            span_b *= 0.3
            span_r *= 0.3
        coherence = float(fine[ib, ir])
        # Height: the horizontal point where the arrays' azimuths cross (or at the known distance),
        # then the height where their elevations agree. Each array also gives its own height and
        # elevation, so their agreement can be checked.
        d_used = self.known_range_m if self.known_range_m else rng
        xy = d_used * np.array([np.sin(np.deg2rad(bearing)), np.cos(np.deg2rad(bearing))])
        z_m, z_arr = self._height_at(covs, weights, xy)
        # A triangulated distance stuck at a limit of intra_range_m is not a distance: no height
        at_limit = not self.known_range_m and not (self.intra_ranges[0] * 1.001 < rng < self.intra_ranges[-1] * 0.999)
        centres = {a: self.positions3[idx].mean(axis=0) for a, idx in self.array_index.items()}

        def seen_from(c, z):  # elevation of the point (xy, z) seen from an array centre
            return float(np.rad2deg(np.arctan2(z - c[2], np.hypot(*(xy - c[:2])))))

        el_arr = {a: seen_from(centres[a], z) for a, z in z_arr.items()}
        elevation = (None if z_m is None else
                     float(np.rad2deg(np.arctan2(z_m - float(np.mean(self.positions3[:, 2])), d_used))))

        tau_mic = np.empty(self.n_mics)
        for a, idx in self.array_index.items():
            # A flat array has no elevation of its own: the source's, seen from it (level if unknown)
            el = el_arr.get(a, seen_from(centres[a], z_m) if z_m is not None else 0.0)
            tau_mic[idx] = self._intra_delays([bearing], [rng], [el])[a][:, 0]
        phase_rms = self._phase_rms(full_cov, lines[0][0], tau_mic)

        if coherence < self.min_coherence:
            result = self._fail("weak_peak", coherence, sharpness, profile)
            result.n_pairs = n_active
            result.pair_phase_rms_deg = phase_rms
            result.direction_only = True
            return result

        # Temporal smoothing of the direction (circular median) with jump reset
        u = np.array([np.sin(np.deg2rad(bearing)), np.cos(np.deg2rad(bearing))])
        if self.history and np.asarray(self.history[-1]).shape != u.shape:
            self.history.clear()  # the previous frames were 3D positions (all pairs)
        rate = None
        if self.tracker is not None and self._frame_time is not None:
            shown, rate = bearing % 360.0, None
            if self._track_here:
                shown, rate = self.track_bearing(bearing, self._frame_time)
        else:
            smooth = self._track(u, lambda a, b: np.dot(a, b / (np.linalg.norm(b) + 1e-12)) < np.cos(np.deg2rad(self.jump_deg)))
            shown = vector_to_bearing(smooth)

        return CrossArrayResult(
            success=True,
            x=None,
            y=None,
            range_m=d_used,  # the known distance, else the triangulated one (indicative: weak parallax, reflections)
            bearing_deg=shown,
            bearing_rate_deg_s=rate,
            bearing_measured_deg=float(bearing % 360.0),
            range_interval_m=None,
            coherence=coherence,
            sharpness=sharpness,
            n_pairs=n_active,
            pair_phase_rms_deg=phase_rms,
            map=profile,
            elevation_deg=elevation,
            direction_only=True,
            z_m=None if at_limit else z_m,
            elevation_by_array=el_arr,
            z_by_array=None if at_limit or z_m is None else z_arr,
            z_source=("no vertical array (flat boards do not measure elevation)" if z_m is None else
                      "known range" if self.known_range_m else ("range at the search limit" if at_limit else "triangulated")),
        )

    def _locate_joint(self, covs, lines, full_cov, target_freq, n_active) -> CrossArrayResult:
        """All pairs (synchronised): 3D position on a near-field grid with a common elevation."""
        maps, weights = [], []
        for fc, cov in covs:
            m = self._srp(fc, cov, self._tau, n_active)
            maps.append(m)
            weights.append(max(float(m.max()), 0.0) * fc / target_freq)
        weights = np.array(weights)
        if weights.sum() <= 0.0:
            return self._fail("incoherent")
        weights /= weights.sum()
        coarse = np.tensordot(weights, np.stack(maps), axes=1)
        shape = (len(self.bearings), len(self.joint_elevations), len(self.ranges))
        grid3 = coarse.reshape(shape)
        b_idx, e_idx, r_idx = np.unravel_index(int(np.argmax(grid3)), shape)
        median = float(np.median(coarse))
        sharpness = float((coarse.max() - median) / (np.std(coarse) + 1e-12))

        # Refine by successive zooms in bearing, elevation and range, from several well separated
        # coarse peaks: range and elevation trade off along a narrow ridge of the 3D map.
        lo_el, hi_el = self.elevation_range_deg
        starts = []
        for flat in np.argsort(coarse)[::-1]:
            ijk = np.unravel_index(int(flat), shape)
            if all(max(abs(ijk[0] - s0[0]) % shape[0], abs(ijk[1] - s0[1]), abs(ijk[2] - s0[2])) > 1 for s0 in starts):
                starts.append(ijk)
            if len(starts) == 4:
                break
        best_val, best_point, best_ijk = -np.inf, None, starts[0]
        for sb, se, sr in starts:
            bearing = float(self.bearings[sb])
            elevation = float(self.joint_elevations[se])
            rng = float(self.ranges[sr])
            span_b, span_e = self.bearing_step_deg, float(np.diff(self.joint_elevations[:2])[0])
            span_r = 3.0 * np.log(self.ranges[1] / self.ranges[0])
            for _ in range(4):
                fb = bearing + np.linspace(-span_b, span_b, 9)
                fe = np.clip(elevation + np.linspace(-span_e, span_e, 9), lo_el, hi_el)
                fr = np.clip(rng * np.exp(np.linspace(-span_r, span_r, 9)), self.ranges[0], self.ranges[-1])
                pts = self._grid_points(fb, fe, fr)
                tau_f = self._delays(pts)
                fine = sum(w * self._srp(fc, cov, tau_f, n_active) for w, (fc, cov) in zip(weights, covs))
                best = int(np.argmax(fine))
                ib, ie, ir = np.unravel_index(best, (9, 9, 9))
                bearing, elevation, rng = float(fb[ib]), float(fe[ie]), float(fr[ir])
                span_b *= 0.3
                span_e *= 0.3
                span_r *= 0.3
            if fine[best] > best_val:
                best_val, best_point, best_ijk = float(fine[best]), pts[best], (sb, se, sr)
        point = best_point
        coherence = best_val
        b_idx, e_idx, r_idx = best_ijk

        # Range interval along the peak direction
        column = grid3[b_idx, e_idx]
        level = column[r_idx] - self.range_level * (column[r_idx] - median)
        lo = hi = r_idx
        while lo > 0 and column[lo - 1] >= level:
            lo -= 1
        while hi < len(self.ranges) - 1 and column[hi + 1] >= level:
            hi += 1
        range_interval = (float(self.ranges[lo]), float(self.ranges[hi]))
        phase_rms = self._phase_rms(full_cov, lines[0][0], self._delays(point[None, :])[:, 0])
        grid_map = grid3.max(axis=1)  # (bearings, ranges) for display

        if coherence < self.min_coherence:
            result = self._fail("weak_peak", coherence, sharpness, grid_map)
            result.n_pairs = n_active
            result.pair_phase_rms_deg = phase_rms
            return result

        if self.history and np.asarray(self.history[-1]).shape != point.shape:
            self.history.clear()  # the previous frames were directions (intra pairs)
        smooth = self._track(point, lambda a, b: np.linalg.norm(a - b) > max(1.0, 0.3 * np.linalg.norm(a)))

        return CrossArrayResult(
            success=True,
            x=float(smooth[0]),
            y=float(smooth[1]),
            range_m=float(np.linalg.norm(smooth)),
            bearing_deg=vector_to_bearing(smooth[:2]),
            range_interval_m=range_interval,
            coherence=coherence,
            sharpness=sharpness,
            n_pairs=n_active,
            pair_phase_rms_deg=phase_rms,
            map=grid_map,
            elevation_deg=float(np.rad2deg(np.arctan2(smooth[2], np.linalg.norm(smooth[:2])))),
            z_m=float(smooth[2]),
        )

    def _track(self, value: np.ndarray, is_jump) -> np.ndarray:
        """Median track with confirmed jumps: a value far from the track is held back until
        jump_confirm_frames consecutive values agree with each other."""
        if self.history:
            current = np.median(np.array(self.history), axis=0)
            if is_jump(value, current):
                if self._pending and is_jump(value, np.median(np.array(self._pending), axis=0)):
                    self._pending = []
                self._pending.append(value)
                if len(self._pending) < self.jump_confirm_frames:
                    return current
                self.history.clear()
                self.history.extend(self._pending)
                self._pending = []
                return np.median(np.array(self.history), axis=0)
        self._pending = []
        self.history.append(value)
        return np.median(np.array(self.history), axis=0)

    def reset(self):
        self.history.clear()
        self._pending = []
        self._cov_state.clear()
        self._height_state.clear()
        if self.tracker is not None:
            self.tracker.reset()


def default_calibration_point(geometry: RigGeometry, reference_id: str = "front", distance_m: float = 1.0) -> np.ndarray:
    """A point on the perpendicular bisector of the two array centres, on the forward side.

    There the geometric TDOA between the arrays is zero whatever the distance, so an error in
    placing the source along that line does not bias the measured device latency.
    """
    other = next(arr_id for arr_id in geometry.arrays if arr_id != reference_id)
    a = geometry.arrays[reference_id].center
    b = geometry.arrays[other].center
    baseline = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-baseline[1], baseline[0]])
    if normal[1] < 0:
        normal = -normal
    return (a + b) / 2.0 + distance_m * normal
