#!/usr/bin/env python3
"""Acoustic calibration of the rig geometry from broadband events (hand claps).

Every clap is heard by every microphone. GCC-PHAT gives the delay of every microphone pair:
  * pairs inside one array share a clock: their delay depends on the geometry only;
  * pairs across two USB devices also contain the offset and drift between the device clocks.

The clap positions do not need to be known. They are estimated together with
  * the pose of every array relative to the reference array (the first array of
    rig_config.json, which defines the frame): horizontal position, height and yaw, plus the
    in-plane roll of a vertical round UMA-8;
  * a linear clock model per device (offset + drift);
by robust least squares over all pairs of all claps. A clock offset is the same in every
direction, while a position error changes the delays differently for each clap direction, so
the two separate when the claps surround the rig. Heights only become observable when the claps
are made at several heights.

Everything about the rig comes from rig_config.json, through RigGeometry, so candidate
geometries use exactly the conventions of the tracker. Procedure settings come from
DEFAULT_SETTINGS, then the optional "geometry_calibration" section of rig_config.json, then
command-line overrides.
"""

import copy
import json
import shutil
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.signal.windows import tukey
from scipy.sparse import coo_matrix

from geometry import RigGeometry, bearing_to_vector
from sync_events import _gcc_lags

DEFAULT_SETTINGS = {
    # --- Procedure: where to clap ---
    "distance_m": 1.5,  # horizontal distance of the clap points from the centre of the rig
    "height_offsets_m": [-0.5, 0.0, 0.7],  # hand height relative to the reference array's centre
    "min_clap_height_m": 0.25,  # clap heights are kept within these limits above the ground
    "max_clap_height_m": 1.9,
    "crouch_below_m": 0.75,  # posture shown to the operator: crouch below, arms raised above
    "raise_above_m": 1.5,
    "edge_deg": 45.0,  # how far the plan extends beyond the outermost array normals
    "claps_per_step": 3,
    "move_s": 6.0,  # time given to walk to the next position (claps are ignored meanwhile)
    "max_offset_deg": 25.0,  # a clap whose direction (seen from the rig) is farther than this from the asked point is refused
    # --- Clap detection on the live stream ---
    "block_s": 0.1,  # audio callback block
    "hop_ms": 1.0,  # envelope resolution
    "band_hz": [300.0, 8000.0],  # default: cross_array.sync.event_band_hz
    "jump_db": 10.0,  # default: cross_array.sync.event_jump_db
    "onset_db": 10.0,  # onset = first frame within this many dB of the clap's peak frame
    "refractory_s": 0.6,  # echoes after a clap are not new claps
    "search_ms": 50.0,  # coarse (timestamp) alignment uncertainty between devices
    "search_wide_ms": 600.0,  # second search when a device lost samples (keep below the clap interval)
    "store_pre_ms": 30.0,  # audio kept before / after each onset (saved in the session)
    "store_post_ms": 90.0,
    # --- Delay measurement ---
    "analysis_pre_ms": 5.0,  # GCC window around the onset: direct sound + early part
    "analysis_post_ms": 20.0,
    "upsample": 8,
    "max_cross_lag_ms": 8.0,  # onset mismatch between devices + longest cross-device path difference
    "min_peak_ratio": 6.0,  # median GCC peak ratio for an array to count as having heard the clap
    "min_pair_ratio": 4.0,  # pairs below this ratio are not used
    "clip_level": 0.99,
    "max_event_rms_us": 30.0,  # a clap whose delays disagree more than this is refused
    "ambiguity_ratio": 2.0,  # solutions fitting within this factor of the best are ambiguous: keep the one nearest the asked point
    "locate_ranges_m": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0],  # coarse search for an unprompted clap
    "locate_height_offsets_m": [-0.8, -0.4, 0.0, 0.4, 0.8, 1.2],
    # --- Fit ---
    "fit": ["position", "height", "orientation", "roll"],  # + "sound_speed" if wanted
    "fit_scale_us": 10.0,  # robust loss scale
    "outlier_factor": 3.0,  # claps whose residual exceeds this x the median are dropped
    "max_clock_jump_us": 2000.0,  # a larger jump of a device clock between claps means lost samples
    "max_nfev": 200,
    "max_passes": 4,
    "min_events": 6,
    # --- Two identical boards (same USB name): which is which is found from the claps ---
    "order_min_share": 0.9,  # part of the deciding claps that must agree before anything is saved
}

FIT_GROUPS = ("position", "height", "orientation", "roll", "sound_speed")


def settings_from_config(cfg: dict, overrides: Optional[dict] = None) -> dict:
    s = copy.deepcopy(DEFAULT_SETTINGS)
    sync = cfg.get("cross_array", {}).get("sync", {})
    if "event_band_hz" in sync:
        s["band_hz"] = [float(v) for v in sync["event_band_hz"]]
    if "event_jump_db" in sync:
        s["jump_db"] = float(sync["event_jump_db"])
    s.update(cfg.get("geometry_calibration", {}))
    for key, value in (overrides or {}).items():
        if value is not None:
            s[key] = value
    unknown = [g for g in s["fit"] if g not in FIT_GROUPS]
    if unknown:
        raise ValueError(f"unknown fit group(s) {unknown}; choose among {FIT_GROUPS}")
    return s


def ms_to_samples(ms: float, fs: float) -> int:
    return int(round(ms * 1e-3 * fs))


# ---------------------------------------------------------------------------------------------
# Plan: where to clap
# ---------------------------------------------------------------------------------------------
@dataclass
class Step:
    index: int
    position: np.ndarray  # (x, y, z) in the rig frame; z on the same reference as height_m
    bearing_deg: float
    where: str  # direction, in words
    height_text: str
    distance_to_nearest_m: float
    nearest_array: str


def rig_centre(geo: RigGeometry) -> np.ndarray:
    return np.mean([arr.center for arr in geo.arrays.values()], axis=0)


def mean_mic_height(geo: RigGeometry) -> float:
    return float(np.mean([h for arr in geo.arrays.values() for h in arr.mic_heights.values()] or [0.0]))


def plan_directions(geo: RigGeometry, edge_deg: float) -> List[Tuple[float, str]]:
    """Bearings that surround the arrays' acoustic faces: each face normal, the bisectors
    between neighbouring normals, and edge_deg beyond the two outermost normals."""
    normals = sorted((arr.orientation_deg % 360.0, arr.name) for arr in geo.arrays.values())
    n = len(normals)
    gaps = [((normals[(i + 1) % n][0] - normals[i][0]) % 360.0) or 360.0 for i in range(n)]
    i_gap = int(np.argmax(gaps))  # the sector covered by the faces is the complement of the widest gap
    order = normals[i_gap + 1:] + normals[:i_gap + 1]
    dirs = [(order[0][0] - edge_deg, f"devant {order[0][1]}, décalé de {edge_deg:.0f}°")]
    for k, (bearing, name) in enumerate(order):
        dirs.append((bearing, f"face à {name}"))
        if k + 1 < len(order):
            nxt_bearing, nxt_name = order[k + 1]
            dirs.append((bearing + ((nxt_bearing - bearing) % 360.0) / 2.0, f"entre {name} et {nxt_name}"))
    dirs.append((order[-1][0] + edge_deg, f"devant {order[-1][1]}, décalé de {edge_deg:.0f}°"))
    out = []
    for bearing, text in dirs:
        bearing %= 360.0
        if all(abs((bearing - b + 180.0) % 360.0 - 180.0) > 5.0 for b, _ in out):
            out.append((bearing, text))
    return out


def reference_height(geo: RigGeometry) -> float:
    """Height of the reference array's centre: the one measured by hand, which frames the plan."""
    arr = next(iter(geo.arrays.values()))
    return float(np.mean(list(arr.mic_heights.values()) or [0.0]))


def heights_are_absolute(geo: RigGeometry) -> bool:
    """True when height_m is measured from the ground (so clap heights can be given from the ground)."""
    return any("height_m" in a for a in geo.cfg.get("arrays", {}).values()) and reference_height(geo) > 0.2


def posture(z: float, offset: float, absolute: bool, settings: dict) -> str:
    """'crouch', 'stand' or 'raised' for a clap at height z (offset: relative to the reference array)."""
    if absolute:
        if z < float(settings["crouch_below_m"]):
            return "crouch"
        return "raised" if z > float(settings["raise_above_m"]) else "stand"
    return "crouch" if offset < -0.15 else "raised" if offset > 0.15 else "stand"


POSTURE_TEXT = {"crouch": "ACCROUPISSEZ-VOUS", "stand": "DEBOUT, mains devant vous", "raised": "BRAS LEVÉS"}


def height_text(z: float, offset: float, absolute: bool, settings: dict) -> str:
    where = "à la hauteur des cartes" if abs(offset) <= 0.05 else f"{offset:+.2f} m par rapport aux cartes"
    text = POSTURE_TEXT[posture(z, offset, absolute, settings)]
    return f"{text} : mains à ~{z:.2f} m du sol ({where})" if absolute else f"{text} : mains {where}"


def make_plan(geo: RigGeometry, settings: dict) -> List[Step]:
    """Clap positions. Heights are the outer loop and the direction order alternates, so every
    direction is visited at several times of the session: a slow clock change then cannot
    masquerade as a direction-dependent (geometric) delay."""
    centre = rig_centre(geo)
    base_h = reference_height(geo)
    absolute = heights_are_absolute(geo)
    dirs = plan_directions(geo, float(settings["edge_deg"]))
    steps = []
    for h_idx, offset in enumerate(settings["height_offsets_m"]):
        seq = dirs if h_idx % 2 == 0 else dirs[::-1]
        for bearing, text in seq:
            xy = centre + float(settings["distance_m"]) * bearing_to_vector(bearing)
            z = base_h + float(offset)
            if absolute:
                z = min(max(z, float(settings["min_clap_height_m"])), float(settings["max_clap_height_m"]))
            dists = {arr.name: float(np.linalg.norm(xy - arr.center)) for arr in geo.arrays.values()}
            nearest = min(dists, key=dists.get)
            steps.append(Step(
                index=len(steps),
                position=np.array([xy[0], xy[1], z]),
                bearing_deg=bearing,
                where=f"{text} (direction {bearing:.0f}°)",
                height_text=height_text(z, z - base_h, absolute, settings),
                distance_to_nearest_m=dists[nearest],
                nearest_array=nearest,
            ))
    return steps


# ---------------------------------------------------------------------------------------------
# Microphone layout shared by measurement and fit
# ---------------------------------------------------------------------------------------------
class MicLayout:
    """Every active microphone of the selected arrays, reference array first, and all pairs."""

    def __init__(self, geo: RigGeometry, ids: Optional[List[str]] = None):
        self.ids = list(ids or geo.arrays)
        self.mics = [(a, ch) for a, ch, _ in geo.all_mics(self.ids)]
        self.owner = np.array([self.ids.index(a) for a, _ in self.mics])
        self.channels = {a: [ch for aa, ch in self.mics if aa == a] for a in self.ids}
        self.I, self.J = np.triu_indices(len(self.mics), 1)
        self.intra = self.owner[self.I] == self.owner[self.J]
        P = self.positions(geo)
        self.max_intra_m = max(
            float(np.max(np.linalg.norm(P[self.owner == k][:, None] - P[self.owner == k][None], axis=2)))
            for k in range(len(self.ids))
        )

    def positions(self, geo: RigGeometry) -> np.ndarray:
        return np.stack([geo.mic_position_3d(a, ch) for a, ch in self.mics])

    def describe(self) -> list:
        return [[a, int(ch)] for a, ch in self.mics]


# ---------------------------------------------------------------------------------------------
# Events: detection on the live stream
# ---------------------------------------------------------------------------------------------
@dataclass
class ClapEvent:
    n_ref: int  # reference-device sample index of the onset
    starts: Dict[str, int]  # device sample index of each stored window's first sample
    windows: Dict[str, np.ndarray]  # (samples, device channels) float32
    onset_offset: int  # samples from a window start to its onset
    wall_time: float
    step: Optional[int] = None
    prompt: Optional[np.ndarray] = None
    heard_at: Optional[float] = None  # time.monotonic() when the onset was first seen (assigns the clap to a step)


def band_envelope(x: np.ndarray, hop: int, fs: float, band) -> np.ndarray:
    """Short-time broadband energy (one value per hop): median power over the band, so a
    steady tone does not count, averaged over the channels."""
    frame = 2 * hop
    n_frames = (len(x) - frame) // hop + 1
    if n_frames < 1:
        return np.zeros(0)
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    X = np.fft.rfft(x[idx] * np.hanning(frame)[None, :, None], axis=1)
    f = np.fft.rfftfreq(frame, 1.0 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    return np.median(np.mean(np.abs(X[:, sel, :]) ** 2, axis=2), axis=1)


class ClapDetector:
    """Finds claps on the reference device and cuts the matching window on every device.

    The other devices' windows are located with the coarse timestamp mapping of
    `MultiDeviceAudioManager.clock_sync` (millisecond level), then on their own onset. The exact
    offset and drift between the clocks are fitted later, together with the geometry.
    """

    def __init__(self, mgr, geo: RigGeometry, settings: dict, ids: Optional[List[str]] = None):
        self.mgr, self.geo, self.s = mgr, geo, settings
        self.ids = list(ids or [a for a in geo.arrays if a in mgr.enabled_arrays])
        self.ref = self.ids[0]
        fs = self.fs = geo.sample_rate
        self.hop = max(8, ms_to_samples(settings["hop_ms"], fs))
        self.band = settings["band_hz"]
        self.jump = 10.0 ** (float(settings["jump_db"]) / 10.0)
        self.onset_drop = 10.0 ** (-float(settings["onset_db"]) / 10.0)
        self.pre = ms_to_samples(settings["store_pre_ms"], fs)
        self.post = ms_to_samples(settings["store_post_ms"], fs)
        self.search = ms_to_samples(settings["search_ms"], fs)
        self.search_wide = max(self.search, ms_to_samples(settings["search_wide_ms"], fs))
        self.refractory = int(float(settings["refractory_s"]) * fs)
        self.channels = {a: sorted(geo.arrays[a].mic_positions) for a in self.ids}
        self.floor = deque(maxlen=max(10, int(2.0 * fs / self.hop)))
        self.min_floor = max(5, int(0.3 * fs / self.hop))
        self.scan = None
        self.last_onset = -np.inf
        self.pending: List[dict] = []

    # Ring access (caller holds mgr.lock) -------------------------------------------------------
    def _segment(self, arr_id: str, start: int, stop: int) -> Optional[np.ndarray]:
        ring = self.mgr.rings.get(arr_id)
        count = self.mgr.ring_count.get(arr_id, 0)
        if ring is None or start < max(0, count - len(ring)) or stop > count or stop <= start:
            return None
        return ring[np.arange(start, stop) % len(ring)].copy()

    def ready(self) -> bool:
        """Audio flows on every device and the coarse clock mapping exists."""
        with self.mgr.lock:
            if any(self.mgr.ring_count.get(a, 0) < self.fs * 0.5 for a in self.ids):
                return False
            n = self.mgr.ring_count[self.ref] - 1
            return all(self.mgr.clock_sync.map(a, n) is not None for a in self.ids)

    def levels(self, seconds: float = 0.1) -> Dict[str, Optional[float]]:
        """Loudest channel RMS of each device over the last `seconds`, in dBFS."""
        out = {}
        with self.mgr.lock:
            for a in self.ids:
                count = self.mgr.ring_count.get(a, 0)
                seg = self._segment(a, count - int(seconds * self.fs), count)
                if seg is None:
                    out[a] = None
                    continue
                rms = np.sqrt(np.mean(seg[:, self.channels[a]].astype(float) ** 2, axis=0))
                out[a] = float(20.0 * np.log10(np.max(rms) + 1e-12))
        return out

    def _onset(self, x: np.ndarray) -> Optional[int]:
        """Start of the contiguous run of frames within onset_db of the loudest frame, or None if
        the loudest frame does not stand out from the segment's own noise."""
        env = band_envelope(x, self.hop, self.fs, self.band)
        if len(env) < 3:
            return None
        k = int(np.argmax(env))
        if env[k] < np.median(env) * self.jump:
            return None
        threshold = env[k] * self.onset_drop
        while k > 0 and env[k - 1] >= threshold:
            k -= 1
        return k * self.hop

    def poll(self) -> List[Tuple[str, object]]:
        """Scan new audio. Returns [("event", ClapEvent) | ("missed", reason)]."""
        out = []
        with self.mgr.lock:
            if any(a not in self.mgr.ring_count for a in self.ids):
                return out
            count = self.mgr.ring_count[self.ref]
            ring_len = len(self.mgr.rings[self.ref])
            if self.scan is None:
                self.scan = max(0, count - int(0.5 * self.fs))
            start = max(self.scan, count - ring_len + 1)
            x = self._segment(self.ref, start, count)
        if x is not None:
            env = band_envelope(x[:, self.channels[self.ref]].astype(float), self.hop, self.fs, self.band)
            for i, e in enumerate(env):
                pos = start + i * self.hop
                floor = np.median(self.floor) if len(self.floor) >= self.min_floor else None
                if floor is not None and e > floor * self.jump and pos - self.last_onset > self.refractory:
                    self.pending.append({"n": pos, "t": time.monotonic()})
                    self.last_onset = pos
                elif pos - self.last_onset > self.refractory:
                    self.floor.append(e)  # the clap and its echoes stay out of the noise floor
            self.scan = start + len(env) * self.hop
        for p in list(self.pending):
            result = self._extract(p["n"])
            if isinstance(result, tuple) and result[0] == "event":
                result[1].heard_at = p["t"]
            if result == "wait":
                if time.monotonic() - p["t"] > 3.0:
                    self.pending.remove(p)
                    out.append(("missed", "audio incomplet sur une des cartes (vérifiez les câbles USB)"))
                continue
            self.pending.remove(p)
            out.append(result)
        return out

    def _extract(self, n_det: int):
        fs = self.fs
        look_back, look_ahead = ms_to_samples(20.0, fs), ms_to_samples(40.0, fs)
        segs = {}
        with self.mgr.lock:
            if self.mgr.ring_count[self.ref] < n_det + look_ahead + self.post:
                return "wait"
            segs[self.ref] = (n_det - look_back, self._segment(self.ref, n_det - look_back, n_det + look_ahead))
            for a in self.ids[1:]:
                mapped = self.mgr.clock_sync.map(a, n_det)
                if mapped is None:
                    return "wait"
                m = int(round(mapped[0]))
                if self.mgr.ring_count.get(a, 0) < m + self.search_wide + look_ahead + self.post:
                    return "wait"
                # Narrow search first; the wide one catches a device that lost samples, whose
                # timestamp mapping is then off by up to a block or two.
                segs[a] = [(m - r, self._segment(a, m - r, m + r + look_ahead)) for r in (self.search, self.search_wide)]
        segs[self.ref] = [segs[self.ref]]
        onsets = {}
        for a, tries in segs.items():
            for s0, seg in tries:
                if seg is None:
                    return ("missed", "audio déjà écrasé (traitement trop lent)")
                k = self._onset(seg[:, self.channels[a]].astype(float))
                if k is not None:
                    onsets[a] = s0 + k
                    break
            else:
                return ("missed", f"{self.geo.arrays[a].name} n'a pas entendu le clap")
        windows, starts = {}, {}
        with self.mgr.lock:
            for a, onset in onsets.items():
                w = self._segment(a, onset - self.pre, onset + self.post)
                if w is None:
                    return "wait"
                windows[a], starts[a] = w, onset - self.pre
        return ("event", ClapEvent(n_ref=int(onsets[self.ref]), starts=starts, windows=windows,
                                   onset_offset=self.pre, wall_time=time.time()))


# ---------------------------------------------------------------------------------------------
# Delay measurement and single-clap localisation
# ---------------------------------------------------------------------------------------------
@dataclass
class EventMeasurement:
    obs: np.ndarray  # per pair, samples: arrival at mic J minus arrival at mic I, each on its device counter
    ratio: np.ndarray  # GCC peak ratio per pair
    n_ref: float
    heard: Dict[str, float]  # median intra-pair peak ratio of each array
    cross_ratio: float
    clipped: List[str]
    position: Optional[np.ndarray] = None  # located from the intra pairs (no clock involved)
    rms_us: float = np.inf
    step: Optional[int] = None
    prompt: Optional[np.ndarray] = None


def measure_event(event: ClapEvent, layout: MicLayout, geo: RigGeometry, settings: dict) -> EventMeasurement:
    fs, c = geo.sample_rate, geo.sound_speed
    pre = ms_to_samples(settings["analysis_pre_ms"], fs)
    n = pre + ms_to_samples(settings["analysis_post_ms"], fs)
    s0 = max(0, event.onset_offset - pre)
    blocks, starts, clipped = [], np.zeros(len(layout.ids)), []
    for k, a in enumerate(layout.ids):
        w = event.windows[a][:, layout.channels[a]].astype(float)
        if len(w) < s0 + n:
            raise ValueError("stored window shorter than the analysis window")
        if np.max(np.abs(w)) >= float(settings["clip_level"]):
            clipped.append(a)
        blocks.append(w[s0:s0 + n])
        starts[k] = event.starts[a] + s0
    x = np.concatenate(blocks, axis=1) * tukey(n, 0.25)[:, None]
    X = np.fft.rfft(x, axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    band = (freqs >= settings["band_hz"][0]) & (freqs <= settings["band_hz"][1])
    A = np.where(band[:, None], X / (np.abs(X) + 1e-12), 0.0)

    up = int(settings["upsample"])
    n_up = n * up
    I, J, intra = layout.I, layout.J, layout.intra
    lags, ratios = np.zeros(len(I)), np.zeros(len(I))
    max_intra = min(int(np.ceil(layout.max_intra_m / c * fs * up)) + 2 * up, n_up // 2 - 1)
    lags[intra], ratios[intra] = _gcc_lags(A, I[intra], J[intra], n_up, max_intra)
    if np.any(~intra):
        max_cross = min(int(float(settings["max_cross_lag_ms"]) * 1e-3 * fs * up), n_up // 2 - 1)
        lags[~intra], ratios[~intra] = _gcc_lags(A, I[~intra], J[~intra], n_up, max_cross)
    obs = lags / up + (starts[layout.owner[J]] - starts[layout.owner[I]])
    heard = {a: float(np.median(ratios[intra & (layout.owner[I] == k)])) for k, a in enumerate(layout.ids)}
    cross_ratio = float(np.median(ratios[~intra])) if np.any(~intra) else np.inf
    return EventMeasurement(obs=obs, ratio=ratios, n_ref=float(event.n_ref), heard=heard,
                            cross_ratio=cross_ratio, clipped=clipped, step=event.step, prompt=event.prompt)


def identical_pair(geo: RigGeometry) -> Optional[Tuple[str, str]]:
    """The two boards that nothing tells apart (same type, USB port not recorded for both), or None."""
    ids = list(geo.arrays)
    cfgs = geo.cfg.get("arrays", {})
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if (geo.arrays[a].array_type == geo.arrays[b].array_type
                    and not (cfgs.get(a, {}).get("usb_port") and cfgs.get(b, {}).get("usb_port"))):
                return a, b
    return None


def swap_event(event: ClapEvent, pair: Tuple[str, str], ref_id: str) -> ClapEvent:
    """The same clap with the recordings of the two boards exchanged."""
    other = {pair[0]: pair[1], pair[1]: pair[0]}
    starts = {a: event.starts[other.get(a, a)] for a in event.starts}
    windows = {a: event.windows[other.get(a, a)] for a in event.windows}
    return replace(event, starts=starts, windows=windows, n_ref=int(starts[ref_id] + event.onset_offset))


class BoardOrder:
    """Which of two identical boards is which, decided by the claps.

    Every clap is made at a known place. It is located with the boards as the system opened them and
    with the two exchanged: in the wrong order the boards point elsewhere, so the clap is refused.
    Neither the quality of the delays nor the coherence tells the two orders apart; the place does. A
    clap accepted in exactly one order is a vote for it.
    """

    def __init__(self, pair: Tuple[str, str], min_votes: int, min_share: float):
        self.pair, self.min_votes, self.min_share = pair, int(min_votes), float(min_share)
        self.votes = {False: 0, True: 0}  # False: as opened, True: exchanged

    def vote(self, accepted: Dict[bool, bool], weight: int = 1) -> None:
        chosen = [k for k, ok in accepted.items() if ok]
        if len(chosen) == 1:
            self.votes[chosen[0]] += weight

    @property
    def swapped(self) -> bool:
        return self.votes[True] > self.votes[False]

    @property
    def decided(self) -> bool:
        total = sum(self.votes.values())
        return total >= self.min_votes and max(self.votes.values()) >= self.min_share * total


def robust_sigma(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) else np.inf


def search_grid(geo: RigGeometry, settings: dict) -> np.ndarray:
    """Coarse candidate source positions around the rig (polar grid, several heights)."""
    centre, base_h = rig_centre(geo), mean_mic_height(geo)
    return np.array([[*(centre + r * bearing_to_vector(b)), base_h + dz]
                     for b in np.arange(0.0, 360.0, 15.0) for r in settings["locate_ranges_m"]
                     for dz in settings["locate_height_offsets_m"]])


def _position_candidates(obs, I, J, clk_pair, positions, fs, c, grid, forced, f_scale, n_best=4):
    """Local minima of the robust delay misfit: refined from the given points and from the best
    distinct grid points. clk_pair is the known clock term of each pair (samples).
    Returns [(position, cost, residuals µs)]."""

    def resid(S):
        d = np.linalg.norm(S[:, None, :] - positions[None], axis=2)
        return (obs[None] - fs * (d[:, J] - d[:, I]) / c - clk_pair[None]) / fs * 1e6

    err = np.sort(np.abs(resid(grid)), axis=1)
    cost = np.mean(err[:, :max(1, int(0.8 * err.shape[1]))], axis=1)  # trimmed: reflections hit some pairs
    starts = [np.asarray(p, dtype=float) for p in forced]
    n_forced = len(starts)
    for i in np.argsort(cost):
        if len(starts) - n_forced >= n_best:
            break
        if all(np.linalg.norm(grid[i] - s) > 0.2 for s in starts):
            starts.append(grid[i])
    out = []
    for s in starts:
        sol = least_squares(lambda p: resid(p[None])[0], s, loss="soft_l1", f_scale=f_scale)
        out.append((sol.x, float(sol.cost), resid(sol.x[None])[0]))
    return out


def locate_event(meas: EventMeasurement, layout: MicLayout, positions: np.ndarray, geo: RigGeometry,
                 settings: dict, prompt: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], float]:
    """Clap position from the intra-array pairs, and the robust spread of their residuals (µs).

    Intra pairs share a clock and their geometry is fixed by the PCB, so their spread measures
    how clean the clap is even when the configured geometry is wrong. Their position is
    ambiguous, though: a vertical board cannot tell a source from its mirror image behind it,
    and two small arrays fix the distance poorly, so ghost solutions fit almost as well as the
    real one. Among solutions within `ambiguity_ratio` of the best fit, the one nearest the
    asked point is kept. The fit later relocates every clap with all pairs once the clock model
    is known, which removes the ambiguity.
    """
    fs, c = geo.sample_rate, geo.sound_speed
    use = layout.intra & (meas.ratio >= float(settings["min_pair_ratio"]))
    if use.sum() < 6:
        return None, np.inf
    sols = _position_candidates(meas.obs[use], layout.I[use], layout.J[use], np.zeros(int(use.sum())),
                                positions, fs, c, search_grid(geo, settings),
                                [] if prompt is None else [prompt], float(settings["fit_scale_us"]))
    best_cost = min(s[1] for s in sols)
    if prompt is not None:
        near = [s for s in sols if s[1] <= float(settings["ambiguity_ratio"]) * best_cost + 1e-9]
        pos, _, r = min(near, key=lambda s: np.linalg.norm(s[0] - prompt))
    else:
        pos, _, r = min(sols, key=lambda s: s[1])
    return pos, robust_sigma(r)


def direction_angles(v) -> Tuple[float, float]:
    """(bearing, elevation) in degrees of a 3D vector, bearing clockwise from +Y."""
    v = np.asarray(v, dtype=float)
    return (float(np.degrees(np.arctan2(v[0], v[1])) % 360.0),
            float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))))


def judge_event(meas: EventMeasurement, geo: RigGeometry, settings: dict,
                prompt: Optional[np.ndarray]) -> Tuple[bool, str]:
    """Accept or refuse a clap, with a sentence for the operator."""
    deaf = [geo.arrays[a].name for a, r in meas.heard.items() if r < float(settings["min_peak_ratio"])]
    if deaf:
        return False, f"clap pas assez net pour {', '.join(deaf)} (claquez plus fort ou rapprochez-vous)"
    if meas.position is None:
        return False, "clap impossible à localiser"
    centre = np.array([*rig_centre(geo), mean_mic_height(geo)])
    az, el = direction_angles(meas.position - centre)
    where = f"entendu direction {az:.0f}°, élévation {el:+.0f}°"
    if meas.rms_us > float(settings["max_event_rms_us"]):
        return False, f"{where} mais retards incohérents ({meas.rms_us:.0f} µs) : écho ou bruit parasite"
    if prompt is not None:
        u, v = meas.position - centre, np.asarray(prompt) - centre
        off = float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))
        if off > float(settings["max_offset_deg"]):
            p_az, p_el = direction_angles(v)
            return False, (f"{where} au lieu de {p_az:.0f}° / {p_el:+.0f}° : placez-vous sur le repère "
                           f"({off:.0f}° d'écart)")
    note = " — attention, saturation (claquez moins fort)" if meas.clipped else ""
    return True, f"{where}, cohérence {meas.rms_us:.1f} µs{note}"


# ---------------------------------------------------------------------------------------------
# Geometry parameters (all read from / written to rig_config.json keys)
# ---------------------------------------------------------------------------------------------
@dataclass
class GeoParam:
    group: str
    array_id: Optional[str]  # None for top-level keys
    key: str
    index: Optional[int]  # element of a list value (x or y of a position)
    label: str
    unit: str  # "m", "deg" or "m/s"
    value: float


def geometry_params(cfg: dict, geo: RigGeometry, ref_id: str, groups) -> List[GeoParam]:
    """Free parameters for the selected groups. The reference array defines the frame: its
    position, yaw and height stay as configured (measure its height with a ruler)."""
    specs = []
    arrays = cfg.get("arrays", {})
    others = [a for a in geo.arrays if a != ref_id]
    for a in others:
        acfg, arr = arrays.get(a, {}), geo.arrays[a]
        if "position" in groups:
            key = next((k for k in ("xmos_center", "center") if k in acfg),
                       "xmos_center" if arr.array_type == "uma16" else "center")
            current = acfg.get(key, list(arr.center))
            for i, axis in enumerate("XY"):
                specs.append(GeoParam("position", a, key, i, f"{arr.name} position {axis}", "m", float(current[i])))
        if "height" in groups:
            specs.append(GeoParam("height", a, "height_m", None, f"{arr.name} hauteur", "m",
                                  float(acfg.get("height_m", 0.0))))
        if "orientation" in groups:
            specs.append(GeoParam("orientation", a, "orientation_deg", None, f"{arr.name} orientation", "deg",
                                  float(arr.orientation_deg)))
    if "roll" in groups and others:
        # In-plane rotation of a vertical round board, observable against the other arrays' vertical axes
        for a, arr in geo.arrays.items():
            if arr.array_type == "uma8" and arr.mount == "vertical":
                specs.append(GeoParam("roll", a, "roll_deg", None, f"{arr.name} roll", "deg",
                                      float(arrays.get(a, {}).get("roll_deg", 0.0))))
    if "sound_speed" in groups:
        specs.append(GeoParam("sound_speed", None, "sound_speed", None, "Vitesse du son", "m/s", float(geo.sound_speed)))
    return specs


def apply_params(cfg: dict, specs: List[GeoParam], values, rounded: bool = False) -> dict:
    new = copy.deepcopy(cfg)
    for p, v in zip(specs, values):
        v = float(v)
        if p.group == "orientation":
            v %= 360.0
        if rounded:
            v = round(v, 5 if p.unit == "m" else 3 if p.unit == "deg" else 2)
        if p.array_id is None:
            new[p.key] = v
            continue
        acfg = new.setdefault("arrays", {}).setdefault(p.array_id, {})
        if p.index is None:
            acfg[p.key] = v
        else:
            current = list(acfg.get(p.key, [0.0, 0.0]))
            current[p.index] = v
            acfg[p.key] = current
    return new


def write_config(path: str, specs: List[GeoParam], values, boards: Optional[Dict[str, dict]] = None) -> str:
    """Write the fitted values into the config file (only those keys), after a backup. boards:
    {array: {"usb_port", "device_index"}} of the boards the claps told apart."""
    with open(path, "r") as f:
        cfg = json.load(f)
    backup = f"{path}.before-geometry-calibration-{time.strftime('%Y%m%d-%H%M%S')}.bak"
    shutil.copy2(path, backup)
    new = apply_params(cfg, specs, values, rounded=True)
    for arr_id, device in (boards or {}).items():
        new["arrays"][arr_id].update(device)
    with open(path, "w") as f:
        json.dump(new, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return backup


# ---------------------------------------------------------------------------------------------
# Joint fit: geometry + device clocks + clap positions
# ---------------------------------------------------------------------------------------------
@dataclass
class FitResult:
    params: List[GeoParam]
    before: np.ndarray
    after: np.ndarray
    sigma: np.ndarray
    rms_before_us: Dict[str, float]
    rms_after_us: Dict[str, float]
    drift_ppm: Dict[str, float]
    clock_jumps: Dict[str, int]
    events_used: List[int]
    events_rejected: Dict[int, str]
    sources: np.ndarray
    mic_sigma_us: Dict[Tuple[str, int], float]
    suspicious_mics: List[Tuple[str, int, float]]
    sound_speed: float
    notes: List[str] = field(default_factory=list)


class _Model:
    def __init__(self, cfg, specs, layout):
        self.cfg, self.specs, self.layout = cfg, specs, layout
        self._key = None

    def mics(self, g):
        key = tuple(np.asarray(g, dtype=float).round(12))
        if key != self._key:
            geo = RigGeometry(cfg=apply_params(self.cfg, self.specs, g))
            self._P, self._c, self._key = self.layout.positions(geo), geo.sound_speed, key
        return self._P, self._c


def _stack(layout, measurements, idx, min_ratio):
    ev, sel = [], []
    for e, i in enumerate(idx):
        keep = measurements[i].ratio >= min_ratio
        sel.append((i, keep))
        ev.append(np.full(int(keep.sum()), e))
    data = {
        "ev": np.concatenate(ev),
        "I": np.concatenate([layout.I[k] for _, k in sel]),
        "J": np.concatenate([layout.J[k] for _, k in sel]),
        "obs": np.concatenate([measurements[i].obs[k] for i, k in sel]),
        "E": len(idx),
    }
    data["oI"], data["oJ"] = layout.owner[data["I"]], layout.owner[data["J"]]
    data["intra"] = data["oI"] == data["oJ"]
    return data


def _clock_index(segments: np.ndarray, k: int):
    """Parameter indices of the clock model for the selected claps. segments: (devices-1, claps)
    segment id of every clap on every non-reference device. Each device has one drift (ppm)
    and one offset (samples) per segment. Returns (drift index (D-1,), offset index (D-1, E),
    index of the first clap-position parameter)."""
    eps_idx = np.zeros(segments.shape[0], dtype=int)
    beta_idx = np.zeros(segments.shape, dtype=int)
    j = k
    for d in range(segments.shape[0]):
        eps_idx[d] = j
        j += 1
        for u in np.unique(segments[d]):
            beta_idx[d, segments[d] == u] = j
            j += 1
    return eps_idx, beta_idx, j


def _residuals(model, data, x, k, cidx, dn, fs):
    eps_idx, beta_idx, off = cidx
    E = data["E"]
    P, c = model.mics(x[:k])
    clk = np.vstack([np.zeros((1, E)), x[beta_idx] + x[eps_idx][:, None] * 1e-6 * dn[None]])
    S = x[off:].reshape(E, 3)
    ev = data["ev"]
    dI = np.linalg.norm(S[ev] - P[data["I"]], axis=1)
    dJ = np.linalg.norm(S[ev] - P[data["J"]], axis=1)
    predicted = clk[data["oJ"], ev] - clk[data["oI"], ev] + fs * (dJ - dI) / c
    return (data["obs"] - predicted) / fs * 1e6  # microseconds


def _sparsity(data, k, cidx):
    eps_idx, beta_idx, off = cidx
    n = len(data["obs"])
    all_rows = np.arange(n)
    rows, cols = [], []
    for j in range(k):
        rows.append(all_rows)
        cols.append(np.full(n, j))
    for d in range(len(eps_idx)):
        r = np.flatnonzero((data["oI"] == d + 1) ^ (data["oJ"] == d + 1))
        rows += [r, r]
        cols += [np.full(len(r), eps_idx[d]), beta_idx[d, data["ev"][r]]]
    for j in range(3):
        rows.append(all_rows)
        cols.append(off + 3 * data["ev"] + j)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, off + 3 * data["E"])).tocsc()


def _solve(model, data, x0, k, cidx, dn, fs, settings, fit_geometry: bool):
    free = np.ones(len(x0), dtype=bool)
    if not fit_geometry:
        free[:k] = False
    sparsity = _sparsity(data, k, cidx)[:, np.flatnonzero(free)]

    def fun(xf):
        x = x0.copy()
        x[free] = xf
        return _residuals(model, data, x, k, cidx, dn, fs)

    sol = least_squares(fun, x0[free], jac_sparsity=sparsity, loss="soft_l1",
                        f_scale=float(settings["fit_scale_us"]), x_scale="jac", method="trf",
                        max_nfev=int(settings["max_nfev"]))
    x = x0.copy()
    x[free] = sol.x
    return x, sol


def _per_event_sigma(r, ev, E):
    return np.array([robust_sigma(r[ev == e]) for e in range(E)])


def _split_sigma(r, data):
    return {
        "toutes": robust_sigma(r),
        "internes": robust_sigma(r[data["intra"]]),
        "entre cartes": robust_sigma(r[~data["intra"]]) if np.any(~data["intra"]) else float("nan"),
    }


def _fit_once(cfg: dict, layout: MicLayout, measurements: List[EventMeasurement], settings: dict,
              log=None) -> FitResult:
    log = log or (lambda msg: None)
    geo0 = RigGeometry(cfg=cfg)
    fs, D = geo0.sample_rate, len(layout.ids)
    if D < 2:
        raise ValueError("la calibration a besoin d'au moins deux réseaux")
    specs = geometry_params(cfg, geo0, layout.ids[0], settings["fit"])
    k = len(specs)
    g0 = np.array([p.value for p in specs])
    model = _Model(cfg, specs, layout)
    P0, c0 = model.mics(g0)
    min_ratio = float(settings["min_pair_ratio"])
    f_scale = float(settings["fit_scale_us"])
    jump = float(settings["max_clock_jump_us"]) * 1e-6 * fs
    owner, I_all, J_all = layout.owner, layout.I, layout.J
    rejected: Dict[int, str] = {}

    def clock_samples(m, position):
        """Per non-reference device: median over its pairs with the reference of (measured - geometric)."""
        d = np.linalg.norm(position[None] - P0, axis=1)
        geom = fs * (d[J_all] - d[I_all]) / c0
        out = []
        for dev in range(1, D):
            sel = (owner[I_all] == 0) & (owner[J_all] == dev) & (m.ratio >= min_ratio)
            out.append(float(np.median(m.obs[sel] - geom[sel])) if np.any(sel) else np.nan)
        return np.array(out)

    idx = []
    for i, m in enumerate(measurements):
        if m.position is None:
            rejected[i] = "non localisé"
        elif not np.all(np.isfinite(clock_samples(m, m.position))):
            rejected[i] = "pas entendu par toutes les cartes"
        else:
            idx.append(i)
    if len(idx) < int(settings["min_events"]):
        raise ValueError(f"seulement {len(idx)} claps utilisables (minimum {settings['min_events']})")
    n_ref = {i: measurements[i].n_ref for i in idx}
    n_mean = float(np.mean(list(n_ref.values())))

    # 1. Clock segments: a jump of a device's offset between consecutive claps means that device
    #    lost samples. Each segment gets its own offset; the drift stays common.
    clocks = {i: clock_samples(measurements[i], measurements[i].position) for i in idx}
    order = sorted(idx, key=lambda i: n_ref[i])
    seg = {i: np.zeros(D - 1, dtype=int) for i in idx}
    n_jumps = {}
    for d in range(D - 1):
        s, prev = 0, None
        for i in order:
            if prev is not None and abs(clocks[i][d] - clocks[prev][d]) > jump + 200e-6 * (n_ref[i] - n_ref[prev]):
                s += 1
            seg[i][d], prev = s, i
        n_jumps[layout.ids[d + 1]] = s

    def clock_fit(clocks, sel):
        """Shared drift + one offset per segment, robust to a few bad claps."""
        eps, beta = np.zeros(D - 1), {i: np.zeros(D - 1) for i in sel}
        dn = np.array([n_ref[i] - n_mean for i in sel])
        for d in range(D - 1):
            segs = np.array([seg[i][d] for i in sel])
            uniq = np.unique(segs)
            A = np.column_stack([dn * 1e-6] + [(segs == u).astype(float) for u in uniq])
            y = np.array([clocks[i][d] for i in sel])
            inl = np.ones(len(y), dtype=bool)
            for _ in range(3):
                coef = np.linalg.lstsq(A[inl], y[inl], rcond=None)[0]
                res = y - A @ coef
                inl = np.abs(res) < max(5.0 * robust_sigma(res[inl]), 2.0)
            eps[d] = coef[0]
            for e, i in enumerate(sel):
                beta[i][d] = coef[1 + int(np.searchsorted(uniq, segs[e]))]
        return eps, beta

    eps, beta = clock_fit(clocks, idx)

    # 2. Relocate every clap with all pairs and the clock model: the cross-device pairs now carry
    #    the absolute distance difference to the arrays, which removes the intra-pair ghosts.
    grid = search_grid(geo0, settings)
    sources = {}
    for i in idx:
        m = measurements[i]
        use = m.ratio >= min_ratio
        clk = np.concatenate([[0.0], beta[i] + eps * 1e-6 * (n_ref[i] - n_mean)])
        clk_pair = clk[owner[J_all[use]]] - clk[owner[I_all[use]]]
        sols = _position_candidates(m.obs[use], I_all[use], J_all[use], clk_pair, P0, fs, c0, grid,
                                    [m.position], f_scale)
        sources[i] = min(sols, key=lambda s: s[1])[0]
    eps, beta = clock_fit({i: clock_samples(measurements[i], sources[i]) for i in idx}, idx)

    def x_init(sel, g):
        segments = np.array([[seg[i][d] for i in sel] for d in range(D - 1)])
        cidx = _clock_index(segments, k)
        eps_idx, beta_idx, off = cidx
        x = np.zeros(off + 3 * len(sel))
        x[:k] = g
        x[eps_idx] = eps
        for e, i in enumerate(sel):
            x[beta_idx[:, e]] = beta[i]
            x[off + 3 * e: off + 3 * e + 3] = sources[i]
        return x, cidx, np.array([n_ref[i] - n_mean for i in sel])

    def unpack(x, sel, cidx):
        eps_idx, beta_idx, off = cidx
        eps[:] = x[eps_idx]
        for e, i in enumerate(sel):
            beta[i] = x[beta_idx[:, e]]
            sources[i] = x[off + 3 * e: off + 3 * e + 3]
        return x[:k].copy()

    # 3. Geometry as configured: only grossly inconsistent claps are dropped here, since a wrong
    #    geometry legitimately makes some directions fit worse than others.
    log("Ajustement avec la géométrie actuelle…")
    keep = list(idx)
    data = _stack(layout, measurements, keep, min_ratio)
    x0, cidx, dn = x_init(keep, g0)
    x, sol = _solve(model, data, x0, k, cidx, dn, fs, settings, fit_geometry=False)
    unpack(x, keep, cidx)
    s_ev = _per_event_sigma(sol.fun, data["ev"], data["E"])
    gross = s_ev > max(10.0 * np.median(s_ev), float(settings["max_event_rms_us"]))
    for e in np.flatnonzero(gross):
        rejected[keep[e]] = f"incohérent avec les autres claps ({s_ev[e]:.0f} µs)"
    keep = [i for e, i in enumerate(keep) if not gross[e]]

    # 4. Geometry free; claps that remain inconsistent are dropped and the fit repeated
    g_fit = g0.copy()
    for _ in range(3):
        log("Ajustement de la géométrie…")
        data = _stack(layout, measurements, keep, min_ratio)
        x0, cidx, dn = x_init(keep, g_fit)
        x, sol = _solve(model, data, x0, k, cidx, dn, fs, settings, fit_geometry=True)
        g_fit = unpack(x, keep, cidx)
        s_ev = _per_event_sigma(sol.fun, data["ev"], data["E"])
        bad = s_ev > max(float(settings["outlier_factor"]) * np.median(s_ev), float(settings["max_event_rms_us"]))
        if not np.any(bad) or len(keep) - bad.sum() < int(settings["min_events"]):
            break
        for e in np.flatnonzero(bad):
            rejected[keep[e]] = f"incohérent après ajustement ({s_ev[e]:.0f} µs)"
        keep = [i for e, i in enumerate(keep) if not bad[e]]
    final_data, final_sol = data, sol

    # 5. Uncertainty: sandwich covariance clustered by clap (the pairs of one clap share errors)
    r = final_sol.fun
    w = 1.0 / np.sqrt(1.0 + (r / f_scale) ** 2)  # soft_l1 IRLS weights
    Jw = final_sol.jac.tocsr()
    rw = np.sqrt(w) * r
    A_inv = np.linalg.pinv((Jw.T @ Jw).toarray())
    meat = np.zeros_like(A_inv)
    for e in range(final_data["E"]):
        rows = np.flatnonzero(final_data["ev"] == e)
        g = Jw[rows].T @ rw[rows]
        meat += np.outer(g, g)
    E = final_data["E"]
    cov = A_inv @ meat @ A_inv * E / max(E - 1, 1)
    sigma = np.sqrt(np.clip(np.diag(cov)[:k], 0.0, None))

    # 6. "Before" on the same claps (geometry as configured, clocks and positions free), diagnostics
    x0, cidx, dn = x_init(keep, g0)
    _, sol_before = _solve(model, final_data, x0, k, cidx, dn, fs, settings, fit_geometry=False)
    mic_sigma = {}
    for m_idx, mic in enumerate(layout.mics):
        sel = (final_data["I"] == m_idx) | (final_data["J"] == m_idx)
        mic_sigma[mic] = robust_sigma(r[sel])
    med = float(np.median(list(mic_sigma.values())))
    suspicious = [(a, ch, s) for (a, ch), s in mic_sigma.items() if s > 2.5 * med and s > 5.0]
    _, c_fit = model.mics(g_fit)

    result = FitResult(
        params=specs, before=g0, after=g_fit, sigma=sigma,
        rms_before_us=_split_sigma(sol_before.fun, final_data), rms_after_us=_split_sigma(r, final_data),
        drift_ppm={layout.ids[d + 1]: float(eps[d]) for d in range(D - 1)}, clock_jumps=n_jumps,
        events_used=keep, events_rejected=rejected,
        sources=np.array([sources[i] for i in keep]), mic_sigma_us=mic_sigma, suspicious_mics=suspicious,
        sound_speed=c_fit,
    )
    result.notes = _notes(result, geo0)
    return result


def fit_geometry(cfg: dict, layout: MicLayout, measurements: List[EventMeasurement], settings: dict,
                 log=None) -> FitResult:
    """Fit the geometry, in passes: each pass relocates the claps with the geometry of the previous
    one, which avoids the local minima a far-off starting geometry can cause. Stops when the
    geometry moves by less than a quarter of its uncertainty. The result is reported against the
    configured geometry."""
    log = log or (lambda msg: None)
    first = result = _fit_once(cfg, layout, measurements, settings, log)
    for n in range(2, int(settings["max_passes"]) + 1):
        cfg_n = apply_params(cfg, result.params, result.after)
        geo_n = RigGeometry(cfg=cfg_n)
        positions = layout.positions(geo_n)
        relocated = []
        for m in measurements:
            m_n = copy.copy(m)
            m_n.position, m_n.rms_us = locate_event(m, layout, positions, geo_n, settings, m.prompt)
            relocated.append(m_n)
        log(f"Passe {n}…")
        new = _fit_once(cfg_n, layout, relocated, settings, log)
        change = np.abs(new.after - result.after)
        for i, p in enumerate(new.params):
            if p.group == "orientation":
                change[i] = abs((new.after[i] - result.after[i] + 180.0) % 360.0 - 180.0)
        result = new
        if np.all(change <= 0.25 * np.maximum(new.sigma, 1e-6)):
            break
    result.params, result.before, result.rms_before_us = first.params, first.before, first.rms_before_us
    result.notes = _notes(result, RigGeometry(cfg=cfg))
    return result


def _notes(res: FitResult, geo: RigGeometry) -> List[str]:
    notes = []
    before, after = res.rms_before_us["toutes"], res.rms_after_us["toutes"]
    if after > 15.0:
        notes.append("Résidus élevés : réflexions (mur proche), vent ou micro défectueux. "
                     "Refaites la mesure loin des murs.")
    if before - after < 0.1 * before:
        notes.append("La géométrie actuelle était déjà cohérente avec les mesures : l'enregistrement est facultatif.")
    for p, b, a, s in zip(res.params, res.before, res.after, res.sigma):
        delta = a - b if p.group != "orientation" else (a - b + 180.0) % 360.0 - 180.0
        loose = s > (0.005 if p.unit == "m" else 1.0 if p.unit == "deg" else 2.0)
        big = abs(delta) > (0.05 if p.unit == "m" else 10.0 if p.unit == "deg" else 10.0)
        if loose:
            notes.append(f"{p.label} : mal déterminé (± {_fmt_delta(p, s)}). Ajoutez des claps "
                         f"(autres directions{' / hauteurs' if p.group in ('height', 'roll') else ''}).")
        if big:
            notes.append(f"{p.label} : changement important ({_fmt_delta(p, delta)}). "
                         "Vérifiez que la carte n'a pas bougé avant d'enregistrer.")
    for arr_id, n in res.clock_jumps.items():
        if n:
            notes.append(f"{geo.arrays[arr_id].name} a perdu des échantillons {n} fois pendant la séance : "
                         "compensé (un décalage d'horloge par tronçon), mais fermez les autres programmes audio.")
    for a, ch, s in res.suspicious_mics:
        notes.append(f"Micro {geo.arrays[a].name} canal {ch} : retards incohérents ({s:.0f} µs). "
                     "Vérifiez-le ou retirez-le de active_channels.")
    return notes


def _fmt_value(p: GeoParam, v: float) -> str:
    if p.unit == "m":
        return f"{v:.4f} m"
    if p.unit == "deg":
        return f"{(v % 360.0) if p.group == 'orientation' else v:.2f}°"
    return f"{v:.1f} m/s"


def _fmt_delta(p: GeoParam, v: float) -> str:
    return f"{v * 1000:+.1f} mm" if p.unit == "m" else f"{v:+.2f}°" if p.unit == "deg" else f"{v:+.1f} m/s"


def format_report(res: FitResult, n_total: int, truth: Optional[np.ndarray] = None) -> str:
    lines = ["RÉSULTAT DE LA CALIBRATION DE LA GÉOMÉTRIE", ""]
    lines.append(f"Claps utilisés : {len(res.events_used)} / {n_total}")
    reasons: Dict[str, int] = {}
    for reason in res.events_rejected.values():
        reasons[reason.split(" (")[0]] = reasons.get(reason.split(" (")[0], 0) + 1
    for reason, count in reasons.items():
        lines.append(f"  - {count} écarté(s) : {reason}")
    b, a = res.rms_before_us, res.rms_after_us
    lines.append("")
    lines.append(f"Écart des retards mesurés / modèle (écart-type robuste) : {b['toutes']:.1f} µs → {a['toutes']:.1f} µs")
    lines.append(f"  paires internes : {b['internes']:.1f} → {a['internes']:.1f} µs   "
                 f"paires entre cartes : {b['entre cartes']:.1f} → {a['entre cartes']:.1f} µs")
    lines.append(f"  (1 µs ≈ {res.sound_speed * 1e-3:.2f} mm de trajet ; vitesse du son utilisée {res.sound_speed:.1f} m/s)")
    lines.append("")
    header = f"{'Paramètre':<34}{'actuel':>13}{'calibré':>13}{'écart':>12}{'± 1σ':>11}"
    if truth is not None:
        header += f"{'vérité (sim.)':>15}"
    lines.append(header)
    lines.append("-" * len(header))
    for i, p in enumerate(res.params):
        delta = res.after[i] - res.before[i]
        if p.group == "orientation":
            delta = (delta + 180.0) % 360.0 - 180.0
        row = (f"{p.label:<34}{_fmt_value(p, res.before[i]):>13}{_fmt_value(p, res.after[i]):>13}"
               f"{_fmt_delta(p, delta):>12}{_fmt_delta(p, res.sigma[i]).lstrip('+'):>11}")
        if truth is not None:
            row += f"{_fmt_value(p, truth[i]):>15}"
        lines.append(row)
    lines.append("")
    for arr_id, ppm in res.drift_ppm.items():
        lines.append(f"Dérive d'horloge de {arr_id} par rapport à la référence : {ppm:+.2f} ppm")
    if res.notes:
        lines.append("")
        lines.append("À noter :")
        lines += [f"  • {n}" for n in res.notes]
    lines.append("")
    lines.append("Les incertitudes sont statistiques : elles ne couvrent pas une erreur de vitesse du son "
                 "(≈ 0,17 % par °C).")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Session files: raw clap windows, so the fit can be redone offline with other settings
# ---------------------------------------------------------------------------------------------
def save_session(path: str, events: List[ClapEvent], cfg: dict, settings: dict, extra: Optional[dict] = None):
    arrays, meta_events = {}, []
    for i, ev in enumerate(events):
        for a, w in ev.windows.items():
            arrays[f"ev{i}__{a}"] = w
        meta_events.append({
            "n_ref": int(ev.n_ref), "starts": {a: int(s) for a, s in ev.starts.items()},
            "onset_offset": int(ev.onset_offset), "wall_time": ev.wall_time, "step": ev.step,
            "prompt": None if ev.prompt is None else [float(v) for v in ev.prompt],
        })
    meta = {"config": cfg, "settings": settings, "events": meta_events, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.update(extra or {})
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def load_session(path: str) -> Tuple[List[ClapEvent], dict]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    events = []
    for i, m in enumerate(meta["events"]):
        windows = {a: data[f"ev{i}__{a}"] for a in m["starts"]}
        events.append(ClapEvent(
            n_ref=m["n_ref"], starts=m["starts"], windows=windows, onset_offset=m["onset_offset"],
            wall_time=m["wall_time"], step=m["step"], prompt=None if m["prompt"] is None else np.array(m["prompt"]),
        ))
    return events, meta


def analyse_events(events: List[ClapEvent], cfg: dict, settings: dict) -> Tuple[MicLayout, List[EventMeasurement]]:
    """Measure and locate every stored clap (used for offline re-fits)."""
    geo = RigGeometry(cfg=cfg)
    layout = MicLayout(geo)
    positions = layout.positions(geo)
    out = []
    for ev in events:
        meas = measure_event(ev, layout, geo, settings)
        meas.position, meas.rms_us = locate_event(meas, layout, positions, geo, settings, ev.prompt)
        out.append(meas)
    return layout, out
