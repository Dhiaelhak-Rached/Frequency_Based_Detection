#!/usr/bin/env python3
"""Multi-device USB audio stream manager and real-time acoustic field simulator.

Coordinates concurrent audio capture across multiple USB audio devices (UMA-8 and
UMA-16 / MCHStreamer arrays) and includes a high-fidelity synthetic wavefield simulator for
testing and verification without physical hardware.
"""

import os
import re
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import sounddevice as sd

from clock_sync import ClockSync
from geometry import RigGeometry, SOUND_SPEED

RING_SECONDS = 3.0  # audio history kept per array for software synchronisation

# Name parts that identify each array type among the system's audio devices
DEVICE_NAME_HINTS = {"uma8": ["micarray", "uma8", "uma-8"], "uma16": ["mchstreamer", "uma16", "uma-16"]}


SYS_SOUND = "/sys/class/sound"


def usb_port_of(device_name: str, sys_sound: str = SYS_SOUND) -> Optional[str]:
    """Physical USB port ("1-2", "1-2.3" behind a hub) of an ALSA device, from the "(hw:N,M)" of its
    sounddevice name. Stable while the board stays plugged into the same socket, unlike the device
    index, which changes when USB devices are re-plugged. None when unknown (not ALSA, not USB)."""
    m = re.search(r"\(hw:(\d+),\d+\)", device_name or "")
    if not m:
        return None
    try:
        path = os.path.realpath(os.path.join(sys_sound, f"card{m.group(1)}", "device"))
    except OSError:
        return None
    # A USB audio card's device is its interface, e.g. .../usb1/1-2/1-2:1.0
    iface = re.match(r"^(\d+-[\d.]+):\d+\.\d+$", os.path.basename(path))
    return iface.group(1) if iface else None


def refresh_devices() -> None:
    """Read the list of audio devices again: PortAudio reads it once, so a board plugged in later
    is unknown until then. Every stream must be closed first."""
    sd._terminate()
    sd._initialize()


def input_devices(sys_sound: str = SYS_SOUND) -> List[Dict]:
    """Every input-capable device: index, name, channels, default sample rate and USB port."""
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append({"index": i, "name": d["name"], "channels": d["max_input_channels"],
                        "samplerate": d["default_samplerate"], "usb_port": usb_port_of(d["name"], sys_sound)})
    return out


def resolve_audio_device(spec: Optional[Union[int, str]], min_channels: int = 1, exclude=()) -> Optional[int]:
    """Resolve an integer index or name substring to a valid sounddevice input index.
    A name matches the first such device that is not in `exclude` (devices already bound)."""
    if spec is None:
        return None
    # 1. Direct integer index
    try:
        idx = int(spec)
        info = sd.query_devices(idx)
        if info["max_input_channels"] >= min_channels:
            return idx
    except (ValueError, TypeError):
        pass
    except Exception:
        pass

    # 2. Match by name substring
    query = str(spec).strip().lower()
    for i, d in enumerate(sd.query_devices()):
        if i in exclude:
            continue
        if d["max_input_channels"] >= min_channels:
            if query in d["name"].lower():
                return i
    return None


def bind_devices(geo: RigGeometry, array_ids, device_map: Optional[Dict[str, Union[int, str]]] = None,
                 devices: Optional[List[Dict]] = None) -> Tuple[Dict[str, int], List[str]]:
    """Choose one input device per array. Returns ({array_id: device index}, messages).

    Order for each array:
      1. its `usb_port` in rig_config.json (written by `main.py identify-arrays`): the only way to
         tell two identical boards apart once their indices have changed;
      2. the caller's device (index or name part), then rig_config.json `device_index`; an index
         whose device is not of the array's type, or not on its configured USB port, is ignored;
      3. the first device of the array's type that no other array uses.
    Two arrays of the same type without a usb_port can be swapped without any visible error: a
    warning says so.
    """
    devices = input_devices() if devices is None else devices
    by_index = {d["index"]: d for d in devices}
    arrays_cfg = geo.cfg.get("arrays", {})
    bound: Dict[str, int] = {}
    messages: List[str] = []

    def fits(arr, i, used):
        d = by_index.get(i)
        hints = DEVICE_NAME_HINTS.get(arr.array_type, [])
        return d is not None and i not in used and d["channels"] >= (16 if arr.array_type == "uma16" else 7) and \
            (not hints or any(h in d["name"].lower() for h in hints))

    # First every array found on its own USB port, so that no other array takes that device
    by_port = set()
    for arr_id in array_ids:
        arr, port = geo.arrays[arr_id], arrays_cfg.get(arr_id, {}).get("usb_port")
        if not port:
            continue
        on_port = [d["index"] for d in devices if d.get("usb_port") == str(port) and fits(arr, d["index"], set(bound.values()))]
        if on_port:
            bound[arr_id] = on_port[0]
            by_port.add(arr_id)
        else:
            messages.append(f"[WARNING] '{arr.name}': no {arr.array_type} on USB port {port} (plugged into another "
                            f"socket?). Falling back to the index / name: run `python3 main.py identify-arrays`.")
    for arr_id in array_ids:
        if arr_id in bound:
            continue
        arr = geo.arrays[arr_id]
        req = 16 if arr.array_type == "uma16" else 7
        used = set(bound.values())

        def ok(i):
            return fits(arr, i, used)

        chosen = None
        for source, spec in (("device map", (device_map or {}).get(arr_id)),
                             ("rig_config.json device_index", arrays_cfg.get(arr_id, {}).get("device_index"))):
            if chosen is not None or spec is None or str(spec).strip() == "":
                continue
            text = str(spec).strip()
            if text.lstrip("-").isdigit():
                i = int(text)
                if ok(i):
                    chosen = i
                elif i in by_index:
                    messages.append(f"[WARNING] {source} {text} of '{arr.name}' is now {by_index[i]['name']!r}, not a free "
                                    f"{arr.array_type} (indices change when USB devices are re-plugged): searching by name.")
            else:
                chosen = next((d["index"] for d in devices if text.lower() in d["name"].lower() and ok(d["index"])), None)
        if chosen is None:
            chosen = next((d["index"] for d in devices if ok(d["index"])), None)
        if chosen is None:
            messages.append(f"[ERROR] No free input device found for array '{arr.name}' (needs {req} channels). "
                            f"Check the USB connection and `python3 main.py list-devices`.")
            continue
        bound[arr_id] = chosen

    for kind in {geo.arrays[a].array_type for a in bound}:
        same = [a for a in bound if geo.arrays[a].array_type == kind]
        if len(same) > 1 and any(a not in by_port for a in same):
            names = " / ".join(geo.arrays[a].name for a in same)
            messages.append(f"[WARNING] {len(same)} identical {kind} boards ({names}) bound without their USB port: they may "
                            f"be swapped, which gives wrong directions. The clap calibration tells them apart "
                            f"(`python3 calibrate_geometry.py`).")
    return bound, messages


class MultiDeviceAudioManager:
    """Coordinates concurrent audio capture across multiple arrays or runs in simulation mode."""

    def __init__(
        self,
        geometry: RigGeometry,
        sample_rate: int = 44100,
        block_duration: float = 0.2,
        simulate: bool = False,
    ):
        self.geo = geometry
        self.sample_rate = sample_rate
        self.block_duration = block_duration
        self.blocksize = max(128, int(round(sample_rate * block_duration)))
        self.simulate = simulate

        self.streams: Dict[str, sd.InputStream] = {}
        self.buffers: Dict[str, np.ndarray] = {}
        self.active_devices: Dict[str, Tuple[int, str]] = {}
        self.enabled_arrays = set(self.geo.arrays)
        self.lock = threading.Lock()
        self.is_running = False

        # Software synchronisation: per-array sample history and capture timestamps
        self.rings: Dict[str, np.ndarray] = {}
        self.ring_count: Dict[str, int] = {}  # total samples received since start
        self.last_callback: Dict[str, float] = {}  # PC clock (time.monotonic) of each device's last block
        sync_cfg = self.geo.cfg.get("cross_array", {}).get("sync", {})
        self.clock_sync = ClockSync(
            reference_id=next(iter(self.geo.arrays)),
            sample_rate=sample_rate,
            max_uncertainty_s=float(sync_cfg.get("max_uncertainty_us", 20.0)) * 1e-6,
            rate_floor_ppm=float(sync_cfg.get("rate_floor_ppm", 2.0)),
        )

        # Simulation state
        self.sim_target_pos = np.array([1.2, 2.5], dtype=float)  # x=1.2m, y=2.5m forward
        # Tone of the virtual source: `simulation.tone_hz`, else the centre of the detection band
        band = geometry.cfg.get("default_detection", {})
        self.sim_freq_hz = float(geometry.cfg.get("simulation", {}).get(
            "tone_hz", 0.5 * (band.get("target_low_hz", 900.0) + band.get("target_high_hz", 1100.0))))
        self.sim_snr_db = 15.0
        # Number of harmonics of the virtual source (`simulation.harmonics`, 1 = pure tone); a
        # drone's rotors give a fundamental plus harmonics, amplitude 1/h here
        self.sim_harmonics = max(1, int(geometry.cfg.get("simulation", {}).get("harmonics", 1)))
        self.sim_t0 = time.time()
        self.sim_speed_rad_per_s = 0.3  # orbit speed for moving virtual drone
        # Unknown hardware latency of each device in synchronised capture (s), and the source
        # waveform: "tone" (target) or "noise" (broadband sound used for sync calibration).
        self.sim_device_delay_s: Dict[str, float] = {}
        self.sim_signal = "tone"
        # Height of the virtual source on the height_m reference (the simulation is 3D, mic heights
        # from the geometry): `simulation.target_height_m` of rig_config.json, else the mean height
        # of the microphones (a source level with the arrays)
        sim_cfg = geometry.cfg.get("simulation", {})
        heights = [h for arr in geometry.arrays.values() for h in arr.mic_heights.values()]
        self.sim_target_height_m = float(sim_cfg.get("target_height_m", np.mean(heights) if heights else 0.0))

    def set_simulation_target(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        freq_hz: Optional[float] = None,
        snr_db: Optional[float] = None,
        z: Optional[float] = None,
    ):
        with self.lock:
            if z is not None:
                self.sim_target_height_m = z
            if x is not None:
                self.sim_target_pos[0] = x
            if y is not None:
                self.sim_target_pos[1] = y
            if freq_hz is not None:
                self.sim_freq_hz = freq_hz
            if snr_db is not None:
                self.sim_snr_db = snr_db

    @staticmethod
    def list_available_devices() -> List[Dict]:
        """Return list of input-capable audio devices (with their USB port when known)."""
        return input_devices()

    def start(
        self,
        device_map: Optional[Dict[str, Union[int, str]]] = None,
        array_ids: Optional[List[str]] = None,
    ):
        """Start capture for the selected arrays or run them in simulation mode."""
        if self.is_running:
            return
        self.enabled_arrays = set(array_ids) if array_ids is not None else set(self.geo.arrays)
        self.is_running = True
        with self.lock:
            self.buffers.clear()
            self.rings.clear()
            self.ring_count.clear()
            # A restarted stream has a new start offset: previous sync events no longer apply
            self.clock_sync.reset()
            self.clock_sync.reference_id = next(a for a in self.geo.arrays if a in self.enabled_arrays)

        if self.simulate:
            return

        # Hardware capture mode
        wanted = [a for a in self.geo.arrays if a in self.enabled_arrays]
        bound, messages = bind_devices(self.geo, wanted, device_map)
        for msg in messages:
            print(msg)
        for arr_id, arr in self.geo.arrays.items():
            if arr_id not in bound:
                continue
            dev_idx = bound[arr_id]
            info = sd.query_devices(dev_idx)
            n_ch = min(info["max_input_channels"], 16 if arr.array_type == "uma16" else 8)
            dev_name = info["name"]
            self.active_devices[arr_id] = (dev_idx, dev_name)
            print(f"[AUDIO] Array '{arr.name}' bound to device [{dev_idx}] {dev_name!r} ({n_ch} channels @ {self.sample_rate} Hz)")

            def make_callback(side_id):
                def callback(indata, frames, time_info, status):
                    adc_time = float(getattr(time_info, "inputBufferAdcTime", 0.0) or 0.0)
                    self._on_audio(side_id, indata, adc_time, time.monotonic())
                return callback

            try:
                stream = sd.InputStream(
                    device=dev_idx,
                    channels=n_ch,
                    samplerate=self.sample_rate,
                    blocksize=self.blocksize,
                    dtype="float32",
                    callback=make_callback(arr_id),
                )
                stream.start()
                self.streams[arr_id] = stream
            except Exception as e:
                print(f"[ERROR] Failed to start audio stream on device [{dev_idx}] for array '{arr_id}': {e}")

    def stop(self):
        self.is_running = False
        for s in self.streams.values():
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self.streams.clear()
        self.active_devices.clear()

    def _on_audio(self, arr_id: str, indata: np.ndarray, adc_time: float, host_time: float):
        """Store one captured block with its timestamps (called from the audio thread)."""
        n = len(indata)
        with self.lock:
            self.buffers[arr_id] = indata.copy()
            ring = self.rings.get(arr_id)
            if ring is None or ring.shape[1] != indata.shape[1]:
                ring = np.zeros((int(RING_SECONDS * self.sample_rate), indata.shape[1]), dtype=np.float32)
                self.rings[arr_id] = ring
                self.ring_count[arr_id] = 0
            start = self.ring_count[arr_id]
            ring[(start + np.arange(n)) % len(ring)] = indata
            self.ring_count[arr_id] = start + n
            self.last_callback[arr_id] = host_time
            # The callback runs once the whole block is in, so the host clock dates its last sample.
            self.clock_sync.add_stamp(arr_id, start, adc_time, host_time - n / self.sample_rate)

    def get_aligned_blocks(self, n_samples: Optional[int] = None):
        """Blocks of the selected arrays covering the same instants (software synchronisation).

        Every device is mapped onto the reference device's sample counter by `self.clock_sync`
        (timestamps for a coarse estimate, acoustic sync events for the fine one). The reference
        block ends at its newest sample that every other device has also captured. Blocks are
        aligned at the window centre: the clocks differ by tens of ppm, so aligning the window
        end would leave the centre, where the analysis weighs most, off by ppm x n / 2.

        Returns (blocks, residual_delays_s, info), or None until enough audio is buffered.
        residual_delays_s[arr] is how late that block is with respect to the reference window
        (below one sample), to compensate as a phase shift. info["sync_sigma_s"] gives the
        alignment uncertainty of each device and info["synced"] whether every device is aligned
        well enough for cross-device phases.
        """
        n = int(n_samples or self.blocksize)
        if self.simulate:
            ids = [arr_id for arr_id in self.geo.arrays if arr_id in self.enabled_arrays]
            info = {"source": "simulation", "synced": True, "sync_epoch": 0, "n_ref_end": None,
                    "dev_end_index": {}, "sync_sigma_s": {arr_id: 0.0 for arr_id in ids},
                    "frame_time_s": time.monotonic(), "age_s": (n - 1) / 2.0 / self.sample_rate}
            return self._simulate_aligned_blocks(n), {arr_id: 0.0 for arr_id in ids}, info

        with self.lock:
            ids = [arr_id for arr_id in self.geo.arrays if arr_id in self.enabled_arrays]
            sync = self.clock_sync
            if not ids or sync.reference_id not in ids or any(self.ring_count.get(a, 0) < n for a in ids):
                return None

            def mapping(i_ref):
                out = {}
                for arr_id in ids:
                    m = sync.map(arr_id, i_ref)
                    if m is None:
                        return None
                    out[arr_id] = m
                return out

            i_ref_end = self.ring_count[sync.reference_id] - 1
            maps = mapping(i_ref_end)
            if maps is None:
                return None
            # Pull the window back until every device has captured its matching sample
            lag = max(maps[a][0] - (self.ring_count[a] - 1) for a in ids)
            if lag > 0:
                i_ref_end -= int(np.ceil(lag)) + 1
                maps = mapping(i_ref_end)

            i_ref_end -= 2  # margin: the centre mapping may differ from the end one by a sample
            half = (n - 1) / 2.0
            n_ref_center = i_ref_end - half
            centers = mapping(n_ref_center)
            ends = mapping(i_ref_end)
            if centers is None or ends is None:
                return None
            blocks, residual, last = {}, {}, {}
            for arr_id in ids:
                s_end = centers[arr_id][0] + half  # device index of the last sample, centre-aligned
                i_end = int(np.floor(s_end))
                ring = self.rings[arr_id]
                count = self.ring_count[arr_id]
                if i_end > count - 1 or i_end - n + 1 < max(0, count - len(ring)):
                    return None  # window already overwritten, or not captured yet
                blocks[arr_id] = ring[(np.arange(i_end - n + 1, i_end + 1)) % len(ring)].copy()
                residual[arr_id] = float((s_end - i_end) / self.sample_rate)
                last[arr_id] = i_end
            sigma = {arr_id: centers[arr_id][1] for arr_id in ids}
            info = {
                "source": "sample-clock",
                "timestamp_source": sync._timestamp_source(),
                "n_ref_end": i_ref_end,
                "n_ref_center": n_ref_center,
                "dev_last_sample": last,  # integer device index of each block's last sample
                "dev_end_index": {arr_id: ends[arr_id][0] for arr_id in ids},
                "sync_sigma_s": sigma,
                "synced": all(v <= sync.max_uncertainty_s for v in sigma.values()),
                "sync_epoch": sync.epoch,
                "drift_ppm": {a: sync.drift_ppm(a) for a in ids if a != sync.reference_id},
                # audio time of the window centre on the reference clock, and how old that instant
                # is now (window half-length + samples not yet used + time since the last block)
                "frame_time_s": n_ref_center / self.sample_rate,
                "age_s": (self.ring_count[sync.reference_id] - 1 - n_ref_center) / self.sample_rate
                         + max(0.0, time.monotonic() - self.last_callback.get(sync.reference_id, time.monotonic())),
            }
            return blocks, residual, info

    def get_latest_blocks(self) -> Dict[str, np.ndarray]:
        """Fetch the latest audio blocks from the selected arrays."""
        if self.simulate:
            return self._generate_simulated_blocks()

        with self.lock:
            out = {}
            for arr_id in self.enabled_arrays:
                if arr_id in self.buffers:
                    out[arr_id] = self.buffers[arr_id].copy()
            return out

    def _simulation_state(self):
        """Current virtual target position, tone frequency and SNR."""
        elapsed = time.time() - self.sim_t0

        # Optional slow orbit to simulate moving drone
        orbit_radius = 2.5
        center_x, center_y = 0.0, 3.0
        angle = self.sim_speed_rad_per_s * elapsed
        target_pos = np.array([
            center_x + orbit_radius * np.sin(angle),
            center_y + orbit_radius * np.cos(angle) * 0.5,
        ])
        with self.lock:
            target_pos = self.sim_target_pos.copy() if self.sim_speed_rad_per_s == 0 else target_pos
            return target_pos, self.sim_freq_hz, self.sim_snr_db

    def _simulate_aligned_blocks(self, n: int) -> Dict[str, np.ndarray]:
        """Synthesize one common time window on every array, each device adding its own latency.

        The waveform is built in the frequency domain so that every microphone receives exactly
        the same signal, delayed by its propagation time plus its device latency.
        """
        target_pos, freq, snr = self._simulation_state()
        rng = np.random.default_rng()
        freqs = np.fft.rfftfreq(n, 1.0 / self.sample_rate)
        if self.sim_signal == "noise":
            source = np.fft.rfft(rng.normal(0.0, 0.3, n))
        else:
            t = np.arange(n) / self.sample_rate
            source = np.fft.rfft(self._source_wave(freq, t))

        out = {}
        for arr_id, arr in self.geo.arrays.items():
            if arr_id not in self.enabled_arrays:
                continue
            n_channels = 8 if arr.array_type == "uma8" else 16
            block = np.zeros((n, n_channels), dtype=np.float32)
            device_delay = self.sim_device_delay_s.get(arr_id, 0.0)
            target3 = np.array([target_pos[0], target_pos[1], self.sim_target_height_m])
            for ch in arr.mic_positions:
                if ch >= n_channels:
                    continue
                dist = np.linalg.norm(target3 - self.geo.mic_position_3d(arr_id, ch))
                amp = 0.5 / max(0.5, dist)
                delay_s = dist / self.geo.sound_speed + device_delay
                x = np.fft.irfft(source * np.exp(-2j * np.pi * freqs * delay_s), n) * amp
                block[:, ch] = x + rng.normal(0, np.std(x) * 10.0 ** (-snr / 20.0), n)
            out[arr_id] = block
        return out

    def _source_wave(self, freq, t):
        """Waveform of the virtual source: the tone and its harmonics (amplitude 1/h) below Nyquist."""
        h = np.arange(1, self.sim_harmonics + 1)
        h = h[h * freq < self.sample_rate / 2.0]
        return np.sum(np.sin(2.0 * np.pi * freq * h[:, None] * np.asarray(t)[None, :]) / h[:, None], axis=0)

    def _generate_simulated_blocks(self) -> Dict[str, np.ndarray]:
        """Synthesize wave propagation from the virtual target to all active microphones."""
        target_pos, freq, snr = self._simulation_state()

        t = np.arange(self.blocksize) / self.sample_rate
        out = {}

        for arr_id, arr in self.geo.arrays.items():
            if arr_id not in self.enabled_arrays:
                continue
            n_channels = 8 if arr.array_type == "uma8" else 16
            block = np.zeros((self.blocksize, n_channels), dtype=np.float32)

            target3 = np.array([target_pos[0], target_pos[1], self.sim_target_height_m])
            for ch in arr.mic_positions:
                if ch >= n_channels:
                    continue
                # Spherical propagation delay, in 3D: the mics of a vertical board sit at
                # different heights, which is what gives the elevation (and so the height z)
                dist = np.linalg.norm(target3 - self.geo.mic_position_3d(arr_id, ch))
                delay_s = dist / SOUND_SPEED
                # Inverse-square amplitude scaling + phase shift
                amp = 0.5 / max(0.5, dist)
                tone = amp * self._source_wave(freq, t - delay_s)

                # Additive sensor noise
                noise_amp = amp * (10.0 ** (-snr / 20.0))
                noise = np.random.normal(0, noise_amp, self.blocksize)
                block[:, ch] = tone + noise

            out[arr_id] = block

        return out
