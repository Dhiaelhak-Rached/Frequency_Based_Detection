#!/usr/bin/env python3
"""2D Tactical Radar GUI for frequency-locked dual-array acoustic triangulation.

Displays real-time FFT spectrum, live drone telemetry, and a top-down 2D
tactical map plotting the physical rig and one validated bearing to the
triangulated (X, Y) target position.
"""

import json
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import Dict

import numpy as np

from geometry import RigGeometry, vector_to_bearing
from detector import FrequencyDetector
from doa_engine import ArrayDOA
from triangulation import Triangulator
from audio_manager import MultiDeviceAudioManager
from cross_array import CrossArrayLocator
from target_detector import TargetDetector
from sync_events import SyncEventDetector, describe_event, describe_sync

# Color Palette
BG = "#161b22"
PANEL = "#21262d"
BORDER = "#30363d"
FG = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#58a6ff"
WARN = "#f85149"
OK = "#3fb950"
RAY_FRONT = "#3fb950"  # Green
RAY_LEFT = "#58a6ff"   # Blue
RAY_RIGHT = "#d29922"  # Orange
GRID_COLOR = "#212b36"


class TacticalGUI:
    def __init__(self, root: tk.Tk, geometry: RigGeometry, simulate: bool = False):
        self.root = root
        self.geo = geometry
        self.simulate = simulate

        root.title("Acoustic Drone Tactical Radar — Dual-Array Triangulation")
        root.configure(bg=BG)
        root.geometry("1180x760")
        root.minsize(950, 650)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Core Engines
        self.detector = FrequencyDetector(
            sample_rate=geometry.sample_rate,
            block_duration=0.2,
            average_blocks=4,
            threshold_dbfs=-65.0,
        )
        self.doa_engines: Dict[str, ArrayDOA] = {}
        for arr_id in self.geo.arrays:
            # With its mic heights, each vertical board also measures the elevation (-> height z)
            self.doa_engines[arr_id] = ArrayDOA.from_geometry(geometry, arr_id, freq_lo=200.0, freq_hi=16000.0)
        self.triangulator = Triangulator(geometry=geometry, min_prominence=1.4)
        # Frames averaged for the height z in the dual / single modes (`doa.height_average_frames`):
        # like the 5-frame bearing track, so z follows a moving source
        self.height_average_frames = int(geometry.cfg.get("doa", {}).get("height_average_frames", 5))
        self.audio_mgr = MultiDeviceAudioManager(
            geometry=geometry,
            sample_rate=geometry.sample_rate,
            block_duration=0.2,
            simulate=simulate,
        )
        self.set_cross_pairs(None)

        self.is_active = False
        # latest estimate shown: {"method", "bearing", "origin", "origin_z", "x", "y", "z", "elevation", "range"}
        self.last_fix = None
        self.array_heights = {a: float(np.mean(list(arr.mic_heights.values()) or [0.0])) for a, arr in self.geo.arrays.items()}
        self.rig_height = float(np.mean([h for arr in self.geo.arrays.values() for h in arr.mic_heights.values()] or [0.0]))
        self.omni = None  # 3D omnisphere window
        self.map_transform = None  # (origin x px, origin y px, px per metre, width, height) of the last map
        self.map_scale = 90.0  # pixels per meter
        self.map_center_offset_y = 220  # offset origin downwards on canvas

        self._build_ui()
        # Pause between two processed frames (ms, `gui.update_interval_ms`): the display loop runs
        # processing + this pause, so a long pause adds to the tracking delay
        self.update_interval_ms = int(geometry.cfg.get("gui", {}).get("update_interval_ms", 100))
        self.frame_stats = {}  # latency of the last frame, shown in the GUI and the log
        # Moving source: show the tracked bearing extrapolated to the present instant, which
        # compensates the processing latency (`tracking.predict_to_now`)
        self.predict_to_now = bool(geometry.cfg.get("tracking", {}).get("predict_to_now", False))
        self.frame_log_path = None  # set by `main.py gui --frame-log PATH`
        self.root.after(self.update_interval_ms, self._update_loop)

    def _build_ui(self):
        # 1. Top Header & Telemetry Bar
        top_frame = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        top_frame.pack(fill="x", padx=10, pady=(10, 6))

        self.status_lbl = tk.Label(
            top_frame,
            text="STANDBY" if not self.simulate else "SIMULATION ACTIVE",
            font=("Helvetica", 14, "bold"),
            bg="#2d333b",
            fg=OK if self.simulate else MUTED,
            padx=16,
            pady=8,
        )
        self.status_lbl.pack(side="left", padx=8, pady=8)

        # Telemetry metrics
        self.lbl_freq = self._create_metric(top_frame, "DETECTED FREQ", "---.- Hz")
        self.lbl_level = self._create_metric(top_frame, "SIGNAL LEVEL", "---.- dBFS")
        self.lbl_range = self._create_metric(top_frame, "RANGE", "-.-- m")
        self.lbl_bearing = self._create_metric(top_frame, "BEARING", "---.-°")
        self.lbl_coords = self._create_metric(top_frame, "COORDINATES (X, Y)", "X: -.--  Y: -.--")
        # Height of the source (same reference as the arrays' height_m), with each array's own value
        self.lbl_z = self._create_metric(top_frame, "HEIGHT Z", "-.-- m")
        self.lbl_z_detail = tk.Label(self.lbl_z.master, text="", font=("Monospace", 8), bg=PANEL, fg=MUTED)
        self.lbl_z_detail.pack(anchor="w")

        # 2. Main Visual Body (Spectrum on Left, Radar Map on Right)
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        # Left: Spectrum Canvas
        spec_frame = tk.LabelFrame(body, text=" Real-Time Spectrum (Narrowband Filter) ", bg=BG, fg=FG,
                                   font=("Helvetica", 10, "bold"), highlightbackground=BORDER)
        spec_frame.pack(side="left", fill="both", expand=False, padx=(0, 6))
        self.canvas_spec = tk.Canvas(spec_frame, width=380, height=480, bg="#0d1117", highlightthickness=0)
        self.canvas_spec.pack(fill="both", expand=True, padx=4, pady=4)

        # Right: 2D Tactical Radar Canvas
        radar_frame = tk.LabelFrame(body, text=" 2D Tactical Spatial Map (Top-Down Triangulation) ", bg=BG, fg=FG,
                                    font=("Helvetica", 10, "bold"), highlightbackground=BORDER)
        radar_frame.pack(side="right", fill="both", expand=True)
        self.canvas_radar = tk.Canvas(radar_frame, width=680, height=480, bg="#0d1117", highlightthickness=0)
        self.canvas_radar.pack(fill="both", expand=True, padx=4, pady=4)

        # 3. Bottom Controls Panel
        ctrl = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        ctrl.pack(fill="x", padx=10, pady=(6, 10))

        # Top row of controls: Audio Device Mapping
        dev_row = tk.Frame(ctrl, bg=PANEL)
        dev_row.pack(fill="x", padx=8, pady=(6, 2))

        tk.Label(dev_row, text="Mic Device IDs:", font=("Helvetica", 9, "bold"), bg=PANEL, fg=ACCENT).pack(side="left", padx=(0, 8))

        tk.Label(dev_row, text=f"Front ({self._array_name('front')}):", bg=PANEL, fg=FG).pack(side="left", padx=(4, 2))
        # Empty = bound by USB port (identify-arrays) or by name; an index typed here is checked
        default_front = str(self.geo.cfg.get("arrays", {}).get("front", {}).get("device_index", ""))
        self.var_dev_front = tk.StringVar(value=default_front)
        tk.Entry(dev_row, textvariable=self.var_dev_front, width=4, bg="#0d1117", fg=FG, insertbackground=FG).pack(side="left")

        tk.Label(dev_row, text=f"{self._array_name('left')}:", bg=PANEL, fg=FG).pack(side="left", padx=(10, 2))
        default_left = str(self.geo.cfg.get("arrays", {}).get("left", {}).get("device_index", ""))
        self.var_dev_left = tk.StringVar(value=default_left)
        tk.Entry(dev_row, textvariable=self.var_dev_left, width=4, bg="#0d1117", fg=FG, insertbackground=FG).pack(side="left")

        # Height of the simulated source (m, same reference as height_m)
        tk.Label(dev_row, text="Sim Z (m):", bg=PANEL, fg=FG).pack(side="left", padx=(14, 2))
        self.var_sim_z = tk.StringVar(value=f"{self.audio_mgr.sim_target_height_m:.2f}")
        entry_sim_z = tk.Entry(dev_row, textvariable=self.var_sim_z, width=5, bg="#0d1117", fg=FG, insertbackground=FG)
        entry_sim_z.pack(side="left")
        entry_sim_z.bind("<Return>", lambda e: self.on_sim_height())
        entry_sim_z.bind("<FocusOut>", lambda e: self.on_sim_height())

        # Live 3D view: the source on a sphere around the rig, coloured by its height z
        tk.Button(dev_row, text="OMNISPHÈRE 3D", font=("Helvetica", 9, "bold"), bg="#21262d", fg=ACCENT,
                  activebackground="#30363d", activeforeground=FG, relief="solid", bd=1, padx=6,
                  command=self.open_omnisphere).pack(side="left", padx=(14, 0))

        # Bearing Kalman filter on/off (Cross Array): off, the direction is the median track
        self.btn_kalman = tk.Button(dev_row, font=("Helvetica", 9, "bold"), fg="#ffffff", relief="solid", bd=1,
                                    padx=6, command=self.on_toggle_kalman)
        self.btn_kalman.pack(side="left", padx=(8, 0))
        self._refresh_kalman_button()

        # Cross-array software synchronisation status and instructions
        self.sync_lbl = tk.Label(dev_row, text="", bg=PANEL, fg=MUTED, font=("Monospace", 9, "bold"), anchor="w")
        self.sync_lbl.pack(side="left", padx=(20, 0), fill="x", expand=True)


        # Bottom row of controls: Filter settings & Action buttons
        act_row = tk.Frame(ctrl, bg=PANEL)
        act_row.pack(fill="x", padx=8, pady=(4, 6))

        self.btn_toggle = tk.Button(
            act_row, text="START LISTENING", font=("Helvetica", 11, "bold"),
            bg="#238636", fg="#ffffff", activebackground="#2ea043",
            padx=14, pady=4, command=self.on_toggle_listening, relief="flat",
        )
        self.btn_toggle.pack(side="left", padx=(0, 10))

        # Band Low
        tk.Label(act_row, text="Band Low (Hz):", font=("Helvetica", 9, "bold"), bg=PANEL, fg=ACCENT).pack(side="left", padx=(4, 2))
        self.var_low = tk.StringVar(value=str(self.geo.cfg["default_detection"]["target_low_hz"]))
        entry_low = tk.Entry(act_row, textvariable=self.var_low, width=7, font=("Monospace", 9, "bold"), bg="#0d1117", fg=FG, insertbackground=FG)
        entry_low.pack(side="left")
        entry_low.bind("<Return>", lambda e: self.on_apply_band())

        # Band High
        tk.Label(act_row, text="Band High (Hz):", font=("Helvetica", 9, "bold"), bg=PANEL, fg=ACCENT).pack(side="left", padx=(10, 2))
        self.var_high = tk.StringVar(value=str(self.geo.cfg["default_detection"]["target_high_hz"]))
        entry_high = tk.Entry(act_row, textvariable=self.var_high, width=7, font=("Monospace", 9, "bold"), bg="#0d1117", fg=FG, insertbackground=FG)
        entry_high.pack(side="left")
        entry_high.bind("<Return>", lambda e: self.on_apply_band())

        # Apply Band button
        btn_apply = tk.Button(
            act_row, text="Apply Band", font=("Helvetica", 9, "bold"),
            bg="#21262d", fg=ACCENT, activebackground="#30363d", activeforeground=FG,
            padx=6, pady=2, command=self.on_apply_band, relief="solid", bd=1
        )
        btn_apply.pack(side="left", padx=(6, 12))

        # Threshold
        tk.Label(act_row, text="Thresh (dBFS):", bg=PANEL, fg=FG).pack(side="left", padx=(4, 2))
        self.var_thresh = tk.StringVar(value=str(self.geo.cfg["default_detection"]["threshold_dbfs"]))
        tk.Entry(act_row, textvariable=self.var_thresh, width=5, bg="#0d1117", fg=FG, insertbackground=FG).pack(side="left")

        # Averaging
        tk.Label(act_row, text="Avg:", bg=PANEL, fg=FG).pack(side="left", padx=(8, 2))
        self.var_avg = tk.StringVar(value=str(self.geo.cfg["default_detection"]["average_blocks"]))
        tk.Entry(act_row, textvariable=self.var_avg, width=3, bg="#0d1117", fg=FG, insertbackground=FG).pack(side="left")

        # Simulation Toggle
        self.var_sim = tk.BooleanVar(value=self.simulate)
        chk_sim = tk.Checkbutton(
            act_row, text="Simulation Mode", variable=self.var_sim, bg=PANEL, fg=FG,
            selectcolor="#0d1117", activebackground=PANEL, activeforeground=FG,
            command=self.on_toggle_sim,
        )
        chk_sim.pack(side="left", padx=(14, 8))

        self.var_front_only = tk.BooleanVar(value=False)
        chk_front = tk.Checkbutton(
            act_row, text=f"{self._array_name('front')} Only", variable=self.var_front_only, bg=PANEL, fg=FG,
            selectcolor="#0d1117", activebackground=PANEL, activeforeground=FG,
            command=lambda: self.on_array_mode_change("front"),
        )
        chk_front.pack(side="left", padx=(4, 8))

        self.var_left_only = tk.BooleanVar(value=False)
        chk_left = tk.Checkbutton(
            act_row, text=f"{self._array_name('left')} Only", variable=self.var_left_only, bg=PANEL, fg=FG,
            selectcolor="#0d1117", activebackground=PANEL, activeforeground=FG,
            command=lambda: self.on_array_mode_change("left"),
        )
        chk_left.pack(side="left", padx=(4, 8))

        # Dual-array mode: both arrays run together and their rays are triangulated
        self.var_dual = tk.BooleanVar(value=True)
        chk_dual = tk.Checkbutton(
            act_row, text="Dual Array", variable=self.var_dual, bg=PANEL, fg=FG,
            selectcolor="#0d1117", activebackground=PANEL, activeforeground=FG,
            command=lambda: self.on_array_mode_change("dual"),
        )
        chk_dual.pack(side="left", padx=(4, 8))

        # Cross-array mode: every microphone of the rig forms one array (joint SRP over every pair)
        self.var_cross = tk.BooleanVar(value=False)
        chk_cross = tk.Checkbutton(
            act_row, text="Cross Array", variable=self.var_cross, bg=PANEL, fg=FG,
            selectcolor="#0d1117", activebackground=PANEL, activeforeground=FG,
            command=lambda: self.on_array_mode_change("cross"),
        )
        chk_cross.pack(side="left", padx=(4, 4))

        # Pair set used by the cross-array mode: the intra pairs (no sync) or every pair
        n_intra, n_all = self._pair_counts()
        self.pair_choices = {
            f"{n_intra} intra pairs": "intra",
            f"{n_all} pairs (sync by claps)": "all",
        }
        current = next(label for label, value in self.pair_choices.items() if value == self.cross_locator.pairs)
        self.var_pairs = tk.StringVar(value=current)
        pairs_box = ttk.Combobox(act_row, textvariable=self.var_pairs, values=list(self.pair_choices),
                                 state="readonly", width=24)
        pairs_box.pack(side="left", padx=(0, 8))
        pairs_box.bind("<<ComboboxSelected>>", lambda e: self.on_pairs_change())

        # Known horizontal distance to the source (m): with the intra pairs, the height z is
        # computed from it (z = z_array + d * tan(elevation)); empty = unknown
        tk.Label(act_row, text="Dist (m):", bg=PANEL, fg=FG).pack(side="left", padx=(4, 2))
        self.var_known_range = tk.StringVar(value="")
        entry_range = tk.Entry(act_row, textvariable=self.var_known_range, width=5, bg="#0d1117", fg=FG, insertbackground=FG)
        entry_range.pack(side="left", padx=(0, 8))
        entry_range.bind("<Return>", lambda e: self.on_known_range())
        entry_range.bind("<FocusOut>", lambda e: self.on_known_range())
        for single_var in (self.var_front_only, self.var_left_only, self.var_cross):
            single_var.trace_add("write", self._sync_dual_checkbox)

        # Scale slider
        tk.Label(act_row, text="Zoom:", bg=PANEL, fg=FG).pack(side="right", padx=(4, 2))
        self.slider_zoom = tk.Scale(
            act_row, from_=30, to=200, orient="horizontal", showvalue=0, bg=PANEL,
            troughcolor="#0d1117", highlightthickness=0, length=80, command=self.on_zoom_change
        )
        self.slider_zoom.set(int(self.map_scale))
        self.slider_zoom.pack(side="right", padx=4)

    def _create_metric(self, parent: tk.Frame, title: str, init_val: str) -> tk.Label:
        box = tk.Frame(parent, bg=PANEL)
        box.pack(side="left", padx=12, pady=4)
        tk.Label(box, text=title, font=("Helvetica", 8), bg=PANEL, fg=MUTED).pack(anchor="w")
        val_lbl = tk.Label(box, text=init_val, font=("Monospace", 12, "bold"), bg=PANEL, fg=FG)
        val_lbl.pack(anchor="w")
        return val_lbl

    def on_zoom_change(self, val):
        self.map_scale = float(val)

    def on_toggle_sim(self):
        self.simulate = self.var_sim.get()
        self.audio_mgr.simulate = self.simulate
        if self.simulate:
            self.status_lbl.configure(text="SIMULATION ACTIVE", fg=OK)
        else:
            self.status_lbl.configure(text="STANDBY" if not self.is_active else "LISTENING", fg=FG)

    def _array_name(self, arr_id):
        arr = self.geo.arrays.get(arr_id)
        return arr.name if arr is not None else arr_id

    def _pair_counts(self):
        """(intra pairs, every pair) of the cross-array locator, from the rig's microphones."""
        loc = self.cross_locator
        return int(loc.intra_mask.sum() // 2), int(loc.n_mics * (loc.n_mics - 1) // 2)

    def _device_map(self):
        return {
            "front": self.var_dev_front.get().strip(),
            "left": self.var_dev_left.get().strip(),
        }

    def _selected_array_ids(self):
        if self.var_front_only.get():
            return ["front"]
        if self.var_left_only.get():
            return ["left"]
        return list(self.geo.arrays)

    def _sync_dual_checkbox(self, *_):
        self.var_dual.set(not (self.var_front_only.get() or self.var_left_only.get() or self.var_cross.get()))

    def set_cross_pairs(self, pairs):
        """(Re)build the cross-array locator; pairs is "intra", "all" or None for rig_config."""
        self.cross_locator = CrossArrayLocator.from_config(self.geo, pairs=pairs)
        self.target_detector = TargetDetector.from_config(self.geo.cfg, self.geo.sample_rate)
        self.cross_integration_s = float(self.geo.cfg.get("target_detection", {}).get("integration_s", 1.0))
        self.sync_detector = SyncEventDetector.from_config(self.geo, self.audio_mgr.clock_sync.reference_id)
        self.last_sync_event = ""
        if hasattr(self, "var_known_range"):
            self.on_known_range()
        if hasattr(self, "var_pairs"):
            self.var_pairs.set(next(label for label, value in self.pair_choices.items() if value == self.cross_locator.pairs))
        if hasattr(self, "btn_kalman"):
            self._refresh_kalman_button()

    def open_omnisphere(self):
        from omnisphere_view import OmnisphereView
        if self.omni is not None and self.omni.is_open:
            self.omni.win.lift()
            return
        self.omni = OmnisphereView(self.root, self)

    def on_sim_height(self):
        try:
            self.set_sim_height(float(self.var_sim_z.get()))
        except ValueError:
            self.var_sim_z.set(f"{self.audio_mgr.sim_target_height_m:.2f}")

    def set_sim_height(self, z):
        """Height of the simulated source (m)."""
        self.audio_mgr.set_simulation_target(z=float(z))
        self.var_sim_z.set(f"{float(z):.2f}")

    def on_known_range(self):
        text = self.var_known_range.get().strip()
        try:
            value = float(text) if text else None
        except ValueError:
            return
        self.cross_locator.known_range_m = value if value and value > 0 else None

    def on_pairs_change(self):
        pairs = self.pair_choices[self.var_pairs.get()]
        if pairs == self.cross_locator.pairs:
            return
        # The capture keeps running: its clock model and past claps stay valid
        self.set_cross_pairs(pairs)
        self._clear_target_telemetry()
        print(f"[CROSS] pair set changed to {pairs} ({self.cross_locator.n_pairs} pairs)", flush=True)

    def on_array_mode_change(self, selected):
        if selected == "front" and self.var_front_only.get():
            self.var_left_only.set(False)
            self.var_cross.set(False)
        elif selected == "left" and self.var_left_only.get():
            self.var_front_only.set(False)
            self.var_cross.set(False)
        elif selected == "cross" and self.var_cross.get():
            self.var_front_only.set(False)
            self.var_left_only.set(False)
        elif selected == "dual":
            # Dual is the mode with no single-array selection; clicking it always enters it.
            self.var_front_only.set(False)
            self.var_left_only.set(False)
            self.var_cross.set(False)
        self._sync_dual_checkbox()
        self._clear_target_telemetry()
        for doa_eng in self.doa_engines.values():
            doa_eng.reset()
        self.cross_locator.reset()
        self.target_detector.reset()
        self.sync_detector.reset()
        self.last_sync_event = ""
        self.audio_mgr.enabled_arrays = set(self._selected_array_ids())
        if self.is_active:
            self.audio_mgr.stop()
            self.audio_mgr.start(device_map=self._device_map(), array_ids=self._selected_array_ids())
            self.status_lbl.configure(text="SEARCHING...", fg=ACCENT)

    def on_toggle_listening(self):
        if not self.is_active:
            try:
                low = float(self.var_low.get())
                high = float(self.var_high.get())
                thresh = float(self.var_thresh.get())
                avg = int(self.var_avg.get())
            except ValueError:
                return

            self.detector.set_parameters(threshold_dbfs=thresh, average_blocks=avg)
            self.save_config()
            self.audio_mgr.start(device_map=self._device_map(), array_ids=self._selected_array_ids())
            self.sync_detector.reset()  # the streams restarted: their alignment is measured again
            self.last_sync_event = ""
            self.is_active = True
            self.btn_toggle.configure(text="STOP", bg=WARN, activebackground="#da3633")
            self.status_lbl.configure(text="SEARCHING...", fg=ACCENT)
        else:
            self.audio_mgr.stop()
            self.is_active = False
            self.btn_toggle.configure(text="START LISTENING", bg="#238636", activebackground="#2ea043")
            self.status_lbl.configure(text="STANDBY", fg=MUTED)

    def on_apply_band(self):
        try:
            low = float(self.var_low.get())
            high = float(self.var_high.get())
            thresh = float(self.var_thresh.get())
            avg = int(self.var_avg.get())
            self.detector.set_parameters(threshold_dbfs=thresh, average_blocks=avg)
            self.save_config()
            sim_txt = ""
            if self.simulate and "tone_hz" not in self.geo.cfg.get("simulation", {}):
                # The simulated source emits in the band being watched (its centre)
                self.audio_mgr.set_simulation_target(freq_hz=0.5 * (low + high))
                sim_txt = f" (sim tone {self.audio_mgr.sim_freq_hz:g} Hz)"
            self.status_lbl.configure(text=f"BAND UPDATED: {low:g}-{high:g} Hz{sim_txt}", fg=ACCENT)
        except ValueError:
            pass

    def _refresh_kalman_button(self):
        on = self.cross_locator.tracker is not None
        self.btn_kalman.configure(text="KALMAN ON" if on else "KALMAN OFF",
                                  bg="#238636" if on else "#30363d", activebackground="#2ea043" if on else "#484f58")

    def on_toggle_kalman(self):
        """Kalman filter of the Cross Array bearing on/off; the choice is saved in rig_config.json."""
        want = self.cross_locator.tracker is None
        on = self.cross_locator.set_tracking(want)
        self._refresh_kalman_button()
        if want and not on:
            self.status_lbl.configure(text="KALMAN: no `tracking` settings in rig_config.json", fg=WARN)
            return
        self.save_config()
        mode = "ON (smoothed, predicted to now)" if on else "OFF (median track, no prediction)"
        self.status_lbl.configure(text=f"KALMAN {mode}", fg=OK if on else ACCENT)
        print(f"[TRACKING] {time.strftime('%H:%M:%S')} Kalman {mode}", flush=True)

    def save_config(self):
        """Save the settings this window owns (band, threshold, averaging, typed device indices,
        Kalman on/off) into rig_config.json as it is on disk now.

        Only these keys are written: the rest of the file may have been changed since this window
        opened (clap calibration, USB ports), and writing the copy loaded at start-up would put
        the old geometry or the old board order back without any visible sign.
        """
        try:
            det = self.geo.cfg["default_detection"]
            det["target_low_hz"] = float(self.var_low.get())
            det["target_high_hz"] = float(self.var_high.get())
            det["threshold_dbfs"] = float(self.var_thresh.get())
            det["average_blocks"] = int(self.var_avg.get())
            with open(self.geo.config_path) as f:
                disk = json.load(f)
            disk.setdefault("default_detection", {}).update(
                {k: det[k] for k in ("target_low_hz", "target_high_hz", "threshold_dbfs", "average_blocks")})
            # A device index is saved only when one is typed (empty = bound by USB port or name)
            for arr_id, var in (("front", self.var_dev_front), ("left", self.var_dev_left)):
                text = var.get().strip()
                if arr_id in self.geo.cfg.get("arrays", {}) and text.isdigit():
                    self.geo.cfg["arrays"][arr_id]["device_index"] = int(text)
                    disk.setdefault("arrays", {}).setdefault(arr_id, {})["device_index"] = int(text)
            if "enabled" in self.geo.cfg.get("tracking", {}) and "tracking" in disk:
                disk["tracking"]["enabled"] = self.geo.cfg["tracking"]["enabled"]
            with open(self.geo.config_path, "w") as f:
                json.dump(disk, f, indent=2)
        except Exception:
            pass

    def _update_loop(self):
        try:
            if self.is_active or self.simulate:
                self._process_frame()
        except Exception:
            # One bad frame must not stop the display loop
            import traceback
            traceback.print_exc()
        finally:
            self.root.after(self.update_interval_ms, self._update_loop)

    def _process_frame(self):
        try:
            low = float(self.var_low.get())
            high = float(self.var_high.get())
        except ValueError:
            low, high = 900.0, 1100.0

        if self.var_cross.get():
            self._process_cross_frame(low, high)
            return

        blocks = self.audio_mgr.get_latest_blocks()
        if not blocks:
            return

        # 1. Frequency Detection (on front array ch0 or first available block)
        det_block = blocks.get("front", next(iter(blocks.values())))
        det_ch = det_block[:, 0]
        det_res = self.detector.process(det_ch, low, high)

        # 2. Narrowband DOA for each selected array
        bearings = {}
        prominences = {}
        doa_errors = {}
        doa_results = {}
        selected_ids = self._selected_array_ids()
        for arr_id in selected_ids:
            if arr_id in blocks:
                doa_eng = self.doa_engines[arr_id]
                target_f = det_res.peak_freq if det_res.detected else None
                res = doa_eng.estimate(blocks[arr_id], target_freq=target_f, band=(low, high))
                doa_results[arr_id] = res
                bearings[arr_id] = res.global_angle_deg
                prominences[arr_id] = res.prominence
                doa_errors[arr_id] = res.error

        single_array_id = selected_ids[0] if len(selected_ids) == 1 else None
        single_doa = doa_results.get(single_array_id) if single_array_id else None
        if single_doa is not None or not det_res.detected:
            tri_res = self.triangulator.triangulate({}, {})
        else:
            tri_res = self.triangulator.triangulate(
                bearings,
                prominences,
                stable={arr_id: res.stable for arr_id, res in doa_results.items()},
            )

        # 3. Height z above the horizontal point given by the azimuths
        height = None
        if det_res.detected:
            height = self._height_fix({a: blocks[a] for a in selected_ids if a in blocks}, det_res.peak_freq,
                                      tri_res, single_doa, single_array_id)

        # 4. Update Telemetry & UI
        self._update_telemetry(det_res, tri_res, doa_errors, single_doa, single_array_id, height)
        self._draw_spectrum(det_res)
        self._draw_tactical_map(tri_res, single_doa if det_res.detected else None, single_array_id, height=height)

    def _single_locked(self, single_doa):
        return single_doa.global_angle_deg is not None and (single_doa.prominence >= 1.4 or single_doa.stable)

    def _height_fix(self, blocks, freq, tri, single_doa, single_array_id):
        """Height z of the source above the horizontal point the azimuths give, from the elevation
        each array measures (`CrossArrayLocator.height_above`, intra pairs: no synchronisation).

        Dual: the rays' crossing; with the Dist field, the point at that distance from the rig
        origin along the triangulated bearing. Single array: its bearing at the Dist distance from
        that array (one array alone gives no distance). None without such a point."""
        d = self.cross_locator.known_range_m
        if single_doa is not None:
            if not d or not self._single_locked(single_doa):
                return None
            origin, bearing = np.asarray(self.geo.arrays[single_array_id].center, dtype=float), single_doa.global_angle_deg
        elif tri.success and tri.x is not None and tri.y is not None:
            origin, bearing = np.zeros(2), tri.bearing_deg
        else:
            return None
        if d:
            xy, source = origin + d * np.array([np.sin(np.deg2rad(bearing)), np.cos(np.deg2rad(bearing))]), "known range"
        else:
            xy, source = np.array([tri.x, tri.y]), "triangulated"
        h = self.cross_locator.height_above(blocks, freq, xy, average_frames=self.height_average_frames)
        if h is not None:
            h.update(source=source, d=float(np.hypot(*(xy - origin))), xy=(float(xy[0]), float(xy[1])))
        return h

    def _show_height(self, h, hint=""):
        """HEIGHT Z box: z, each array's own z, and where the horizontal distance came from."""
        if h is None or h.get("z") is None:
            self.lbl_z.configure(text="-.-- m", fg=MUTED)
            self.lbl_z_detail.configure(text=hint)
            return
        how = {"known range": "Dist entered", "triangulated": "d triangulated",
               "rays": "d from the rays' crossing"}.get(h.get("source"), h.get("source") or "")
        per = " / ".join(f"{self.geo.arrays[a].name.split()[0]} {z:+.2f}" for a, z in (h.get("z_by_array") or {}).items())
        self.lbl_z.configure(text=f"{h['z']:+.2f} m", fg=OK)
        self.lbl_z_detail.configure(text=" | ".join(t for t in (per, f"d {h['d']:.1f} m {how}") if t))

    def _process_cross_frame(self, low, high):
        """One frame of cross-array processing on software-synchronised blocks."""
        t_start = time.monotonic()
        n = int(self.cross_integration_s * self.geo.sample_rate)
        aligned = self.audio_mgr.get_aligned_blocks(n)
        if aligned is None:
            self.status_lbl.configure(text="CROSS ARRAY / SYNCING CLOCKS...", fg=ACCENT, bg="#1a2733")
            return
        blocks, residual, info = aligned
        loc = self.cross_locator
        if loc.pairs == "all":
            report = self.sync_detector.process(blocks, residual, info, self.audio_mgr.clock_sync)
            if report is not None:
                self.last_sync_event = describe_event(report)
                print(f"[SYNC EVENT] {self.last_sync_event}", flush=True)
                aligned = self.audio_mgr.get_aligned_blocks(n)
                if aligned is None:
                    return
                blocks, residual, info = aligned
            status = describe_sync(info, self.audio_mgr.clock_sync, self.sync_detector)
            text = status + (f"   |   last: {self.last_sync_event}" if self.last_sync_event else "")
            self.sync_lbl.configure(text=text, fg=OK if info["synced"] else WARN)
        else:
            self.sync_lbl.configure(text=f"{int(loc.intra_mask.sum() // 2)} intra pairs: no synchronisation needed", fg=MUTED)
        sync_text = self.sync_lbl.cget("text")
        self.cross_active_pairs = loc.n_pairs if (loc.pairs == "all" and info["synced"]) else int(loc.intra_mask.sum() // 2)
        det_res = self.target_detector.process(blocks, loc.channels, low, high)
        frame_time = info.get("frame_time_s")
        res = loc.estimate(blocks, det_res.peak_freq if det_res.detected else None, residual,
                           cross_enabled=info["synced"], sync_epoch=info.get("sync_epoch"),
                           frame_time_s=frame_time, track=False)
        self._last_ray_crossing = None
        if det_res.detected and res.success and res.direction_only and not loc.known_range_m:
            self._cross_height_from_rays(blocks, det_res.peak_freq, (low, high), res)
        use_frame = self._follow_close_rays(res, frame_time)
        if use_frame and res.success and res.direction_only and loc.tracker is not None and frame_time is not None:
            # The bearing comes from the pair map: it uses both boards at once, so a board's mirror
            # image is outvoted. The rays of one board alone cannot tell front from back; they only
            # give the distance (and z) when they cross.
            res.bearing_deg, res.bearing_rate_deg_s = loc.track_bearing(res.bearing_measured_deg, frame_time)
        self._frame_latency(t_start, info, n)
        if (self.predict_to_now and res.success and res.direction_only and loc.tracker is not None
                and info.get("frame_time_s") is not None and not getattr(res, "held", False)):
            now_bearing = loc.tracker.predict(info["frame_time_s"] + self.frame_stats["latency_s"])  # present instant
            if now_bearing is not None:
                res.bearing_deg = now_bearing
        if res.success and res.bearing_deg is not None:
            self._last_shown_bearing = res.bearing_deg
        self.sync_lbl.configure(text=f"{sync_text}   |   {self.frame_stats['text']}")
        self._write_frame_log(det_res, res, info)
        self._log_cross_frame(det_res, res, info)
        self._update_cross_telemetry(det_res, res)
        self._draw_spectrum(det_res)
        self._draw_tactical_map(None, cross=res)

    def _cross_height_from_rays(self, blocks, freq, band, res):
        """Intra pairs, no Dist: the distance for z from the arrays' own azimuths crossed in closed
        form (each board's azimuth scanned under its elevation, as in Dual), instead of the
        locator's range grid (`intra_range_m`, which starts at several metres). When the rays
        cross too flat (distant source) the locator's own triangulated distance is kept."""
        doa = {a: self.doa_engines[a].estimate(blocks[a], target_freq=freq, band=band)
               for a in self.cross_locator.array_ids if a in blocks}
        self._last_rays = {a: (r.global_angle_deg, r.prominence, r.stable, r.elevation_deg) for a, r in doa.items()}
        tri = self.triangulator.triangulate({a: r.global_angle_deg for a, r in doa.items()},
                                            {a: r.prominence for a, r in doa.items()},
                                            stable={a: r.stable for a, r in doa.items()})
        if tri.success and tri.x is not None and tri.y is not None:
            self._last_ray_crossing = (float(tri.x), float(tri.y))
        h = self._height_fix(blocks, freq, tri, None, None)
        if h is None:
            return
        res.z_m, res.z_by_array, res.range_m, res.z_source = h["z"], h["z_by_array"], h["d"], "rays"
        res.elevation_by_array = h["elevation_by_array"]
        res.ray_xy = (tri.x, tri.y)

    def _follow_close_rays(self, res, frame_time) -> bool:
        """Follow the rays: the direction is where the boards' rays cross.

        Each board's own ray points at the source at any distance, while the pair map can settle
        between the two boards for a close source (they see it under very different angles).
        When the rays cross nearer than `cross_array.ray_bearing_below_m`, the direction from the
        origin to that crossing replaces the map's bearing (before the tracker). 0 or absent = off.

        Frames without such a crossing are treated as noise for `cross_array.ray_hold_s` seconds
        after the last one: they do not move the track, the display holds it. Past that time
        (rays lost, or a distant source whose rays no longer cross) the map's bearing is used.
        Returns False when this frame must not update the track.
        """
        cfg = self.geo.cfg.get("cross_array", {})
        near_m = float(cfg.get("ray_bearing_below_m", 0.0) or 0.0)
        hold_s = float(cfg.get("ray_hold_s", 0.0) or 0.0)
        if near_m <= 0.0 or not res.success or not res.direction_only:
            return True
        xy = getattr(self, "_last_ray_crossing", None)
        if xy is not None and float(np.hypot(*xy)) < near_m:
            bearing = vector_to_bearing(np.asarray(xy, dtype=float))
            res.bearing_measured_deg = bearing
            self._last_ray_time = frame_time
            if self.cross_locator.tracker is None:
                res.bearing_deg = bearing  # no tracker: shown as measured (the map's median track is not used)
            return True
        last = getattr(self, "_last_ray_time", None)
        if hold_s > 0.0 and last is not None and frame_time is not None and 0.0 <= frame_time - last <= hold_s:
            tracker = self.cross_locator.tracker
            held = tracker.predict(frame_time) if tracker is not None and tracker.x is not None else None
            if held is None:
                held = getattr(self, "_last_shown_bearing", None)
            if held is not None:
                res.bearing_deg, res.bearing_measured_deg, res.held = held, held, True
                return False
        return True

    def _write_frame_log(self, det, res, info):
        """One JSON line per cross-array frame (`--frame-log`): raw and tracked bearings, rays,
        latency, to analyse a live test and replay it offline."""
        if not self.frame_log_path:
            return
        tracker = self.cross_locator.tracker
        row = {
            "wall": time.time(), "t": info.get("frame_time_s"), "age": info.get("age_s"),
            "freq": det.peak_freq, "det": bool(det.detected), "snr": det.snr_db,
            "ok": bool(res.success), "err": res.error, "coh": res.coherence,
            "grid": res.bearing_measured_deg, "shown": res.bearing_deg, "rate": res.bearing_rate_deg_s,
            "ray_xy": list(res.ray_xy) if res.ray_xy is not None else None,
            "rays": getattr(self, "_last_rays", None) if res.ray_xy is not None or res.success else None,
            "held": bool(getattr(res, "held", False)),
            "kalman": tracker is not None,
            "kf": None if tracker is None or tracker.x is None else [float(tracker.x[0]), float(tracker.x[1])],
            "latency": self.frame_stats.get("latency_s"), "compute": self.frame_stats.get("compute_s"),
        }
        self._last_rays = None
        with open(self.frame_log_path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")

    def _frame_latency(self, t_start, info, n):
        """How old the shown estimate is: the audio window's centre was captured age_s before this
        frame started (half the window + samples waiting), plus the computing time of the frame."""
        now = time.monotonic()
        compute = now - t_start
        period = now - self.frame_stats.get("t", now)
        age = float(info.get("age_s", 0.0))
        self.frame_stats = {
            "t": now, "compute_s": compute, "audio_age_s": age, "latency_s": age + compute,
            "period_s": period if period > 0 else None,
            "text": (f"latency {age + compute:.2f} s (audio {age:.2f} s, of which window/2 {(n - 1) / 2 / self.geo.sample_rate:.2f} s;"
                     f" compute {compute * 1e3:.0f} ms)" + (f" | {1.0 / period:.1f} frames/s" if period > 0 else "")),
        }

    def _log_cross_frame(self, det, res, info):
        """One console line per second, so a run can be followed and analysed afterwards."""
        now = time.time()
        if now - getattr(self, "_last_log", 0.0) < 1.0:
            return
        self._last_log = now
        sigma = max((v for a, v in info.get("sync_sigma_s", {}).items() if a != self.audio_mgr.clock_sync.reference_id), default=0.0)
        if not res.success:
            where = f"no fix ({res.error}, coherence {res.coherence:.2f})"
        elif res.direction_only:
            z_txt = (f" z {res.z_m:+6.2f} m ({res.z_source}, d {res.range_m:.1f} m, per-array {res.z_by_array})"
                     if res.z_m is not None else "")
            where = (f"bearing {res.bearing_deg:5.1f} deg elevation {res.elevation_deg:+5.1f} deg{z_txt} "
                     f"per-array {res.elevation_by_array} (direction only) coherence {res.coherence:.2f}")
        else:
            where = (f"bearing {res.bearing_deg:5.1f} deg X {res.x:+5.2f} Y {res.y:+5.2f} range {res.range_m:4.2f} "
                     f"elevation {res.elevation_deg:+5.1f} coherence {res.coherence:.2f}")
        snr = f"{det.snr_db:4.1f}" if det.snr_db is not None else " -- "
        lat = self.frame_stats
        print(f"[CROSS] {time.strftime('%H:%M:%S')} latency {lat.get('latency_s', 0):.2f}s compute {lat.get('compute_s', 0) * 1e3:.0f}ms "
              f"pairs {self.cross_active_pairs} synced {int(info['synced'])} "
              f"sync_sigma {sigma * 1e6:7.1f} us | freq {det.peak_freq or 0:6.1f} Hz SNR {snr} det {int(det.detected)} "
              f"kalman {int(self.cross_locator.tracker is not None)} | {where}",
              flush=True)

    def _update_cross_telemetry(self, det, res):
        self._update_signal_metrics(det)
        if det.peak_db is not None and det.snr_db is not None:
            self.lbl_level.configure(text=f"{det.peak_db:5.1f} dBFS / SNR {det.snr_db:4.1f} dB",
                                     fg=WARN if det.detected else FG)
        loc = self.cross_locator
        label = f"CROSS {self.cross_active_pairs} PAIRS"
        if det.detected and res.success:
            rate = f" {res.bearing_rate_deg_s:+.0f}°/s" if res.bearing_rate_deg_s is not None else ""
            self.lbl_bearing.configure(text=f"{res.bearing_deg:5.1f}°{rate}", fg=OK)
            self.last_fix = {"method": f"cross ({self.cross_active_pairs} pairs)", "bearing": res.bearing_deg,
                             "origin": (0.0, 0.0), "x": None if res.direction_only else res.x,
                             "y": None if res.direction_only else res.y, "z": res.z_m, "origin_z": self.rig_height,
                             "elevation": res.elevation_deg, "range": res.range_m if res.direction_only else None}
            self._show_height({"z": res.z_m, "z_by_array": res.z_by_array, "d": res.range_m,
                               "source": res.z_source if res.direction_only else "3D position"})
            if res.direction_only:
                self.status_lbl.configure(text=f"{label} / DIRECTION LOCKED", fg=WARN, bg="#3b1d1d")
                if res.ray_xy is not None:  # distance computed from the two arrays' azimuths
                    self.lbl_range.configure(text=f"{res.range_m:4.2f} m (rays)", fg=OK)
                    self.lbl_coords.configure(text=f"X:{res.ray_xy[0]:+4.2f}m  Y:{res.ray_xy[1]:+4.2f}m (rays)", fg=OK)
                    self.last_fix.update(x=res.ray_xy[0], y=res.ray_xy[1])
                else:
                    self.lbl_range.configure(text="-.-- m (direction only)", fg=MUTED)
                    self.lbl_coords.configure(text=f"DIRECTION ONLY (EL {res.elevation_deg:+.0f}°)", fg=MUTED)
            else:
                lo, hi = res.range_interval_m
                self.status_lbl.configure(text=f"{label} / TARGET LOCKED", fg=WARN, bg="#3b1d1d")
                self.lbl_range.configure(text=f"{res.range_m:4.2f} m [{lo:.1f}-{hi:.1f}]", fg=OK)
                self.lbl_coords.configure(text=f"X:{res.x:+4.2f}m  Y:{res.y:+4.2f}m", fg=OK)
            return
        if det.detected and res.error == "spatial_aliasing":
            status = f"FREQ OK / DOA BLOCKED ABOVE {loc.max_direction_freq_hz:.0f} Hz"
        elif det.detected:
            status = f"{label} / WAITING COHERENT PEAK"
        else:
            self.status_lbl.configure(text=f"{label} / SCANNING", fg=ACCENT, bg="#1a2733")
            self._clear_target_telemetry()
            return
        self.status_lbl.configure(text=status, fg=WARN, bg="#2b2010")
        self._clear_target_telemetry()

    def _clear_target_telemetry(self):
        self.last_fix = None
        self.lbl_range.configure(text="-.-- m", fg=MUTED)
        self.lbl_bearing.configure(text="---.-°", fg=MUTED)
        self.lbl_coords.configure(text="X: -.--  Y: -.--", fg=MUTED)
        self._show_height(None)

    def _update_signal_metrics(self, det):
        if det.peak_freq is not None:
            self.lbl_freq.configure(text=f"{det.peak_freq:6.1f} Hz", fg=WARN if det.detected else FG)
        else:
            self.lbl_freq.configure(text="---.- Hz", fg=FG)

        if det.peak_db is not None:
            self.lbl_level.configure(text=f"{det.peak_db:5.1f} dBFS", fg=WARN if det.detected else FG)

    def _update_telemetry(self, det: FrequencyDetector, tri: Triangulator, doa_errors=None, single_doa=None,
                          single_array_id=None, height=None):
        self._update_signal_metrics(det)

        if single_doa is not None:
            array_label = self._array_name(single_array_id)
            if det.detected and self._single_locked(single_doa):
                self.status_lbl.configure(text=f"{array_label} ONLY / BEARING LOCK", fg=OK, bg="#1a2733")
                self.last_fix = {"method": f"{array_label} only", "bearing": single_doa.global_angle_deg,
                                 "origin": tuple(self.geo.arrays[single_array_id].center),
                                 "origin_z": self.array_heights[single_array_id],
                                 "x": height["xy"][0] if height else None, "y": height["xy"][1] if height else None,
                                 "z": height["z"] if height else None, "elevation": single_doa.elevation_deg}
                self.lbl_range.configure(text="-.-- m", fg=MUTED)
                self.lbl_bearing.configure(text=f"{single_doa.global_angle_deg:5.1f}°", fg=OK)
                el = single_doa.elevation_deg
                self.lbl_coords.configure(text="DIRECTION ONLY" + (f" (EL {el:+.0f}°)" if el is not None else ""), fg=MUTED)
                self._show_height(height, hint="enter Dist (m) for Z")
            elif det.detected:
                if single_doa.error == "spatial_aliasing":
                    max_safe_freq = self.doa_engines[single_array_id].max_direction_freq_hz
                    status = f"FREQ OK / DOA BLOCKED ABOVE {max_safe_freq:.0f} Hz"
                else:
                    status = f"FREQ DETECTED (WAITING {array_label} BEARING)"
                self.status_lbl.configure(text=status, fg=WARN, bg="#2b2010")
                self._clear_target_telemetry()
            else:
                self.status_lbl.configure(text=f"{array_label} ONLY / SCANNING", fg=ACCENT, bg="#1a2733")
                self._clear_target_telemetry()
            return

        if det.detected:
            if tri.success and tri.x is not None and tri.y is not None:
                self.status_lbl.configure(text="TARGET LOCKED", fg=WARN, bg="#3b1d1d")
                self.last_fix = {"method": "dual (ray intersection)", "bearing": tri.bearing_deg, "origin": (0.0, 0.0),
                                 "origin_z": self.rig_height, "x": tri.x, "y": tri.y, "z": height["z"] if height else None}
                self.lbl_range.configure(text=f"{tri.range_m:4.2f} m", fg=OK)
                self.lbl_bearing.configure(text=f"{tri.bearing_deg:5.1f}°", fg=OK)
                self.lbl_coords.configure(text=f"X:{tri.x:+4.2f}m  Y:{tri.y:+4.2f}m", fg=OK)
                self._show_height(height)
            else:
                if doa_errors and all(err == "spatial_aliasing" for err in doa_errors.values()):
                    max_safe_freq = min(self.doa_engines[arr_id].max_direction_freq_hz for arr_id in doa_errors)
                    status = f"FREQ OK / DOA BLOCKED ABOVE {max_safe_freq:.0f} Hz"
                else:
                    status = "FREQ DETECTED (WAITING VALID TRIANGULATION)"
                self.status_lbl.configure(text=status, fg=WARN, bg="#2b2010")
                self._clear_target_telemetry()
        else:
            self.status_lbl.configure(text="SCANNING", fg=ACCENT, bg="#1a2733")
            self._clear_target_telemetry()

    def _draw_spectrum(self, det):
        c = self.canvas_spec
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10:
            w, h = 380, 480

        # Dynamic frequency scale based on user's target band
        max_f = max(4000.0, float(det.band[1]) * 1.25)
        mags = det.mags
        freqs = det.freqs
        if mags is None or len(mags) == 0:
            return

        # Target band highlight
        x_lo = (det.band[0] / max_f) * w
        x_hi = (det.band[1] / max_f) * w
        c.create_rectangle(x_lo, 0, x_hi, h, fill="#1c2430", width=0)
        c.create_line(x_lo, 0, x_lo, h, fill=ACCENT, dash=(2, 2))
        c.create_line(x_hi, 0, x_hi, h, fill=ACCENT, dash=(2, 2))

        # Spectrum line
        db_floor = -100.0
        db_ceil = 0.0
        step = max(1, len(freqs) // 180)
        pts = []
        for i in range(0, len(freqs), step):
            if freqs[i] > max_f:
                break
            px = (freqs[i] / max_f) * w
            db = max(db_floor, min(db_ceil, mags[i]))
            py = h - ((db - db_floor) / (db_ceil - db_floor)) * (h - 20) - 10
            pts.extend([px, py])

        if len(pts) >= 4:
            c.create_line(pts, fill=FG, width=1.5)

        # Threshold line
        py_thresh = h - ((det.threshold_db - db_floor) / (db_ceil - db_floor)) * (h - 20) - 10
        c.create_line(0, py_thresh, w, py_thresh, fill=WARN, dash=(4, 4), width=1)
        c.create_text(w - 65, py_thresh - 8, text=f"Thresh {det.threshold_db:.0f}dB", fill=WARN, font=("Monospace", 8))

        # Peak marker
        if det.peak_freq is not None and det.peak_freq <= max_f:
            px_peak = (det.peak_freq / max_f) * w
            c.create_line(px_peak, 0, px_peak, h, fill=WARN, width=2)
            c.create_text(px_peak + 4, 18, text=f"{det.peak_freq:.0f} Hz", fill=WARN, anchor="w", font=("Monospace", 9, "bold"))

        # Axis ticks
        tick_interval = 1000.0 if max_f <= 7000.0 else 2000.0
        for f_tick in np.arange(tick_interval, max_f, tick_interval):
            tx = (f_tick / max_f) * w
            c.create_line(tx, h - 5, tx, h, fill=MUTED)
            c.create_text(tx, h - 12, text=f"{f_tick/1000:g}k", fill=MUTED, font=("Monospace", 7))

    def _draw_cross_overlay(self, c, to_canvas, res):
        """Cells of the joint pair map scoring close to its peak, then the located target."""
        loc = self.cross_locator
        if res.direction_only:
            if res.success:
                origin = to_canvas(0.0, 0.0)
                rad = np.deg2rad(res.bearing_deg)
                far = 50.0  # metres, beyond the drawn area: a ray, not a position
                end = to_canvas(far * np.sin(rad), far * np.cos(rad))
                c.create_line(origin[0], origin[1], end[0], end[1], fill=WARN, width=3, arrow="last")
                z_txt = f" | z {res.z_m:+.1f} m" if res.z_m is not None else ""
                c.create_text(origin[0] + 14, origin[1] - 20,
                              text=f"DIRECTION {res.bearing_deg:.0f}°{z_txt} | {res.n_pairs} pairs | coherence {res.coherence:.2f}",
                              fill=WARN, anchor="w", font=("Helvetica", 9, "bold"))
                if res.ray_xy is not None:  # point where the arrays' own rays cross (distance for z)
                    tx, ty = to_canvas(*res.ray_xy)
                    c.create_oval(tx - 6, ty - 6, tx + 6, ty + 6, fill=WARN, outline="#ffffff", width=2)
                    c.create_text(tx + 12, ty - 8, text=f"RAYS ({res.ray_xy[0]:+.1f}m, {res.ray_xy[1]:+.1f}m) z {res.z_m:+.1f}m",
                                  fill=WARN, anchor="w", font=("Helvetica", 9, "bold"))
            return
        if res.map is not None and np.ndim(res.map) == 2:
            grid = res.map
            peak = float(grid.max())
            median = float(np.median(grid))
            level = peak - 0.05 * (peak - median)
            for b_idx, r_idx in zip(*np.nonzero(grid >= level)):
                strength = (grid[b_idx, r_idx] - level) / max(peak - level, 1e-12)
                rad = np.deg2rad(loc.bearings[b_idx])
                rng = loc.ranges[r_idx]
                px, py = to_canvas(rng * np.sin(rad), rng * np.cos(rad))
                shade = int(60 + 150 * strength)
                c.create_rectangle(px - 2, py - 2, px + 2, py + 2, outline="",
                                   fill=f"#{shade:02x}{shade // 3:02x}{shade // 4:02x}")
        if not res.success:
            return
        tx, ty = to_canvas(res.x, res.y)
        origin = to_canvas(0.0, 0.0)
        c.create_line(origin[0], origin[1], tx, ty, fill=WARN, width=3)
        c.create_oval(tx - 6, ty - 6, tx + 6, ty + 6, fill=WARN, outline="#ffffff", width=2)
        c.create_text(tx + 12, ty - 8, text=f"TARGET ({res.x:+.1f}m, {res.y:+.1f}m) z {res.z_m:+.1f}m",
                      fill=WARN, anchor="w", font=("Helvetica", 9, "bold"))
        c.create_text(tx + 12, ty + 8, text=f"{res.n_pairs} pairs | coherence {res.coherence:.2f}",
                      fill=MUTED, anchor="w", font=("Helvetica", 8))

    def _draw_tactical_map(self, tri, single_doa=None, single_array_id=None, cross=None, height=None):
        c = self.canvas_radar
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10:
            w, h = 680, 480

        # Origin on canvas (rig position)
        ox = w / 2.0
        oy = h - 100

        # Radar Grid Rings
        for r_m in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            r_px = r_m * self.map_scale
            c.create_oval(ox - r_px, oy - r_px, ox + r_px, oy + r_px, outline=GRID_COLOR, dash=(2, 4))
            c.create_text(ox + 8, oy - r_px + 8, text=f"{r_m:g}m", fill=MUTED, font=("Monospace", 7))

        # Coordinate axes
        c.create_line(ox, 10, ox, h - 10, fill=GRID_COLOR)
        c.create_line(10, oy, w - 10, oy, fill=GRID_COLOR)
        c.create_text(ox + 12, 20, text="FORWARD (+Y)", fill=MUTED, font=("Monospace", 8))
        c.create_text(w - 60, oy - 10, text="+X (RIGHT)", fill=MUTED, font=("Monospace", 8))

        # Helper to convert metric (x, y) to canvas (px, py)
        def to_canvas(x_m, y_m):
            return ox + x_m * self.map_scale, oy - y_m * self.map_scale

        self.map_transform = (ox, oy, self.map_scale, w, h)
        if self.simulate:  # where the simulated source really is, to judge the estimate
            sx, sy = to_canvas(*self.audio_mgr._simulation_state()[0])
            c.create_oval(sx - 10, sy - 10, sx + 10, sy + 10, outline="#d2a8ff", width=2, dash=(3, 2))
            c.create_text(sx + 13, sy + 13, text=f"SIM TRUTH z {self.audio_mgr.sim_target_height_m:+.1f} m", fill="#d2a8ff",
                          anchor="w", font=("Helvetica", 8, "bold"))

        # Draw the selected array geometry
        for arr_id, arr in self.geo.arrays.items():
            if arr_id not in self._selected_array_ids():
                continue
            cx, cy = to_canvas(arr.center[0], arr.center[1])
            col = RAY_FRONT if arr_id == "front" else (RAY_LEFT if arr_id == "left" else RAY_RIGHT)
            if arr.array_type == "uma8" and arr.mount != "vertical":
                c.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, fill=col, outline="#ffffff")
                c.create_text(cx, cy + 12, text=f"{arr.name} ({len(arr.mic_positions)} mics)", fill=col, font=("Helvetica", 7, "bold"))
            elif arr.mount == "vertical":
                rad = np.deg2rad(arr.orientation_deg)
                column_axis = np.array([np.cos(rad), -np.sin(rad)])
                # Half the board's horizontal extent, from its microphones
                half_width = max(float(np.max(np.abs([(p - arr.center) @ column_axis for p in arr.mic_positions.values()]))), 0.01)
                p0 = to_canvas(*(arr.center - half_width * column_axis))
                p1 = to_canvas(*(arr.center + half_width * column_axis))
                c.create_line(p0[0], p0[1], p1[0], p1[1], fill=col, width=5)
                c.create_text(cx, cy + 12, text=f"{arr.name} ({len(arr.mic_positions)} mics)", fill=col, font=("Helvetica", 7))
            else:
                c.create_rectangle(cx - 10, cy - 10, cx + 10, cy + 10, fill=col, outline="#ffffff")
                c.create_text(cx, cy + 16, text=f"{arr.name} ({len(arr.mic_positions)} mics)", fill=col, font=("Helvetica", 7))

        if cross is not None:
            self._draw_cross_overlay(c, to_canvas, cross)
            return

        if single_doa is not None and self._single_locked(single_doa):
            arr = self.geo.arrays[single_array_id]
            ray_color = RAY_FRONT if single_array_id == "front" else RAY_LEFT
            array_label = self._array_name(single_array_id)
            angle = np.deg2rad(single_doa.global_angle_deg)
            origin = to_canvas(*arr.center)
            endpoint = to_canvas(
                arr.center[0] + 2.0 * np.sin(angle),
                arr.center[1] + 2.0 * np.cos(angle),
            )
            c.create_line(origin[0], origin[1], endpoint[0], endpoint[1], fill=ray_color, width=3, arrow="last")
            c.create_text(origin[0] + 10, origin[1] - 16,
                          text=f"{array_label} DIRECTION ONLY" + (f" | z {height['z']:+.1f} m at Dist" if height else ""),
                          fill=ray_color, anchor="w", font=("Helvetica", 8, "bold"))
        elif tri is not None and tri.success and tri.x is not None and tri.y is not None:
            # Bearing ray actually used for each array (mirror-resolved for vertical arrays)
            for arr_id, (ray_origin, ray_bearing) in tri.rays.items():
                ray_color = RAY_FRONT if arr_id == "front" else (RAY_LEFT if arr_id == "left" else RAY_RIGHT)
                ray_len = float(np.hypot(tri.x - ray_origin[0], tri.y - ray_origin[1]))
                ray_rad = np.deg2rad(ray_bearing)
                p0 = to_canvas(*ray_origin)
                p1 = to_canvas(
                    ray_origin[0] + ray_len * np.sin(ray_rad),
                    ray_origin[1] + ray_len * np.cos(ray_rad),
                )
                c.create_line(p0[0], p0[1], p1[0], p1[1], fill=ray_color, width=2, dash=(6, 3))
            tx, ty = to_canvas(tri.x, tri.y)
            origin = to_canvas(0.0, 0.0)
            c.create_line(origin[0], origin[1], tx, ty, fill=WARN, width=3)
            c.create_oval(tx - 6, ty - 6, tx + 6, ty + 6, fill=WARN, outline="#ffffff", width=2)
            z_txt = f" z {height['z']:+.1f}m" if height else ""
            c.create_text(tx + 12, ty - 8, text=f"TARGET ({tri.x:+.1f}m, {tri.y:+.1f}m){z_txt}",
                          fill=WARN, anchor="w", font=("Helvetica", 9, "bold"))

    def on_close(self):
        self.audio_mgr.stop()
        self.root.destroy()
