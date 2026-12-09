#!/usr/bin/env python3
"""Guided acoustic calibration of the rig geometry: claps at positions shown on screen.

  python3 calibrate_geometry.py                 # live, both arrays connected
  python3 calibrate_geometry.py --simulate      # demo without hardware (simulated rig with a known error)
  python3 calibrate_geometry.py --session calibration_sessions/geometry_<date>.npz [--save]
                                                # redo the computation from a recorded session

The window walks through the procedure: a preparation checklist, then for every position a top
view (where to stand) and a side view (how high to clap), live feedback on each clap, and the
result with the option to write it into rig_config.json (a backup is made first).

Everything about the rig is read from rig_config.json; procedure settings come from
geometry_calibration.DEFAULT_SETTINGS, the optional "geometry_calibration" section of the config,
and the command-line options below.
"""

import argparse
import copy
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox

import numpy as np

from audio_manager import MultiDeviceAudioManager, refresh_devices, usb_port_of
from phone_remote import PhoneRemote, stable_token
from calibration_sim import SyntheticRig, perturbed_config
from geometry import RigGeometry, bearing_to_vector
from geometry_calibration import POSTURE_TEXT
from geometry_calibration import (
    BoardOrder, ClapDetector, MicLayout, analyse_events, fit_geometry, format_report, geometry_params,
    heights_are_absolute, identical_pair, judge_event, load_session, locate_event, make_plan, measure_event, posture,
    reference_height, rig_centre, save_session, settings_from_config, swap_event, write_config,
)

HERE = os.path.dirname(os.path.abspath(__file__))

# Light theme: readable outdoors and from a distance
BG, PANEL, FG, MUTED = "#ffffff", "#f3f4f6", "#111827", "#6b7280"
ACCENT, OK, WARN, ERR = "#2563eb", "#15803d", "#c2410c", "#b91c1c"
BOARD, TARGET, DONE, TODO = "#1f2937", "#f97316", "#16a34a", "#9ca3af"
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"


def sound_speed_from_temperature(t_celsius: float) -> float:
    return 331.3 + 0.606 * t_celsius


class CalibrationApp:
    def __init__(self, root: tk.Tk, args, cfg: dict, settings: dict):
        self.root, self.args, self.settings = root, args, settings
        self.config_path = args.config
        self.cfg = cfg
        self.cfg_fit = copy.deepcopy(cfg)
        if args.temperature is not None:
            self.cfg_fit["sound_speed"] = sound_speed_from_temperature(args.temperature)
        self.geo = RigGeometry(cfg=self.cfg_fit)
        self.ids = list(self.geo.arrays)
        self.layout = MicLayout(self.geo)
        self.positions = self.layout.positions(self.geo)
        self.plan = make_plan(self.geo, settings)
        self.n_claps = int(settings["claps_per_step"])
        # Two boards with the same USB name: the claps tell which is which (see BoardOrder)
        pair = None if args.device_map else identical_pair(self.geo)
        self.order = BoardOrder(pair, settings["min_events"], settings["order_min_share"]) if pair else None
        self._order_logged = None
        self.claps = []  # accepted claps: (event as opened, {exchanged?: measurement}, step)
        self.heard = []  # every clap heard during a position, accepted or not (saved on quit, for offline checks)
        self.session_path = None
        self.log_path = None if args.simulate or args.session else os.path.join(
            args.out_dir, f"calibration_log_{time.strftime('%Y%m%d-%H%M%S')}.txt")
        self.events, self.meas = [], []  # the claps kept for the fit, boards in their true order
        self.accepted = [0] * len(self.plan)
        self.skipped = set()
        self.state, self.step, self.preview = "intro", 0, 0
        self.timeline = [(time.monotonic(), "intro", None)]
        self.move_deadline = None
        self.resume_state = None
        self.results_q = queue.Queue()
        self.result = None
        self.truth = None
        self.sim = None
        self.last_sim_clap = 0.0
        self._ui_key = None
        # What the phone page shows (built in the Tk thread, read by the web server threads)
        self.remote_q = queue.Queue()
        self.export_q = queue.Queue()
        self._title, self._title_color, self._instr = "", FG, ""
        self._status_text, self._status_color = "", MUTED
        self._levels, self._report_text, self._saved = {}, "", False
        self._phone_snapshot, self._images, self._img_key, self._img_version = {}, {}, None, -1
        self.phone, self.phone_urls = None, []

        self._build_ui()
        self._start_audio()
        self._start_phone()
        self._refresh(force=True)
        self.root.after(100, self._tick)
        self.root.protocol("WM_DELETE_WINDOW", self._quit)

    # ------------------------------------------------------------------------------------------
    # Phone remote
    # ------------------------------------------------------------------------------------------
    def _start_phone(self):
        if self.args.no_phone:
            return
        self._phone_clients = set()
        try:
            # The address stays the same from one launch to the next (code kept in the sessions folder)
            token = stable_token(os.path.join(self.args.out_dir, "phone_token.txt"))
            self.phone = PhoneRemote(lambda: self._phone_snapshot, self._images.get,
                                     lambda name, params: self.remote_q.put(name),
                                     port=self.args.phone_port, token=token, on_request=self._phone_request)
        except OSError as exc:
            self._log(f"Page téléphone indisponible : {exc}", "warn")
            return
        self.phone_urls = self.phone.urls()
        self._gs = shutil.which("gs")  # drawings are sent to the phone as PNG through Ghostscript
        if self._gs:
            threading.Thread(target=self._export_worker, daemon=True).start()
        else:
            self._log("Ghostscript (gs) absent : la page téléphone n'aura pas les images.", "warn")
        self.lbl_phone.configure(text="Téléphone (même Wi-Fi) : " + "   ou   ".join(self.phone_urls))
        for url in self.phone_urls:
            print(f"[PHONE] open {url} on the phone (same network as this PC)")

    def _phone_request(self, client, path, code):
        """Called from the web server threads: report each new phone, and every wrong address."""
        if code == 404 and not path.endswith(".png"):
            print(f"[PHONE] {client} asked {path!r}: wrong or old address", flush=True)
            self.remote_q.put(("log", f"Téléphone {client} : adresse incomplète ou ancienne (code manquant)."))
        elif client not in self._phone_clients and code == 200:
            self._phone_clients.add(client)
            print(f"[PHONE] {client} connected", flush=True)
            self.remote_q.put(("log", f"Téléphone connecté ({client})."))

    def _export_images(self, key):
        if self.phone is None or not self._gs or key == self._img_key:
            return
        self._img_key = key
        self.export_q.put({name: cv.postscript(colormode="color", width=int(cv.cget("width")),
                                               height=int(cv.cget("height")))
                           for name, cv in (("top", self.cv_top), ("side", self.cv_side))})

    def _export_worker(self):
        tmp = tempfile.mkdtemp(prefix="calibration_phone_")
        while True:
            ps = self.export_q.get()
            while not self.export_q.empty():  # only the newest drawing matters
                ps = self.export_q.get()
            images = {}
            for name, text in ps.items():
                src, dst = os.path.join(tmp, name + ".ps"), os.path.join(tmp, name + ".png")
                with open(src, "w") as f:
                    f.write(text)
                try:
                    subprocess.run([self._gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", "-r110",
                                    "-dEPSCrop", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                                    f"-sOutputFile={dst}", src], check=True, timeout=15, capture_output=True)
                    with open(dst, "rb") as f:
                        images[name] = f.read()
                except (OSError, subprocess.SubprocessError):
                    continue
            self._images.update(images)
            self._img_version += 1

    def _remote_action(self, name):
        actions = {
            "primary": self._start_or_pause, "redo": self._redo, "skip": self._skip,
            "prev": lambda: self._browse(-1), "next": lambda: self._browse(+1),
            "finish": lambda: self._finish(confirm=False), "save": lambda: self._save_result(None),
        }
        if name in actions:
            actions[name]()

    def _update_phone_snapshot(self):
        st_idx = self.preview if self.state == "intro" else self.step
        running = self.state in ("moving", "listening", "paused")
        self._phone_snapshot = {
            "title": self._title, "title_color": self._title_color, "instr": self._instr,
            "status": self._status_text, "status_color": self._status_color,
            "claps": [self.accepted[st_idx], self.n_claps] if running else None,
            "primary": {"intro": "Démarrer", "paused": "Reprendre"}.get(self.state, "Pause"),
            "browse": self.state == "intro", "running": running,
            "can_finish": self.state in ("intro", "moving", "listening", "paused"),
            "can_save": self.result is not None and not self.args.simulate and not self._saved,
            "levels": [[self.geo.arrays[a].name, self._levels.get(a)] for a in self.ids],
            "report": self._report_text, "version": self._img_version,
        }

    # ------------------------------------------------------------------------------------------
    # Audio
    # ------------------------------------------------------------------------------------------
    def _start_audio(self):
        self.mgr = MultiDeviceAudioManager(self.geo, sample_rate=self.geo.sample_rate,
                                           block_duration=float(self.settings["block_s"]))
        if self.args.simulate:
            groups = [g for g in self.settings["fit"] if g != "sound_speed"]
            true_cfg, _, truth = perturbed_config(self.cfg_fit, groups=groups, seed=self.args.seed)
            n_fit = len(geometry_params(self.cfg_fit, self.geo, self.ids[0], self.settings["fit"]))
            self.truth = truth if len(truth) == n_fit else None
            self.sim = SyntheticRig(true_cfg, self.mgr.blocksize, seed=self.args.seed)
            self.mgr.enabled_arrays = set(self.ids)
            self.mgr.is_running = True
            self.sim_t0 = time.monotonic()
            threading.Thread(target=self._feed_simulation, daemon=True).start()
            self.devices = {a: (True, "simulation") for a in self.ids}
        else:
            self.mgr.start(device_map=self.args.device_map, array_ids=self.ids)
            self.devices = {a: (a in self.mgr.active_devices,
                                self.mgr.active_devices[a][1] if a in self.mgr.active_devices else "non trouvée")
                            for a in self.ids}
        self.detector = ClapDetector(self.mgr, self.geo, self.settings, ids=self.ids)

    def _feed_simulation(self):
        while self.mgr.is_running:
            self.sim.feed(self.mgr, time.monotonic() - self.sim_t0)
            time.sleep(float(self.settings["block_s"]) / 2.0)

    def _sim_clap(self, position, spread=(0.15, 0.05)):
        rng = np.random.default_rng()
        pos = np.asarray(position, dtype=float) + np.r_[rng.normal(0, spread[0], 2), rng.normal(0, spread[1])]
        self.sim.add_clap(time.monotonic() - self.sim_t0 + 0.05, pos)
        self.last_sim_clap = time.monotonic()

    def _reconnect(self):
        self.mgr.stop()
        if not self.args.simulate:
            refresh_devices()  # boards plugged in since the window was opened
        self._start_audio()
        self._log("Recherche des cartes relancée.", "info")
        self._refresh(force=True)

    def _all_devices_ok(self) -> bool:
        return all(ok for ok, _ in self.devices.values())

    # ------------------------------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------------------------------
    def _build_ui(self):
        r = self.root
        r.title("Calibration de la géométrie (claps)")
        r.configure(bg=BG)
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        self.scale_ui = max(0.75, min(1.3, sh / 1100.0))
        s = self.scale_ui
        f = lambda size, weight="normal": (SANS, int(round(size * s)), weight)
        self.f_title, self.f_big, self.f_mid, self.f_small = f(22, "bold"), f(17), f(13), f(11)
        self.f_mono = (MONO, int(round(11 * s)))
        canvas_h = int(max(260, min(520, sh - 560 * s)))
        self.top_w, self.top_h = int(min(sw * 0.5, 1.35 * canvas_h)), canvas_h
        self.side_w, self.side_h = int(min(sw * 0.4, 1.1 * canvas_h)), canvas_h

        head = tk.Frame(r, bg=BG)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(10, 4))
        self.lbl_title = tk.Label(head, text="", font=self.f_title, bg=BG, fg=FG, anchor="w")
        self.lbl_title.pack(side="left")
        self.lbl_phone = tk.Label(r, text="", font=self.f_mid, bg=BG, fg=ACCENT, anchor="w")
        self.lbl_phone.grid(row=6, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 10))
        self.cv_claps = tk.Canvas(head, width=int(260 * s), height=int(40 * s), bg=BG, highlightthickness=0)
        self.cv_claps.pack(side="right")

        self.cv_top = tk.Canvas(r, width=self.top_w, height=self.top_h, bg=PANEL, highlightthickness=1,
                                highlightbackground="#d1d5db")
        self.cv_top.grid(row=1, column=0, padx=(14, 6), pady=4)
        self.cv_side = tk.Canvas(r, width=self.side_w, height=self.side_h, bg=PANEL, highlightthickness=1,
                                 highlightbackground="#d1d5db")
        self.cv_side.grid(row=1, column=1, padx=(6, 14), pady=4)

        self.lbl_instr = tk.Label(r, text="", font=self.f_big, bg=BG, fg=FG, justify="left", anchor="w",
                                  wraplength=self.top_w + self.side_w)
        self.lbl_instr.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(6, 2))
        self.lbl_status = tk.Label(r, text="", font=self.f_mid, bg=BG, fg=MUTED, justify="left", anchor="w",
                                   wraplength=self.top_w + self.side_w)
        self.lbl_status.grid(row=3, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 4))

        bottom = tk.Frame(r, bg=BG)
        bottom.grid(row=4, column=0, columnspan=2, sticky="ew", padx=14, pady=4)
        self.cv_levels = tk.Canvas(bottom, width=int(self.top_w * 0.55), height=int(30 * s * len(self.ids) + 10),
                                   bg=BG, highlightthickness=0)
        self.cv_levels.pack(side="left", anchor="n")
        self.txt_log = tk.Text(bottom, height=5, font=(SANS, int(round(10 * s))), bg=PANEL, fg=FG, relief="flat",
                               wrap="word")
        self.txt_log.pack(side="left", fill="both", expand=True, padx=(10, 0))
        for tag, color in (("ok", OK), ("warn", WARN), ("err", ERR), ("info", MUTED)):
            self.txt_log.tag_configure(tag, foreground=color)

        bar = tk.Frame(r, bg=BG)
        bar.grid(row=5, column=0, columnspan=2, sticky="ew", padx=14, pady=(4, 12))
        btn = lambda text, cmd, color=ACCENT: tk.Button(bar, text=text, command=cmd, font=self.f_mid, bg=color,
                                                        fg="white", activebackground=color, relief="flat",
                                                        padx=12, pady=6)
        self.b_prev = btn("◀ Position précédente", lambda: self._browse(-1), "#4b5563")
        self.b_next = btn("Position suivante ▶", lambda: self._browse(+1), "#4b5563")
        self.b_start = btn("Démarrer (Espace)", self._start_or_pause, OK)
        self.b_redo = btn("Refaire la position (R)", self._redo, "#4b5563")
        self.b_skip = btn("Passer (S)", self._skip, "#4b5563")
        self.b_finish = btn("Terminer et calculer (F)", self._finish, ACCENT)
        self.b_retry = btn("Rechercher les cartes", self._reconnect, WARN)
        self.b_simclap = btn("Clap test simulé", lambda: self._sim_clap(self.plan[self.preview].position), "#7c3aed")
        for b in (self.b_prev, self.b_next, self.b_start, self.b_redo, self.b_skip, self.b_finish):
            b.pack(side="left", padx=4)
        if self.args.simulate:
            self.b_simclap.pack(side="right", padx=4)
        r.bind("<space>", lambda e: self._start_or_pause())
        r.bind("<Key-r>", lambda e: self._redo())
        r.bind("<Key-s>", lambda e: self._skip())
        r.bind("<Key-f>", lambda e: self._finish())
        r.bind("<Left>", lambda e: self._browse(-1))
        r.bind("<Right>", lambda e: self._browse(+1))

    # ------------------------------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------------------------------
    def _set_state(self, state, step=None):
        if step is not None:
            self.step = step
        self.state = state
        self.timeline.append((time.monotonic(), state, self.step))
        self._refresh(force=True)

    def _state_at(self, t):
        """State and step that were active at monotonic time t (a clap is processed ~1 s later)."""
        state, step = self.timeline[0][1], self.timeline[0][2]
        for t_i, s_i, step_i in self.timeline:
            if t_i > t:
                break
            state, step = s_i, step_i
        return state, step

    def _start_or_pause(self):
        if self.state == "intro":
            if not self._all_devices_ok():  # no blocking dialog: the operator may be on the phone
                self._status("✘ Toutes les cartes doivent être branchées avant de commencer.", ERR)
                return
            self.move_deadline = time.monotonic() + float(self.settings["move_s"])
            self._set_state("moving", step=0)
            self._log("Calibration démarrée.", "info")
        elif self.state in ("moving", "listening"):
            self.resume_state = self.state
            self._set_state("paused")
        elif self.state == "paused":
            self.move_deadline = time.monotonic() + 3.0  # time to get back in place
            self._set_state("moving")

    def _advance(self):
        nxt = next((i for i in range(self.step + 1, len(self.plan))
                    if self.accepted[i] < self.n_claps and i not in self.skipped), None)
        if nxt is None:
            self._set_state("complete")
            self._log("Toutes les positions sont faites : calcul en cours.", "ok")
            self._finish(confirm=False)
            return
        self.move_deadline = time.monotonic() + float(self.settings["move_s"])
        self._set_state("moving", step=nxt)

    def _redo(self):
        if self.state not in ("moving", "listening", "paused"):
            return
        kept = [c for c in self.claps if c[2] != self.step]
        for c in self.claps:
            if c[2] == self.step and self.order is not None:
                self.order.vote({k: m is not None for k, m in c[1].items()}, weight=-1)
        self.claps = kept
        self.accepted[self.step] = 0
        self.move_deadline = time.monotonic() + 2.0
        self._set_state("moving")
        self._log(f"Position {self.step + 1} : claps effacés, recommencez.", "info")

    def _skip(self):
        if self.state not in ("moving", "listening", "paused"):
            return
        self.skipped.add(self.step)
        self._log(f"Position {self.step + 1} passée.", "info")
        self._advance()

    def _browse(self, delta):
        if self.state != "intro":
            return
        self.preview = (self.preview + delta) % len(self.plan)
        self._refresh(force=True)

    def _finish(self, confirm=True):
        if self.state in ("computing", "done"):
            return
        self._keep_claps_in_true_order()
        n = len(self.meas)
        if n < int(self.settings["min_events"]):
            self._status(f"✘ {n} clap(s) accepté(s) : il en faut au moins {self.settings['min_events']} pour calculer.",
                         WARN)
            return
        if confirm and not messagebox.askyesno("Terminer", f"Calculer la géométrie avec {n} claps acceptés ?"):
            return
        os.makedirs(self.args.out_dir, exist_ok=True)
        path = os.path.join(self.args.out_dir, f"geometry_{time.strftime('%Y%m%d-%H%M%S')}.npz")
        extra = {"simulated": bool(self.args.simulate)}
        if self.truth is not None:
            extra["truth"] = [float(v) for v in self.truth]
        boards = self._boards()
        if boards:
            extra["boards"] = boards
        save_session(path, self.events, self.cfg_fit, self.settings, extra)
        self.session_path = path
        self._log(f"Session enregistrée : {path}", "info")
        self._set_state("computing")
        meas = list(self.meas)

        def work():
            try:
                res = fit_geometry(self.cfg_fit, self.layout, meas, self.settings,
                                   log=lambda msg: self.results_q.put(("log", msg)))
                self.results_q.put(("result", res))
            except Exception as exc:  # shown to the operator, the session file is kept
                self.results_q.put(("error", str(exc)))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------------------------------
    # Periodic work
    # ------------------------------------------------------------------------------------------
    def _tick(self):
        now = time.monotonic()
        if self.state == "moving" and now >= self.move_deadline:
            self._set_state("listening")
        if (self.sim is not None and self.state == "listening" and now - self.last_sim_clap > 1.3
                and self.accepted[self.step] < self.n_claps):
            self._sim_clap(self.plan[self.step].position)  # the simulated operator claps at the asked point
        if self.detector.ready():
            for kind, payload in self.detector.poll():
                if kind == "missed":
                    self._log(f"Clap perdu : {payload}", "warn")
                    self._status(f"✘ {payload}", WARN)
                else:
                    self._handle_event(payload)
        while not self.results_q.empty():
            kind, payload = self.results_q.get()
            if kind == "log":
                self._log(payload, "info")
            elif kind == "result":
                self.result = payload
                self._set_state("done")
                self._show_result(payload)
            else:
                self._set_state("done")
                self._log(f"Calcul impossible : {payload}", "err")
                self._status(f"✘ Calcul impossible : {payload}", ERR)
        while not self.remote_q.empty():
            item = self.remote_q.get()
            if isinstance(item, tuple):  # message from the web server threads
                self._log(item[1], "ok" if "connecté" in item[1] else "warn")
            else:
                self._remote_action(item)
        self._draw_levels()
        self._refresh()
        self._update_phone_snapshot()
        self.root.after(100, self._tick)

    def _handle_event(self, ev):
        state, step = self._state_at(ev.heard_at if ev.heard_at is not None else time.monotonic())
        prompt = self.plan[step].position if state == "listening" else None
        try:
            judged = self._judge_both_orders(ev, prompt)
        except Exception as exc:
            self._log(f"Clap illisible : {exc}", "warn")
            return
        ok = any(good for _, good, _ in judged.values())
        # Message of the order that accepts the clap, else of the order the claps point to so far
        best = next((k for k, j in judged.items() if j[1]), bool(self.order and self.order.swapped))
        msg = judged[best][2]
        if self.order is not None and not self.order.decided and prompt is not None and not ok and "au lieu de" in msg:
            msg = "le clap ne vient pas de la position demandée : placez-vous sur le repère"
        if state == "listening":
            ev.step, ev.prompt = step, prompt
            self.heard.append(ev)
            if ok:
                by_order = {k: (m if good else None) for k, (m, good, _) in judged.items()}
                for m in by_order.values():
                    if m is not None:
                        m.step, m.prompt = step, prompt
                self.claps.append((ev, by_order, step))
                if self.order is not None:
                    self.order.vote({k: m is not None for k, m in by_order.items()})
                    self._announce_boards()
                self.accepted[step] += 1
                self._status(f"✔ Clap {self.accepted[step]}/{self.n_claps} accepté — {msg}", OK)
                self._log(f"Position {step + 1}, clap {self.accepted[step]} : {msg}", "ok")
                if step == self.step and self.accepted[step] >= self.n_claps and self.state == "listening":
                    self._advance()
            else:
                self._status(f"✘ Clap refusé — {msg}", WARN)
                self._log(f"Position {step + 1}, clap refusé : {msg}", "warn")
            self._refresh(force=True)
        elif state == "intro":
            text = "✔ Clap test entendu par toutes les cartes" if ok else "✘ Clap test"
            self._status(f"{text} — {msg}", OK if ok else WARN)
            self._log(f"Clap test : {msg}", "ok" if ok else "warn")
        else:
            self._log("Clap ignoré (déplacement ou pause en cours).", "info")

    # ------------------------------------------------------------------------------------------
    # Two identical boards: which is which, from the claps (nothing more to do for the operator)
    # ------------------------------------------------------------------------------------------
    def _judge_both_orders(self, ev, prompt):
        """{exchanged?: (measurement, accepted, message)} for the boards as opened and, when two boards
        are identical, exchanged."""
        out = {}
        for swapped in ((False, True) if self.order is not None else (False,)):
            e = swap_event(ev, self.order.pair, self.ids[0]) if swapped else ev
            meas = measure_event(e, self.layout, self.geo, self.settings)
            meas.position, meas.rms_us = locate_event(meas, self.layout, self.positions, self.geo,
                                                      self.settings, prompt)
            out[swapped] = (meas, *judge_event(meas, self.geo, self.settings, prompt))
        return out

    def _keep_claps_in_true_order(self):
        """Claps for the fit: those accepted in the order the claps decided, boards put in that order."""
        swapped = bool(self.order and self.order.swapped)
        kept = [(ev, m[swapped]) for ev, m, _ in self.claps if m.get(swapped) is not None]
        self.events = [swap_event(ev, self.order.pair, self.ids[0]) if swapped else ev for ev, _ in kept]
        self.meas = [m for _, m in kept]

    def _boards(self):
        """{array: {"usb_port", "device_index"}} of the two boards once the claps have told them apart."""
        if self.order is None or not self.order.decided or self.args.simulate:
            return None
        a, b = self.order.pair
        source = {a: b, b: a} if self.order.swapped else {a: a, b: b}
        out = {}
        for arr_id, opened_as in source.items():
            index, name = self.mgr.active_devices[opened_as]
            out[arr_id] = {"usb_port": usb_port_of(name), "device_index": int(index)}
        return out

    def _announce_boards(self):
        if not self.order.decided or self._order_logged == self.order.swapped:
            return
        self._order_logged = self.order.swapped
        boards = self._boards() or {}
        names = ", ".join(f"{self.geo.arrays[a].name} = port USB {d['usb_port'] or '?'}" for a, d in boards.items())
        self._log("Cartes reconnues par les claps" + (f" : {names}." if names else "."), "ok")

    # ------------------------------------------------------------------------------------------
    # Text panels
    # ------------------------------------------------------------------------------------------
    def _log(self, text, tag="info"):
        line = time.strftime("%H:%M:%S ") + text + "\n"
        self.txt_log.insert("end", line, tag)
        self.txt_log.see("end")
        if self.log_path:  # same journal on disk, to look at a session afterwards
            try:
                os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line)
            except OSError:
                self.log_path = None

    def _status(self, text, color=MUTED):
        self.lbl_status.configure(text=text, fg=color)
        self._status_text, self._status_color = text, color

    def _step_text(self, st):
        return (f"{st.where[:1].upper() + st.where[1:]}, à {self.settings['distance_m']:.1f} m du centre du montage "
                f"(≈ {st.distance_to_nearest_m:.1f} m de {st.nearest_array}).\n"
                f"{st.height_text}.\nFaites face au montage et claquez des mains {self.n_claps} fois, "
                f"fort et sec, environ une fois par seconde.")

    def _intro_text(self):
        ref = self.geo.arrays[self.ids[0]]
        h_ref = self.cfg.get("arrays", {}).get(self.ids[0], {}).get("height_m")
        dev_lines = "   ".join(f"{'✔' if ok else '✘'} {self.geo.arrays[a].name} : {name}"
                               for a, (ok, name) in self.devices.items())
        return (
            "PRÉPARATION\n"
            f"1. Cartes : {dev_lines}\n"
            f"2. Mesurez au mètre la hauteur du centre de {ref.name} depuis le sol "
            f"(rig_config.json : {h_ref if h_ref is not None else 'non renseignée'} m). C'est la seule mesure à faire à la main.\n"
            "3. Éloignez le montage des murs (au moins 2 m) et évitez les autres bruits.\n"
            "4. Placez l'écran pour le voir depuis 1,5 m. Faites un clap test : la ligne en dessous doit dire « entendu ».\n"
            f"5. Démarrer : {len(self.plan)} positions × {self.n_claps} claps. L'image montre où vous placer ; "
            f"vous avez {self.settings['move_s']:.0f} s pour y aller, puis claquez. La position suivante démarre seule.\n"
            + (f"6. Loin du PC : ouvrez sur le téléphone (même Wi-Fi) {self.phone_urls[0]}\n" if self.phone_urls else "")
            + "Utilisez ◀ ▶ pour voir les positions avant de commencer."
        )

    def _refresh(self, force=False):
        st_idx = self.preview if self.state == "intro" else self.step
        countdown = None
        if self.state == "moving":
            countdown = max(0, int(np.ceil(self.move_deadline - time.monotonic())))
        key = (self.state, st_idx, countdown, tuple(self.accepted), len(self.skipped),
               tuple(sorted(self.devices.items())))
        if key == self._ui_key and not force:
            return
        self._ui_key = key
        st = self.plan[st_idx]
        n = len(self.plan)
        if self.state == "intro":
            title, instr = f"Calibration — aperçu de la position {st_idx + 1}/{n}", self._intro_text()
        elif self.state == "moving":
            title = f"→ Allez à la position {st_idx + 1}/{n}  ({countdown} s)"
            instr = self._step_text(st)
        elif self.state == "listening":
            title = f"Position {st_idx + 1}/{n} : CLAQUEZ MAINTENANT"
            instr = self._step_text(st)
        elif self.state == "paused":
            title, instr = "En pause", "Appuyez sur Espace (ou Démarrer) pour reprendre."
        elif self.state in ("complete", "computing"):
            title, instr = "Calcul en cours…", "Vous pouvez revenir à l'ordinateur."
        else:
            title = "Calibration terminée"
            instr = "Le résultat est affiché dans une fenêtre séparée." if self.result else "Voir le journal."
        self._title, self._title_color, self._instr = title, ERR if self.state == "listening" else FG, instr
        self.lbl_title.configure(text=title, fg=self._title_color)
        self.lbl_instr.configure(text=instr)
        self.b_start.configure(text={"intro": "Démarrer (Espace)", "paused": "Reprendre (Espace)"}.get(
            self.state, "Pause (Espace)"))
        for b in (self.b_prev, self.b_next):
            b.configure(state="normal" if self.state == "intro" else "disabled")
        if self.state == "intro" and not self._all_devices_ok():
            self.b_retry.pack(side="left", padx=4)
        else:
            self.b_retry.pack_forget()
        self._draw_claps(st_idx)
        self._draw_top(st_idx)
        self._draw_side(st_idx)
        self._export_images((st_idx, tuple(self.accepted), tuple(sorted(self.skipped))))

    # ------------------------------------------------------------------------------------------
    # Drawings
    # ------------------------------------------------------------------------------------------
    def _draw_claps(self, st_idx):
        c = self.cv_claps
        c.delete("all")
        s = self.scale_ui
        if self.state == "intro":
            return
        c.create_text(4, 20 * s, text="claps :", anchor="w", font=self.f_mid, fill=MUTED)
        for i in range(self.n_claps):
            x = 80 * s + i * 36 * s
            filled = i < self.accepted[st_idx]
            c.create_oval(x, 6 * s, x + 28 * s, 34 * s, fill=DONE if filled else BG, outline=DONE, width=3)

    def _draw_levels(self):
        c = self.cv_levels
        c.delete("all")
        s = self.scale_ui
        levels = dict(self.detector.levels())
        if self.order is not None and self.order.swapped:  # label each bar with the board it really is
            a, b = self.order.pair
            levels[a], levels[b] = levels.get(b), levels.get(a)
        self._levels = levels
        w = int(c.cget("width"))
        for k, a in enumerate(self.ids):
            y = 6 + k * 30 * s
            name = self.geo.arrays[a].name
            db = levels.get(a)
            c.create_text(2, y + 10 * s, text=name, anchor="w", font=self.f_small, fill=FG)
            x0, x1 = int(130 * s), w - int(70 * s)
            c.create_rectangle(x0, y, x1, y + 20 * s, outline="#d1d5db", fill=PANEL)
            if db is None:
                c.create_text(x1 + 6, y + 10 * s, text="aucun son", anchor="w", font=self.f_small, fill=ERR)
                continue
            frac = min(1.0, max(0.0, (db + 90.0) / 90.0))
            c.create_rectangle(x0, y, x0 + frac * (x1 - x0), y + 20 * s, outline="",
                               fill=ERR if db > -3 else OK)
            c.create_text(x1 + 6, y + 10 * s, text=f"{db:.0f} dB", anchor="w", font=self.f_small, fill=FG)

    def _draw_top(self, st_idx):
        """Top view: the boards, every clap position, and where to stand now."""
        c, W, H = self.cv_top, self.top_w, self.top_h
        c.delete("all")
        s = self.scale_ui
        centre = rig_centre(self.geo)
        mics = np.array([m for arr in self.geo.arrays.values() for m in arr.mic_positions.values()])
        pts = np.vstack([mics, np.array([st.position[:2] for st in self.plan])])
        lo, hi = pts.min(axis=0) - 0.45, pts.max(axis=0) + 0.45
        margin = 34 * s
        scale = min((W - 2 * margin) / (hi[0] - lo[0]), (H - 2 * margin) / (hi[1] - lo[1]))
        mid = (lo + hi) / 2

        def P(xy):
            return W / 2 + (xy[0] - mid[0]) * scale, H / 2 - (xy[1] - mid[1]) * scale

        c.create_text(10, 10, text="VUE DE DESSUS", anchor="nw", font=self.f_small, fill=MUTED)
        ref = self.geo.arrays[self.ids[0]]
        c.create_text(W / 2, 12, text=f"▲ AVANT ({ref.name} regarde par ici)", anchor="n", font=self.f_small, fill=MUTED)
        c.create_text(W / 2, H - 8, text="ARRIÈRE", anchor="s", font=self.f_small, fill=MUTED)
        c.create_text(8, H / 2, text="GAUCHE", anchor="w", font=self.f_small, fill=MUTED)
        c.create_text(W - 8, H / 2, text="DROITE", anchor="e", font=self.f_small, fill=MUTED)
        cx, cy = P(centre)
        for radius in np.arange(0.5, float(self.settings["distance_m"]) + 0.6, 0.5):
            r = radius * scale
            c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#e5e7eb", dash=(2, 4))

        self._draw_rig(c, P, names=False)

        # One marker per place: the heights of a direction share it, so its numbers are grouped
        places = {}
        for st in self.plan:
            places.setdefault(tuple(np.round(st.position[:2], 3)), []).append(st)
        current_xy = tuple(np.round(self.plan[st_idx].position[:2], 3))
        for xy, sts in places.items():
            x, y = P(np.array(xy))
            if all(self.accepted[t.index] >= self.n_claps or t.index in self.skipped for t in sts):
                color = DONE
            else:
                color = TODO
            r = 9 * s
            c.create_oval(x - r, y - r, x + r, y + r, outline=color, width=2, fill=PANEL)
            if xy == current_xy:
                continue  # the big marker and its own label are drawn on top
            out = np.array([x - cx, y - cy])
            out = out / (np.linalg.norm(out) + 1e-9) * 26 * s
            c.create_text(x + out[0], y + out[1], text=", ".join(str(t.index + 1) for t in sts),
                          font=(SANS, int(10 * s), "bold"), fill=color)

        # Zoomed inset: which board is which
        iw, ih = 0.34 * W, 0.34 * H
        markers = np.array([P(np.array(xy)) for xy in places])
        corners = [(8, 30), (W - iw - 8, 30), (8, H - ih - 8), (W - iw - 8, H - ih - 8)]
        ix0, iy0 = max(corners, key=lambda o: np.min(np.linalg.norm(
            markers - np.clip(markers, [o[0], o[1]], [o[0] + iw, o[1] + ih]), axis=1)))
        c.create_rectangle(ix0, iy0, ix0 + iw, iy0 + ih, fill=BG, outline="#d1d5db")
        c.create_text(ix0 + 6, iy0 + 4, text="zoom sur les cartes", anchor="nw", font=self.f_small, fill=MUTED)
        mlo, mhi = mics.min(axis=0) - 0.22, mics.max(axis=0) + 0.22
        zs = min((iw - 16) / (mhi[0] - mlo[0]), (ih - 30) / (mhi[1] - mlo[1]))
        zmid = (mlo + mhi) / 2

        def Z(xy):
            return ix0 + iw / 2 + (xy[0] - zmid[0]) * zs, iy0 + 12 + ih / 2 - (xy[1] - zmid[1]) * zs

        self._draw_rig(c, Z, names=True, arrow_m=0.12)

        st = self.plan[st_idx]
        x, y = P(st.position[:2])
        c.create_line(cx, cy, x, y, fill=TARGET, dash=(6, 4), width=2)
        c.create_text((cx + x) / 2, (cy + y) / 2 - 12 * s, text=f"{self.settings['distance_m']:.1f} m",
                      font=self.f_mid, fill=TARGET)
        r = 22 * s
        c.create_oval(x - r, y - r, x + r, y + r, fill=TARGET, outline="")
        look = np.array([cx - x, cy - y])
        look = look / (np.linalg.norm(look) + 1e-9) * 34 * s
        c.create_line(x, y, x + look[0], y + look[1], arrow="last", width=3, fill=FG)
        c.create_text(x, y, text="VOUS", font=(SANS, int(9 * s), "bold"), fill="white")
        out = np.array([x - cx, y - cy])
        out = out / (np.linalg.norm(out) + 1e-9) * (r + 18 * s)
        c.create_text(x + out[0], y + out[1], text=f"position {st_idx + 1}", font=(SANS, int(10 * s), "bold"),
                      fill=TARGET)

    def _draw_rig(self, c, P, names, arrow_m=0.22):
        """Boards (a line for a vertical board seen from above), microphones and face directions."""
        s = self.scale_ui
        for arr in self.geo.arrays.values():
            xy = np.array(list(arr.mic_positions.values()))
            spread = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
            side = bearing_to_vector(arr.orientation_deg + 90.0)
            if len(spread) > 1 and spread[1] < 1e-3:
                d = (xy - arr.center) @ side
                c.create_line(*P(arr.center + (d.min() - 0.02) * side), *P(arr.center + (d.max() + 0.02) * side),
                              fill=BOARD, width=max(4, int(6 * s)))
            else:
                ax, ay = P(arr.center)
                ex, _ = P(arr.center + np.array([np.max(np.linalg.norm(xy - arr.center, axis=1)) + 0.01, 0.0]))
                rr = abs(ex - ax)
                c.create_oval(ax - rr, ay - rr, ax + rr, ay + rr, outline=BOARD, width=3)
            for m in xy:
                mx, my = P(m)
                c.create_oval(mx - 2, my - 2, mx + 2, my + 2, fill=ACCENT, outline="")
            c.create_line(*P(arr.center), *P(arr.center + arrow_m * bearing_to_vector(arr.orientation_deg)),
                          arrow="last", fill=BOARD, width=2)
            if names:
                u = bearing_to_vector(arr.orientation_deg)
                anchor = ("e" if u[0] < -0.5 else "w" if u[0] > 0.5 else "") or ("s" if u[1] > 0 else "n")
                c.create_text(*P(arr.center + 1.15 * arrow_m * u), text=arr.name, anchor=anchor,
                              font=self.f_small, fill=BOARD)

    def _draw_side(self, st_idx):
        """Side view: the boards' height and how high to clap at this position."""
        c, W, H = self.cv_side, self.side_w, self.side_h
        c.delete("all")
        s = self.scale_ui
        st = self.plan[st_idx]
        board_h = reference_height(self.geo)
        z_top = max(2.0, max(float(p.position[2]) for p in self.plan) + 0.4)
        dist = st.distance_to_nearest_m
        ground = H - 36 * s
        x_rig = 125 * s  # room for the board name on the left
        scale = min((ground - 30 * s) / z_top, (W - x_rig - 60 * s) / (dist + 0.6))

        def P(x, z):
            return x_rig + x * scale, ground - z * scale

        c.create_text(10, 10, text="VUE DE CÔTÉ", anchor="nw", font=self.f_small, fill=MUTED)
        c.create_line(0, ground, W, ground, fill=BOARD, width=3)
        c.create_text(W - 8, ground + 6, text="sol", anchor="ne", font=self.f_small, fill=MUTED)
        # Stand and board
        c.create_rectangle(*P(-0.03, 0), *P(0.03, board_h - 0.08), fill="#d1d5db", outline="")
        c.create_rectangle(*P(-0.015, board_h - 0.08), *P(0.015, board_h + 0.08), fill=BOARD, outline="")
        c.create_text(*P(-0.06, board_h), text=f"{self.geo.arrays[self.ids[0]].name}\n{board_h:.2f} m", anchor="e",
                      font=self.f_small, fill=BOARD, justify="right")
        # Operator: stick figure, pose from the clap height
        z = float(st.position[2])
        pose_name = posture(z, z - board_h, heights_are_absolute(self.geo), self.settings)
        crouch, raised = pose_name == "crouch", pose_name == "raised"
        xb = dist
        w = max(2, int(4 * s))
        if crouch:  # knees bent forward, hips low
            joints = {"foot1": (xb - 0.10, 0.0), "foot2": (xb + 0.08, 0.0), "knee1": (xb - 0.28, 0.36),
                      "knee2": (xb - 0.20, 0.32), "hip": (xb + 0.02, 0.48), "shoulder": (xb - 0.08, 0.95),
                      "head": (xb - 0.10, 1.13)}
            legs = [("foot1", "knee1", "hip"), ("foot2", "knee2", "hip")]
        else:
            joints = {"foot1": (xb - 0.08, 0.0), "foot2": (xb + 0.08, 0.0), "hip": (xb, 0.92),
                      "shoulder": (xb, 1.42), "head": (xb, 1.62)}
            legs = [("foot1", "hip"), ("foot2", "hip")]
        for chain in legs + [("hip", "shoulder")]:
            c.create_line(*[v for name in chain for v in P(*joints[name])], width=w, fill=FG)
        hr = 0.11 * scale
        hx, hy = P(*joints["head"])
        c.create_oval(hx - hr, hy - hr, hx + hr, hy + hr, outline=FG, width=w)
        hand_x = joints["shoulder"][0] - (0.32 if raised else 0.38)
        c.create_line(*P(*joints["shoulder"]), *P(hand_x, z), width=w, fill=FG)
        px, py = P(hand_x, z)
        for ang in np.linspace(0, 2 * np.pi, 9)[:-1]:
            c.create_line(px + 9 * s * np.cos(ang), py + 9 * s * np.sin(ang),
                          px + 18 * s * np.cos(ang), py + 18 * s * np.sin(ang), fill=TARGET, width=2)
        c.create_oval(px - 7 * s, py - 7 * s, px + 7 * s, py + 7 * s, fill=TARGET, outline="")
        c.create_line(*P(0.05, z), px - 20 * s, py, fill=TARGET, dash=(5, 4), width=2)
        c.create_text((P(0.05, z)[0] + px) / 2, py - 12 * s, text=f"mains à {z:.2f} m", font=self.f_mid, fill=TARGET)
        c.create_line(*P(0, -0.06), *P(xb, -0.06), arrow="both", fill=MUTED)
        c.create_text(*P(xb / 2, -0.06), text=f"≈ {dist:.1f} m", anchor="n", font=self.f_small, fill=MUTED)
        c.create_text(W / 2, 32 * s, text=POSTURE_TEXT[pose_name].upper(), font=self.f_mid, fill=TARGET)

    # ------------------------------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------------------------------
    def _show_result(self, res):
        top = tk.Toplevel(self.root)
        top.title("Résultat de la calibration")
        top.configure(bg=BG)
        text = format_report(res, len(self.meas), self.truth)
        if self.args.simulate:
            text = "MODE SIMULATION : aucune carte réelle n'a été utilisée.\n\n" + text
        txt = tk.Text(top, font=self.f_mono, width=110, height=min(40, text.count("\n") + 3), bg=PANEL, fg=FG,
                      relief="flat", wrap="none")
        txt.insert("1.0", text)
        txt.configure(state="disabled")
        txt.pack(padx=12, pady=12, fill="both", expand=True)
        bar = tk.Frame(top, bg=BG)
        bar.pack(fill="x", padx=12, pady=(0, 12))

        def save():
            if not self.args.simulate and not messagebox.askyesno(
                    "Enregistrer", f"Écrire ces valeurs dans {self.config_path} ?\nUne copie de sauvegarde sera créée.",
                    parent=top):
                return
            self._save_result(top)

        self._report_text = text
        tk.Button(bar, text="Enregistrer dans rig_config.json", command=save, font=self.f_mid, bg=OK, fg="white",
                  relief="flat", padx=12, pady=6).pack(side="left")
        tk.Button(bar, text="Fermer", command=top.destroy, font=self.f_mid, bg="#4b5563", fg="white",
                  relief="flat", padx=12, pady=6).pack(side="left", padx=8)

    def _save_result(self, parent=None):
        """Write the fitted values (parent: the PC result window for a confirmation dialog, None from the phone)."""
        res = self.result
        if res is None or self._saved:
            return
        if self.args.simulate:
            self._status("Mode simulation : rien n'est écrit dans rig_config.json.", MUTED)
            if parent is not None:
                messagebox.showinfo("Simulation", "En mode simulation, rien n'est écrit dans rig_config.json.",
                                    parent=parent)
            return
        if self.order is not None and not self.order.decided:
            text = (f"Les claps ne disent pas clairement quelle carte est laquelle ({self.order.votes[False]} contre "
                    f"{self.order.votes[True]}) : rien n'est écrit. Refaites la calibration en restant sur les repères.")
            self._status("✘ " + text, ERR)
            self._log(text, "err")
            if parent is not None:
                messagebox.showwarning("Cartes non reconnues", text, parent=parent)
            return
        backup = write_config(self.config_path, res.params, res.after, self._boards())
        self._saved = True
        self._log(f"Géométrie enregistrée. Sauvegarde de l'ancienne config : {backup}", "ok")
        self._status(f"✔ Géométrie enregistrée dans rig_config.json (ancienne version : {os.path.basename(backup)})", OK)
        if parent is not None:
            messagebox.showinfo("Enregistré", f"Valeurs écrites.\nAncienne configuration : {backup}", parent=parent)

    def _quit(self):
        # Closed before the computation: keep every clap heard (boards as opened) for an offline check
        if self.session_path is None and self.heard and not self.args.simulate and not self.args.session:
            try:
                os.makedirs(self.args.out_dir, exist_ok=True)
                path = os.path.join(self.args.out_dir, f"geometry_{time.strftime('%Y%m%d-%H%M%S')}_incomplete.npz")
                save_session(path, self.heard, self.cfg_fit, self.settings,
                             {"incomplete": True, "accepted_per_step": [int(n) for n in self.accepted]})
                print(f"[CALIB] {len(self.heard)} claps heard saved (incomplete session): {path}")
            except Exception as exc:  # never block closing the window
                print(f"[CALIB] incomplete session not saved: {exc}")
        self.mgr.is_running = False
        self.mgr.stop()
        if self.phone is not None:
            self.phone.close()
        self.root.destroy()


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Calibration acoustique de la géométrie du montage (claps guidés à l'écran)")
    p.add_argument("--config", default=os.path.join(HERE, "rig_config.json"), help="rig configuration file")
    p.add_argument("--simulate", action="store_true", help="demo without hardware: simulated rig with a known geometry error")
    p.add_argument("--seed", type=int, default=0, help="simulation: random seed of the geometry error and noise")
    p.add_argument("--session", default=None, help="redo the computation from a recorded session (.npz), no capture")
    p.add_argument("--save", action="store_true", help="with --session: write the result into the config (backup first)")
    p.add_argument("--dev", action="append", default=[], metavar="ARRAY=DEVICE",
                   help="audio device of an array (index or name part), e.g. --dev left=9; repeatable. Two identical boards need none: the claps tell them apart")
    p.add_argument("--distance", type=float, default=None, help="clap distance from the rig centre (m)")
    p.add_argument("--heights", type=float, nargs="+", default=None,
                   help="clap heights relative to the boards (m), e.g. --heights -0.5 0 0.7")
    p.add_argument("--claps", type=int, default=None, help="claps per position")
    p.add_argument("--move-s", type=float, default=None, help="seconds given to walk to the next position")
    p.add_argument("--fit", default=None, help="parameter groups to fit, comma separated: "
                                               "position,height,orientation,roll[,sound_speed]")
    p.add_argument("--temperature", type=float, default=None,
                   help="air temperature (°C): sound speed for the computation (default: sound_speed of the config)")
    p.add_argument("--out-dir", default=os.path.join(HERE, "calibration_sessions"), help="where sessions are saved")
    p.add_argument("--phone-port", type=int, default=8765, help="port of the phone page (next free one if taken)")
    p.add_argument("--no-phone", action="store_true", help="do not serve the phone page")
    args = p.parse_args()
    args.device_map = {}
    for item in args.dev:
        if "=" not in item:
            p.error(f"--dev expects ARRAY=DEVICE, got {item!r}")
        arr, dev = item.split("=", 1)
        args.device_map[arr.strip()] = dev.strip()
    args.device_map = args.device_map or None
    return args


def overrides_from_args(args) -> dict:
    return {
        "distance_m": args.distance,
        "height_offsets_m": args.heights,
        "claps_per_step": args.claps,
        "move_s": args.move_s,
        "fit": [g.strip() for g in args.fit.split(",")] if args.fit else None,
    }


def run_session(args):
    """Offline: measure the recorded claps again and redo the fit."""
    events, meta = load_session(args.session)
    cfg = meta["config"]
    if args.temperature is not None:
        cfg["sound_speed"] = sound_speed_from_temperature(args.temperature)
    settings = dict(meta["settings"])
    settings.update({k: v for k, v in overrides_from_args(args).items() if v is not None})
    print(f"Session {args.session}: {len(events)} claps ({meta.get('created', '?')})")
    layout, measurements = analyse_events(events, cfg, settings)
    res = fit_geometry(cfg, layout, measurements, settings, log=print)
    truth = np.array(meta["truth"]) if "truth" in meta and len(meta["truth"]) == len(res.params) else None
    print()
    print(format_report(res, len(measurements), truth))
    with open(args.config) as f:
        current = json.load(f)
    session_geo, current_geo = RigGeometry(cfg=cfg), RigGeometry(cfg=current)
    then = geometry_params(cfg, session_geo, next(iter(session_geo.arrays)), settings["fit"])
    now = geometry_params(current, current_geo, next(iter(current_geo.arrays)), settings["fit"])
    changed = [p.label for p, q in zip(then, now) if abs(p.value - q.value) > 1e-9]
    if changed:
        print(f"\n[ATTENTION] {args.config} a changé depuis la session pour : {', '.join(changed)}")
    if args.save:
        if meta.get("simulated"):
            print("\nSession simulée : rien n'est écrit.")
        else:
            backup = write_config(args.config, res.params, res.after, meta.get("boards"))
            print(f"\nÉcrit dans {args.config} (ancienne version : {backup})")
    else:
        print("\nRien n'est écrit. Ajoutez --save pour enregistrer ces valeurs dans la configuration.")


def main():
    args = parse_args()
    if args.session:
        run_session(args)
        return
    with open(args.config) as f:
        cfg = json.load(f)
    settings = settings_from_config(cfg, overrides_from_args(args))
    root = tk.Tk()
    CalibrationApp(root, args, cfg, settings)
    root.mainloop()


if __name__ == "__main__":
    main()
