#!/usr/bin/env python3
"""Guided identification of identical boards (e.g. two UMA-8), in the same style as the clap
calibration: a top view and a side view show WHICH board to tap, big instructions, live levels,
a log, and the phone page (same address as the calibration).

  python3 main.py identify-arrays          (or: python3 identify_arrays.py)

Two identical boards have the same device name, and their device indices change when USB devices
are re-plugged, so nothing tells the front board from the left one: bound the wrong way round they
give directions that look valid but are wrong. The USB port (the physical socket) does not change
while each board stays plugged into the same socket.

For every board in turn: a few seconds of silence, then you tap the board shown in orange; the device
whose level rises the most is that board. It is accepted only when its rise is clear of the noise
and of the other devices (margin_db). When every board is identified, the USB port and the device
index of each are written into rig_config.json at once (backup first); the window then offers to go
on with the clap calibration.

Settings: IDENTIFY_DEFAULTS, the optional "identify_arrays" section of rig_config.json, then the
command-line options.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from typing import Dict, List, Optional, Tuple

import numpy as np
import sounddevice as sd

from audio_manager import DEVICE_NAME_HINTS, input_devices
from geometry import RigGeometry, bearing_to_vector
from phone_remote import CALIBRATION_PAGE, PhoneRemote, stable_token

HERE = os.path.dirname(os.path.abspath(__file__))

IDENTIFY_DEFAULTS = {
    "quiet_s": 2.0,  # silence measured before each tapping step
    "tap_s": 3.0,  # tapping step
    "block_s": 0.05,  # level measured over blocks of this length
    "margin_db": 6.0,  # the tapped board must rise this much above its silence AND above the others
    "tap_percentile": 90.0,  # tapping is intermittent: level of the loudest blocks of the step
}

# Where each array sits, for the instructions
PLACE = {"front": "à l'avant, l'origine du banc", "left": "à gauche", "right": "à droite"}
MOUNT = {"vertical": "DEBOUT", "flat": "À PLAT"}

# Same light theme as the clap calibration: readable outdoors and from a distance
BG, PANEL, FG, MUTED = "#ffffff", "#f3f4f6", "#111827", "#6b7280"
ACCENT, OK, WARN, ERR = "#2563eb", "#15803d", "#c2410c", "#b91c1c"
BOARD, TARGET, DONE = "#1f2937", "#f97316", "#16a34a"
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"


def board_words(arr) -> str:
    """How the operator recognises a board: "la carte DEBOUT (à l'avant, l'origine du banc)"."""
    return f"la carte {MOUNT.get(arr.mount, arr.mount)} ({PLACE.get(arr.array_id, arr.array_id)})"


def settings_from_config(cfg: dict, tap_s: Optional[float] = None) -> dict:
    s = dict(IDENTIFY_DEFAULTS)
    s.update(cfg.get("identify_arrays", {}))
    if tap_s is not None:
        s["tap_s"] = float(tap_s)
    return s


def candidates(geo: RigGeometry, devices: List[Dict]) -> List[Dict]:
    """Input devices that can be one of the rig's boards (name of the board type, enough channels)."""
    out = []
    for d in devices:
        for arr in geo.arrays.values():
            req = 16 if arr.array_type == "uma16" else 7
            if d["channels"] >= req and any(h in d["name"].lower() for h in DEVICE_NAME_HINTS.get(arr.array_type, [])):
                out.append(d)
                break
    return out


def pick_device(quiet_db: Dict[int, float], tap_db: Dict[int, float], margin_db: float,
                exclude=()) -> Tuple[Optional[int], str]:
    """Device that reacted to the tapping: (index, "") or (None, reason in French)."""
    rise = {i: tap_db[i] - quiet_db[i] for i in tap_db if i in quiet_db and i not in exclude}
    if not rise:
        return None, "aucun appareil mesuré"
    order = sorted(rise, key=rise.get, reverse=True)
    best = order[0]
    if rise[best] < margin_db:
        return None, (f"le niveau n'a monté que de {rise[best]:.1f} dB (il faut {margin_db:.0f} dB) : "
                      f"tapotez plus fort, directement sur le bord de la carte")
    if len(order) > 1 and rise[best] - rise[order[1]] < margin_db:
        return None, (f"deux appareils ont réagi presque pareil ({rise[best]:.1f} et {rise[order[1]]:.1f} dB) : "
                      f"tapotez seulement la carte demandée, sans toucher la table ni l'autre carte")
    return best, ""


def save_assignment(config_path: str, assignment: Dict[str, Dict]) -> str:
    """Write usb_port and device_index of every identified board into the config, after a backup.
    Returns the backup path."""
    with open(config_path, "r") as f:
        cfg = json.load(f)
    backup = f"{config_path}.before-identify-arrays-{time.strftime('%Y%m%d-%H%M%S')}.bak"
    shutil.copy2(config_path, backup)
    for arr_id, dev in assignment.items():
        acfg = cfg.setdefault("arrays", {}).setdefault(arr_id, {})
        acfg["usb_port"] = dev.get("usb_port")
        acfg["device_index"] = int(dev["index"])
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return backup


class LevelMeter:
    """Live level (dBFS, mean power over the channels) of several input devices."""

    def __init__(self, devices: List[Dict], sample_rate: int, block_s: float):
        self.lock = threading.Lock()
        self.levels: Dict[int, float] = {}
        self.history: Dict[int, List[Tuple[float, float]]] = {}
        self.streams, self.errors = [], {}
        blocksize = max(64, int(round(sample_rate * block_s)))
        for d in devices:
            i = d["index"]
            try:
                stream = sd.InputStream(device=i, channels=min(int(d["channels"]), 16), samplerate=sample_rate,
                                        blocksize=blocksize, dtype="float32", callback=self._callback(i))
                stream.start()
                self.streams.append(stream)
            except Exception as e:  # busy (GUI running), unplugged...
                self.errors[i] = str(e)

    def _callback(self, i):
        def cb(indata, frames, time_info, status):
            db = float(10.0 * np.log10(np.mean(np.square(indata, dtype=np.float64)) + 1e-12))
            with self.lock:
                self.levels[i] = db
                self.history.setdefault(i, []).append((time.monotonic(), db))
                del self.history[i][:-2000]
        return cb

    def window(self, t0: float, t1: float, percentile: float) -> Dict[int, float]:
        with self.lock:
            out = {}
            for i, h in self.history.items():
                v = [db for t, db in h if t0 <= t <= t1]
                if v:
                    out[i] = float(np.percentile(v, percentile))
            return out

    def close(self):
        for s in self.streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass


class IdentifyApp:
    def __init__(self, root: tk.Tk, geo: RigGeometry, settings: dict, args):
        self.root, self.geo, self.settings, self.args = root, geo, settings, args
        self.ids = list(geo.arrays)
        self.assignment: Dict[str, Dict] = {}
        self.step = 0
        self.phase = "idle"  # idle -> quiet -> tap -> idle
        self.t_phase = 0.0
        self.t_quiet = (0.0, 0.0)
        self.meter = None
        self.devices: List[Dict] = []
        self.saved_backup = None
        self.next_calibration = False
        self._title, self._title_color = "", FG
        self._instr, self._status_text, self._status_color = "", "", MUTED
        self._rise: Dict[int, float] = {}
        self.remote_q = queue.Queue()
        self.export_q = queue.Queue()
        self.phone, self.phone_urls = None, []
        self._phone_snapshot, self._images, self._img_key, self._img_version = {}, {}, None, -1
        self._build_ui()
        self._start_phone()
        self._scan()
        self.root.after(100, self._tick)

    # UI --------------------------------------------------------------------------------------
    def _build_ui(self):
        r = self.root
        r.title("Identifier les cartes (avant la calibration)")
        r.configure(bg=BG)
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        self.scale_ui = s = max(0.75, min(1.3, sh / 1100.0))
        f = lambda size, weight="normal": (SANS, int(round(size * s)), weight)
        self.f_title, self.f_big, self.f_mid, self.f_small = f(22, "bold"), f(17), f(13), f(11)
        self.f_count = f(40, "bold")
        canvas_h = int(max(260, min(480, sh - 600 * s)))
        self.top_w, self.top_h = int(min(sw * 0.5, 1.35 * canvas_h)), canvas_h
        self.side_w, self.side_h = int(min(sw * 0.4, 1.1 * canvas_h)), canvas_h

        head = tk.Frame(r, bg=BG)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(10, 4))
        self.lbl_title = tk.Label(head, text="", font=self.f_title, bg=BG, fg=FG, anchor="w")
        self.lbl_title.pack(side="left")

        self.cv_top = tk.Canvas(r, width=self.top_w, height=self.top_h, bg=PANEL, highlightthickness=1,
                                highlightbackground="#d1d5db")
        self.cv_top.grid(row=1, column=0, padx=(14, 6), pady=4)
        self.cv_side = tk.Canvas(r, width=self.side_w, height=self.side_h, bg=PANEL, highlightthickness=1,
                                 highlightbackground="#d1d5db")
        self.cv_side.grid(row=1, column=1, padx=(6, 14), pady=4)

        # Countdown on its own row, always one line high, so the window never changes size
        self.lbl_count = tk.Label(r, text="", font=self.f_count, bg=BG, fg=TARGET, height=1, anchor="center")
        self.lbl_count.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(4, 0))
        self.lbl_instr = tk.Label(r, text="", font=self.f_big, bg=BG, fg=FG, justify="left", anchor="w",
                                  wraplength=self.top_w + self.side_w)
        self.lbl_instr.grid(row=3, column=0, columnspan=2, sticky="ew", padx=16, pady=(6, 2))
        self.lbl_status = tk.Label(r, text="", font=self.f_mid, bg=BG, fg=MUTED, justify="left", anchor="w",
                                   wraplength=self.top_w + self.side_w)
        self.lbl_status.grid(row=4, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 4))

        bottom = tk.Frame(r, bg=BG)
        bottom.grid(row=5, column=0, columnspan=2, sticky="ew", padx=14, pady=4)
        self.cv_levels = tk.Canvas(bottom, width=int(self.top_w * 0.75), height=int(34 * s * 3 + 10),
                                   bg=BG, highlightthickness=0)
        self.cv_levels.pack(side="left", anchor="n")
        self.txt_log = tk.Text(bottom, height=5, font=(SANS, int(round(10 * s))), bg=PANEL, fg=FG, relief="flat",
                               wrap="word")
        self.txt_log.pack(side="left", fill="both", expand=True, padx=(10, 0))
        for tag, color in (("ok", OK), ("warn", WARN), ("err", ERR), ("info", MUTED)):
            self.txt_log.tag_configure(tag, foreground=color)

        bar = tk.Frame(r, bg=BG)
        bar.grid(row=6, column=0, columnspan=2, sticky="ew", padx=14, pady=(4, 12))
        btn = lambda text, cmd, color=ACCENT: tk.Button(bar, text=text, command=cmd, font=self.f_mid, bg=color,
                                                        fg="white", activebackground=color, relief="flat",
                                                        padx=12, pady=6)
        self.b_start = btn("Démarrer l'étape (Espace)", self._start_step, OK)
        self.b_redo = btn("Refaire la carte précédente (R)", self._redo, "#4b5563")
        self.b_scan = btn("Rechercher les cartes", self._scan, WARN)
        self.b_calib = btn("Passer à la calibration par claps ▶", self._go_calibration, ACCENT)
        self.b_quit = btn("Fermer", self._quit, "#4b5563")
        for b in (self.b_start, self.b_redo, self.b_scan, self.b_quit):
            b.pack(side="left", padx=4)
        self.lbl_phone = tk.Label(r, text="", font=self.f_mid, bg=BG, fg=ACCENT, anchor="w")
        self.lbl_phone.grid(row=7, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 10))
        r.bind("<space>", lambda e: self._start_step())
        r.bind("<r>", lambda e: self._redo())
        r.protocol("WM_DELETE_WINDOW", self._quit)

    def _set_title(self, text, color=FG):
        self._title, self._title_color = text, color
        self.lbl_title.configure(text=text, fg=color)

    def _set_instr(self, text):
        self._instr = text
        self.lbl_instr.configure(text=text)

    def _status(self, text, color=MUTED):
        self._status_text, self._status_color = text, color
        self.lbl_status.configure(text=text, fg=color)

    def _log(self, text, tag="info"):
        self.txt_log.insert("end", time.strftime("%H:%M:%S ") + text + "\n", tag)
        self.txt_log.see("end")

    # Phone -----------------------------------------------------------------------------------
    def _start_phone(self):
        if self.args.no_phone:
            return
        try:
            token = stable_token(os.path.join(HERE, "calibration_sessions", "phone_token.txt"))
            self.phone = PhoneRemote(lambda: self._phone_snapshot, self._images.get,
                                     lambda name, params: self.remote_q.put(name),
                                     port=self.args.phone_port, token=token, page=CALIBRATION_PAGE)
        except OSError as exc:
            self._log(f"Page téléphone indisponible : {exc}", "warn")
            return
        self.phone_urls = self.phone.urls()
        self._gs = shutil.which("gs")  # drawings are sent to the phone as PNG through Ghostscript
        if self._gs:
            threading.Thread(target=self._export_worker, daemon=True).start()
        self.lbl_phone.configure(text="Téléphone (même Wi-Fi) : " + "   ou   ".join(self.phone_urls))
        for url in self.phone_urls:
            print(f"[PHONE] open {url} on the phone (same network as this PC)", flush=True)

    def _export_images(self, key):
        if self.phone is None or not getattr(self, "_gs", None) or key == self._img_key:
            return
        self._img_key = key
        self.export_q.put({name: cv.postscript(colormode="color", width=int(cv.cget("width")),
                                               height=int(cv.cget("height")))
                           for name, cv in (("top", self.cv_top), ("side", self.cv_side))})

    def _export_worker(self):
        tmp = tempfile.mkdtemp(prefix="identify_phone_")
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

    def _update_phone_snapshot(self):
        levels = dict(self.meter.levels) if self.meter else {}
        done = len(self.assignment)
        self._phone_snapshot = {
            "title": self._title, "title_color": self._title_color,
            "instr": self._instr + (("\n\n" + self.lbl_count.cget("text")) if self.lbl_count.cget("text") else ""),
            "status": self._status_text, "status_color": self._status_color,
            "claps": [done, len(self.ids)],
            "primary": "Démarrer l'étape" if self.step < len(self.ids) else "Terminé",
            "browse": False, "running": done > 0, "can_finish": False,
            "can_save": False,
            "levels": [[self._device_label(d), levels.get(d["index"])] for d in self.devices],
            "report": self._summary() if self.step >= len(self.ids) else "",
            "version": self._img_version,
        }

    def _remote_action(self, name):
        if name == "primary":
            self._start_step()
        elif name == "redo":
            self._redo()

    # Devices ---------------------------------------------------------------------------------
    def _device_label(self, d):
        owner = next((self.geo.arrays[a].name for a, x in self.assignment.items() if x["index"] == d["index"]), None)
        return f"[{d['index']}] port {d.get('usb_port') or '?'}" + (f" = {owner}" if owner else "")

    def _scan(self):
        if self.phase != "idle":
            return
        if self.meter:
            self.meter.close()
        self.devices = candidates(self.geo, input_devices())
        self.meter = LevelMeter(self.devices, self.geo.sample_rate, float(self.settings["block_s"]))
        types = ", ".join(sorted({a.array_type for a in self.geo.arrays.values()}))
        if len(self.devices) < len(self.ids):
            self._status(f"✘ {len(self.devices)} carte(s) {types} trouvée(s) pour {len(self.ids)} : branchez toutes "
                         f"les cartes (USB), puis « Rechercher les cartes ».", ERR)
            self._log(f"{len(self.devices)} carte(s) trouvée(s) sur {len(self.ids)}.", "err")
        elif self.meter.errors:
            msg = "; ".join(f"[{i}] {e}" for i, e in self.meter.errors.items())
            self._status("✘ Cartes occupées : fermez l'interface (main.py gui) et la calibration, puis « Rechercher "
                         "les cartes ».", ERR)
            self._log("Impossible d'ouvrir : " + msg, "err")
        else:
            ports = ", ".join(f"[{d['index']}] port {d.get('usb_port') or '?'}" for d in self.devices)
            self._log(f"{len(self.devices)} carte(s) trouvée(s) : {ports}.", "ok")
            self._status("Les cartes restent à leur place, rien à débrancher.", MUTED)
        self.assignment.clear()
        self.step = 0
        self._show_step()

    # Steps -----------------------------------------------------------------------------------
    def _show_step(self):
        self.lbl_count.configure(text="")
        if self.step >= len(self.ids):
            self._set_title("Identification terminée ✔", OK)
            self._set_instr(self._summary())
            self.b_start.pack_forget()
            self.b_calib.pack(side="left", padx=4, before=self.b_quit)
            self._save()
            return
        self.b_calib.pack_forget()
        if not self.b_start.winfo_ismapped():
            self.b_start.pack(side="left", padx=4, before=self.b_redo)
        a = self.ids[self.step]
        arr = self.geo.arrays[a]
        q, t = self.settings["quiet_s"], self.settings["tap_s"]
        self._set_title(f"Carte {self.step + 1} / {len(self.ids)} : {board_words(arr)}")
        self._set_instr(
            f"1. Mettez la main près de {board_words(arr)}, en orange sur les dessins (« {arr.name} »).\n"
            f"2. Touchez « Démarrer l'étape » (Espace, ou sur le téléphone), puis ne touchez à rien pendant {q:g} s.\n"
            f"3. Quand « TAPOTEZ » s'affiche, tapotez du doigt le bord de cette carte pendant {t:g} s "
            f"(ou soufflez doucement dessus), sans toucher l'autre carte ni le carton.")

    def _summary(self):
        lines = [f"{self.geo.arrays[a].name} ({MOUNT.get(self.geo.arrays[a].mount, '')}) → appareil [{d['index']}], "
                 f"port USB {d.get('usb_port') or 'inconnu'}" for a, d in self.assignment.items()]
        return "\n".join(lines)

    def _start_step(self):
        if self.phase != "idle" or self.step >= len(self.ids) or len(self.devices) < len(self.ids):
            return
        self.phase, self.t_phase = "quiet", time.monotonic()
        self._status("Silence…", MUTED)

    def _redo(self):
        if self.phase != "idle" or not self.assignment:
            return
        last = self.ids[len(self.assignment) - 1]
        self.assignment.pop(last, None)
        self.step = len(self.assignment)
        self.saved_backup = None
        self._log(f"On refait « {self.geo.arrays[last].name} ».", "warn")
        self._status("Refaites l'étape.", WARN)
        self._show_step()

    def _tick(self):
        while not self.remote_q.empty():
            self._remote_action(self.remote_q.get())
        now = time.monotonic()
        q, t = float(self.settings["quiet_s"]), float(self.settings["tap_s"])
        if self.phase == "quiet":
            left = q - (now - self.t_phase)
            if left <= 0:
                self.t_quiet = (self.t_phase, now)
                self.phase, self.t_phase = "tap", now
                self.root.bell()
            else:
                self.lbl_count.configure(text=f"SILENCE {left:.1f} s", fg=MUTED)
                self._status("Ne touchez à rien…", MUTED)
        if self.phase == "tap":
            left = t - (now - self.t_phase)
            if left <= 0:
                self.phase = "idle"
                self.lbl_count.configure(text="")
                self._finish_step(self.t_quiet, (self.t_phase, now))
            else:
                arr = self.geo.arrays[self.ids[self.step]]
                self.lbl_count.configure(text=f"TAPOTEZ ! {left:.1f} s", fg=TARGET)
                self._status(f"Tapotez {board_words(arr)}…", TARGET)
        if self.phase in ("quiet", "tap") and self.meter:
            base = self.meter.window(*(self.t_quiet if self.phase == "tap" else (self.t_phase, now)), 50.0)
            cur = self.meter.levels
            self._rise = {i: cur[i] - base[i] for i in cur if i in base} if self.phase == "tap" else {}
        self._draw_top()
        self._draw_side()
        self._draw_levels()
        self._export_images((self.step, len(self.assignment), self.phase))
        self._update_phone_snapshot()
        self.root.after(50, self._tick)

    def _finish_step(self, quiet, tap):
        quiet_db = self.meter.window(*quiet, 50.0)
        tap_db = self.meter.window(*tap, float(self.settings["tap_percentile"]))
        a = self.ids[self.step]
        arr = self.geo.arrays[a]
        best, why = pick_device(quiet_db, tap_db, float(self.settings["margin_db"]))
        taken = {d["index"]: x for x, d in self.assignment.items()}
        if best is not None and best in taken:
            best, why = None, f"c'est la carte déjà reconnue comme « {self.geo.arrays[taken[best]].name} » qui a réagi"
        rises = ", ".join(f"[{i}] +{tap_db[i] - quiet_db[i]:.1f} dB" for i in tap_db if i in quiet_db)
        if best is None:
            self._status(f"✘ Pas reconnu : {why}. Touchez « Démarrer l'étape » pour recommencer.", ERR)
            self._log(f"{arr.name} : pas reconnu ({rises}).", "err")
            return
        dev = next(d for d in self.devices if d["index"] == best)
        self.assignment[a] = dev
        self._status(f"✔ {board_words(arr)} = appareil [{dev['index']}], port USB {dev.get('usb_port') or 'inconnu'} "
                     f"(+{tap_db[best] - quiet_db[best]:.1f} dB).", OK)
        self._log(f"{arr.name} = [{dev['index']}] port {dev.get('usb_port') or '?'} ({rises}).", "ok")
        self.step += 1
        # The last board is the remaining device: it still has to react, as a check
        self._show_step()

    def _save(self):
        if self.saved_backup or len(self.assignment) < len(self.ids):
            return
        try:
            self.saved_backup = save_assignment(self.geo.config_path, self.assignment)
        except OSError as exc:
            self._status(f"✘ Écriture impossible : {exc}", ERR)
            return
        self._log(f"Enregistré dans rig_config.json (sauvegarde : {os.path.basename(self.saved_backup)}).", "ok")
        self._status("✔ Enregistré dans rig_config.json. Étape suivante : la calibration par claps.", OK)
        if any(not d.get("usb_port") for d in self.assignment.values()):
            self._log("Port USB inconnu pour une carte : seul le numéro est enregistré ; refaites l'identification "
                      "après chaque rebranchement.", "warn")

    # Drawings --------------------------------------------------------------------------------
    def _board_color(self, a):
        if a in self.assignment:
            return DONE
        if self.step < len(self.ids) and a == self.ids[self.step]:
            return TARGET
        return BOARD

    def _draw_top(self):
        """Top view of the boards (a line for a standing board, a circle for a flat one); the board to
        tap in orange, the identified ones in green with their device."""
        c, W, H, s = self.cv_top, self.top_w, self.top_h, self.scale_ui
        c.delete("all")
        mics = np.array([p for arr in self.geo.arrays.values() for p in arr.mic_positions.values()])
        lo, hi = mics.min(axis=0) - 0.16, mics.max(axis=0) + 0.16
        scale = min((W - 40) / (hi[0] - lo[0]), (H - 70) / (hi[1] - lo[1]))
        mid = (lo + hi) / 2

        def P(xy):
            return W / 2 + (xy[0] - mid[0]) * scale, H / 2 + 10 - (xy[1] - mid[1]) * scale

        c.create_text(10, 10, text="VUE DE DESSUS", anchor="nw", font=self.f_small, fill=MUTED)
        c.create_text(W / 2, 12, text=f"▲ AVANT ({self.geo.arrays[self.ids[0]].name} regarde par ici)", anchor="n",
                      font=self.f_small, fill=MUTED)
        for a, arr in self.geo.arrays.items():
            col = self._board_color(a)
            xy = np.array(list(arr.mic_positions.values()))
            if arr.mount == "vertical":
                side = bearing_to_vector(arr.orientation_deg + 90.0)
                d = (xy - arr.center) @ side
                c.create_line(*P(arr.center + (d.min() - 0.02) * side), *P(arr.center + (d.max() + 0.02) * side),
                              fill=col, width=max(6, int(9 * s)))
                c.create_line(*P(arr.center), *P(arr.center + 0.09 * bearing_to_vector(arr.orientation_deg)),
                              arrow="last", fill=col, width=2)
            else:
                ax, ay = P(arr.center)
                rr = (np.max(np.linalg.norm(xy - arr.center, axis=1)) + 0.012) * scale
                c.create_oval(ax - rr, ay - rr, ax + rr, ay + rr, outline=col, width=max(4, int(6 * s)))
            for m in xy:
                mx, my = P(m)
                c.create_oval(mx - 2, my - 2, mx + 2, my + 2, fill=ACCENT, outline="")
            cx, cy = P(arr.center)
            label = f"{arr.name}\n{MOUNT.get(arr.mount, arr.mount)}"
            if a in self.assignment:
                d = self.assignment[a]
                label += f"\n✔ [{d['index']}] port {d.get('usb_port') or '?'}"
            elif col == TARGET:
                label += "\nTAPOTEZ CETTE CARTE"
            c.create_text(cx, cy + 0.085 * scale, text=label, anchor="n", font=self.f_mid if col == TARGET else self.f_small,
                          fill=col, justify="center")

    def _draw_side(self):
        """Side view (from behind the rig): which board stands and which lies flat, and their heights."""
        c, W, H, s = self.cv_side, self.side_w, self.side_h, self.scale_ui
        c.delete("all")
        c.create_text(10, 10, text="VUE DE CÔTÉ (depuis l'arrière)", anchor="nw", font=self.f_small, fill=MUTED)
        ground = H - 36 * s
        arrs = list(self.geo.arrays.values())
        xs = np.array([arr.center[0] for arr in arrs])
        zs = np.array([float(np.mean(list(arr.mic_heights.values()))) for arr in arrs])
        x_lo, x_hi = xs.min() - 0.25, xs.max() + 0.25
        scale = min((W - 40) / (x_hi - x_lo), (ground - 50 * s) / (zs.max() + 0.15))

        def P(x, z):
            return 20 + (x - x_lo) * scale, ground - z * scale

        c.create_line(0, ground, W, ground, fill=BOARD, width=3)
        c.create_text(W - 8, ground + 6, text="sol", anchor="ne", font=self.f_small, fill=MUTED)
        for arr, x, z in zip(arrs, xs, zs):
            col = self._board_color(arr.array_id)
            hs = np.array(list(arr.mic_heights.values()))
            half = max(float(np.ptp(hs)) / 2.0 + 0.012, 0.012)
            width = 0.10 if arr.mount != "vertical" else 0.012
            c.create_line(*P(x, 0), *P(x, z - half), fill="#d1d5db", width=max(3, int(5 * s)))
            c.create_rectangle(*P(x - width / 2 - 0.004, z + half), *P(x + width / 2 + 0.004, z - half),
                               fill=col, outline="")
            c.create_text(*P(x, z + half + 0.03), text=f"{arr.name}\n{MOUNT.get(arr.mount, arr.mount)}, {z:.2f} m", anchor="s",
                          font=self.f_mid if col == TARGET else self.f_small, fill=col, justify="center")

    def _draw_levels(self):
        c, s = self.cv_levels, self.scale_ui
        c.delete("all")
        W = int(c.cget("width"))
        levels = dict(self.meter.levels) if self.meter else {}
        for k, d in enumerate(self.devices):
            y = 18 * s + k * 34 * s
            owner = any(x["index"] == d["index"] for x in self.assignment.values())
            c.create_text(4, y, text=self._device_label(d), anchor="w", font=self.f_small, fill=OK if owner else FG)
            db = levels.get(d["index"])
            x0, x1 = int(W * 0.5), W - 70
            c.create_rectangle(x0, y - 8 * s, x1, y + 8 * s, fill="#e5e7eb", outline="")
            if db is not None:
                frac = float(np.clip((db + 90.0) / 90.0, 0.0, 1.0))  # display: -90..0 dBFS
                rise = self._rise.get(d["index"])
                color = TARGET if rise is not None and rise >= float(self.settings["margin_db"]) else ACCENT
                c.create_rectangle(x0, y - 8 * s, x0 + frac * (x1 - x0), y + 8 * s, fill=color, outline="")
                c.create_text(W - 2, y, text=(f"{rise:+.0f} dB" if rise is not None else f"{db:.0f} dBFS"), anchor="e",
                              font=self.f_small, fill=FG)

    # Exit ------------------------------------------------------------------------------------
    def _close_devices(self):
        if self.meter:
            self.meter.close()
            self.meter = None
        if self.phone is not None:
            self.phone.close()
            self.phone = None

    def _go_calibration(self):
        self.next_calibration = True
        self._quit()

    def _quit(self):
        if self.step >= len(self.ids) and not self.saved_backup:
            self._save()
        self._close_devices()
        self.root.destroy()


def run_identification(geo: RigGeometry, args=None):
    """Open the window; afterwards, start the clap calibration when asked from the window."""
    import argparse
    args = args or argparse.Namespace(tap_s=None, phone_port=8765, no_phone=False)
    root = tk.Tk()
    app = IdentifyApp(root, geo, settings_from_config(geo.cfg, args.tap_s), args)
    root.mainloop()
    if app.next_calibration:
        print("[IDENTIFY] starting the clap calibration", flush=True)
        subprocess.Popen([sys.executable, os.path.join(HERE, "calibrate_geometry.py")], cwd=HERE)


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Identifier les cartes identiques (tapoter chaque carte)")
    p.add_argument("--tap-s", type=float, default=None, help="duration of each tapping step (s)")
    p.add_argument("--phone-port", type=int, default=8765, help="port of the phone page (next free one if taken)")
    p.add_argument("--no-phone", action="store_true", help="do not serve the phone page")
    return p.parse_args()


if __name__ == "__main__":
    run_identification(RigGeometry(), parse_args())
