#!/usr/bin/env python3
"""Phone view of the tactical GUI (python3 main.py gui): status, map, spectrum and controls.

The phone (same Wi-Fi as the PC, or the PC on the phone's hotspot) shows what the PC shows, can
switch the method (one board only, the other board only, Dual = ray intersection, Cross Array = every
microphone as one array) and, in Cross Array, the bearing Kalman filter, start/stop listening, and in simulation move the virtual source by touching the
map and change its SNR. In simulation the error of the current estimate against the true source
is computed, so the methods can be compared from the phone.
"""

import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk

import numpy as np

from geometry import vector_to_bearing
from phone_remote import PhoneRemote, stable_token

TRACKER_PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Suivi acoustique</title>
<style>
 body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:10px;background:#fff;color:#111827}
 #status{font-size:1.15rem;font-weight:700;padding:.6rem;border-radius:10px;color:#fff;background:#374151}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:8px 0}
 .m{background:#f3f4f6;border-radius:8px;padding:6px 8px}.m b{display:block;font-size:.72rem;color:#6b7280}
 .m span{font-family:ui-monospace,monospace;font-size:1rem}
 .card{background:#f5f3ff;border:1px solid #ddd6fe;border-radius:10px;padding:8px;margin:8px 0}
 .card .err{font-size:1.1rem;font-weight:700}
 img{width:100%;border-radius:10px;margin-top:6px;background:#0d1117;touch-action:manipulation}
 .btns{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:8px 0}
 button{font-size:1rem;padding:12px 6px;border:0;border-radius:10px;color:#fff;background:#4b5563}
 button.on{background:#2563eb;outline:3px solid #93c5fd}
 .wide{grid-column:1/3}
 #listen{background:#15803d}#listen.stop{background:#b91c1c}
 #kalman.kon{background:#15803d;outline:3px solid #86efac}
 small{color:#6b7280}
 #conn{color:#b91c1c;font-weight:600}
</style></head><body>
<div id="conn"></div>
<div id="status">Connexion…</div>
<div class="grid" id="metrics"></div>
<div class="card" id="sim" style="display:none">
 <div><b>SIMULATION</b> — cible réelle : <span id="truth"></span></div>
 <div class="err" id="err"></div>
 <div class="btns" style="grid-template-columns:1fr 1fr 1fr">
  <button onclick="act('snr',{d:-5})">SNR −5 dB</button>
  <button onclick="act('snr',{d:5})">SNR +5 dB</button>
  <button onclick="act('orbit')">Cible en orbite</button>
  <button onclick="act('height',{d:-1})">Hauteur −</button>
  <button onclick="act('height',{d:1})">Hauteur +</button>
  <button onclick="act('height',{d:0})">Hauteur des UMA</button>
 </div>
 <small>Touchez la carte pour placer la cible simulée à cet endroit.</small>
</div>
<img id="map" alt="carte">
<div id="omnibox" style="display:none">
 <img id="omni" alt="omnisphère 3D">
 <div class="btns" style="grid-template-columns:1fr 1fr 1fr 1fr">
  <button onclick="act('view',{yaw:-1})">⟲</button><button onclick="act('view',{yaw:1})">⟳</button>
  <button onclick="act('view',{pitch:1})">▲</button><button onclick="act('view',{pitch:-1})">▼</button>
 </div>
</div>
<img id="spec" alt="spectre">
<div class="btns">
 <button id="m_front" onclick="act('mode',{m:'front'})">@FRONT@ seul</button>
 <button id="m_left" onclick="act('mode',{m:'left'})">@LEFT@ seul</button>
 <button id="m_dual" onclick="act('mode',{m:'dual'})">Dual (2 rayons)</button>
 <button id="m_cross" onclick="act('mode',{m:'cross'})">Cross Array (@NMICS@ micros)</button>
 <button id="p_intra" onclick="act('pairs',{p:'intra'})">@INTRA@ paires internes</button>
 <button id="p_all" onclick="act('pairs',{p:'all'})">@ALL@ paires (claps)</button>
 <button id="kalman" class="wide" onclick="act('kalman')">Filtre de Kalman</button>
 <button id="listen" class="wide" onclick="act('listen')">Démarrer l'écoute</button>
 <button id="simbtn" class="wide" onclick="act('sim')">Simulation</button>
 <button id="omnibtn" class="wide" onclick="act('omni')">Omnisphère 3D</button>
</div>
<small id="sync"></small>
<script>
const base = location.pathname.replace(/\\/$/, '') + '/';
const $ = id => document.getElementById(id);
let version = -1, mapSize = null;
async function act(name, params){
  const q = params ? '?' + new URLSearchParams(params).toString() : '';
  try { await fetch(base + 'action/' + name + q, {method: 'POST'}); setTimeout(poll, 150); } catch (e) {}
}
$('map').addEventListener('click', ev => {
  const r = $('map').getBoundingClientRect();
  act('target', {fx: ((ev.clientX - r.left) / r.width).toFixed(4), fy: ((ev.clientY - r.top) / r.height).toFixed(4)});
});
async function poll(){
  try {
    const s = await (await fetch(base + 'state', {cache: 'no-store'})).json();
    $('conn').textContent = '';
    $('status').textContent = s.status; $('status').style.background = s.status_bg; $('status').style.color = s.status_fg;
    const m = $('metrics'); m.textContent = '';
    for (const [k, v] of s.metrics) { const d = document.createElement('div'); d.className = 'm';
      const b = document.createElement('b'); b.textContent = k; const sp = document.createElement('span'); sp.textContent = v;
      d.appendChild(b); d.appendChild(sp); m.appendChild(d); }
    for (const id of ['front', 'left', 'dual', 'cross']) $('m_' + id).className = s.mode === id ? 'on' : '';
    for (const id of ['intra', 'all']) { $('p_' + id).className = s.pairs === id ? 'on' : ''; $('p_' + id).style.display = s.mode === 'cross' ? '' : 'none'; }
    $('kalman').style.display = s.mode === 'cross' ? '' : 'none';
    $('kalman').className = 'wide' + (s.kalman ? ' kon' : '');
    $('kalman').textContent = s.kalman ? 'Filtre de Kalman : ON (toucher pour arrêter)'
                                       : 'Filtre de Kalman : OFF, médiane (toucher pour activer)';
    $('listen').textContent = s.listening ? "Arrêter l'écoute" : "Démarrer l'écoute";
    $('listen').className = 'wide' + (s.listening ? ' stop' : '');
    $('simbtn').textContent = s.simulate ? 'Simulation : OUI (toucher pour arrêter)' : 'Simulation : NON (toucher pour activer)';
    $('sim').style.display = s.simulate ? '' : 'none';
    $('truth').textContent = s.truth || ''; $('err').textContent = s.error || '';
    $('sync').textContent = s.sync || '';
    if (s.version !== version && s.version >= 0) { version = s.version;
      $('map').src = base + 'img/map.png?v=' + version; $('spec').src = base + 'img/spectrum.png?v=' + version;
      if (s.omni) $('omni').src = base + 'img/omni.png?v=' + version; }
    $('omnibox').style.display = s.omni ? '' : 'none';
    $('omnibtn').textContent = s.omni ? 'Omnisphère 3D : OUVERTE (toucher pour fermer)' : 'Omnisphère 3D : afficher';
  } catch (e) { $('conn').textContent = 'Connexion perdue avec le PC…'; }
}
setInterval(poll, 700); poll();
</script></body></html>
"""


def page_for(gui) -> str:
    """The phone page with this rig's board names and microphone / pair counts."""
    n_intra, n_all = gui._pair_counts()
    values = {"@FRONT@": gui._array_name("front"), "@LEFT@": gui._array_name("left"),
              "@NMICS@": str(gui.cross_locator.n_mics), "@INTRA@": str(n_intra), "@ALL@": str(n_all)}
    page = TRACKER_PAGE
    for key, value in values.items():
        page = page.replace(key, value)
    return page


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class TrackerPhone:
    """Attaches the phone page to a running TacticalGUI (all GUI work happens in the Tk thread)."""

    def __init__(self, root: tk.Tk, gui, token_path: str, port: int = 8765, export_period_s: float = 1.0,
                 height_step_m: float = 0.5, view_step_deg: float = 20.0):
        self.root, self.gui = root, gui
        self.export_period_s = export_period_s
        self.height_step_m = height_step_m  # "Hauteur -/+" buttons: step of the simulated source height
        self.view_step_deg = view_step_deg  # rotation of the 3D view per button press
        self.start_height_m = gui.audio_mgr.sim_target_height_m  # "Hauteur des UMA": back to the start value
        self.actions = queue.Queue()
        self.snapshot, self.images, self.version = {}, {}, -1
        self.orbit_speed = gui.audio_mgr.sim_speed_rad_per_s or 0.3
        self.export_q = queue.Queue()
        self._last_export = 0.0
        self.remote = PhoneRemote(lambda: self.snapshot, self.images.get, lambda n, p: self.actions.put((n, p)),
                                  port=port, token=stable_token(token_path), page=page_for(gui))
        self.urls = self.remote.urls()
        tk.Label(root, text="Téléphone (même Wi-Fi) : " + "   ou   ".join(self.urls), bg="#161b22", fg="#58a6ff",
                 font=("Helvetica", 11, "bold"), anchor="w").pack(fill="x", padx=12, pady=(0, 6))
        for url in self.urls:
            print(f"[PHONE] open {url} on the phone (same network as this PC)", flush=True)
        self._gs = shutil.which("gs")
        if self._gs:
            threading.Thread(target=self._export_worker, daemon=True).start()
        root.after(300, self._tick)

    # Actions from the phone ----------------------------------------------------------------------
    def _act(self, name, params):
        g = self.gui
        mgr = g.audio_mgr
        if name == "listen":
            g.on_toggle_listening()
        elif name == "mode" and params.get("m") in ("front", "left", "dual", "cross"):
            mode = params["m"]
            {"front": g.var_front_only, "left": g.var_left_only, "cross": g.var_cross}.get(mode, g.var_dual).set(True)
            g.on_array_mode_change(mode)
        elif name == "pairs" and params.get("p") in ("intra", "all"):
            g.var_pairs.set(next(label for label, value in g.pair_choices.items() if value == params["p"]))
            g.on_pairs_change()
        elif name == "kalman":
            g.on_toggle_kalman()
        elif name == "sim":
            g.var_sim.set(not g.simulate)
            g.on_toggle_sim()
        elif name == "snr" and g.simulate:
            mgr.set_simulation_target(snr_db=float(np.clip(mgr.sim_snr_db + float(params.get("d", 0)), -20.0, 40.0)))
        elif name == "omni":
            if g.omni is not None and g.omni.is_open:
                g.omni.close()
            else:
                g.open_omnisphere()
        elif name == "view" and g.omni is not None and g.omni.is_open:
            g.omni.rotate(float(params.get("yaw", 0)) * self.view_step_deg, float(params.get("pitch", 0)) * self.view_step_deg / 2)
        elif name == "height" and g.simulate:
            step = float(params.get("d", 0))
            g.set_sim_height(mgr.sim_target_height_m + step * self.height_step_m if step else self.start_height_m)
        elif name == "orbit" and g.simulate:
            mgr.sim_speed_rad_per_s = self.orbit_speed
        elif name == "target" and g.simulate and g.map_transform is not None:
            ox, oy, scale, w, h = g.map_transform
            x = (float(params.get("fx", 0.5)) * w - ox) / scale
            y = (oy - float(params.get("fy", 0.5)) * h) / scale
            mgr.sim_speed_rad_per_s = 0.0
            mgr.set_simulation_target(x=x, y=y)

    # Snapshot and images -------------------------------------------------------------------------
    def _mode(self):
        g = self.gui
        if g.var_cross.get():
            return "cross"
        if g.var_front_only.get():
            return "front"
        return "left" if g.var_left_only.get() else "dual"

    def _simulation_text(self):
        g = self.gui
        if not g.simulate:
            return None, None
        true_xy = np.asarray(g.audio_mgr._simulation_state()[0], dtype=float)
        moving = g.audio_mgr.sim_speed_rad_per_s != 0
        true_z = g.audio_mgr.sim_target_height_m
        truth = (f"X {true_xy[0]:+.2f} m, Y {true_xy[1]:+.2f} m, Z {true_z:+.2f} m, direction {vector_to_bearing(true_xy):.0f}°, "
                 f"{np.hypot(*true_xy):.2f} m — {g.audio_mgr.sim_freq_hz:.0f} Hz, SNR {g.audio_mgr.sim_snr_db:.0f} dB"
                 f"{' (en orbite)' if moving else ''}")
        fix = g.last_fix
        if fix is None:
            return truth, f"{self._mode_label()} : pas d'estimation pour l'instant"
        origin = np.asarray(fix["origin"], dtype=float)
        err = f"{fix['method']} : erreur de direction {angle_diff(fix['bearing'], vector_to_bearing(true_xy - origin)):.1f}°"
        if fix.get("x") is not None:
            err += f", erreur de position {np.hypot(fix['x'] - true_xy[0], fix['y'] - true_xy[1]):.2f} m"
        else:
            err += " (direction seule)"
        if fix.get("z") is not None:
            err += f", erreur de hauteur {fix['z'] - true_z:+.2f} m"
        return truth, err

    def _mode_label(self):
        g = self.gui
        return {"front": f"{g._array_name('front')} seul", "left": f"{g._array_name('left')} seul",
                "dual": "Dual", "cross": "Cross Array"}[self._mode()]

    def _update_snapshot(self):
        g = self.gui
        truth, error = self._simulation_text()
        self.snapshot = {
            "status": g.status_lbl.cget("text"), "status_bg": g.status_lbl.cget("bg"), "status_fg": g.status_lbl.cget("fg"),
            "metrics": [["Fréquence", g.lbl_freq.cget("text")], ["Niveau", g.lbl_level.cget("text")],
                        ["Distance", g.lbl_range.cget("text")], ["Direction", g.lbl_bearing.cget("text")],
                        ["Position", g.lbl_coords.cget("text")],
                        ["Hauteur Z", " ".join(t for t in (g.lbl_z.cget("text"), g.lbl_z_detail.cget("text")) if t)],
                        ["Méthode", self._mode_label()]],
            "mode": self._mode(), "pairs": g.cross_locator.pairs, "kalman": g.cross_locator.tracker is not None,
            "listening": g.is_active, "simulate": g.simulate,
            "truth": truth, "error": error, "sync": g.sync_lbl.cget("text"), "version": self.version,
            "omni": g.omni is not None and g.omni.is_open and "omni" in self.images,
        }

    def _export(self):
        if not self._gs or time.monotonic() - self._last_export < self.export_period_s or not self.export_q.empty():
            return
        self._last_export = time.monotonic()
        jobs = {}
        canvases = [("map", self.gui.canvas_radar), ("spectrum", self.gui.canvas_spec)]
        if self.gui.omni is not None and self.gui.omni.is_open:
            canvases.append(("omni", self.gui.omni.canvas))
        for name, cv in canvases:
            w, h = cv.winfo_width(), cv.winfo_height()
            if w <= 10 or h <= 10:  # window not mapped yet: the canvas' configured size
                w, h = int(cv.cget("width")), int(cv.cget("height"))
            if w > 10 and h > 10:
                # PostScript leaves out the canvas background: paint it for the export only, and
                # scale the page to one point per pixel so the PNG keeps the canvas size
                bg = cv.create_rectangle(0, 0, w, h, fill=cv.cget("bg"), width=0)
                cv.tag_lower(bg)
                jobs[name] = cv.postscript(colormode="color", width=w, height=h, pagewidth=f"{w}p")
                cv.delete(bg)
        if jobs:
            self.export_q.put(jobs)

    def _export_worker(self):
        tmp = tempfile.mkdtemp(prefix="tracker_phone_")
        while True:
            jobs = self.export_q.get()
            images = {}
            for name, text in jobs.items():
                src, dst = os.path.join(tmp, name + ".ps"), os.path.join(tmp, name + ".png")
                with open(src, "w") as f:
                    f.write(text)
                try:
                    subprocess.run([self._gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", "-r72",
                                    "-dEPSCrop", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={dst}", src],
                                   check=True, timeout=15, capture_output=True)
                    with open(dst, "rb") as f:
                        images[name] = f.read()
                except (OSError, subprocess.SubprocessError):
                    continue
            self.images.update(images)
            self.version += 1

    def _tick(self):
        try:
            while not self.actions.empty():
                self._act(*self.actions.get())
            self._update_snapshot()
            self._export()
        except Exception:  # the phone view must never stop the tracker
            import traceback
            traceback.print_exc()
        self.root.after(300, self._tick)

    def close(self):
        self.remote.close()
