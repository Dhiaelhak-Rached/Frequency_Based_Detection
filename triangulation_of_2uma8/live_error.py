#!/usr/bin/env python3
"""Live angle error on the phone, beside a running GUI (no restart needed).

Reads the frame log written by `main.py gui ... --frame-log FILE` as it grows and shows, against a
reference direction chosen on the page, the error of the displayed bearing and of the raw bearing
(this frame and over the last seconds), each board's own bearing, the frequency, SNR and Kalman mode.

    python3 live_error.py --frame-log FILE [--port 8770] [--window-s 10]

Reference presets: the face and the back of every board centred on the rig origin (bearings from the
origin are the GUI's), from rig_config.json; the page also nudges it by +-1, +-5, +-45 deg or takes a value.
"""

import argparse
import collections
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from geometry import RigGeometry
from phone_remote import PhoneRemote, stable_token

PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Erreur d'angle</title>
<style>
 body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:10px;background:#fff;color:#111827}
 #big{font-size:4.2rem;font-weight:800;text-align:center;padding:10px;border-radius:14px;color:#fff;background:#6b7280}
 #bigsub{text-align:center;color:#374151;margin:4px 0 10px;font-size:1rem}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:8px 0}
 .m{background:#f3f4f6;border-radius:8px;padding:6px 8px}.m b{display:block;font-size:.72rem;color:#6b7280}
 .m span{font-family:ui-monospace,monospace;font-size:1.05rem}
 table{width:100%;border-collapse:collapse;margin:6px 0;font-size:.95rem}
 td,th{padding:6px 4px;border-bottom:1px solid #e5e7eb;text-align:right}td:first-child,th:first-child{text-align:left}
 .btns{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:8px 0}
 button{font-size:1rem;padding:12px 4px;border:0;border-radius:10px;color:#fff;background:#4b5563}
 button.on{background:#2563eb;outline:3px solid #93c5fd}
 .wide{grid-column:1/4} #reset{background:#b45309}
 #conn{color:#b91c1c;font-weight:600} small{color:#6b7280}
 input{font-size:1rem;padding:10px;border:1px solid #d1d5db;border-radius:10px;width:100%;box-sizing:border-box}
</style></head><body>
<div id="conn"></div>
<div id="big">—</div>
<div id="bigsub">Connexion…</div>
<div class="grid" id="metrics"></div>
<table id="stats"></table>
<div><b>Vraie direction (référence) : <span id="ref"></span></b></div>
<div class="btns" id="presets"></div>
<div class="btns">
 <button onclick="act('add',{d:-45})">−45°</button><button onclick="act('add',{d:-5})">−5°</button><button onclick="act('add',{d:-1})">−1°</button>
 <button onclick="act('add',{d:45})">+45°</button><button onclick="act('add',{d:5})">+5°</button><button onclick="act('add',{d:1})">+1°</button>
 <input id="refin" class="wide" type="number" inputmode="decimal" placeholder="ou tapez la direction (°) puis OK">
 <button class="wide" onclick="const v=document.getElementById('refin').value; if(v!=='') act('ref',{v:v})">OK</button>
</div>
<div class="btns">
 <button id="w5" onclick="act('window',{s:5})">5 s</button><button id="w10" onclick="act('window',{s:10})">10 s</button>
 <button id="w30" onclick="act('window',{s:30})">30 s</button>
 <button id="reset" class="wide" onclick="act('reset')">Nouvelle position : remettre les stats à zéro</button>
</div>
<small>Erreur = direction mesurée − vraie direction (+ = sens horaire). Statistiques sur la fenêtre choisie,
depuis la dernière remise à zéro.</small>
<script>
const base = location.pathname.replace(/\\/$/, '') + '/';
const $ = id => document.getElementById(id);
const f = (v, d = 1) => v === null || v === undefined ? '—' : (v > 0 ? '+' : '') + v.toFixed(d) + '°';
async function act(name, params){
  const q = params ? '?' + new URLSearchParams(params).toString() : '';
  try { await fetch(base + 'action/' + name + q, {method: 'POST'}); setTimeout(poll, 100); } catch (e) {}
}
let built = false;
async function poll(){
  try {
    const s = await (await fetch(base + 'state', {cache: 'no-store'})).json();
    $('conn').textContent = '';
    const e = s.now_shown;
    $('big').textContent = s.live ? f(e) : 'pas de mesure';
    const a = Math.abs(e ?? 999);
    $('big').style.background = !s.live || e === null ? '#6b7280' : a <= s.good ? '#15803d' : a <= s.fair ? '#d97706' : '#b91c1c';
    $('bigsub').textContent = s.live ? `erreur affichée maintenant · brute ${f(s.now_raw)} · direction ${s.bearing_shown ?? '—'}°`
                                     : `aucune image localisée depuis ${s.age.toFixed(1)} s`;
    const m = $('metrics'); m.textContent = '';
    for (const [k, v] of s.metrics) { const d = document.createElement('div'); d.className = 'm';
      const b = document.createElement('b'); b.textContent = k; const sp = document.createElement('span'); sp.textContent = v;
      d.appendChild(b); d.appendChild(sp); m.appendChild(d); }
    const t = $('stats'); t.textContent = '';
    const hdr = document.createElement('tr');
    for (const h of [`sur ${s.window} s (${s.n} images)`, 'médiane', '90 % <', `> ${s.jump}°`]) { const th = document.createElement('th'); th.textContent = h; hdr.appendChild(th); }
    t.appendChild(hdr);
    for (const [name, st] of s.rows) { const tr = document.createElement('tr');
      const cells = st ? [name, f(st.median), st.p90.toFixed(1) + '°', st.over.toFixed(0) + ' %'] : [name, '—', '—', '—'];
      for (const c of cells) { const td = document.createElement('td'); td.textContent = c; tr.appendChild(td); }
      t.appendChild(tr); }
    $('ref').textContent = s.ref.toFixed(1) + '°' + (s.ref_label ? ' (' + s.ref_label + ')' : '');
    if (!built) { built = true; const p = $('presets');
      s.presets.forEach(([label, v], i) => { const b = document.createElement('button'); b.textContent = label + ' ' + v.toFixed(0) + '°';
        b.onclick = () => act('preset', {i: i}); p.appendChild(b); }); }
    [...$('presets').children].forEach((b, i) => b.className = s.presets[i][0] === s.ref_label ? 'on' : '');
    for (const w of [5, 10, 30]) $('w' + w).className = s.window === w ? 'on' : '';
  } catch (err) { $('conn').textContent = 'Connexion perdue avec le PC…'; }
}
setInterval(poll, 500); poll();
</script></body></html>
"""


def wrap(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


class LiveError:
    def __init__(self, geo: RigGeometry, log_path: str, window_s: float, keep_s: float = 120.0):
        self.geo, self.path, self.window_s, self.keep_s = geo, log_path, float(window_s), keep_s
        cfg = geo.cfg
        self.jump = float(cfg.get("cross_array", {}).get("jump_deg", 30.0))
        # Face and back of every board centred on the rig origin: from the origin, its bearings are exact
        self.presets = []
        for a, arr in geo.arrays.items():
            if np.hypot(*np.asarray(arr.center, dtype=float)) < 0.01:
                short = arr.name.split()[0]
                self.presets.append((f"Face {short}", float(arr.orientation_deg) % 360.0))
                if arr.mount == "vertical":
                    self.presets.append((f"Dos {short}", (float(arr.orientation_deg) + 180.0) % 360.0))
        self.ref, self.ref_label = (self.presets[0][1], self.presets[0][0]) if self.presets else (0.0, "")
        self.frames = collections.deque()
        self.lock = threading.Lock()
        self.since = time.time()
        self._last_t, self._buf = None, ""
        self._pos = os.path.getsize(log_path) if os.path.exists(log_path) else 0  # only frames from now on

    def _read(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self._pos:  # a new log with the same name
            self._pos = 0
        with open(self.path) as f:
            f.seek(self._pos)
            chunk = f.read()
            self._pos = f.tell()
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("t") is None or r["t"] == self._last_t:  # the GUI logs one audio frame several times
                continue
            self._last_t = r["t"]
            self.frames.append(r)
        while self.frames and self.frames[0]["wall"] < time.time() - self.keep_s:
            self.frames.popleft()

    def _summary(self, values):
        if not values:
            return None
        e = wrap(values)
        a = np.abs(e)
        return {"median": float(np.median(e)), "p90": float(np.percentile(a, 90)), "over": 100.0 * float(np.mean(a > self.jump))}

    def state(self):
        with self.lock:
            self._read()
            now = time.time()
            last = self.frames[-1] if self.frames else None
            win = [r for r in self.frames if r["wall"] >= max(now - self.window_s, self.since)]
            ok = [r for r in win if r.get("ok") and r.get("grid") is not None]
            last_ok = next((r for r in reversed(self.frames) if r.get("ok") and r.get("grid") is not None), None)
            age = now - last_ok["wall"] if last_ok else float("inf")
            live = last_ok is not None and age < 1.0
            rows = [["Affichée", self._summary([r["shown"] - self.ref for r in ok if r.get("shown") is not None])],
                    ["Brute (combinée)", self._summary([r["grid"] - self.ref for r in ok])]]
            for a, arr in self.geo.arrays.items():
                v = [r["rays"][a][0] - self.ref for r in ok
                     if r.get("rays") and r["rays"].get(a) and r["rays"][a][0] is not None]
                rows.append([f"{arr.name.split()[0]} seule", self._summary(v)])
            det = [r for r in win if r.get("det")]
            kal = last.get("kalman") if last else None
            metrics = [["Fréquence", f"{np.median([r['freq'] for r in det]):.0f} Hz" if det else "—"],
                       ["SNR", f"{np.median([r['snr'] for r in det if r.get('snr') is not None]):.0f} dB" if det else "—"],
                       ["Kalman", "—" if kal is None else ("ON" if kal else "OFF (médiane)")],
                       ["Localisées", f"{len(ok)} / {len(win)} images"]]
            return {
                "live": live, "age": 0.0 if age == float("inf") else age,
                "now_shown": float(wrap(last_ok["shown"] - self.ref)) if live and last_ok.get("shown") is not None else None,
                "now_raw": float(wrap(last_ok["grid"] - self.ref)) if live else None,
                "bearing_shown": round(float(last_ok["shown"]), 1) if live and last_ok.get("shown") is not None else None,
                "ref": self.ref, "ref_label": self.ref_label, "presets": self.presets,
                "window": int(self.window_s) if self.window_s == int(self.window_s) else self.window_s,
                "n": len(ok), "jump": int(self.jump), "rows": rows, "metrics": metrics,
                # colour of the big number: within one grid step x2 = good, within the jump gate / 2 = fair
                "good": 5.0, "fair": self.jump / 2.0,
            }

    def action(self, name, params):
        with self.lock:
            try:
                if name == "ref":
                    self.ref, self.ref_label = float(params["v"]) % 360.0, ""
                elif name == "add":
                    self.ref, self.ref_label = (self.ref + float(params.get("d", 0))) % 360.0, ""
                elif name == "preset":
                    self.ref_label, self.ref = self.presets[int(params["i"])]
                elif name == "window":
                    self.window_s = float(params["s"])
                else:
                    if name != "reset":
                        return
                self.since = time.time()  # new reference or window: fresh statistics
            except (KeyError, ValueError, IndexError):
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frame-log", required=True, help="frame log of the running GUI (main.py gui --frame-log FILE)")
    ap.add_argument("--port", type=int, default=8770, help="first port tried for the page")
    ap.add_argument("--window-s", type=float, default=10.0, help="statistics over the last seconds")
    args = ap.parse_args()
    geo = RigGeometry()
    live = LiveError(geo, args.frame_log, args.window_s)
    token = stable_token(str(Path(__file__).parent / "calibration_sessions" / "phone_token.txt"))
    remote = PhoneRemote(live.state, lambda name: None, live.action, port=args.port, token=token, page=PAGE)
    for url in remote.urls():
        print(f"[ERROR PAGE] open {url} on the phone", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        remote.close()


if __name__ == "__main__":
    main()
