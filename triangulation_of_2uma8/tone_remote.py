#!/usr/bin/env python3
"""Remote tone generator: the phone plays the tone, the PC switches it on and off.

The phone is put down at the test position, far from the operator, who stays at the PC (no body
near the rig, no hand moving the source). The phone opens the address shown in the PC window
(same Wi-Fi), taps "Activer le son" once (browsers only allow sound after a tap), and is left
there. The PC window then starts and stops the tone, changes its frequency and volume, and shows
whether the phone is still answering and really playing.

    python3 tone_remote.py [--freq HZ] [--volume 0..1] [--port 8775]

Without --freq the tone starts at the centre of the detection band saved in rig_config.json.
"""

import argparse
import threading
import time
from pathlib import Path

from geometry import RigGeometry
from phone_remote import PhoneRemote, stable_token

PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Son</title>
<style>
 body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:16px;background:#fff;color:#111827}
 h1{font-size:1.5rem;margin:.2rem 0 .8rem}
 #arm{width:100%;font-size:1.4rem;padding:22px;border:0;border-radius:14px;color:#fff;background:#2563eb}
 #status{font-size:1.3rem;font-weight:600;padding:.8rem;border-radius:12px;background:#f3f4f6;margin:12px 0}
 #status.on{background:#dcfce7;color:#166534}
 #status.bad{background:#fee2e2;color:#991b1b}
 ul{line-height:1.5;padding-left:1.2rem}
</style></head><body>
<h1>Générateur de son</h1>
<button id="arm">Activer le son</button>
<div id="status">Touchez « Activer le son », puis posez le téléphone.</div>
<ul>
 <li>Laissez cette page ouverte et l'écran allumé.</li>
 <li>Volume média du téléphone au maximum.</li>
 <li>iPhone : désactivez le mode silencieux.</li>
 <li>Le son se lance et s'arrête depuis le PC.</li>
</ul>
<script>
const base = location.pathname.endsWith('/') ? location.pathname : location.pathname + '/';
let ctx = null, osc = null, gain = null, on = false, freq = 0, lock = null;
const st = document.getElementById('status');
function show(text, cls){ st.textContent = text; st.className = cls || ''; }
async function keepAwake(){
  try { if ('wakeLock' in navigator) lock = await navigator.wakeLock.request('screen'); } catch (e) {}
}
document.getElementById('arm').onclick = async () => {
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.resume();
  osc = ctx.createOscillator(); gain = ctx.createGain();
  osc.type = 'sine'; gain.gain.value = 0;
  osc.connect(gain); gain.connect(ctx.destination); osc.start();
  document.getElementById('arm').style.display = 'none';
  keepAwake();
};
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') { keepAwake(); if (ctx) ctx.resume(); }
});
function apply(s){
  if (!ctx) return;
  const t = ctx.currentTime;
  if (s.freq !== freq) { osc.frequency.setTargetAtTime(s.freq, t, 0.01); freq = s.freq; }
  gain.gain.setTargetAtTime(s.on ? s.volume : 0, t, 0.015);  // short ramp: no click
  on = s.on;
}
async function poll(){
  try {
    const s = await (await fetch(base + 'state', {cache: 'no-store'})).json();
    apply(s);
    const audio = ctx ? ctx.state : 'none';
    if (!ctx) show('Touchez « Activer le son », puis posez le téléphone.');
    else if (audio !== 'running') show('Son bloqué : touchez l\\'écran.', 'bad');
    else if (on) show('♪ Son en cours : ' + Math.round(freq) + ' Hz', 'on');
    else show('Prêt. Le PC lancera le son.');
    fetch(base + 'action/heartbeat?audio=' + audio + '&on=' + (on ? 1 : 0) + '&freq=' + freq,
          {method: 'POST'}).catch(() => {});
  } catch (e) { show('Connexion au PC perdue…', 'bad'); }
  setTimeout(poll, 300);
}
document.body.addEventListener('click', () => { if (ctx && ctx.state !== 'running') ctx.resume(); });
poll();
</script></body></html>"""


class ToneControl:
    """What the phone must play (set by the PC) and what the phone last reported."""

    def __init__(self, freq_hz: float, volume: float, lost_s: float):
        self.lock = threading.Lock()
        self.on, self.freq, self.volume = False, float(freq_hz), float(volume)
        self.lost_s = lost_s
        self.seen = None  # time of the last phone report
        self.phone = {}
        self.on_since = None

    def state(self) -> dict:
        with self.lock:
            return {"on": self.on, "freq": self.freq, "volume": self.volume}

    def action(self, name: str, params: dict):
        if name != "heartbeat":
            return
        with self.lock:
            self.seen = time.monotonic()
            self.phone = params

    def set(self, on=None, freq=None, volume=None):
        with self.lock:
            if on is not None and on != self.on:
                self.on = on
                self.on_since = time.monotonic() if on else None
            if freq is not None:
                self.freq = float(freq)
            if volume is not None:
                self.volume = float(volume)

    def status(self):
        """(text, colour) for the PC window."""
        with self.lock:
            seen, phone, on, freq = self.seen, dict(self.phone), self.on, self.freq
            since = self.on_since
        if seen is None:
            return "En attente du téléphone : ouvrez l'adresse ci-dessus.", "#6b7280"
        if time.monotonic() - seen > self.lost_s:
            return "Le téléphone ne répond plus (écran verrouillé ? Wi-Fi ?)", "#b91c1c"
        if phone.get("audio") != "running":
            return "Téléphone connecté : touchez « Activer le son » sur le téléphone.", "#c2410c"
        playing = phone.get("on") == "1" and abs(float(phone.get("freq", 0) or 0) - freq) < 0.5
        if on and playing:
            return f"Le téléphone joue {freq:g} Hz depuis {time.monotonic() - since:.0f} s", "#15803d"
        if on:
            return "Envoi au téléphone…", "#c2410c"
        return "Téléphone prêt, son arrêté.", "#1d4ed8"


def run_window(ctrl: ToneControl, urls, band_half_width_hz: float):
    import tkinter as tk

    root = tk.Tk()
    root.title("Son à distance (téléphone)")
    big = ("TkDefaultFont", 14)
    tk.Label(root, text="Adresse à ouvrir sur le téléphone :", font=big).pack(anchor="w", padx=12, pady=(12, 0))
    for url in urls:
        e = tk.Entry(root, font=("TkFixedFont", 13), width=len(url) + 2)
        e.insert(0, url)
        e.configure(state="readonly")
        e.pack(anchor="w", padx=12)

    row = tk.Frame(root)
    row.pack(anchor="w", padx=12, pady=(14, 0))
    tk.Label(row, text="Fréquence (Hz) :", font=big).pack(side="left")
    var_f = tk.StringVar(value=f"{ctrl.state()['freq']:g}")
    ent_f = tk.Entry(row, textvariable=var_f, width=8, font=big)
    ent_f.pack(side="left", padx=6)
    hint = tk.Label(root, font=("TkDefaultFont", 12), fg="#374151")
    hint.pack(anchor="w", padx=12)

    def apply_freq(*_):
        try:
            f = float(var_f.get())
        except ValueError:
            return
        if 20.0 <= f <= 20000.0:
            ctrl.set(freq=f)
            hint.configure(text=f"Bande à mettre dans l'interface de détection : "
                                f"{f - band_half_width_hz:g} – {f + band_half_width_hz:g} Hz")
    tk.Button(row, text="Appliquer", font=big, command=apply_freq).pack(side="left")
    ent_f.bind("<Return>", apply_freq)
    apply_freq()

    vol = tk.Scale(root, from_=0, to=100, orient="horizontal", length=320, label="Volume (%)",
                   font=big, command=lambda v: ctrl.set(volume=float(v) / 100.0))
    vol.set(round(ctrl.state()["volume"] * 100))
    vol.pack(anchor="w", padx=12, pady=(8, 0))

    btn = tk.Button(root, font=("TkDefaultFont", 18, "bold"), width=22, pady=10)
    btn.pack(padx=12, pady=12)

    def toggle(*_):
        apply_freq()
        ctrl.set(on=not ctrl.state()["on"])
    btn.configure(command=toggle)
    root.bind("<space>", toggle)
    status = tk.Label(root, font=big, wraplength=520, justify="left")
    status.pack(anchor="w", padx=12, pady=(0, 12))
    tk.Label(root, text="Barre d'espace = lancer / arrêter", fg="#6b7280").pack(anchor="w", padx=12, pady=(0, 10))

    def refresh():
        on = ctrl.state()["on"]
        btn.configure(text="■  Arrêter le son" if on else "▶  Lancer le son",
                      bg="#dc2626" if on else "#16a34a", fg="white", activebackground="#374151")
        text, colour = ctrl.status()
        status.configure(text=text, fg=colour)
        root.after(200, refresh)

    def close():
        ctrl.set(on=False)
        root.after(800, root.destroy)  # leave the phone time to read "off"
    root.protocol("WM_DELETE_WINDOW", close)
    refresh()
    root.mainloop()


def main():
    geo = RigGeometry()
    band = geo.cfg.get("default_detection", {})
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--freq", type=float, default=None,
                    help="tone frequency (Hz); default: centre of the detection band of rig_config.json")
    ap.add_argument("--volume", type=float, default=0.8, help="tone volume 0..1 (phone media volume set to max)")
    ap.add_argument("--port", type=int, default=8775, help="first port tried for the phone page")
    ap.add_argument("--lost-s", type=float, default=2.0, help="phone reported lost after this silence (s)")
    ap.add_argument("--band-half-width-hz", type=float, default=100.0,
                    help="half width of the detection band suggested around the tone (Hz)")
    args = ap.parse_args()
    freq = args.freq if args.freq is not None else \
        0.5 * (float(band.get("target_low_hz")) + float(band.get("target_high_hz")))
    ctrl = ToneControl(freq, args.volume, args.lost_s)
    token = stable_token(str(Path(__file__).parent / "calibration_sessions" / "phone_token.txt"))
    remote = PhoneRemote(ctrl.state, lambda name: None, ctrl.action, port=args.port, token=token, page=PAGE)
    for url in remote.urls():
        print(f"[TONE PAGE] open {url} on the phone", flush=True)
    try:
        run_window(ctrl, remote.urls(), args.band_half_width_hz)
    finally:
        remote.close()


if __name__ == "__main__":
    main()
