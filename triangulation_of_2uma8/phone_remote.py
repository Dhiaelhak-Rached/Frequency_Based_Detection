#!/usr/bin/env python3
"""Phone remote for the guided calibration: a small web page served on the local network.

The operator, standing at the clap positions far from the PC, opens the printed address in the
phone's browser (same Wi-Fi as the PC, or the PC connected to the phone's hotspot) and sees the
instructions, the position drawings and the result of every clap, with the main buttons. The
phone vibrates when a clap is accepted or refused.

The address contains a random token, so only someone who sees it on the PC can drive the session.
The page only polls a JSON state and posts button names; the application does all the work in its
own thread.
"""

import json
import os
import secrets
from urllib.parse import parse_qs
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, List, Optional

CALIBRATION_PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibration</title>
<style>
 body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:12px;background:#fff;color:#111827}
 h1{font-size:1.45rem;margin:.2rem 0 .4rem}
 #status{font-size:1.15rem;font-weight:600;padding:.6rem;border-radius:10px;background:#f3f4f6;min-height:1.2em}
 #instr{white-space:pre-line;font-size:1.05rem;line-height:1.35}
 img{width:100%;border:1px solid #d1d5db;border-radius:10px;margin-top:8px;background:#f3f4f6}
 .claps{margin:.3rem 0}
 .claps span{display:inline-block;width:26px;height:26px;border-radius:50%;border:3px solid #16a34a;margin-right:6px}
 .claps span.on{background:#16a34a}
 .btns{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0}
 button{font-size:1.1rem;padding:14px;border:0;border-radius:12px;color:#fff;background:#4b5563}
 button:disabled{opacity:.35}
 .wide{grid-column:1/3}
 #primary{background:#15803d}#finish{background:#2563eb}#save{background:#15803d}
 pre{white-space:pre-wrap;font-size:.72rem;background:#f3f4f6;padding:8px;border-radius:8px}
 .lv{display:flex;align-items:center;gap:8px;margin:4px 0;font-size:.9rem}
 .lv .track{flex:1;height:10px;background:#e5e7eb;border-radius:5px}
 .lv .bar{height:10px;border-radius:5px;background:#16a34a}
 #conn{color:#b91c1c;font-weight:600}
</style></head><body>
<div id="conn"></div>
<h1 id="title">Connexion…</h1>
<div class="claps" id="claps"></div>
<div id="status"></div>
<img id="top" alt="vue de dessus"><img id="side" alt="vue de côté">
<p id="instr"></p>
<div class="btns">
 <button id="primary" class="wide" onclick="act('primary')">Démarrer</button>
 <button id="prev" onclick="act('prev')">◀ Position</button>
 <button id="next" onclick="act('next')">Position ▶</button>
 <button id="redo" onclick="act('redo')">Refaire</button>
 <button id="skip" onclick="act('skip')">Passer</button>
 <button id="finish" class="wide" onclick="if(confirm('Terminer et calculer ?'))act('finish')">Terminer et calculer</button>
 <button id="save" class="wide" style="display:none"
   onclick="if(confirm('Écrire le résultat dans rig_config.json ? (une sauvegarde est faite)'))act('save')">
   Enregistrer dans rig_config.json</button>
</div>
<div id="levels"></div>
<pre id="report" style="display:none"></pre>
<script>
const base = location.pathname.replace(/\\/$/, '') + '/';
const $ = id => document.getElementById(id);
let version = -1, lastStatus = null;
async function act(name){ try { await fetch(base + 'action/' + name, {method: 'POST'}); setTimeout(poll, 150); } catch (e) {} }
async function poll(){
  try {
    const s = await (await fetch(base + 'state', {cache: 'no-store'})).json();
    $('conn').textContent = '';
    $('title').textContent = s.title; $('title').style.color = s.title_color;
    $('status').textContent = s.status; $('status').style.color = s.status_color;
    $('instr').textContent = s.instr;
    const c = $('claps'); c.textContent = '';
    if (s.claps) for (let i = 0; i < s.claps[1]; i++) { const d = document.createElement('span'); if (i < s.claps[0]) d.className = 'on'; c.appendChild(d); }
    $('primary').textContent = s.primary;
    for (const id of ['prev', 'next']) $(id).disabled = !s.browse;
    for (const id of ['redo', 'skip']) $(id).disabled = !s.running;
    $('finish').disabled = !s.can_finish;
    $('save').style.display = s.can_save ? '' : 'none';
    const lv = $('levels'); lv.textContent = '';
    for (const [name, db] of s.levels) {
      const row = document.createElement('div'); row.className = 'lv';
      const label = document.createElement('span'); label.textContent = name + ' ' + (db === null ? '—' : Math.round(db) + ' dB');
      const track = document.createElement('div'); track.className = 'track';
      const bar = document.createElement('div'); bar.className = 'bar';
      bar.style.width = (db === null ? 0 : Math.max(0, Math.min(100, (db + 90) / 0.9))) + '%';
      track.appendChild(bar); row.appendChild(label); row.appendChild(track); lv.appendChild(row);
    }
    $('report').style.display = s.report ? '' : 'none'; $('report').textContent = s.report || '';
    if (s.version !== version && s.version >= 0) {
      version = s.version;
      $('top').src = base + 'img/top.png?v=' + version; $('side').src = base + 'img/side.png?v=' + version;
    }
    if (lastStatus !== null && s.status !== lastStatus && navigator.vibrate) {
      if (s.status.startsWith('\\u2714')) navigator.vibrate(150);
      else if (s.status.startsWith('\\u2718')) navigator.vibrate([90, 70, 90, 70, 90]);
    }
    lastStatus = s.status;
  } catch (e) { $('conn').textContent = 'Connexion perdue avec le PC…'; }
}
setInterval(poll, 700); poll();
</script></body></html>
"""


def local_ipv4_addresses() -> List[str]:
    """IPv4 addresses of this PC on its networks (the phone must be on one of them)."""
    found = []
    try:
        # No packet is sent: connecting a UDP socket only selects the outgoing interface
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout
        found += [a for a in out.split() if "." in a]
    except (OSError, subprocess.SubprocessError):
        pass
    return [a for i, a in enumerate(found) if not a.startswith("127.") and a not in found[:i]]


WRONG_ADDRESS_PAGE = """<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Calibration</title></head>
<body style="font-family:system-ui,sans-serif;padding:16px;font-size:1.15rem">
<h2>Adresse incomplète ou ancienne</h2>
<p>Le PC répond bien, mais il manque le code de l'adresse ou il a changé.</p>
<p>Utilisez l'adresse affichée <b>en bas de la fenêtre de calibration</b> sur le PC.</p>
</body></html>"""


def new_token() -> str:
    return secrets.token_hex(3)  # short enough to type on a phone


def stable_token(path: str) -> str:
    """The phone code of this PC: read from `path`, created there the first time, so the address
    stays the same from one launch (and one program) to the next."""
    try:
        with open(path) as f:
            token = f.read().strip()
        if token:
            return token
    except OSError:
        pass
    token = new_token()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(token + "\n")
    return token


class PhoneRemote:
    def __init__(self, get_state: Callable[[], dict], get_image: Callable[[str], Optional[bytes]],
                 on_action: Callable[[str, dict], None], port: int = 8765, tries: int = 10,
                 token: Optional[str] = None, on_request: Optional[Callable[[str, str, int], None]] = None,
                 page: str = CALIBRATION_PAGE):
        self.token = token or new_token()
        prefix = f"/{self.token}/"
        report = on_request or (lambda client, path, code: None)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the terminal quiet
                pass

            def _send(self, code, body=b"", ctype="text/plain; charset=utf-8"):
                report(self.client_address[0], self.path.split("?", 1)[0], code)
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                elif path in (prefix, prefix.rstrip("/")):
                    self._send(200, page.encode(), "text/html; charset=utf-8")
                elif path == prefix + "state":
                    self._send(200, json.dumps(get_state()).encode(), "application/json")
                elif path.startswith(prefix + "img/") and path.endswith(".png"):
                    data = get_image(path[len(prefix + "img/"):-4])
                    self._send(200, data, "image/png") if data else self._send(404)
                else:  # root, old or mistyped address: say so instead of a blank error
                    self._send(404, WRONG_ADDRESS_PAGE.encode(), "text/html; charset=utf-8")

            def do_POST(self):
                path, _, query = self.path.partition("?")
                if path.startswith(prefix + "action/"):
                    params = {k: v[0] for k, v in parse_qs(query).items()}
                    on_action(path[len(prefix + "action/"):], params)
                    self._send(204)
                else:
                    self._send(404)

        self.httpd = None
        for p in range(port, port + tries):
            try:
                self.httpd = ThreadingHTTPServer(("0.0.0.0", p), Handler)
                break
            except OSError:
                continue
        if self.httpd is None:
            raise OSError(f"no free port in {port}-{port + tries - 1}")
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def urls(self) -> List[str]:
        return [f"http://{ip}:{self.port}/{self.token}/" for ip in local_ipv4_addresses()] or \
            [f"http://<adresse-du-PC>:{self.port}/{self.token}/"]

    def close(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
