#!/usr/bin/env python3
"""Two explanatory images of the process, from the sound to the screen: process_fr.png and process_en.png.

Rig facts (boards, mics, pairs, band, window, sync, jump rule, distance limit) are read from
rig_config.json; the live numbers (latency, computing time, frame rate) come from a frame log written by
`main.py gui ... --frame-log FILE`, or default to the ones measured on the rig on 2026-11-19.

    python3 docs/make_process_images.py [--frame-log FILE] [--first N]

Rendering uses headless Google Chrome (or Chromium), then the picture is cropped with Pillow.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from geometry import RigGeometry  # noqa: E402

# Measured live on the rig, 2026-11-19, cross array / intra pairs, first 279 frames of frames_live3.jsonl
MEASURED = {"date": "2026-11-19", "frames": 279, "half_window_s": 0.100, "wait_s": 0.107,
            "compute_s": 0.076, "fps": 9.46}

SOUND, U8, U16, OK, BAD = "#e8590c", "#2563eb", "#7c3aed", "#0f766e", "#dc2626"
INK, MUTED, LINE = "#1f2937", "#64748b", "#cbd5e1"


# ----------------------------------------------------------------------------------------- facts
def rig_facts():
    geo = RigGeometry()
    cfg = geo.cfg
    boards = []
    for aid, a in cfg["arrays"].items():
        n = len(a.get("active_channels", range(a["channels"])))
        xy = np.mean([geo.mic_position_3d(aid, ch)[:2] for b, ch, _ in geo.all_mics() if b == aid], axis=0)
        boards.append({"id": aid, "label": a["name"].split()[0], "type": a["type"], "n": n, "xy": xy})
    n_all = sum(b["n"] for b in boards)
    baseline = float(np.linalg.norm(boards[0]["xy"] - boards[1]["xy"])) if len(boards) > 1 else 0.0
    min_cross = math.radians(float(cfg.get("triangulation", {}).get("min_crossing_deg", 5.0)))
    tracking = cfg.get("tracking", {})
    return {
        "sr": int(cfg["sample_rate"]),
        "boards": boards,
        "pairs_intra": sum(b["n"] * (b["n"] - 1) // 2 for b in boards),
        "pairs_all": n_all * (n_all - 1) // 2,
        "band": (cfg["default_detection"]["target_low_hz"], cfg["default_detection"]["target_high_hz"]),
        "window_s": float(cfg["target_detection"]["integration_s"]),
        "sync_us": float(cfg["cross_array"]["sync"]["max_uncertainty_us"]),
        "confirm_s": float(tracking.get("confirm_s", cfg["cross_array"].get("jump_confirm_s", 0.4))),
        # broadside source: the two rays cross at about baseline / range
        "max_range_m": baseline / (2.0 * math.tan(min_cross / 2.0)) if baseline > 0 else None,
    }


def measured_from_log(path, first=None):
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r.get("latency") is not None][: first or None]
    age = np.array([r["age"] for r in rows])
    comp = np.array([r["compute"] for r in rows])
    window_s = rig_facts()["window_s"]
    half = window_s / 2.0
    return {"date": None, "frames": len(rows), "half_window_s": half, "wait_s": float(age.mean() - half),
            "compute_s": float(comp.mean()), "fps": float(1.0 / np.median(np.diff([r["wall"] for r in rows])))}


# ----------------------------------------------------------------------------------------- drawing
def drone(x, y, s=1.0):
    a, r = 12 * s, 7 * s
    out = [f'<line x1="{x - a}" y1="{y - a}" x2="{x + a}" y2="{y + a}" stroke="{INK}" stroke-width="{2.4 * s}"/>',
           f'<line x1="{x - a}" y1="{y + a}" x2="{x + a}" y2="{y - a}" stroke="{INK}" stroke-width="{2.4 * s}"/>']
    for dx in (-a, a):
        for dy in (-a, a):
            out.append(f'<circle cx="{x + dx}" cy="{y + dy}" r="{r}" fill="{SOUND}" fill-opacity=".22" '
                       f'stroke="{SOUND}" stroke-width="{1.8 * s}"/>')
    out.append(f'<rect x="{x - 6 * s}" y="{y - 6 * s}" width="{12 * s}" height="{12 * s}" rx="{3 * s}" fill="{INK}"/>')
    return "".join(out)


def uma8(x, y, s=1.0):
    out = [f'<circle cx="{x}" cy="{y}" r="{24 * s}" fill="#fff" stroke="{U8}" stroke-width="{3 * s}"/>',
           f'<circle cx="{x}" cy="{y}" r="{3.2 * s}" fill="{U8}"/>']
    for k in range(6):
        t = math.radians(60 * k)
        out.append(f'<circle cx="{x + 15 * s * math.cos(t):.1f}" cy="{y + 15 * s * math.sin(t):.1f}" '
                   f'r="{3.2 * s}" fill="{U8}"/>')
    return "".join(out)


def uma16(x, y, s=1.0):
    h = 25 * s
    out = [f'<rect x="{x - h}" y="{y - h}" width="{2 * h}" height="{2 * h}" rx="{5 * s}" fill="#fff" '
           f'stroke="{U16}" stroke-width="{3 * s}"/>']
    for i in range(4):
        for j in range(4):
            out.append(f'<circle cx="{x + (i - 1.5) * 11 * s:.1f}" cy="{y + (j - 1.5) * 11 * s:.1f}" '
                       f'r="{2.8 * s}" fill="{U16}"/>')
    return "".join(out)


def arrow_defs(uid, color):
    return (f'<defs><marker id="{uid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{color}"/></marker></defs>')


def svg(body):
    return f'<svg viewBox="0 0 360 150" xmlns="http://www.w3.org/2000/svg" font-family="Ubuntu, DejaVu Sans, sans-serif">{body}</svg>'


def text(x, y, s, size=13, color=MUTED, anchor="middle", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def ill_listen(L, F):
    out = [drone(62, 64)]
    for k, r in enumerate((36, 56, 76)):
        a1, a2 = math.radians(-34), math.radians(34)
        out.append(f'<path d="M{62 + r * math.cos(a1):.1f} {64 + r * math.sin(a1):.1f} A{r} {r} 0 0 1 '
                   f'{62 + r * math.cos(a2):.1f} {64 + r * math.sin(a2):.1f}" fill="none" stroke="{SOUND}" '
                   f'stroke-width="3" stroke-linecap="round" stroke-opacity="{0.9 - 0.25 * k}"/>')
    b8, b16 = F["boards"][0], F["boards"][1]
    out += [uma8(222, 70), uma16(308, 70), text(222, 122, b8["label"], 14, U8, weight=700),
            text(308, 122, b16["label"], 14, U16, weight=700),
            text(222, 140, L["n_mics"].format(b8["n"]), 12), text(308, 140, L["n_mics"].format(b16["n"]), 12)]
    return svg("".join(out))


def clock(x, y, color, minute_deg):
    out = [f'<circle cx="{x}" cy="{y}" r="30" fill="#fff" stroke="{color}" stroke-width="3.5"/>']
    for k in range(12):
        t = math.radians(30 * k)
        out.append(f'<line x1="{x + 24 * math.sin(t):.1f}" y1="{y - 24 * math.cos(t):.1f}" '
                   f'x2="{x + 27 * math.sin(t):.1f}" y2="{y - 27 * math.cos(t):.1f}" stroke="{MUTED}" stroke-width="1.6"/>')
    m, hr = math.radians(minute_deg), math.radians(305)
    out.append(f'<line x1="{x}" y1="{y}" x2="{x + 21 * math.sin(m):.1f}" y2="{y - 21 * math.cos(m):.1f}" '
               f'stroke="{INK}" stroke-width="3" stroke-linecap="round"/>')
    out.append(f'<line x1="{x}" y1="{y}" x2="{x + 13 * math.sin(hr):.1f}" y2="{y - 13 * math.cos(hr):.1f}" '
               f'stroke="{INK}" stroke-width="4" stroke-linecap="round"/>')
    out.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{INK}"/>')
    return "".join(out)


def ill_sync(L, F):
    cx, cy = 180, 40
    pts = []
    for k in range(16):
        r = 22 if k % 2 == 0 else 10
        t = math.radians(22.5 * k)
        pts.append(f"{cx + r * math.sin(t):.1f},{cy - r * math.cos(t):.1f}")
    out = [arrow_defs("a2", SOUND),
           f'<line x1="160" y1="52" x2="112" y2="78" stroke="{SOUND}" stroke-width="2.5" stroke-dasharray="6 5" marker-end="url(#a2)"/>',
           f'<line x1="200" y1="52" x2="248" y2="78" stroke="{SOUND}" stroke-width="2.5" stroke-dasharray="6 5" marker-end="url(#a2)"/>',
           f'<polygon points="{" ".join(pts)}" fill="{SOUND}"/>',
           text(180, 82, L["clap"], 15, SOUND, weight=700),
           clock(78, 98, U8, 0), clock(282, 98, U16, 0),
           text(180, 112, "=", 30, OK, weight=700), text(180, 136, L["aligned"], 13, OK, weight=700),
           text(78, 146, F["boards"][0]["label"], 12, U8, weight=700),
           text(282, 146, F["boards"][1]["label"], 12, U16, weight=700)]
    return svg("".join(out))


def ill_spectrum(L, F):
    base, x0, f0x = 120, 18, 80
    peaks = [(x0 + h * (f0x - x0), 92 / h ** 0.7, f"{h if h > 1 else ''}f₀") for h in range(1, 6)]
    out = [f'<rect x="{f0x - 18}" y="18" width="36" height="{base - 18}" rx="6" fill="{OK}" fill-opacity=".10"/>',
           text(f0x, 13, L["band"].format(*F["band"]), 12, OK, weight=700)]
    for x in range(22, 346, 6):
        if min(abs(x - p[0]) for p in peaks) < 7:
            continue
        h = 4 + 12 * abs(math.sin(x * 0.37) * math.cos(x * 0.11))
        out.append(f'<rect x="{x - 2}" y="{base - h:.1f}" width="4" height="{h:.1f}" fill="{LINE}"/>')
    for x, h, lab in peaks:
        out.append(f'<rect x="{x - 4}" y="{base - h:.1f}" width="8" height="{h:.1f}" rx="2" fill="{OK}"/>')
        out.append(text(x, 140, lab, 13, OK, weight=700))
    out.append(f'<line x1="14" y1="{base}" x2="350" y2="{base}" stroke="{MUTED}" stroke-width="1.5"/>')
    out.append(text(250, 46, L["noise"], 12, MUTED, weight=400))
    out.append(f'<line x1="250" y1="52" x2="250" y2="98" stroke="{MUTED}" stroke-width="1" stroke-dasharray="3 3"/>')
    return svg("".join(out))


def ill_pairs(L, F):
    A, B = np.array([110.0, 116.0]), np.array([250.0, 116.0])
    u = np.array([0.5, math.sqrt(3) / 2])  # travel direction of the sound
    w = np.array([u[1], -u[0]])            # along the wave front
    out = [arrow_defs("a4", SOUND),
           f'<line x1="{A[0]}" y1="{A[1]}" x2="{B[0]}" y2="{B[1]}" stroke="{LINE}" stroke-width="2" stroke-dasharray="4 4"/>']
    for k, op in ((2, .25), (1, .5), (0, 1.0)):
        c = A - 24 * k * u
        p, q = c - 45 * w, c + 160 * w
        out.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{SOUND}" '
                   f'stroke-width="3" stroke-opacity="{op}" stroke-linecap="round"/>')
    foot = A + float((B - A) @ w) * w
    out.append(f'<line x1="{foot[0]:.1f}" y1="{foot[1]:.1f}" x2="{B[0]}" y2="{B[1] - 8}" stroke="{INK}" '
               f'stroke-width="2.2" stroke-dasharray="5 4"/>')
    mid = (foot + B) / 2 + 18 * w
    out.append(text(mid[0] + 6, mid[1] + 6, "Δt", 18, INK, weight=700))
    s0 = A - 112 * u - 28 * w
    s1 = s0 + 42 * u
    out.append(f'<line x1="{s0[0]:.1f}" y1="{s0[1]:.1f}" x2="{s1[0]:.1f}" y2="{s1[1]:.1f}" stroke="{SOUND}" '
               f'stroke-width="3" marker-end="url(#a4)"/>')
    out.append(text(s0[0] - 4, s0[1] - 6, L["sound"], 13, SOUND, anchor="start", weight=700))
    for P, lab in ((A, "A"), (B, "B")):
        out.append(f'<circle cx="{P[0]}" cy="{P[1]}" r="7" fill="{INK}"/>')
        out.append(text(P[0], P[1] + 26, f"{L['mic']} {lab}", 13, INK, weight=700))
    return svg("".join(out))


def ill_direction(L, F):
    cx, cy, R = 180, 76, 54
    true_b, mirror_b = 60.0, (4.4 - 60.0) % 360  # mirror plane of the UMA-16 board runs along 2.2 deg

    def heat(b):
        d1 = (b - true_b + 180) % 360 - 180
        d2 = (b - mirror_b + 180) % 360 - 180
        return max(0.95 * math.exp(-0.5 * (d1 / 20) ** 2), 0.45 * math.exp(-0.5 * (d2 / 20) ** 2), 0.05)

    def mix(h):
        c0, c1 = (226, 232, 240), (15, 118, 110)
        return "#%02x%02x%02x" % tuple(int(a + (b - a) * h) for a, b in zip(c0, c1))

    def at(b, r):
        t = math.radians(b)
        return cx + r * math.sin(t), cy - r * math.cos(t)

    out = []
    for k in range(72):
        b1, b2 = 5 * k, 5 * k + 5.4
        p, q = at(b1, R), at(b2, R)
        out.append(f'<path d="M{p[0]:.1f} {p[1]:.1f} A{R} {R} 0 0 1 {q[0]:.1f} {q[1]:.1f}" fill="none" '
                   f'stroke="{mix(heat(5 * k + 2.5))}" stroke-width="16"/>')
    m = at(mirror_b, 80)
    out.append(f'<line x1="{cx}" y1="{cy}" x2="{m[0]:.1f}" y2="{m[1]:.1f}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="5 4"/>')
    out.append(f'<g stroke="{BAD}" stroke-width="3.2" stroke-linecap="round"><line x1="{m[0] - 7:.1f}" y1="{m[1] - 7:.1f}" '
               f'x2="{m[0] + 7:.1f}" y2="{m[1] + 7:.1f}"/><line x1="{m[0] - 7:.1f}" y1="{m[1] + 7:.1f}" '
               f'x2="{m[0] + 7:.1f}" y2="{m[1] - 7:.1f}"/></g>')
    out.append(text(m[0] - 14, m[1] + 4, L["mirror"], 13, BAD, anchor="end", weight=700))
    d = at(true_b, 84)
    out.append(f'<line x1="{cx}" y1="{cy}" x2="{d[0]:.1f}" y2="{d[1]:.1f}" stroke="{OK}" stroke-width="3"/>')
    out.append(drone(d[0], d[1], 0.7))
    out.append(text(d[0] + 18, d[1] + 26, "✓ " + L["true"], 13, OK, anchor="start", weight=700))
    out.append(uma8(cx - 11, cy, 0.34) + uma16(cx + 11, cy, 0.34))
    return svg("".join(out))


def ill_track(L, F):
    def y_of(x):
        return 118 - 0.32 * (x - 24)

    noise = [6, -5, 3, -7, 4, -3, 0, -4, 2, -5, 3]
    out = [arrow_defs("a6", OK),
           f'<line x1="24" y1="{y_of(24):.1f}" x2="236" y2="{y_of(236):.1f}" stroke="{OK}" stroke-width="3.5" stroke-linecap="round"/>',
           f'<line x1="236" y1="{y_of(236):.1f}" x2="312" y2="{y_of(312):.1f}" stroke="{OK}" stroke-width="3" '
           f'stroke-dasharray="7 5" marker-end="url(#a6)"/>']
    for k, n in enumerate(noise):
        x = 24 + 21.2 * k
        if k == 6:  # an isolated jump (mirror image, echo)
            yo = 132
            out.append(f'<circle cx="{x:.1f}" cy="{yo}" r="5" fill="{BAD}"/>')
            out.append(f'<g stroke="{BAD}" stroke-width="2.2"><line x1="{x - 9:.1f}" y1="{yo - 9}" x2="{x + 9:.1f}" y2="{yo + 9}"/>'
                       f'<line x1="{x - 9:.1f}" y1="{yo + 9}" x2="{x + 9:.1f}" y2="{yo - 9}"/></g>')
            out.append(text(x + 16, yo + 5, L["jump_ignored"], 12, BAD, anchor="start", weight=700))
            continue
        out.append(f'<circle cx="{x:.1f}" cy="{y_of(x) + n:.1f}" r="4.5" fill="{MUTED}" fill-opacity=".75"/>')
    out.append(text(236, y_of(236) + 24, L["ago"], 12, MUTED, weight=700))
    out.append(drone(334, y_of(334) + 4, 0.7))
    out.append(text(318, y_of(318) + 34, L["now"], 14, OK, weight=700))
    return svg("".join(out))


def ill_distance(L, F):
    out = [f'<line x1="186" y1="10" x2="186" y2="144" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="4 4"/>',
           text(14, 18, L["top"], 12, MUTED, anchor="start", weight=700),
           text(200, 18, L["side"], 12, MUTED, anchor="start", weight=700)]
    # top view: two rays crossing on the drone
    b8, b16, dr = (44, 124), (104, 124), (146, 40)
    out.append(f'<line x1="{b8[0]}" y1="{b8[1]}" x2="{dr[0]}" y2="{dr[1]}" stroke="{U8}" stroke-width="3"/>')
    out.append(f'<line x1="{b16[0]}" y1="{b16[1]}" x2="{dr[0]}" y2="{dr[1]}" stroke="{U16}" stroke-width="3"/>')
    out.append(uma8(*b8, 0.45) + uma16(*b16, 0.45) + drone(*dr, 0.72))
    out.append(text(98, 102, "d", 17, INK, weight=700))
    # side view: vertical angle -> height z
    g, bx = 134, 214
    out.append(f'<line x1="196" y1="{g}" x2="352" y2="{g}" stroke="{MUTED}" stroke-width="2"/>')
    out.append(f'<rect x="{bx - 4}" y="{g - 34}" width="8" height="34" rx="2" fill="{U8}" fill-opacity=".25" stroke="{U8}" stroke-width="2"/>')
    m, dz = (bx, g - 26), (322, 44)
    out.append(f'<line x1="{m[0]}" y1="{m[1]}" x2="304" y2="{m[1]}" stroke="{MUTED}" stroke-width="1.4" stroke-dasharray="4 4"/>')
    out.append(f'<line x1="{m[0]}" y1="{m[1]}" x2="{dz[0]}" y2="{dz[1]}" stroke="{U8}" stroke-width="3"/>')
    el = math.atan2(m[1] - dz[1], dz[0] - m[0])
    r = 30
    out.append(f'<path d="M{m[0] + r} {m[1]} A{r} {r} 0 0 0 {m[0] + r * math.cos(el):.1f} {m[1] - r * math.sin(el):.1f}" '
               f'fill="none" stroke="{INK}" stroke-width="2"/>')
    out.append(text(m[0] + r + 8, m[1] - 5, L["angle"], 12, INK, anchor="start", weight=700))
    out.append(f'<line x1="{dz[0]}" y1="{dz[1] + 14}" x2="{dz[0]}" y2="{g}" stroke="{SOUND}" stroke-width="2.5" stroke-dasharray="5 4"/>')
    out.append(text(dz[0] + 10, 102, "z", 20, SOUND, anchor="start", weight=700))
    out.append(drone(*dz, 0.72))
    return svg("".join(out))


def ill_display(L, F):
    out = [f'<rect x="20" y="12" width="210" height="114" rx="9" fill="#fff" stroke="{INK}" stroke-width="3"/>',
           f'<path d="M115 126 L135 126 L143 142 L107 142 Z" fill="{INK}"/>']
    cx, cy = 74, 69
    for r in (40, 22):
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{LINE}" stroke-width="1.6"/>')
    out.append(f'<line x1="{cx - 42}" y1="{cy}" x2="{cx + 42}" y2="{cy}" stroke="{LINE}" stroke-width="1.2"/>')
    out.append(f'<line x1="{cx}" y1="{cy - 42}" x2="{cx}" y2="{cy + 42}" stroke="{LINE}" stroke-width="1.2"/>')
    tx, ty = cx + 40 * math.sin(math.radians(60)), cy - 40 * math.cos(math.radians(60))
    out.append(f'<line x1="{cx}" y1="{cy}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{OK}" stroke-width="3"/>')
    out.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="5" fill="{SOUND}"/>')
    sx, sy = 172, 69
    out.append(f'<circle cx="{sx}" cy="{sy}" r="38" fill="{U16}" fill-opacity=".06" stroke="{U16}" stroke-width="2"/>')
    out.append(f'<ellipse cx="{sx}" cy="{sy}" rx="38" ry="12" fill="none" stroke="{U16}" stroke-opacity=".55" stroke-width="1.5"/>')
    out.append(f'<ellipse cx="{sx}" cy="{sy}" rx="13" ry="38" fill="none" stroke="{U16}" stroke-opacity=".55" stroke-width="1.5"/>')
    out.append(f'<circle cx="{sx + 22}" cy="{sy - 24}" r="6" fill="{SOUND}"/>')
    out.append(f'<rect x="262" y="20" width="70" height="120" rx="12" fill="#fff" stroke="{INK}" stroke-width="3"/>')
    out.append(f'<line x1="287" y1="29" x2="307" y2="29" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>')
    px, py = 297, 80
    out.append(f'<circle cx="{px}" cy="{py}" r="24" fill="none" stroke="{LINE}" stroke-width="1.6"/>')
    qx, qy = px + 24 * math.sin(math.radians(60)), py - 24 * math.cos(math.radians(60))
    out.append(f'<line x1="{px}" y1="{py}" x2="{qx:.1f}" y2="{qy:.1f}" stroke="{OK}" stroke-width="2.6"/>')
    out.append(f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="4" fill="{SOUND}"/>')
    return svg("".join(out))


# ----------------------------------------------------------------------------------------- texts
UNIT = re.compile(r"(\d) (s|ms|µs|Hz|kHz|m|micros|mics|paires|pairs|images|frames)(?![\w-])")


def nbsp(obj):
    """Keep a number with its unit (and 'z' with its word) on the same line."""
    if isinstance(obj, str):
        return UNIT.sub("\\1&nbsp;\\2", obj).replace("hauteur z", "hauteur&nbsp;z").replace("height z", "height&nbsp;z")
    if isinstance(obj, (list, tuple)):
        return type(obj)(nbsp(o) for o in obj)
    if isinstance(obj, dict):
        return {k: nbsp(v) for k, v in obj.items()}
    return obj


def num(x, nd, lang):
    s = f"{x:,.{nd}f}" if abs(x) >= 10000 else f"{x:.{nd}f}"
    if lang == "fr":
        s = s.replace(",", "\u00a0").replace(".", ",")
    return s


def texts(lang, F, M):
    b8, b16 = F["boards"][0], F["boards"][1]
    lo, hi = F["band"]
    total_ms = 1000 * (M["half_window_s"] + M["wait_s"] + M["compute_s"])
    n = lambda x, d=0: num(x, d, lang)  # noqa: E731
    if lang == "fr":
        L = {"n_mics": "{} micros", "clap": "clap", "aligned": "horloges alignées",
             "band": f"{n(lo)}–{n(hi)} Hz", "noise": "bruit ignoré",
             "sound": "son", "mic": "micro", "mirror": "miroir", "true": "vrai",
             "jump_ignored": "saut ignoré", "ago": f"il y a {n(total_ms / 1000, 2)} s", "now": "maintenant",
             "top": "VUE DE DESSUS", "side": "VUE DE CÔTÉ", "angle": "angle"}
        T = {
            "title": "Comment nos micros suivent un drone",
            "sub": "Du son capté à la position affichée, en 8 étapes · mode Cross Array",
            "tags": [f"{b8['label']} · {b8['n']} micros", f"{b16['label']} · {b16['n']} micros", f"{n(F['sr'] / 1000, 1)} kHz"],
            "cards": [
                ("Écouter", f"Deux cartes de micros enregistrent en continu : {b8['label']} ({b8['n']} micros) et "
                            f"{b16['label']} ({b16['n']} micros). Chacune a sa propre horloge, sans lien entre elles.",
                 f"{n(F['sr'])} mesures/s par micro"),
                ("Synchroniser", "Un clap de mains arrive sur tous les micros. Il sert de top commun pour aligner "
                                 "les deux horloges.",
                 f"précision ≤ {n(F['sync_us'])} µs · indispensable pour {F['pairs_all']} paires"),
                ("Isoler le drone", "On ne garde que la fréquence du drone et ses harmoniques. Le reste (vent, voix, "
                                    "bruit) est ignoré.",
                 f"bande {n(lo)}–{n(hi)} Hz · fenêtre {n(F['window_s'], 1)} s"),
                ("Comparer les micros deux à deux", "Le son touche un micro un peu avant l'autre. Ce petit retard "
                                                    "indique de quel côté il vient.",
                 f"{F['pairs_intra']} paires (dans chaque carte) · {F['pairs_all']} (toutes)"),
                ("Trouver la direction", "On essaie toutes les directions : celle où les paires sont d'accord gagne. "
                                         "Les deux cartes votent à égalité, ce qui limite fortement l'image miroir.",
                 f"{n(1000 * M['compute_s'])} ms de calcul par image"),
                ("Suivre et anticiper", "Un filtre de Kalman lisse les mesures, estime la vitesse et affiche où est "
                                        f"le drone maintenant. Un saut isolé est ignoré ; un vrai déplacement doit "
                                        f"durer {n(F['confirm_s'], 0 if F['confirm_s'] == int(F['confirm_s']) else 1)} s.",
                 f"{n(M['fps'], 1)} images par seconde"),
                ("Distance et hauteur", "Les rayons des deux cartes se croisent sur le drone : c'est la distance. Les "
                                        "micros placés à des hauteurs différentes donnent l'angle vertical, donc la hauteur z.",
                 f"distance précise jusqu'à ≈ {n(math.floor(F['max_range_m']))} m" if F["max_range_m"] else "distance"),
                ("Afficher", "La carte tactique, l'omnisphère 3D et le téléphone se mettent à jour en direct.",
                 "PC + téléphone sur le même Wi-Fi"),
            ],
            "tl_title": f"Du son à l'écran : {n(total_ms / 1000, 2)} s",
            "tl_sub": "moyenne mesurée en direct",
            "segs": [("moitié de la fenêtre audio", M["half_window_s"]), ("attente des données USB", M["wait_s"]),
                     ("calcul", M["compute_s"])],
            "tl_comp": "<b>Retard compensé :</b> le filtre de Kalman affiche la position prédite pour l'instant présent.",
            "foot": (f"Valeurs mesurées en direct sur le banc"
                     + (f" le {M['date'][8:10]}/{M['date'][5:7]}/{M['date'][:4]}" if M.get("date") else "")
                     + f" ({M['frames']} images, {F['pairs_intra']} paires). Réglages : rig_config.json."),
        }
    else:
        L = {"n_mics": "{} mics", "clap": "clap", "aligned": "clocks aligned",
             "band": f"{n(lo)}–{n(hi)} Hz", "noise": "noise ignored", "sound": "sound", "mic": "mic",
             "mirror": "mirror", "true": "true", "jump_ignored": "jump ignored",
             "ago": f"{n(total_ms / 1000, 2)} s ago", "now": "now", "top": "TOP VIEW", "side": "SIDE VIEW",
             "angle": "angle"}
        T = {
            "title": "How our microphones track a drone",
            "sub": "From the captured sound to the displayed position, in 8 steps · Cross Array mode",
            "tags": [f"{b8['label']} · {b8['n']} mics", f"{b16['label']} · {b16['n']} mics", f"{n(F['sr'] / 1000, 1)} kHz"],
            "cards": [
                ("Listen", f"Two microphone boards record non-stop: {b8['label']} ({b8['n']} mics) and "
                           f"{b16['label']} ({b16['n']} mics). Each has its own clock, with no link between them.",
                 f"{n(F['sr'])} samples/s per mic"),
                ("Synchronize", "A hand clap reaches every mic. It is used as a common start signal to line up "
                                "the two clocks.",
                 f"accuracy ≤ {n(F['sync_us'])} µs · needed for {F['pairs_all']} pairs"),
                ("Isolate the drone", "Only the drone's frequency and its harmonics are kept. Everything else "
                                      "(wind, voices, noise) is ignored.",
                 f"{n(lo)}–{n(hi)} Hz band · {n(F['window_s'], 1)} s window"),
                ("Compare mics two by two", "Sound reaches one mic slightly before the other. That tiny delay "
                                            "tells which side it comes from.",
                 f"{F['pairs_intra']} pairs (within each board) · {F['pairs_all']} (all)"),
                ("Find the direction", "Every direction is tried: the one where the pairs agree wins. Both boards "
                                       "vote equally, which strongly limits the mirror image.",
                 f"{n(1000 * M['compute_s'])} ms of computing per frame"),
                ("Track and anticipate", "A Kalman filter smooths the measurements, estimates the speed and shows "
                                         "where the drone is now. An isolated jump is ignored; a real move must last "
                                         f"{n(F['confirm_s'], 0 if F['confirm_s'] == int(F['confirm_s']) else 1)} s.",
                 f"{n(M['fps'], 1)} frames per second"),
                ("Distance and height", "The two boards' rays cross on the drone: that gives the distance. Mics at "
                                        "different heights give the vertical angle, hence the height z.",
                 f"distance accurate up to ≈ {n(math.floor(F['max_range_m']))} m" if F["max_range_m"] else "distance"),
                ("Display", "The tactical map, the 3D omnisphere and the phone update live.",
                 "PC + phone on the same Wi-Fi"),
            ],
            "tl_title": f"From sound to screen: {n(total_ms / 1000, 2)} s",
            "tl_sub": "live measured average",
            "segs": [("half the audio window", M["half_window_s"]), ("waiting for USB data", M["wait_s"]),
                     ("computing", M["compute_s"])],
            "tl_comp": "<b>Delay compensated:</b> the Kalman filter shows the position predicted for the present moment.",
            "foot": (f"Values measured live on the rig"
                     + (f" on {M['date']}" if M.get("date") else "")
                     + f" ({M['frames']} frames, {F['pairs_intra']} pairs). Settings: rig_config.json."),
        }
    L["band"] = f"{n(lo)}–{n(hi)} Hz"
    return L, nbsp(T)


# ----------------------------------------------------------------------------------------- page
CSS = """
body{margin:0;background:#f4f6f9;font-family:Ubuntu,"DejaVu Sans",sans-serif;color:#1f2937;width:1800px}
.page{padding:44px 52px 40px}
header{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:28px;gap:30px}
h1{font-size:48px;margin:0 0 8px;letter-spacing:-.5px}
.sub{font-size:23px;color:#64748b}
.tags{display:flex;gap:10px;flex:none}
.tag{border:2px solid;border-radius:999px;padding:8px 16px;font-size:18px;font-weight:700;background:#fff}
.grid{display:grid;grid-template-columns:1fr 34px 1fr 34px 1fr 34px 1fr;row-gap:28px}
.arrow{display:flex;align-items:center;justify-content:center}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:18px;padding:20px 22px;display:flex;flex-direction:column}
.head{display:flex;align-items:center;gap:12px;margin-bottom:12px;min-height:58px}
.num{width:38px;height:38px;border-radius:50%;background:#1f2937;color:#fff;display:flex;align-items:center;
     justify-content:center;font-weight:700;font-size:20px;flex:none}
h2{font-size:24px;margin:0;line-height:1.15}
.ill{background:#f8fafc;border-radius:12px;margin:0 0 16px;padding:6px 4px}
.ill svg{display:block;width:100%;height:auto}
p{font-size:18.5px;line-height:1.45;margin:0 0 16px;color:#334155}
.chip{margin-top:auto;align-self:flex-start;background:#e6f4f1;color:#0f766e;font-weight:700;font-size:16px;
      padding:7px 12px;border-radius:8px}
.band{margin-top:28px;background:#fff;border:1px solid #e2e8f0;border-radius:18px;padding:24px 30px;
      display:grid;grid-template-columns:380px 1fr 400px;gap:36px;align-items:center}
.band h3{font-size:31px;margin:0 0 6px}
.band .small{font-size:17px;color:#64748b}
.bar{display:flex;height:48px;border-radius:10px;overflow:hidden}
.seg{display:flex;align-items:center;justify-content:center;font-weight:700;font-size:19px}
.labels{display:flex;margin-top:8px}
.labels div{font-size:16px;color:#475569;text-align:center;padding:0 4px}
.comp{border-left:5px solid #0f766e;background:#e6f4f1;color:#134e4a;padding:14px 18px;border-radius:8px;
      font-size:19px;line-height:1.4}
.foot{margin-top:18px;font-size:15px;color:#64748b}
"""

ILLS = [ill_listen, ill_sync, ill_spectrum, ill_pairs, ill_direction, ill_track, ill_distance, ill_display]
SEG_COLORS = [("#dbeafe", "#1d4ed8"), ("#e2e8f0", "#475569"), ("#ccfbf1", "#0f766e")]
CHEVRON = '<svg width="26" height="30" viewBox="0 0 26 30"><path d="M7 4 L19 15 L7 26" fill="none" stroke="#94a3b8" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'


def page(lang, F, M):
    L, T = texts(lang, F, M)
    tag_colors = [U8, U16, MUTED]
    tags = "".join(f'<span class="tag" style="color:{c};border-color:{c}">{t}</span>' for t, c in zip(T["tags"], tag_colors))
    cells = []
    for row in (0, 1):
        for col in range(4):
            k = 4 * row + col
            title, desc, chip = T["cards"][k]
            cells.append(f'<div class="card"><div class="head"><div class="num">{k + 1}</div><h2>{title}</h2></div>'
                         f'<div class="ill">{ILLS[k](L, F)}</div><p>{desc}</p><div class="chip">{chip}</div></div>')
            if col < 3:
                cells.append(f'<div class="arrow">{CHEVRON}</div>')
    total = sum(s for _, s in T["segs"])
    segs = "".join(f'<div class="seg" style="flex:{s / total:.4f};background:{bg};color:{fg}">{num(1000 * s, 0, lang)} ms</div>'
                   for (_, s), (bg, fg) in zip(T["segs"], SEG_COLORS))
    labels = "".join(f'<div style="flex:{s / total:.4f}">{name}</div>' for name, s in T["segs"])
    return f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>{T['title']}</title>
<style>{CSS}</style></head><body><div class="page">
<header><div><h1>{T['title']}</h1><div class="sub">{T['sub']}</div></div><div class="tags">{tags}</div></header>
<div class="grid">{''.join(cells)}</div>
<div class="band"><div><h3>{T['tl_title']}</h3><div class="small">{T['tl_sub']}</div></div>
<div><div class="bar">{segs}</div><div class="labels">{labels}</div></div>
<div class="comp">{T['tl_comp']}</div></div>
<div class="foot">{T['foot']}</div>
</div></body></html>"""


def render(html_path, png_path, scale=1.5, height=1700):
    chrome = next((shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if chrome is None:
        raise SystemExit("Google Chrome or Chromium is needed to render the images")
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={prof}", f"--force-device-scale-factor={scale}", f"--window-size=1800,{height}",
                        f"--screenshot={png_path}", html_path.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    a = np.asarray(im).astype(int)
    rows = np.where(np.abs(a - a[-1, -1]).sum(axis=2).max(axis=1) > 10)[0]
    bottom = min(a.shape[0], int(rows[-1] + 36 * scale)) if rows.size else a.shape[0]
    im.crop((0, 0, a.shape[1], bottom)).save(png_path, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frame-log", help="frame log (jsonl) of main.py gui --frame-log, for the live numbers")
    ap.add_argument("--first", type=int, help="use only the first N frames of the log")
    ap.add_argument("--out", default=str(HERE), help="output folder")
    args = ap.parse_args()
    F = rig_facts()
    M = measured_from_log(args.frame_log, args.first) if args.frame_log else MEASURED
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for lang in ("fr", "en"):
        html = out / f"process_{lang}.html"
        html.write_text(page(lang, F, M), encoding="utf-8")
        render(html, out / f"process_{lang}.png")
        print(out / f"process_{lang}.png")


if __name__ == "__main__":
    main()
