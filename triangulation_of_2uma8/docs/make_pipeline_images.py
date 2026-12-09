#!/usr/bin/env python3
"""Technical diagram of the Cross Array process (intra pairs + Kalman): pipeline_fr.png and pipeline_en.png.

Everything drawn comes from the rig and the code, nothing is typed in:
  * boards, mics, pairs, window, detection threshold, spectral lines, aliasing limits, search grid,
    weighting, coherence floor: rig_config.json through RigGeometry and CrossArrayLocator;
  * the score curves of section 3: computed by the locator's own maps for a simulated source;
  * the Kalman settings: the tracker built from the `tracking` section;
  * the live numbers (frame period, computing time, latency, jumps): a frame log written by
    `main.py gui ... --frame-log FILE`, or the ones measured on the rig on 2026-11-20.

    python3 docs/make_pipeline_images.py [--frame-log FILE] [--bearing 40] [--range 10] [--z 2] [--f0 1000]
"""

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from cross_array import CrossArrayLocator  # noqa: E402
from geometry import RigGeometry  # noqa: E402
from make_process_images import (  # noqa: E402
    BAD, CHEVRON, INK, LINE, MUTED, OK, SOUND, U8, U16, arrow_defs, drone, nbsp, num, render, text, uma8, uma16,
)

# Measured live on the rig, 2026-11-20, cross array / intra pairs (frames_vertical_repeat.jsonl, each audio
# frame counted once, at its first display)
MEASURED = {"date": "2026-11-20", "frames": 2851, "period_s": 0.161, "compute_s": 0.0666, "latency_s": 0.2479,
            "raw_jump": 0.1672, "shown_jump": 0.068}


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------------------------------- facts
def simulated_blocks(geo, src, f0, harmonics, n, seed=0):
    """Noise-free (almost) tone + harmonics from point src to every mic, as the boards would record it."""
    fs, c = geo.sample_rate, geo.sound_speed
    t = np.arange(n) / fs
    f = np.fft.rfftfreq(n, 1.0 / fs)
    h = np.arange(1, harmonics + 1)
    h = h[h * f0 < fs / 2.0]
    S = np.fft.rfft(np.sum(np.sin(2 * np.pi * f0 * h[:, None] * t[None, :]) / h[:, None], axis=0))
    rng = np.random.default_rng(seed)
    out = {}
    for a, arr in geo.arrays.items():
        n_ch = max(max(arr.mic_positions) + 1, int(geo.cfg["arrays"][a].get("channels", 0)))
        b = np.zeros((n, n_ch))
        for ch in arr.mic_positions:
            d = np.linalg.norm(src - geo.mic_position_3d(a, ch))
            b[:, ch] = np.fft.irfft(S * np.exp(-2j * np.pi * f * d / c) / d, n) + rng.normal(0, 1e-5, n)
        out[a] = b
    return out


def score_maps(geo, loc, bearing, rng_m, z, f0, n):
    """Each board's score over bearing and the combined one, from the locator's own intra maps."""
    src = np.array([rng_m * math.sin(math.radians(bearing)), rng_m * math.cos(math.radians(bearing)), z])
    blocks = simulated_blocks(geo, src, f0, int(geo.cfg.get("simulation", {}).get("harmonics", 8)), n)
    freqs, X = loc._spectra(blocks, None)
    lines, covs = loc._line_covariances(freqs, X, f0, {}, alpha=1.0)
    covs = [(fc, cov * loc.intra_mask) for fc, cov in covs]
    shape = (len(loc.bearings), len(loc.intra_ranges), len(loc.intra_elevations))
    per = {a: [] for a in loc.array_index}
    for a, idx in loc.array_index.items():
        for (fc, cov), steer in zip(covs, loc._harmonic_steering(covs, loc._tau_intra[a])):
            c = cov[np.ix_(idx, idx)].astype(np.complex64)
            m = (np.real(np.sum(steer * (c @ steer.conj()), axis=0)) / (2.0 * loc.array_pairs[a])).reshape(shape)
            per[a].append(m.max(axis=2))
    combined, _ = loc._intra_maps(covs, loc._tau_intra, shape)
    w = np.array([max(float(m.max()), 0.0) * fc / f0 for (fc, _), m in zip(covs, combined)])
    w /= w.sum()
    board = {a: np.tensordot(w, np.stack(v), axes=1).max(axis=1) for a, v in per.items()}
    both = np.tensordot(w, np.stack(combined), axes=1).max(axis=1)
    return {"bearings": loc.bearings, "board": board, "both": both, "lines": [fc for fc, _ in lines],
            "mirror": {a: geo.mirror_bearing(a, bearing) for a in loc.array_index}}


def rig_facts(args):
    geo = RigGeometry()
    cfg = geo.cfg
    loc = CrossArrayLocator.from_config(geo, pairs="intra")
    boards = []
    for a in loc.array_ids:
        k = len(loc.array_index[a])
        boards.append({"id": a, "label": cfg["arrays"][a]["name"].split()[0], "n": k, "pairs": k * (k - 1) // 2})
    n_all = sum(b["n"] for b in boards)
    cross = int((loc.cross_mask.sum()) // 2)
    p = loc.positions3
    d_cross = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)[loc.cross_mask]
    tr = loc.tracker
    t = cfg["tracking"]
    window_s = float(cfg["target_detection"]["integration_s"])
    n = int(round(geo.sample_rate * window_s))
    el = loc.intra_elevations
    return {
        "geo": geo, "loc": loc, "boards": boards, "n_all": n_all, "intra": loc.n_pairs, "cross": cross,
        "sr": geo.sample_rate, "window_s": window_s, "samples": n,
        "snr_db": float(cfg["target_detection"]["snr_threshold_db"]),
        "half_bw": loc.target_bandwidth_hz / 2.0, "harm_snr": loc.harmonic_min_snr_db,
        "max_harm": loc.max_harmonic_freq_hz, "max_dir": loc.max_direction_freq_hz,
        "cov_s": float(loc.cov_average_s or 0.0),
        "n_b": len(loc.bearings), "step_b": loc.bearing_step_deg,
        "n_r": len(loc.intra_ranges), "r": (float(loc.intra_ranges[0]), float(loc.intra_ranges[-1])),
        "n_e": len(el), "e": (float(el[0]), float(el[-1])), "e_step": float(el[1] - el[0]) if len(el) > 1 else 0.0,
        "weighting": loc.array_weighting, "min_coh": loc.min_coherence,
        "cross_d": float(d_cross.min()), "cross_alias": geo.sound_speed / (2.0 * float(d_cross.min())),
        "kf": {"rate": tr.max_rate, "accel": math.sqrt(tr.q), "sigma": math.sqrt(tr.r), "gate": tr.gate,
               "confirm": tr.confirm_s, "speed": float(t["max_speed_mps"]), "accel_m": float(t["max_accel_mps2"]),
               "near": float(t["near_range_m"])},
        "jump_deg": float(cfg["cross_array"].get("jump_deg", 30.0)),
        "f0": args.f0, "kept": [h * args.f0 for h in range(1, 64) if h * args.f0 <= loc.max_harmonic_freq_hz],
        "ex": {"bearing": args.bearing, "range": args.range, "z": args.z},
        "maps": score_maps(geo, loc, args.bearing, args.range, args.z, args.f0, n),
    }


def measured_from_log(path, jump_deg):
    rows, last = [], None
    for line in open(path):
        r = json.loads(line)
        if r.get("t") is None or r["t"] == last:  # the GUI logs one audio frame several times
            continue
        last = r["t"]
        rows.append(r)
    t = np.array([r["t"] for r in rows])
    dt = np.diff(t)
    period = float(np.median(dt[dt > 0]))
    ok = [r for r in rows if r.get("ok") and r.get("grid") is not None]
    jumps = {"grid": [0, 0], "shown": [0, 0]}
    for a, b in zip(ok, ok[1:]):
        if b["t"] - a["t"] > 1.5 * period:
            continue
        for k in jumps:
            if a.get(k) is not None and b.get(k) is not None:
                jumps[k][1] += 1
                jumps[k][0] += abs(wrap(b[k] - a[k])) > jump_deg
    return {"date": None, "frames": len(ok), "period_s": period,
            "compute_s": float(np.median([r["compute"] for r in ok])),
            "latency_s": float(np.median([r["latency"] for r in ok])),
            "raw_jump": jumps["grid"][0] / max(1, jumps["grid"][1]),
            "shown_jump": jumps["shown"][0] / max(1, jumps["shown"][1])}


# ----------------------------------------------------------------------------------------- drawing
def svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="Ubuntu, DejaVu Sans, sans-serif">{body}</svg>')


def ill_listen(L, F):
    b8, b16 = F["boards"]
    out = [uma8(56, 36, 1.0), uma16(150, 36, 1.0),
           text(56, 80, b8["label"], 13, U8, weight=700), text(150, 80, b16["label"], 13, U16, weight=700)]
    pts = " ".join(f"{x},{106 + 7 * math.sin(x * 0.21) * math.cos(x * 0.05):.1f}" for x in range(14, 288, 3))
    out.append(f'<rect x="196" y="94" width="90" height="24" rx="5" fill="{SOUND}" fill-opacity=".14" stroke="{SOUND}" stroke-width="1.6"/>')
    out.append(f'<polyline points="{pts}" fill="none" stroke="{MUTED}" stroke-width="1.6"/>')
    out.append(text(241, 84, L["window"], 12.5, SOUND, weight=700))
    return svg(300, 122, "".join(out))


def ill_detect(L, F):
    base, peak = 106, 112
    out = []
    for x in range(16, 290, 7):
        if abs(x - peak) < 6:
            continue
        h = 6 + 10 * abs(math.sin(x * 0.37) * math.cos(x * 0.11))
        out.append(f'<rect x="{x - 2}" y="{base - h:.1f}" width="4" height="{h:.1f}" fill="{LINE}"/>')
    out.append(f'<rect x="{peak - 5}" y="22" width="10" height="{base - 22}" rx="2" fill="{OK}"/>')
    out.append(f'<line x1="12" y1="62" x2="292" y2="62" stroke="{BAD}" stroke-width="1.8" stroke-dasharray="6 4"/>')
    out.append(text(290, 56, L["threshold"], 12, BAD, anchor="end", weight=700))
    out.append(f'<line x1="12" y1="{base}" x2="292" y2="{base}" stroke="{MUTED}" stroke-width="1.5"/>')
    out.append(text(peak, 121, "f₀", 13, OK, weight=700))
    return svg(300, 124, "".join(out))


def ill_lines(L, F):
    base, kept = 100, len(F["kept"])
    shown = kept + 2
    x_of = lambda h: 26 + (h - 1) * (250 / max(1, shown - 1))  # noqa: E731  (schematic, not to scale)
    out = []
    for h in range(1, shown + 1):
        x, hh = x_of(h), 70 / h ** 0.55
        col = OK if h <= kept else LINE
        out.append(f'<rect x="{x - 6:.1f}" y="{base - hh:.1f}" width="12" height="{hh:.1f}" rx="2" fill="{col}"/>')
        out.append(text(x, 117, f"{h if h > 1 else ''}f₀", 12, OK if h <= kept else MUTED, weight=700))
    xl = (x_of(kept) + x_of(kept + 1)) / 2
    out.append(f'<line x1="{xl:.1f}" y1="12" x2="{xl:.1f}" y2="{base}" stroke="{BAD}" stroke-width="1.8" stroke-dasharray="5 4"/>')
    out.append(text(xl + 6, 22, L["limit"], 12, BAD, anchor="start", weight=700))
    out.append(f'<line x1="12" y1="{base}" x2="292" y2="{base}" stroke="{MUTED}" stroke-width="1.5"/>')
    return svg(300, 124, "".join(out))


def ill_phat(L, F):
    out = [arrow_defs("ph8", U8), arrow_defs("ph16", U16), arrow_defs("phg", MUTED)]

    def phasor(cx, cy, r, ang, col, mid):
        x, y = cx + r * math.cos(math.radians(ang)), cy - r * math.sin(math.radians(ang))
        return (f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="3.2" '
                f'marker-end="url(#{mid})"/>')
    out.append(f'<circle cx="62" cy="62" r="3" fill="{INK}"/>')
    out.append(phasor(62, 62, 50, 35, U8, "ph8") + phasor(62, 62, 28, 150, U16, "ph16"))
    out.append(f'<line x1="128" y1="62" x2="168" y2="62" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#phg)"/>')
    out.append(f'<circle cx="232" cy="62" r="38" fill="none" stroke="{LINE}" stroke-width="2" stroke-dasharray="4 4"/>')
    out.append(f'<circle cx="232" cy="62" r="3" fill="{INK}"/>')
    out.append(phasor(232, 62, 38, 35, U8, "ph8") + phasor(232, 62, 38, 150, U16, "ph16"))
    out.append(text(62, 118, L["amp_diff"], 12, MUTED, weight=700))
    out.append(text(232, 118, "|A| = 1", 12, OK, weight=700))
    return svg(300, 124, "".join(out))


def ill_cov(L, F):
    s, x0, y0, k = 17, 40, 14, 5
    out = []
    for i in range(k):
        for j in range(k):
            hit = (i, j) == (1, 3)
            col = OK if hit else ("#ffffff" if i == j else "#eef2f7")
            out.append(f'<rect x="{x0 + j * s}" y="{y0 + i * s}" width="{s - 2}" height="{s - 2}" rx="2" fill="{col}" '
                       f'stroke="{LINE}" stroke-width="1"/>')
    out.append(text(x0 + 3 * s + 7, y0 - 2, "j", 12, INK, weight=700))
    out.append(text(x0 - 9, y0 + s + 12, "i", 12, INK, weight=700))
    out.append(f'<line x1="{x0 + 4 * s + 4}" y1="{y0 + s + 7}" x2="152" y2="{y0 + s + 7}" stroke="{OK}" stroke-width="2"/>')
    out.append(text(158, y0 + s + 12, 'e<tspan dy="-7" font-size="12">iΔφ</tspan>', 18, OK, anchor="start", weight=700))
    out.append(text(158, y0 + s + 36, L["tdoa"], 12, MUTED, anchor="start", weight=700))
    out.append(text(150, 117, L["avg"], 12, MUTED, weight=700))
    return svg(300, 124, "".join(out))


def matrix_svg(L, F):
    b8, b16 = F["boards"]
    n8, n = b8["n"], F["n_all"]
    s, x0, y0 = 15, 64, 44
    out = ['<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           f'<rect width="6" height="6" fill="#eef2f7"/><line x1="0" y1="0" x2="0" y2="6" stroke="#cbd5e1" stroke-width="2.2"/>'
           '</pattern></defs>']
    for i in range(n):
        for j in range(n):
            same8, same16 = i < n8 and j < n8, i >= n8 and j >= n8
            if i == j:
                fill, op = "#ffffff", 1
            elif same8 or same16:
                fill, op = (U8 if same8 else U16), (0.95 if j > i else 0.28)
            else:
                fill, op = "url(#hatch)", 1
            out.append(f'<rect x="{x0 + j * s}" y="{y0 + i * s}" width="{s - 1.5}" height="{s - 1.5}" rx="2" '
                       f'fill="{fill}" fill-opacity="{op}"/>')
    w8, w = n8 * s, n * s
    out.append(f'<rect x="{x0 - 2}" y="{y0 - 2}" width="{w8 + 1}" height="{w8 + 1}" fill="none" stroke="{U8}" stroke-width="2.5" rx="3"/>')
    out.append(f'<rect x="{x0 + w8 - 1}" y="{y0 + w8 - 1}" width="{w - w8 + 1}" height="{w - w8 + 1}" fill="none" '
               f'stroke="{U16}" stroke-width="2.5" rx="3"/>')
    out.append(text(x0 + w8 / 2, y0 - 12, f"{b8['label']} ({b8['n']})", 14, U8, weight=700))
    out.append(text(x0 + w8 + (w - w8) / 2, y0 - 12, f"{b16['label']} ({b16['n']})", 14, U16, weight=700))
    for lab, mid, col in ((f"{b8['label']}", y0 + w8 / 2, U8), (f"{b16['label']}", y0 + w8 + (w - w8) / 2, U16)):
        out.append(f'<text x="{x0 - 14}" y="{mid:.1f}" font-size="14" fill="{col}" font-weight="700" text-anchor="middle" '
                   f'transform="rotate(-90 {x0 - 14} {mid:.1f})">{lab}</text>')
    for (bx, size, col, val, fs) in ((x0, w8, U8, b8["pairs"], 17), (x0 + w8, w - w8, U16, b16["pairs"], 24)):
        cxb, cyb = bx + 0.3 * size, (bx - x0) + y0 + 0.72 * size
        bw, bh = 0.9 * fs * len(str(val)) + 14, fs + 12
        out.append(f'<rect x="{cxb - bw / 2:.1f}" y="{cyb - bh / 2:.1f}" width="{bw:.1f}" height="{bh}" rx="7" fill="#fff" '
                   f'stroke="{col}" stroke-width="2"/>')
        out.append(text(cxb, cyb + fs * 0.36, str(val), fs, col, weight=700))
    out.append(f'<rect x="{x0 + w8 + 40}" y="{y0 + w8 / 2 - 15}" width="{w - w8 - 80}" height="28" rx="6" fill="#ffffff" fill-opacity=".92"/>')
    out.append(text(x0 + w8 + (w - w8) / 2, y0 + w8 / 2 + 5, L["cross_cells"].format(F["cross"]), 14, MUTED, weight=700))
    return svg(x0 + w + 12, y0 + w + 10, "".join(out))


def polar_svg(prof, bearings, color, marks, title, fill_op=0.22):
    """Polar score curve: radius grows with the score (0 inside, 1 on the outer circle)."""
    cx, cy, r0, r1 = 150, 138, 26, 100

    def at(b, r):
        return cx + r * math.sin(math.radians(b)), cy - r * math.cos(math.radians(b))
    lo = min(0.0, float(prof.min()))
    out = [f'<circle cx="{cx}" cy="{cy}" r="{r1}" fill="none" stroke="{LINE}" stroke-width="1.6"/>',
           f'<circle cx="{cx}" cy="{cy}" r="{(r0 + r1) / 2}" fill="none" stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>',
           f'<circle cx="{cx}" cy="{cy}" r="{r0}" fill="none" stroke="{LINE}" stroke-width="1"/>']
    for b, lab in ((0, "0°"), (90, "90°"), (180, "180°"), (270, "270°")):
        x, y = at(b, r1 + 12)
        out.append(text(x, y + 4, lab, 11, MUTED, anchor="middle"))
    pts = " ".join("%.1f,%.1f" % at(b, r0 + (r1 - r0) * (v - lo) / (1.0 - lo)) for b, v in zip(bearings, prof))
    out.append(f'<polygon points="{pts}" fill="{color}" fill-opacity="{fill_op}" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>')
    for b, label, col, kind in marks:
        v = float(np.interp(wrap(b - bearings[0]) % 360.0, (bearings - bearings[0]) % 360.0, prof, period=360.0))
        x, y = at(b, r0 + (r1 - r0) * (v - lo) / (1.0 - lo))
        if kind == "true":
            out.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.4"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{col}"/>')
        else:
            out.append(f'<g stroke="{col}" stroke-width="3" stroke-linecap="round"><line x1="{x - 6:.1f}" y1="{y - 6:.1f}" '
                       f'x2="{x + 6:.1f}" y2="{y + 6:.1f}"/><line x1="{x - 6:.1f}" y1="{y + 6:.1f}" x2="{x + 6:.1f}" y2="{y - 6:.1f}"/></g>')
        sx = math.sin(math.radians(b))
        anchor = "start" if sx > 0.3 else ("end" if sx < -0.3 else "middle")
        lx, ly = at(b, r1 + 26)
        dy = 0 if abs(math.cos(math.radians(b))) < 0.5 else (-4 if math.cos(math.radians(b)) > 0 else 12)
        for k, part in enumerate(label.split("|")):
            out.append(text(lx, ly + dy + 15 * k, part, 13, col, anchor=anchor, weight=700))
    out.append(text(cx, 284, title, 15, color, weight=700))
    return svg(300, 294, "".join(out))


def kalman_svg(L, F, M):
    out = [arrow_defs("ka", MUTED), arrow_defs("kok", OK), arrow_defs("kbad", BAD)]

    def box(x, y, w, h, lines, col, numtxt=None):
        g = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#fff" stroke="{col}" stroke-width="2.6"/>']
        yy = y + 30
        for k, s in enumerate(lines):
            g.append(text(x + w / 2, yy, s, 18 if k == 0 else 14.5, INK if k == 0 else MUTED, weight=700 if k == 0 else 400))
            yy += 22 if k == 0 else 19
        if numtxt:
            g.append(f'<circle cx="{x + 4}" cy="{y + 4}" r="14" fill="{col}"/>')
            g.append(text(x + 4, y + 9, numtxt, 14, "#fff", weight=700))
        return "".join(g)

    def arrow(x1, y1, x2, y2, col=MUTED, mid="ka", dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="2.6"{d} '
                f'marker-end="url(#{mid})"/>')
    Y = 78
    out.append(box(10, Y, 180, 92, L["k_in"], MUTED))
    out.append(box(240, Y, 200, 92, L["k_pred"], OK, "1"))
    cx, cy, hw, hh = 575, Y + 46, 98, 70
    out.append(f'<polygon points="{cx - hw},{cy} {cx},{cy - hh} {cx + hw},{cy} {cx},{cy + hh}" fill="#fff" '
               f'stroke="{OK}" stroke-width="2.6"/>')
    out.append(f'<circle cx="{cx - hw / 2 - 6}" cy="{cy - hh / 2 - 6}" r="14" fill="{OK}"/>')
    out.append(text(cx - hw / 2 - 6, cy - hh / 2 - 1, "2", 14, "#fff", weight=700))
    for k, s in enumerate(L["k_gate"]):
        out.append(text(cx, cy - 8 + 20 * k, s, 18 if k == 0 else 14.5, INK if k == 0 else MUTED, weight=700 if k == 0 else 400))
    out.append(box(720, Y, 210, 92, L["k_corr"], OK, "3"))
    out.append(box(980, Y, 200, 92, L["k_now"], OK, "4"))
    out.append(box(980, Y + 172, 200, 80, L["k_disp"], INK))
    out.append(box(455, Y + 172, 240, 92, L["k_rej"], BAD))
    out.append(arrow(190, cy, 236, cy))
    out.append(arrow(440, cy, cx - hw - 4, cy))
    out.append(arrow(cx + hw, cy, 716, cy, OK, "kok"))
    out.append(text((cx + hw + 716) / 2, cy - 10, L["yes"], 14, OK, weight=700))
    out.append(arrow(930, cy, 976, cy, OK, "kok"))
    out.append(arrow(1080, Y + 92, 1080, Y + 168, OK, "kok"))
    out.append(arrow(cx, cy + hh, cx, Y + 168, BAD, "kbad"))
    out.append(text(cx + 10, cy + hh + 22, L["no"], 14, BAD, anchor="start", weight=700))
    out.append(arrow(695, Y + 212, 976, Y + 212, BAD, "kbad", "6 5"))
    out.append(text(836, Y + 202, L["k_rej_edge"], 13.5, BAD, weight=700))
    # recursion: the state is kept for the next frame
    out.append(f'<path d="M825 {Y} L825 22 L340 22 L340 {Y - 4}" fill="none" stroke="{MUTED}" stroke-width="2.2" '
               f'stroke-dasharray="6 5" marker-end="url(#ka)"/>')
    out.append(f'<rect x="{(825 + 340) / 2 - 175}" y="10" width="350" height="24" fill="#fff"/>')
    out.append(text((825 + 340) / 2, 27, L["k_loop"], 14, MUTED, weight=700))
    return svg(1192, Y + 276, "".join(out))


# ----------------------------------------------------------------------------------------- texts
def texts(lang, F, M):
    b8, b16 = F["boards"]
    kf, ex = F["kf"], F["ex"]
    n = lambda x, d=0: num(x, d, lang)  # noqa: E731
    d1 = lambda x: n(x, 0 if abs(x - round(x)) < 1e-9 else 1).replace("-", "−")  # noqa: E731
    mir8, mir16 = F["maps"]["mirror"][b8["id"]], F["maps"]["mirror"][b16["id"]]
    both = F["maps"]["both"]
    B = F["maps"]["bearings"]
    val = lambda b: float(np.interp(b % 360.0, B, both, period=360.0))  # noqa: E731
    kept = " · ".join(n(f) for f in F["kept"])
    reach = kf["rate"] * M["period_s"] + kf["gate"] * kf["sigma"]
    share16 = b16["pairs"] / (b8["pairs"] + b16["pairs"])
    eq = F["weighting"] == "equal"
    date = M.get("date")
    fr = lang == "fr"
    if fr:
        L = {
            "window": f"fenêtre {d1(F['window_s'])} s", "threshold": f"seuil +{n(F['snr_db'])} dB",
            "limit": f"limite {n(F['max_harm'])} Hz", "amp_diff": "amplitudes ≠", "tdoa": "= retard de la paire",
            "avg": f"moyenne sur {d1(F['cov_s'])} s", "cross_cells": "{} paires croisées : mises à zéro",
            "k_in": ["Direction brute", "de cette image,", f"datée t − {d1(F['cov_s'])} s"],
            "k_pred": ["Prédire", "θ ← θ + ω·dt", "incertitude ↑"],
            "k_gate": ["Porte", "plausible et", "atteignable ?"],
            "k_corr": ["Corriger", "[θ, ω] ← [θ, ω] + K·ν", "K : mesure ou prédiction ?"],
            "k_now": ["Prédire à maintenant", f"θ + ω × {n(M['latency_s'], 2)} s", "compense la latence"],
            "k_disp": ["Affichage", "carte · omnisphère · tél."],
            "k_rej": ["Refusée (miroir, écho)", "mise en attente", f"accord {d1(kf['confirm'])} s → redémarre ici"],
            "k_rej_edge": "affiche la prédiction", "yes": "oui", "no": "non",
            "k_loop": "état [θ, ω] gardé pour l'image suivante",
        }
        T = {
            "title": f"Cross Array : des {F['intra']} paires à la direction affichée",
            "sub": "Mode paires intra · ce que fait le code à chaque image · réglages lus dans rig_config.json",
            "tags": [f"{b8['label']} · {b8['n']} micros · {b8['pairs']} paires",
                     f"{b16['label']} · {b16['n']} micros · {b16['pairs']} paires"],
            "s1": "① Mesurer les phases",
            "cards": [
                ("Écouter", "Les deux cartes enregistrent en continu, chacune avec sa propre horloge. On prend la "
                            "dernière fenêtre de chaque carte.",
                 f"{d1(F['window_s'])} s = {n(F['samples'])} échantillons"),
                ("Détecter f₀", f"Spectre moyen des {F['n_all']} micros. La fréquence est retenue si elle dépasse "
                                "le bruit voisin.", f"SNR ≥ {n(F['snr_db'])} dB"),
                ("Garder les raies", f"f₀ ± {n(F['half_bw'])} Hz et ses harmoniques nettes (≥ {n(F['harm_snr'])} dB), "
                                     f"sous la limite de repliement de l'{b16['label']}.",
                 f"ex. {n(F['f0'])} Hz → {kept} Hz"),
                ("Ne garder que la phase", "PHAT : chaque micro est ramené à l'amplitude 1. Les gains différents "
                                           "des deux cartes ne comptent plus.", "phase seule"),
                ("Matrice des paires", "Case (i, j) = déphasage entre les micros i et j, donc leur retard (TDOA). "
                                       "Moyennée dans le temps : les échos changent, le trajet direct reste.",
                 f"{F['n_all']} × {F['n_all']} · moyenne {d1(F['cov_s'])} s"),
            ],
            "s2": f"② Les {F['intra']} paires",
            "legend": [
                (U8, "", f"{b8['label']} × {b8['label']} : {b8['n']} × {b8['n'] - 1} / 2 = <b>{b8['pairs']} paires</b>"),
                (U16, "", f"{b16['label']} × {b16['label']} : {b16['n']} × {b16['n'] - 1} / 2 = <b>{b16['pairs']} paires</b>"),
                ("hatch", "", f"croisées : {b8['n']} × {b16['n']} = <b>{F['cross']} paires, mises à zéro</b>"),
            ],
            "why": [f"deux horloges USB indépendantes : décalage inconnu, qui dérive",
                    f"micros à ≥ {n(F['cross_d'], 2)} m d'une carte à l'autre : repliement dès {n(F['cross_alias'])} Hz"],
            "total": f"Utilisées : {b8['pairs']} + {b16['pairs']} = {F['intra']} paires",
            "s3": "③ Trouver la direction",
            "grid": (f"Grille : <b>{F['n_b']} directions</b> (pas {d1(F['step_b'])}°) × <b>{F['n_r']} distances</b> "
                     f"({d1(F['r'][0])}–{d1(F['r'][1])} m) × <b>{F['n_e']} élévations</b> ({d1(F['e'][0])} à {d1(F['e'][1])}°). "
                     "Pour chaque point, le code calcule le retard attendu vers chaque micro, en 3D. "
                     "<b>Score d'une carte</b> = moyenne sur ses paires de cos(phase mesurée − phase attendue) : 1 = toutes d'accord."),
            "p8": f"{b8['label']} seule", "p16": f"{b16['label']} seule",
            "pboth": "Somme ½ + ½" if eq else "Somme (par paires)",
            "true": f"{n(ex['bearing'])}°|vrai", "mirror": "{}°|miroir", "mval": "{}",
            "res_title": "Maximum + 3 zooms",
            "res": [f"→ <b>direction brute</b> de l'image", f"rejetée si le pic &lt;&nbsp;{n(F['min_coh'], 1)}",
                    (f"à égalité : sinon l'{b16['label']} pèserait {n(100 * share16)} % et imposerait son miroir"
                     if eq else f"pondération par paires : l'{b16['label']} pèse {n(100 * share16)} %")],
            "cap": (f"Scores calculés par cross_array.py pour une source simulée à {n(ex['bearing'])}°, {d1(ex['range'])} m, "
                    f"{d1(ex['z'])} m de haut (raies {' · '.join(n(f) for f in F['maps']['lines'])} Hz). "
                    "Chaque carte seule a deux pics égaux, le vrai et son miroir : seule la vraie direction reçoit le "
                    "maximum des deux cartes."),
            "s4": "④ Filtre de Kalman : lisser et anticiper",
            "par_title": "Réglages (section tracking)",
            "pars": [f"vitesse max {d1(kf['speed'])} m/s à {d1(kf['near'])} m → <b>ω max {n(kf['rate'], 1)}°/s</b>",
                     f"accélération {d1(kf['accel_m'])} m/s² → <b>{n(kf['accel'], 1)}°/s²</b>",
                     f"bruit d'une mesure <b>σ = {d1(kf['sigma'])}°</b>",
                     f"porte <b>{d1(kf['gate'])}σ = {d1(kf['gate'] * kf['sigma'])}°</b> · confirmation <b>{d1(kf['confirm'])} s</b>"],
            "par_ex": (f"Ex. : {n(M['period_s'], 3)} s après la dernière mesure acceptée, un saut de plus de "
                       f"<b>{n(reach)}°</b> est refusé ({n(kf['rate'], 1)} × {n(M['period_s'], 3)} + {d1(kf['gate'] * kf['sigma'])})."),
            "s5": "Mesuré en direct" + (f" le {date[8:10]}/{date[5:7]}/{date[:4]}" if date else "") + f"<br><small>{n(M['frames'])} images localisées</small>",
            "stats": [(f"{n(100 * M['raw_jump'], 1)} % → {n(100 * M['shown_jump'], 1)} %",
                       f"sauts > {n(F['jump_deg'])}° : brut → affiché"),
                      (f"{n(1000 * M['compute_s'])} ms", "calcul par image"),
                      (f"{n(M['period_s'], 3)} s", "entre deux images"),
                      (f"{n(M['latency_s'], 2)} s", "latence, compensée par l'étape 4")],
            "foot": "Réglages et paramètres : rig_config.json et le code (cross_array.py, tracking.py). "
                    "Courbes de l'étape ③ : source simulée. Image générée par docs/make_pipeline_images.py.",
        }
    else:
        L = {
            "window": f"{d1(F['window_s'])} s window", "threshold": f"threshold +{n(F['snr_db'])} dB",
            "limit": f"limit {n(F['max_harm'])} Hz", "amp_diff": "amplitudes ≠", "tdoa": "= delay of the pair",
            "avg": f"averaged over {d1(F['cov_s'])} s", "cross_cells": "{} cross pairs: set to zero",
            "k_in": ["Raw bearing", "of this frame,", f"dated t − {d1(F['cov_s'])} s"],
            "k_pred": ["Predict", "θ ← θ + ω·dt", "uncertainty ↑"],
            "k_gate": ["Gate", "plausible and", "reachable?"],
            "k_corr": ["Correct", "[θ, ω] ← [θ, ω] + K·ν", "K: trust data or model?"],
            "k_now": ["Predict to now", f"θ + ω × {n(M['latency_s'], 2)} s", "offsets the latency"],
            "k_disp": ["Display", "map · omnisphere · phone"],
            "k_rej": ["Rejected (mirror, echo)", "kept pending", f"agree {d1(kf['confirm'])} s → restart here"],
            "k_rej_edge": "shows the prediction", "yes": "yes", "no": "no",
            "k_loop": "state [θ, ω] kept for the next frame",
        }
        T = {
            "title": f"Cross Array: from {F['intra']} pairs to the displayed bearing",
            "sub": "Intra-pair mode · what the code does on every frame · settings read from rig_config.json",
            "tags": [f"{b8['label']} · {b8['n']} mics · {b8['pairs']} pairs",
                     f"{b16['label']} · {b16['n']} mics · {b16['pairs']} pairs"],
            "s1": "① Measure the phases",
            "cards": [
                ("Listen", "Both boards record non-stop, each with its own clock. The latest window of each board "
                           "is taken.", f"{d1(F['window_s'])} s = {n(F['samples'])} samples"),
                ("Detect f₀", f"Mean spectrum of the {F['n_all']} mics. The frequency is kept if it stands above "
                              "the nearby noise.", f"SNR ≥ {n(F['snr_db'])} dB"),
                ("Keep the lines", f"f₀ ± {n(F['half_bw'])} Hz and its clear harmonics (≥ {n(F['harm_snr'])} dB), "
                                   f"below the {b16['label']}'s aliasing limit.",
                 f"e.g. {n(F['f0'])} Hz → {kept} Hz"),
                ("Keep only the phase", "PHAT: every mic is brought to amplitude 1. The different gains of the two "
                                        "boards no longer matter.", "phase only"),
                ("Pair matrix", "Cell (i, j) = phase difference between mics i and j, i.e. their delay (TDOA). "
                                "Averaged over time: echoes change, the direct path stays.",
                 f"{F['n_all']} × {F['n_all']} · {d1(F['cov_s'])} s average"),
            ],
            "s2": f"② The {F['intra']} pairs",
            "legend": [
                (U8, "", f"{b8['label']} × {b8['label']}: {b8['n']} × {b8['n'] - 1} / 2 = <b>{b8['pairs']} pairs</b>"),
                (U16, "", f"{b16['label']} × {b16['label']}: {b16['n']} × {b16['n'] - 1} / 2 = <b>{b16['pairs']} pairs</b>"),
                ("hatch", "", f"cross: {b8['n']} × {b16['n']} = <b>{F['cross']} pairs, set to zero</b>"),
            ],
            "why": ["two independent USB clocks: unknown offset, drifting",
                    f"mics ≥ {n(F['cross_d'], 2)} m apart across boards: aliasing from {n(F['cross_alias'])} Hz"],
            "total": f"Used: {b8['pairs']} + {b16['pairs']} = {F['intra']} pairs",
            "s3": "③ Find the direction",
            "grid": (f"Grid: <b>{F['n_b']} bearings</b> ({d1(F['step_b'])}° step) × <b>{F['n_r']} ranges</b> "
                     f"({d1(F['r'][0])}–{d1(F['r'][1])} m) × <b>{F['n_e']} elevations</b> ({d1(F['e'][0])} to {d1(F['e'][1])}°). "
                     "For every point the code computes the expected delay to every mic, in 3D. "
                     "<b>A board's score</b> = mean over its pairs of cos(measured phase − expected phase): 1 = all agree."),
            "p8": f"{b8['label']} alone", "p16": f"{b16['label']} alone",
            "pboth": "Sum ½ + ½" if eq else "Sum (by pairs)",
            "true": f"{n(ex['bearing'])}°|true", "mirror": "{}°|mirror", "mval": "{}",
            "res_title": "Maximum + 3 zooms",
            "res": ["→ <b>raw bearing</b> of the frame", f"rejected if the peak &lt;&nbsp;{n(F['min_coh'], 1)}",
                    (f"equal say: otherwise the {b16['label']} would weigh {n(100 * share16)} % and impose its mirror"
                     if eq else f"weighted by pairs: the {b16['label']} weighs {n(100 * share16)} %")],
            "cap": (f"Scores computed by cross_array.py for a simulated source at {n(ex['bearing'])}°, {d1(ex['range'])} m, "
                    f"{d1(ex['z'])} m high (lines {' · '.join(n(f) for f in F['maps']['lines'])} Hz). "
                    "Each board alone has two equal peaks, the true one and its mirror: only the true bearing gets the "
                    "maximum of both boards."),
            "s4": "④ Kalman filter: smooth and anticipate",
            "par_title": "Settings (tracking section)",
            "pars": [f"top speed {d1(kf['speed'])} m/s at {d1(kf['near'])} m → <b>ω max {n(kf['rate'], 1)}°/s</b>",
                     f"acceleration {d1(kf['accel_m'])} m/s² → <b>{n(kf['accel'], 1)}°/s²</b>",
                     f"noise of one measurement <b>σ = {d1(kf['sigma'])}°</b>",
                     f"gate <b>{d1(kf['gate'])}σ = {d1(kf['gate'] * kf['sigma'])}°</b> · confirmation <b>{d1(kf['confirm'])} s</b>"],
            "par_ex": (f"E.g. {n(M['period_s'], 3)} s after the last accepted measurement, a jump of more than "
                       f"<b>{n(reach)}°</b> is rejected ({n(kf['rate'], 1)} × {n(M['period_s'], 3)} + {d1(kf['gate'] * kf['sigma'])})."),
            "s5": "Measured live" + (f" on {date}" if date else "") + f"<br><small>{n(M['frames'])} located frames</small>",
            "stats": [(f"{n(100 * M['raw_jump'], 1)} % → {n(100 * M['shown_jump'], 1)} %",
                       f"jumps > {n(F['jump_deg'])}°: raw → displayed"),
                      (f"{n(1000 * M['compute_s'])} ms", "computing per frame"),
                      (f"{n(M['period_s'], 3)} s", "between two frames"),
                      (f"{n(M['latency_s'], 2)} s", "latency, offset by step 4")],
            "foot": "Settings and parameters: rig_config.json and the code (cross_array.py, tracking.py). "
                    "Curves of step ③: simulated source. Picture made by docs/make_pipeline_images.py.",
        }
    marks8 = [(ex["bearing"], T["true"], OK, "true"), (mir8, T["mirror"].format(n(mir8)), BAD, "mirror")]
    marks16 = [(ex["bearing"], T["true"], OK, "true"), (mir16, T["mirror"].format(n(mir16)), BAD, "mirror")]
    marks_b = [(ex["bearing"], f"{n(ex['bearing'])}° ✓|{n(val(ex['bearing']), 2)}", OK, "true"),
               (mir8, f"{n(mir8)}°|{n(val(mir8), 2)}", BAD, "mirror"),
               (mir16, f"{n(mir16)}°|{n(val(mir16), 2)}", BAD, "mirror")]
    T["marks"] = (marks8, marks16, marks_b)
    return nbsp(L), nbsp(T)


# ----------------------------------------------------------------------------------------- page
CSS = """
body{margin:0;background:#f4f6f9;font-family:Ubuntu,"DejaVu Sans",sans-serif;color:#1f2937;width:1800px}
.page{padding:40px 52px 36px}
header{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:24px;gap:30px}
h1{font-size:44px;margin:0 0 8px;letter-spacing:-.5px}
.sub{font-size:21px;color:#64748b}
.tags{display:flex;gap:10px;flex:none}
.tag{border:2px solid;border-radius:999px;padding:8px 16px;font-size:17px;font-weight:700;background:#fff}
.sec{background:#fff;border:1px solid #e2e8f0;border-radius:18px;padding:20px 24px 22px;margin-bottom:22px}
.sec h2{font-size:27px;margin:0 0 16px}
.row5{display:grid;grid-template-columns:1fr 30px 1fr 30px 1fr 30px 1fr 30px 1fr}
.arrow{display:flex;align-items:center;justify-content:center}
.card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:14px;padding:14px 16px;display:flex;flex-direction:column}
.card h3{font-size:20px;margin:0 0 8px;display:flex;align-items:center;gap:10px}
.n{width:30px;height:30px;border-radius:50%;background:#1f2937;color:#fff;display:inline-flex;align-items:center;
   justify-content:center;font-size:16px;flex:none}
.ill{background:#fff;border-radius:10px;margin:0 0 10px;padding:4px}
.ill svg{display:block;width:100%;height:auto}
.card p{font-size:16px;line-height:1.42;margin:0 0 12px;color:#334155}
.chip{margin-top:auto;align-self:flex-start;background:#e6f4f1;color:#0f766e;font-weight:700;font-size:15px;
      padding:6px 11px;border-radius:8px}
.two{display:grid;grid-template-columns:560px 1fr;gap:22px}
.two .sec{margin-bottom:22px}
.mx svg{display:block;width:370px;height:auto;margin:0 auto}
.leg{list-style:none;padding:0;margin:14px 0 0;font-size:16.5px;line-height:1.5}
.leg li{display:flex;gap:10px;align-items:flex-start;margin-bottom:6px}
.sw{width:18px;height:18px;border-radius:4px;flex:none;margin-top:3px}
.why{margin:2px 0 8px 28px;padding:0;font-size:15.5px;color:#475569;line-height:1.45}
.total{margin-top:10px;background:#eef2ff;color:#3730a3;font-weight:700;font-size:18px;padding:10px 14px;border-radius:10px}
.gridtxt{font-size:16.5px;line-height:1.5;color:#334155;margin:0 0 6px}
.polars{display:grid;grid-template-columns:1fr 34px 1fr 34px 1fr;align-items:center}
.polars svg{display:block;width:100%;height:auto}
.op{font-size:34px;font-weight:700;color:#94a3b8;text-align:center}
.res{display:flex;gap:22px;align-items:center;background:#e6f4f1;border-left:5px solid #0f766e;border-radius:10px;padding:12px 18px;font-size:16px;line-height:1.4;color:#134e4a;margin-top:8px}
.res h4{margin:0;font-size:19px;flex:none}
.res div{padding-left:18px;border-left:1px solid #99d5c9}
.res div:nth-of-type(-n+2){white-space:nowrap}
.cap{font-size:14.5px;color:#64748b;margin-top:4px;line-height:1.45}
.kal{display:grid;grid-template-columns:1fr 400px;gap:24px;align-items:center}
.kal svg{display:block;width:100%;height:auto}
.par{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:14px 18px;font-size:16px;line-height:1.55}
.par h4{margin:0 0 8px;font-size:18px}
.par ul{margin:0 0 10px;padding-left:20px}
.ex{border-left:4px solid #dc2626;background:#fef2f2;color:#7f1d1d;padding:8px 12px;border-radius:6px;font-size:15px}
.band{display:grid;grid-template-columns:330px repeat(4,1fr);gap:18px;align-items:center}
.band h2{margin:0;font-size:22px;line-height:1.3}
.band small{font-size:17px;color:#64748b;font-weight:400}
.stat{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:12px 16px}
.stat b{display:block;font-size:27px;color:#0f766e}
.stat span{font-size:15px;color:#475569}
.foot{font-size:14px;color:#64748b;margin-top:2px}
"""

ILLS = [ill_listen, ill_detect, ill_lines, ill_phat, ill_cov]


def page(lang, F, M):
    L, T = texts(lang, F, M)
    b8, b16 = F["boards"]
    tags = "".join(f'<span class="tag" style="color:{c};border-color:{c}">{t}</span>' for t, c in zip(T["tags"], (U8, U16)))
    cells = []
    for k, (title, desc, chip) in enumerate(T["cards"]):
        cells.append(f'<div class="card"><h3><span class="n">{k + 1}</span>{title}</h3><div class="ill">{ILLS[k](L, F)}</div>'
                     f'<p>{desc}</p><div class="chip">{chip}</div></div>')
        if k < len(T["cards"]) - 1:
            cells.append(f'<div class="arrow">{CHEVRON}</div>')
    hatch = "background:repeating-linear-gradient(45deg,#eef2f7 0 3px,#cbd5e1 3px 5px)"
    leg = ""
    for col, _, s in T["legend"]:
        style = hatch if col == "hatch" else f"background:{col}"
        leg += f'<li><span class="sw" style="{style}"></span><span>{s}</span></li>'
        if col == "hatch":
            leg += '<ul class="why">' + "".join(f"<li>{w}</li>" for w in T["why"]) + "</ul>"
    maps, B = F["maps"], F["maps"]["bearings"]
    m8, m16, mb = T["marks"]
    polars = (f'<div>{polar_svg(maps["board"][b8["id"]], B, U8, m8, T["p8"])}</div><div class="op">+</div>'
              f'<div>{polar_svg(maps["board"][b16["id"]], B, U16, m16, T["p16"])}</div><div class="op">=</div>'
              f'<div>{polar_svg(maps["both"], B, OK, mb, T["pboth"], 0.28)}</div>')
    res = f'<div class="res"><h4>{T["res_title"]}</h4>' + "".join(f"<div>{r}</div>" for r in T["res"]) + "</div>"
    stats = "".join(f'<div class="stat"><b>{v}</b><span>{s}</span></div>' for v, s in T["stats"])
    return f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>{T['title']}</title>
<style>{CSS}</style></head><body><div class="page">
<header><div><h1>{T['title']}</h1><div class="sub">{T['sub']}</div></div><div class="tags">{tags}</div></header>
<div class="sec"><h2>{T['s1']}</h2><div class="row5">{''.join(cells)}</div></div>
<div class="two">
 <div class="sec"><h2>{T['s2']}</h2><div class="mx">{matrix_svg(L, F)}</div><ul class="leg">{leg}</ul>
  <div class="total">{T['total']}</div></div>
 <div class="sec"><h2>{T['s3']}</h2><p class="gridtxt">{T['grid']}</p><div class="polars">{polars}</div>{res}
  <div class="cap">{T['cap']}</div></div>
</div>
<div class="sec"><h2>{T['s4']}</h2><div class="kal"><div>{kalman_svg(L, F, M)}</div>
 <div class="par"><h4>{T['par_title']}</h4><ul>{''.join(f'<li>{p}</li>' for p in T['pars'])}</ul>
 <div class="ex">{T['par_ex']}</div></div></div></div>
<div class="sec"><div class="band"><h2>{T['s5']}</h2>{stats}</div></div>
<div class="foot">{T['foot']}</div>
</div></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frame-log", help="frame log (jsonl) of main.py gui --frame-log, for the live numbers")
    ap.add_argument("--bearing", type=float, default=40.0, help="bearing of the simulated source of step 3 (deg)")
    ap.add_argument("--range", type=float, default=10.0, help="its horizontal distance (m)")
    ap.add_argument("--z", type=float, default=2.0, help="its height (m, same reference as height_m)")
    ap.add_argument("--f0", type=float, default=1000.0, help="its fundamental (Hz), also the example of step 1.3")
    ap.add_argument("--out", default=str(HERE), help="output folder")
    args = ap.parse_args()
    F = rig_facts(args)
    M = measured_from_log(args.frame_log, F["jump_deg"]) if args.frame_log else MEASURED
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for lang in ("fr", "en"):
        html = out / f"pipeline_{lang}.html"
        html.write_text(page(lang, F, M), encoding="utf-8")
        render(html, out / f"pipeline_{lang}.png", height=2600)
        print(out / f"pipeline_{lang}.png")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in M.items()}))


if __name__ == "__main__":
    main()
