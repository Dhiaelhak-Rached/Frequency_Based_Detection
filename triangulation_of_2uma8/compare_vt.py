#!/usr/bin/env python3
"""Virginia Tech processing chain (vt_method.py) vs ours, on the same simulated sound, flat UMA-16.

Sound model (per trial, LISTEN_S seconds, every microphone with its exact propagation delay):
  * a drone = 4 motors; each motor's blade-pass frequency (BPF) wanders on its own inside a range
    (thesis: 172-258 Hz for their X500 in hover), with harmonics of amplitude 1/h; or a pure tone;
  * optionally OUR drone: 4 rotors around and above the array (the array under its centre), same
    kind of sound plus broadband rotor noise; its motor speeds are known (as from ESC telemetry);
  * white noise on every microphone.

Methods, each on exactly the same samples:
  ours        TargetDetector (CFAR) + CrossArrayLocator (intra pairs) + Kalman, 0.2 s blocks;
              band 980-4000 Hz (current setting) or 100-4000 Hz; optionally after the same notches
  VT          vt_method.vt_locate: peak = lowest (thesis default) or highest below the aliasing limit
              (their recommendation); notches "mean" (+-10 Hz) or "range" (whole BPF range)

Scenarios:
  S0  microphone noise only: every detection is a false alarm
  S1  target alone (drone, then a 1000 Hz tone), per-mic SNR swept
  S2  our drone + a DIFFERENT target (BPF 350-400 Hz, like their DJI Mavic Mini), 20 and 40 m
  S3  our drone + a target of the SAME model (BPF 172-258 Hz), 20 and 40 m

Usage: python3 compare_vt.py [--scenarios S1 S2 S3] [--bearings 18] [--out docs/comparaison_vt]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cross_array import CrossArrayLocator  # noqa: E402
from geometry import RigGeometry  # noqa: E402
from rig_fixtures import uma16_flat_alone_cfg  # noqa: E402
from target_detector import TargetDetector  # noqa: E402
from vt_method import VT_DEFAULTS, bandstop, own_noise_bands, vt_locate  # noqa: E402

SIM = {
    "listen_s": 1.0,  # VT listens 1 s per decision; ours updates every block over the same second
    "motors": 4,
    "bpf_same_model_hz": (172.0, 258.0),  # thesis, X500 in hover
    "bpf_other_model_hz": (350.0, 400.0),  # thesis, DJI Mavic Mini
    "bpf_wander_hz": 15.0,  # standard deviation of each motor's BPF around its own mean
    "bpf_wander_s": 0.15,  # time constant of that wander
    "max_harmonic_hz": 6000.0,
    "rotor_xyz_m": [(0.25, 0.25, 0.15), (-0.25, 0.25, 0.15), (-0.25, -0.25, 0.15), (0.25, -0.25, 0.15)],
    "rotor_broadband_db": -10.0,  # broadband rotor noise power relative to its tonal power
    "target_snr_at_20m_db": 10.0,  # S2/S3: target vs microphone noise at 20 m (1/r beyond)
    "target_vs_own_source_db": 0.0,  # S2/S3: target source level relative to one of our rotors x 4
    "tone_hz": 1000.0,
    "success_deg": 10.0,
}


class Rig:
    def __init__(self):
        self.geo = RigGeometry(cfg=uma16_flat_alone_cfg())
        self.cfg = self.geo.cfg
        self.fs, self.c = self.geo.sample_rate, self.geo.sound_speed
        arr = self.geo.arrays["front"]
        self.ch = sorted(arr.mic_positions)
        self.P = np.stack([self.geo.mic_position_3d("front", ch) for ch in self.ch])
        self.n = int(round(self.fs * SIM["listen_s"]))
        self.block = int(round(self.fs * self.cfg["default_detection"]["block_duration"]))
        self.max_dir = CrossArrayLocator.from_config(self.geo, pairs="intra").max_direction_freq_hz


def bpf_tracks(rng, n_motors, rng_hz, n, fs):
    """Each motor's BPF over time: its own mean in the range, plus a slow random wander (clipped)."""
    lo, hi = rng_hz
    means = rng.uniform(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo), n_motors)
    a = np.exp(-1.0 / (SIM["bpf_wander_s"] * fs))
    w = rng.normal(0, SIM["bpf_wander_hz"] * np.sqrt(1 - a * a), (n_motors, n))
    dev = np.zeros((n_motors, n))
    dev[:, 0] = rng.normal(0, SIM["bpf_wander_hz"], n_motors)
    for k in range(1, n):  # Ornstein-Uhlenbeck, vectorised over motors
        dev[:, k] = a * dev[:, k - 1] + w[:, k]
    return np.clip(means[:, None] + dev, lo, hi)


def tonal_at_mics(rig, src_xyz, tracks, phases):
    """Harmonic sound of rotors with BPF tracks (motors, n), every harmonic 1/h, at every mic (n, M).
    Each mic hears the source delayed by d/c and scaled by 1/d (exact, via the cumulative phase)."""
    t = np.arange(rig.n) / rig.fs
    out = np.zeros((rig.n, len(rig.P)))
    for m, track in enumerate(tracks):
        cum = 2 * np.pi * np.cumsum(track) / rig.fs  # phase of the fundamental
        hmax = int(SIM["max_harmonic_hz"] // track.max())
        src = src_xyz[m] if np.ndim(src_xyz) == 2 else src_xyz
        for i, p in enumerate(rig.P):
            d = np.linalg.norm(np.asarray(src) - p)
            ph = np.interp(t - d / rig.c, t, cum)
            z = np.exp(1j * ph)
            acc, zh = np.zeros(rig.n), np.ones(rig.n, complex)
            for h in range(1, hmax + 1):
                zh = zh * z
                acc += np.imag(zh * np.exp(1j * phases[m][h - 1])) / h
            out[:, i] += acc / d
    return out


def tone_at_mics(rig, src_xyz, f, phase):
    t = np.arange(rig.n) / rig.fs
    out = np.zeros((rig.n, len(rig.P)))
    for i, p in enumerate(rig.P):
        d = np.linalg.norm(np.asarray(src_xyz) - p)
        out[:, i] = np.sin(2 * np.pi * f * (t - d / rig.c) + phase) / d
    return out


def broadband_at_mics(rig, rng, src_xyz, power):
    """Independent broadband noise per rotor, propagated with its exact delay to each mic."""
    out = np.zeros((rig.n, len(rig.P)))
    f = np.fft.rfftfreq(rig.n, 1.0 / rig.fs)
    for src in src_xyz:
        S = np.fft.rfft(rng.normal(0, np.sqrt(power), rig.n))
        for i, p in enumerate(rig.P):
            d = np.linalg.norm(np.asarray(src) - p)
            out[:, i] += np.fft.irfft(S * np.exp(-2j * np.pi * f * d / rig.c), rig.n) / d
    return out


def make_trial(rig, rng, scenario, bearing, snr_db=None, range_m=20.0):
    """Returns (samples (n, M), true bearing, our motors' BPF tracks or None)."""
    tgt = np.array([range_m * np.sin(np.deg2rad(bearing)), range_m * np.cos(np.deg2rad(bearing)), 0.0])
    own = None
    if scenario == "S0-noise":  # nothing to find: every detection is a false alarm
        return rng.normal(0.0, 1.0, (rig.n, len(rig.P))), None, None
    if scenario == "S1-tone":
        x = tone_at_mics(rig, tgt, SIM["tone_hz"], rng.uniform(0, 2 * np.pi))
    else:
        rng_hz = SIM["bpf_other_model_hz"] if scenario == "S2" else SIM["bpf_same_model_hz"]
        tr = bpf_tracks(rng, SIM["motors"], rng_hz, rig.n, rig.fs)
        ph = rng.uniform(0, 2 * np.pi, (SIM["motors"], 64))
        x = tonal_at_mics(rig, tgt, tr, ph)
    target_power = np.mean(x ** 2)
    if scenario in ("S2", "S3"):
        own = bpf_tracks(rng, SIM["motors"], SIM["bpf_same_model_hz"], rig.n, rig.fs)
        rotors = np.array(SIM["rotor_xyz_m"])
        y = tonal_at_mics(rig, rotors, own, rng.uniform(0, 2 * np.pi, (SIM["motors"], 64)))
        # one target rotor vs one of ours, at the source: same model -> same source level
        k = 10 ** (-SIM["target_vs_own_source_db"] / 20)
        tonal_power_1m = np.mean(tonal_at_mics(rig, rig.P.mean(axis=0) + [0, 1.0, 0], own[:1],
                                               rng.uniform(0, 2 * np.pi, (1, 64))) ** 2)
        y += broadband_at_mics(rig, rng, rotors, tonal_power_1m * 10 ** (SIM["rotor_broadband_db"] / 10))
        x = x + k * y
        # microphone noise fixed by the target's SNR at 20 m; farther, the target is weaker (1/r)
        noise_power = target_power * (range_m / 20.0) ** 2 * 10 ** (-SIM["target_snr_at_20m_db"] / 10)
    else:
        noise_power = target_power * 10 ** (-snr_db / 10)
    x = x + rng.normal(0, np.sqrt(noise_power), x.shape)
    true_b = float(np.degrees(np.arctan2(tgt[0], tgt[1])) % 360.0)
    return x, true_b, own


def err(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def run_ours(rig, x, band, notch_tracks=None):
    t0 = time.perf_counter()
    if notch_tracks is not None:
        x = bandstop(x, rig.fs, own_noise_bands(notch_tracks, VT_DEFAULTS["own_harmonics"], "range",
                                                VT_DEFAULTS["notch_margin_hz"]), VT_DEFAULTS["filter_order"])
    det = TargetDetector.from_config(rig.cfg, rig.fs)
    loc = CrossArrayLocator.from_config(rig.geo, pairs="intra")
    res = d = None
    for k in range(rig.n // rig.block):
        blk = {"front": x[k * rig.block:(k + 1) * rig.block]}
        d = det.process(blk, loc.channels, *band)
        res = loc.estimate(blk, d.peak_freq if d.detected else None, None, cross_enabled=False,
                           frame_time_s=k * rig.block / rig.fs)
    ok = bool(d is not None and d.detected and res is not None and res.success)
    return ok, (res.bearing_deg if ok else None), time.perf_counter() - t0, (d.peak_freq if ok else None)


METHODS = {
    "S1": [("ours 980-4000", "ours", {"band": (980.0, 4000.0)}), ("ours 100-4000", "ours", {"band": (100.0, 4000.0)}),
           ("VT pic grave", "vt", {"peak": "lowest"}), ("VT pic aigu", "vt", {"peak": "highest"})],
    "S23": [("ours 980-4000", "ours", {"band": (980.0, 4000.0)}),
            ("ours 980-4000 + coupe-bandes", "ours", {"band": (980.0, 4000.0), "notch": True}),
            ("ours 100-4000 + coupe-bandes", "ours", {"band": (100.0, 4000.0), "notch": True}),
            ("VT pic grave, coupe-bandes moyenne", "vt", {"peak": "lowest", "notch": "mean"}),
            ("VT pic grave, coupe-bandes plage", "vt", {"peak": "lowest", "notch": "range"}),
            ("VT pic aigu, coupe-bandes moyenne", "vt", {"peak": "highest", "notch": "mean"}),
            ("VT pic aigu, coupe-bandes plage", "vt", {"peak": "highest", "notch": "range"})],
}


def run_method(rig, kind, opts, x, own):
    if kind == "ours":
        ok, b, cs, f = run_ours(rig, x, opts["band"], own if opts.get("notch") else None)
        return ok, b, cs, f, None, None
    r = vt_locate(x, rig.fs, rig.P[:, :2], rig.c, rig.max_dir, own, opts.get("notch"),
                  {"peak_choice": opts["peak"]})
    ok = r.bearing_deg is not None
    return ok, r.bearing_deg, r.compute_s, r.chosen_hz, r.spread_deg, r.distinct_beams


def report(paths, out):
    """Markdown table + figure from the JSON files of several runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for p in paths:
        with open(p) as f:
            rows += json.load(f)["rows"]
    pct = lambda v: f"{100 * v:.0f} %"
    num = lambda v: "—" if v is None else f"{v:.1f}°"
    md = ["# Comparaison : méthode Virginia Tech vs notre méthode (simulation, UMA-16 à plat)", "",
          "Toutes les valeurs sont **[simu]**. « Réussi » = détecté **et** cap à moins de "
          f"{SIM['success_deg']:.0f}° du vrai. Écoute par décision : VT {SIM['listen_s']:.0f} s, notre méthode "
          "0,2 s par mise à jour (mêmes échantillons).", ""]
    sc_names = {"S0-noise": "S0 — bruit seul (fausses alarmes)", "S1-tone": "S1 — son pur 1000 Hz",
                "S1-drone": "S1 — drone seul", "S2": "S2 — notre drone + cible différente",
                "S3": "S3 — notre drone + cible de même modèle"}
    for sc in ("S0-noise", "S1-tone", "S1-drone", "S2", "S3"):
        sub = [r for r in rows if r["scenario"] == sc]
        if not sub:
            continue
        for w in sorted({r["wander_hz"] for r in sub}):
            part = [r for r in sub if r["wander_hz"] == w]
            title = sc_names[sc] + ("" if sc in ("S0-noise", "S1-tone") else f" (variation des moteurs ±{w:g} Hz)")
            md += [f"## {title}", ""]
            key = "range" if "range" in part[0] else "snr"
            conds = sorted({r[key] for r in part if r[key] is not None}) or [None]
            methods = list(dict.fromkeys(r["method"] for r in part))
            if sc == "S0-noise":
                md += ["| Méthode | Fausses alarmes | Calcul |", "|---|---|---|"]
                for m in methods:
                    r = next(x for x in part if x["method"] == m)
                    md.append(f"| {m} | {pct(r['detected'])} | {1000 * r['compute_s']:.0f} ms |")
            else:
                lab = "SNR/micro" if key == "snr" else "distance"
                unit = " dB" if key == "snr" else " m"
                md += ["| Méthode | " + " | ".join(f"{lab} {c:g}{unit}" for c in conds) + " | erreur médiane (meilleur cas) |",
                       "|---|" + "---|" * (len(conds) + 1)]
                for m in methods:
                    cells, best = [], None
                    for c in conds:
                        r = next(x for x in part if x["method"] == m and x[key] == c)
                        cells.append(f"{pct(r['success'])} ({pct(r['detected'])} dét.)")
                        if r["median_err"] is not None and (best is None or r["success"] >= best[0]):
                            best = (r["success"], r["median_err"])
                    md.append(f"| {m} | " + " | ".join(cells) + f" | {num(best[1] if best else None)} |")
            md.append("")
    from scipy.stats import binom
    p_chance = 2 * SIM["success_deg"] / 360.0
    n = min(r["trials"] for r in rows)
    k = next(k for k in range(n + 1) if binom.sf(k - 1, n, p_chance) < 0.05)  # fewest hits chance rarely reaches
    md += ["Lecture : « 50 % (100 % dét.) » = la méthode a donné un cap pour 100 % des essais, juste à "
           f"{SIM['success_deg']:.0f}° près pour 50 %. Un cap tiré au hasard tombe juste {100 * p_chance:.1f} % du "
           f"temps : avec {n} essais par case, jusqu'à {k - 1} réussites ({100 * (k - 1) / n:.0f} %) restent "
           "compatibles avec le hasard (test binomial, 5 %).", ""]
    with open(out + ".md", "w") as f:
        f.write("\n".join(md))
    # figure: bearing error on the tone (S1), success vs SNR (drone), success at 20 m with our drone (S2/S3)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.6))
    colors = {"ours": "#1d4ed8", "vt": "#c2410c"}
    faint = lambda m: 0.55 if "grave" in m or "980" in m else 1.0
    ax = axs[0]
    part = [r for r in rows if r["scenario"] == "S1-tone"]
    for m in dict.fromkeys(r["method"] for r in part):
        pts = sorted((r["snr"], r["median_err"]) for r in part if r["method"] == m and r["median_err"] is not None)
        kind = next(r["kind"] for r in part if r["method"] == m)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", marker="o", color=colors[kind], alpha=faint(m), label=m)
    ax.set_title("S1 — son pur : tout le monde le trouve,\nerreur de cap médiane")
    ax.set_xlabel("SNR par micro (dB)")
    ax.set_ylabel("erreur médiane (°)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    ax = axs[1]
    part = [r for r in rows if r["scenario"] == "S1-drone"]
    for w_ in sorted({r["wander_hz"] for r in part}):
        for m in dict.fromkeys(r["method"] for r in part):
            pts = sorted((r["snr"], r["success"]) for r in part if r["method"] == m and r["wander_hz"] == w_)
            kind = next(r["kind"] for r in part if r["method"] == m)
            ls = "-" if w_ == min(r["wander_hz"] for r in part) else "--"
            ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], ls, marker="o", color=colors[kind], alpha=faint(m),
                    label=f"{m} (±{w_:g} Hz)")
    ax.set_title("S1 — drone seul : réussi (cap à moins de %.0f°)" % SIM["success_deg"])
    ax.set_xlabel("SNR par micro (dB)")
    ax.set_ylabel("réussi (%)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax = axs[2]
    part = [r for r in rows if r["scenario"] in ("S2", "S3") and r["range"] == 20.0]
    labels = list(dict.fromkeys(r["method"] for r in part))
    xs = np.arange(len(labels))
    for k, (sc, w) in enumerate(sorted({(r["scenario"], r["wander_hz"]) for r in part})):
        vals = [100 * next((r["success"] for r in part if r["method"] == m and r["scenario"] == sc and r["wander_hz"] == w), 0) for m in labels]
        ax.bar(xs + k * 0.2 - 0.3, vals, 0.2, label=f"{sc} ±{w:g} Hz")
    chance = 100 * 2 * SIM["success_deg"] / 360.0
    ax.axhline(chance, color="#111827", ls=":", lw=1.2, label=f"cap tiré au hasard ({chance:.1f} %)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("réussi (%) à 20 m")
    ax.set_title("S2 / S3 — avec le bruit de notre drone (20 m)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=130)
    print("written", out + ".md", out + ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["S1-drone", "S1-tone", "S2", "S3"])
    ap.add_argument("--bearings", type=int, default=18)
    ap.add_argument("--snrs", type=float, nargs="+", default=[-20.0, -15.0, -10.0, -5.0, 0.0, 10.0])
    ap.add_argument("--ranges", type=float, nargs="+", default=[20.0, 40.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wander", type=float, default=None,
                    help="std of each motor's BPF wander (Hz); default SIM['bpf_wander_hz']. Unknown for a real "
                         "drone: measure it from the ESC RPM logs")
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "comparaison_vt"))
    ap.add_argument("--report", nargs="+", default=None, help="JSON files of earlier runs: write the report only")
    args = ap.parse_args()
    if args.report:
        report(args.report, args.out)
        return
    if args.wander is not None:
        SIM["bpf_wander_hz"] = args.wander
    rig = Rig()
    rng = np.random.default_rng(args.seed)
    bearings = (np.arange(args.bearings) * 360.0 / args.bearings + 7.0) % 360.0
    rows = []
    for sc in args.scenarios:
        methods = METHODS["S1" if sc[:2] in ("S0", "S1") else "S23"]
        conds = ([("snr", None)] if sc == "S0-noise" else [("snr", s) for s in args.snrs] if sc.startswith("S1")
                 else [("range", r) for r in args.ranges])
        for key, val in conds:
            acc = {name: [] for name, _, _ in methods}
            for b in bearings:
                x, true_b, own = make_trial(rig, rng, sc, b, snr_db=val if key == "snr" else None,
                                            range_m=val if key == "range" else 20.0)
                for name, kind, opts in methods:
                    ok, est, cs, f, spread, beams = run_method(rig, kind, opts, x, own)
                    e = None if (est is None or true_b is None) else err(est, true_b)
                    acc[name].append((ok, e, cs, f, spread, beams))
            for name, kind, _ in methods:
                a = acc[name]
                det = [r for r in a if r[0]]
                errs = np.array([r[1] for r in det if r[1] is not None])
                row = {"scenario": sc, key: val, "wander_hz": SIM["bpf_wander_hz"], "method": name, "kind": kind,
                       "trials": len(a),
                       "detected": len(det) / len(a),
                       "success": float(np.mean([bool(r[0] and r[1] is not None and r[1] <= SIM["success_deg"])
                                                 for r in a])),
                       "median_err": float(np.median(errs)) if len(errs) else None,
                       "p90_err": float(np.percentile(errs, 90)) if len(errs) else None,
                       "compute_s": float(np.mean([r[2] for r in a])),
                       "freq_hz_median": float(np.median([r[3] for r in det])) if det else None,
                       "vt_spread_deg": float(np.median([r[4] for r in det if r[4] is not None]))
                       if any(r[4] is not None for r in det) else None,
                       "vt_beams": int(det[0][5]) if det and det[0][5] else None}
                rows.append(row)
                print(f"{sc:8s} {key} {(val if val is not None else 0):+6.1f} | {name:36s} | détecté {row['detected']:4.0%} | réussi (≤{SIM['success_deg']:.0f}°) "
                      f"{row['success']:4.0%} | erreur méd {row['median_err'] if row['median_err'] is None else round(row['median_err'], 1)} "
                      f"p90 {row['p90_err'] if row['p90_err'] is None else round(row['p90_err'], 1)} | calcul {row['compute_s'] * 1000:6.0f} ms"
                      + (f" | f {row['freq_hz_median']:.0f} Hz" if row['freq_hz_median'] else ""), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump({"settings": SIM, "vt_defaults": {k: list(v) if isinstance(v, tuple) else v for k, v in VT_DEFAULTS.items()},
                   "bearings": len(bearings), "rows": rows}, f, indent=1)
    print("written", args.out + ".json")


if __name__ == "__main__":
    main()
