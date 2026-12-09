#!/usr/bin/env python3
"""Images (French) that explain, step by step, how the rig finds a sound: wave propagation,
delays, phases, beamforming (SRP-PHAT), the two boards, frequency, averaging, distance.

Everything comes from rig_config.json (geometry, block length, averaging, thresholds) and the
same SRP-PHAT formula as cross_array.py; the combined result is checked against the program's
own CrossArrayLocator on the simulated rig. Signals are simulated (said on every image).

    python3 docs/make_beamforming_images.py [--freq 1500] [--bearing 60] [--out docs/beamforming_fr]
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from geometry import RigGeometry, bearing_to_vector, vector_to_bearing  # noqa: E402

# Palette (dataviz reference palette, validated: 3 categorical slots, all pairs)
FRONT, RIGHT, BOTH = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURF = "#191919", "#666666", "#d9d9d9", "#ffffff"
WAVE = LinearSegmentedColormap.from_list("wave", ["#1757ac", "#84b9f3", "#efefef", "#f2a3a3", "#c62f30"])
BLUES = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]  # sequential (frequency)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlecolor": INK})


def fr(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------------------------
# Rig and signals
# ---------------------------------------------------------------------------------------------
class Rig:
    def __init__(self, geo):
        self.geo = geo
        self.c = geo.sound_speed
        self.fs = geo.sample_rate
        self.ids = list(geo.arrays)
        self.P = {a: np.array([geo.mic_position_3d(a, ch) for ch in sorted(geo.arrays[a].mic_positions)])
                  for a in self.ids}
        self.name = {a: geo.arrays[a].name for a in self.ids}
        self.color = {self.ids[0]: FRONT, self.ids[1]: RIGHT} if len(self.ids) > 1 else {self.ids[0]: FRONT}
        self.height = float(np.mean([p[:, 2].mean() for p in self.P.values()]))
        self.centre = np.mean([geo.arrays[a].center for a in self.ids], axis=0)
        cfg = geo.cfg
        self.block_s = float(cfg.get("target_detection", {}).get("integration_s", 0.2))
        self.cov_s = float(cfg.get("cross_array", {}).get("cov_average_s", 1.0))
        el = cfg.get("cross_array", {}).get("elevation_range_deg", [-60.0, 80.0])
        self.elevations = np.arange(el[0], el[1] + 0.1, float(cfg.get("cross_array", {}).get("elevation_step_deg", 5.0)))

    def radius(self, a):
        """Ring radius of array a: farthest mic from the board centre (3D)."""
        c = np.r_[self.geo.arrays[a].center, self.P[a][:, 2].mean()]
        return float(np.max(np.linalg.norm(self.P[a] - c, axis=1)))

    def source(self, bearing, dist, dz=0.0):
        xy = self.centre + dist * bearing_to_vector(bearing)
        return np.array([xy[0], xy[1], self.height + dz])

    def delays(self, a, src):
        """Arrival time (s) of a spherical wave from src at each mic of array a."""
        return np.linalg.norm(self.P[a] - src, axis=1) / self.c

    def frames(self, src, f, n_frames, snr_db, rng):
        """Simulated blocks {array: (n_frames, n, mics)}: tone + white noise, per-mic SNR (time domain)."""
        n = int(round(self.block_s * self.fs))
        t = np.arange(n_frames * n) / self.fs
        out = {}
        sigma = np.sqrt(0.5) * 10 ** (-snr_db / 20.0)
        phase0 = rng.uniform(0, 2 * np.pi)
        for a in self.ids:
            tau = self.delays(a, src)
            x = np.cos(2 * np.pi * f * (t[:, None] - tau[None, :]) + phase0)
            x = x + rng.normal(0.0, sigma, x.shape)
            out[a] = x.reshape(n_frames, n, -1)
        return out

    def covariances(self, frames, f, alpha=None):
        """PHAT covariance at the tone bin of each array, per frame and EMA-averaged as cross_array.py."""
        alpha = self.block_s / self.cov_s if alpha is None else alpha
        single, avg = {}, {}
        for a, x in frames.items():
            n = x.shape[1]
            k = int(round(f * n / self.fs))
            X = np.fft.rfft(x * np.hanning(n)[None, :, None], axis=1)[:, k, :]
            A = X / (np.abs(X) + 1e-12)
            covs = np.einsum("fi,fj->fij", A, A.conj())
            single[a] = covs[-1]
            c = covs[0]
            for cf in covs[1:]:
                c = (1 - alpha) * c + alpha * cf
            avg[a] = c
        return single, avg

    def board_map(self, a, cov, f, bearings, elevations=None):
        """Pair-only SRP-PHAT of array a (1 = every pair agrees), best elevation per bearing."""
        el = self.elevations if elevations is None else np.atleast_1d(elevations)
        b, e = np.meshgrid(np.radians(bearings), np.radians(el), indexing="ij")
        u = np.stack([np.sin(b) * np.cos(e), np.cos(b) * np.cos(e), np.sin(e)], axis=-1)  # (B, E, 3)
        tau = -(u @ self.P[a].T) / self.c  # (B, E, M)
        s = np.exp(2j * np.pi * f * tau)
        m = len(self.P[a])
        off = cov - np.diag(np.diag(cov))
        val = np.real(np.einsum("bei,ij,bej->be", s, off, s.conj())) / (m * (m - 1))
        return val.max(axis=1)


# ---------------------------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------------------------
def new_fig(title, subtitle=None):
    fig = plt.figure(figsize=(16, 9), dpi=110, facecolor=SURF)
    fig.text(0.03, 0.95, title, fontsize=27, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.03, 0.885, subtitle, fontsize=16, color=INK2, va="top")
    return fig


def footer(fig, text):
    fig.text(0.03, 0.025, text, fontsize=12.5, color=INK2, va="bottom")


def caption(fig, x, y, text, size=15, color=INK, ha="left", weight="normal"):
    fig.text(x, y, text, fontsize=size, color=color, va="top", ha=ha, weight=weight, linespacing=1.45)


def draw_boards(ax, rig, labels=True, scale=1.0, label_offset=0.12):
    for a in rig.ids:
        arr = rig.geo.arrays[a]
        col = rig.color[a]
        P = rig.P[a]
        ax.scatter(P[:, 0], P[:, 1], s=28 * scale, color=col, zorder=6, edgecolor="white", linewidth=0.8)
        normal = bearing_to_vector(arr.orientation_deg)
        along = np.array([normal[1], -normal[0]])
        half = 0.05
        c = np.asarray(arr.center)
        ax.plot(*np.c_[c - half * along, c + half * along], color=col, lw=4 * scale, solid_capstyle="round", zorder=5)
        ax.add_patch(FancyArrowPatch(c, c + 0.12 * normal, arrowstyle="-|>", mutation_scale=14 * scale,
                                     color=col, lw=2, zorder=5))
        if labels:
            p = c + label_offset * np.array([-1.0, 0.6]) if a == rig.ids[0] else c + label_offset * np.array([0.3, -1.0])
            ax.text(*p, rig.name[a], color=INK, fontsize=12.5, ha="center", va="center", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.5))


def polar_axes(fig, rect, title=None):
    ax = fig.add_axes(rect, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # bearings clockwise from north, like the GUI
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels(["0,5", "1"], fontsize=11, color=INK2)
    ax.set_xticks(np.radians(np.arange(0, 360, 45)))
    ax.set_xticklabels([f"{d}°" for d in range(0, 360, 45)], fontsize=12, color=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.spines["polar"].set_color(GRID)
    if title:
        ax.set_title(title, pad=16, fontsize=16)
    return ax


def polar_curve(ax, bearings, values, color, lw=2.4, label=None, fill=True):
    th = np.radians(np.r_[bearings, bearings[:1]])
    v = np.clip(np.r_[values, values[:1]], 0, None)
    ax.plot(th, v, color=color, lw=lw, label=label, zorder=4)
    if fill:
        ax.fill(th, v, color=color, alpha=0.12, zorder=3)


def mark_true(ax, bearing, text="vraie direction", r=1.05):
    ax.plot([np.radians(bearing)] * 2, [0, r], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=5)
    ax.text(np.radians(bearing), r + 0.17, text, fontsize=12, color=INK, ha="center", va="center")


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------
def img_waves(rig, args, path):
    f = args.freq
    lam = rig.c / f
    fig = new_fig("1. Le son se propage en ondes, comme des ronds dans l'eau",
                  f"Un son pur à {fr(f, 0)} Hz : une crête tous les λ = c / f = {fr(rig.c, 0)} / {fr(f, 0)} = "
                  f"{fr(lam * 100, 0)} cm, à {fr(rig.c, 0)} m/s (vue de dessus, couleurs = pression)")
    half = args.view_m
    xs = np.linspace(-half, half, 700) + rig.centre[0]
    ys = np.linspace(-half, half, 700) + rig.centre[1]
    X, Y = np.meshgrid(xs, ys)
    for k, (dist, ttl, txt) in enumerate([
        (args.near_m, f"Source proche ({fr(args.near_m)} m)",
         "Près de la source, les crêtes sont des cercles :\nles deux cartes ne la voient pas sous le même angle."),
        (args.far_m, f"Source lointaine ({fr(args.far_m, 0)} m)",
         "Loin, les crêtes deviennent presque droites (onde plane) :\nla seule chose mesurable est la direction d'arrivée."),
    ]):
        ax = fig.add_axes([0.06 + k * 0.48, 0.22, 0.40, 0.58])
        s = rig.source(args.bearing, dist)
        r = np.hypot(X - s[0], Y - s[1])
        amp = np.sqrt(lam / np.maximum(r, lam))  # softened spreading (1/sqrt r; physical 3D law is 1/r), for legibility
        amp = amp / np.percentile(amp, 99)  # each panel on its own scale, so the far (weak) wave stays visible
        p = np.clip(np.cos(2 * np.pi * r / lam) * amp, -1, 1)
        ax.imshow(p, extent=[xs[0], xs[-1], ys[0], ys[-1]], origin="lower", cmap=WAVE, vmin=-1, vmax=1,
                  interpolation="bilinear")
        draw_boards(ax, rig, scale=1.0)
        if abs(s[0] - rig.centre[0]) < half and abs(s[1] - rig.centre[1]) < half:
            ax.scatter([s[0]], [s[1]], s=260, marker="*", color=INK, zorder=8)
            ax.text(s[0], s[1] + 0.22, "source", ha="center", fontsize=13, color=INK, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        else:
            v = bearing_to_vector(args.bearing)
            a0 = rig.centre + 0.80 * half * v
            ax.add_patch(FancyArrowPatch(a0, a0 - 0.35 * half * v, arrowstyle="-|>", mutation_scale=22, color=INK, lw=2.2, zorder=8))
            ax.text(*(a0 + 0.08 * half * v), f"le son arrive\nde {fr(args.bearing, 0)}°", ha="center", va="center",
                    fontsize=12.5, color=INK, zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_title(ttl)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m, vers l'est)")
        ax.set_ylabel("y (m, vers le nord)")
        caption(fig, 0.06 + k * 0.48, 0.125, txt, size=14.5)
    footer(fig, "Simulation (positions de rig_config.json). Rouge = surpression, bleu = dépression. Pour la lisibilité : "
                "atténuation adoucie (1/√r au lieu de 1/r), échelle propre à chaque vue.")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_delays(rig, args, path):
    f, a = args.freq, rig.ids[0]
    arr = rig.geo.arrays[a]
    src = rig.source(args.bearing, args.far_m)
    tau = rig.delays(a, src)
    tau_rel = (tau - tau.min()) * 1e6
    fig = new_fig("2. Chaque micro entend la même onde, un peu plus tôt ou plus tard",
                  f"Carte {rig.name[a]} ({len(rig.P[a])} micros sur un cercle de {fr(2 * rig.radius(a) * 100, 1)} cm), "
                  f"son venant de {fr(args.bearing, 0)}°")
    # Face view of the standing board, seen from behind it (looking where it faces): its right is on the right
    ax = fig.add_axes([0.05, 0.16, 0.36, 0.64])
    P = rig.P[a]
    c3 = np.r_[arr.center, P[:, 2].mean()]
    normal = bearing_to_vector(arr.orientation_deg)
    right = np.r_[normal[1], -normal[0], 0.0]  # horizontal, to the right when looking along the normal
    h = (P - c3) @ right * 100
    v = (P[:, 2] - c3[2]) * 100
    rad = rig.radius(a) * 100
    ax.add_patch(plt.Circle((0, 0), rad * 1.45, color="#e8f1fc", ec=FRONT, lw=2, zorder=1))
    order = np.argsort(tau)
    shades = LinearSegmentedColormap.from_list("delay", ["#cce3fd", "#0e3d7e"])
    span = max(np.ptp(tau_rel), 1e-9)
    for i in range(len(tau)):
        ax.scatter(h[i], v[i], s=520, color=shades(tau_rel[i] / span), edgecolor="white", lw=1.5, zorder=3)
        ax.text(h[i], v[i], f"M{i}", ha="center", va="center", fontsize=11, color="white" if tau_rel[i] > span / 2 else INK,
                zorder=4, weight="bold")
        ax.text(h[i], v[i] - 1.25, f"+{fr(tau_rel[i], 0)} µs", ha="center", va="top", fontsize=11.5, color=INK, zorder=4)
    local = wrap(args.bearing - arr.orientation_deg)
    side = "droite" if local > 0 else "gauche"
    x_arrow = np.sign(local) * rad * 2.1 if abs(local) > 1 else 0.0
    ax.add_patch(FancyArrowPatch((x_arrow, rad * 1.9), (np.sign(local) * rad * 1.3, rad * 1.1), arrowstyle="-|>",
                                 mutation_scale=22, color=INK, lw=2, zorder=5))
    ax.text(x_arrow, rad * 2.05, f"le son arrive par la {side}\n({fr(args.bearing, 0)}°)", ha="center", va="bottom", fontsize=13)
    ax.set_xlim(-rad * 2.6, rad * 2.6)
    ax.set_ylim(-rad * 2.0, rad * 2.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("La carte debout, vue de derrière : retard de chaque micro", fontsize=14.5)
    caption(fig, 0.05, 0.135, "Foncé = le son arrive plus tard. Les micros au-dessus l'un de l'autre\n"
            "ont presque le même retard : le son vient de l'horizontale.", size=13.5, color=INK2)
    first = order[0]
    # Signals
    ax2 = fig.add_axes([0.52, 0.22, 0.40, 0.58])
    t = np.linspace(0, 2.0 / f, 600)
    for row, i in enumerate(order):
        y0 = -row * 1.25
        ax2.plot(t * 1e3, y0 + 0.5 * np.cos(2 * np.pi * f * (t - tau[i] + tau[first])), color=FRONT, lw=2)
        ax2.text(-0.03, y0, f"M{i}", ha="right", va="center", fontsize=13, color=INK)
        ax2.text(2.0 / f * 1e3 + 0.03, y0, f"+{fr(tau_rel[i], 0)} µs", ha="left", va="center", fontsize=13, color=INK)
    ax2.set_xlim(-0.05, 2.0 / f * 1e3 + 0.25)
    ax2.set_yticks([])
    ax2.set_xlabel("temps (ms)")
    ax2.set_title("Ce que reçoit chaque micro : la même sinusoïde, décalée", fontsize=15)
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    caption(fig, 0.52, 0.135, "Retard du micro m :   τ_m = − (p_m · u) / c\n"
            "p_m : position du micro,  u : direction du son,  c = vitesse du son", size=14.5)
    footer(fig, "Retards calculés avec la vraie position des micros (rig_config.json, calibration du 08/12). Simulation.")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_phase(rig, args, path):
    f, a = args.freq, rig.ids[0]
    src = rig.source(args.bearing, args.far_m)
    tau = rig.delays(a, src)
    i, j = int(np.argmin(tau)), int(np.argmax(tau))
    dt = tau[j] - tau[i]
    fig = new_fig("3. Le retard devient un angle : la phase",
                  "On passe au domaine des fréquences (FFT) : à la fréquence du son, chaque micro donne une flèche ; "
                  "son angle = sa phase")
    ax = fig.add_axes([0.05, 0.24, 0.40, 0.56])
    t = np.linspace(0, 1.5 / f, 500) * 1e3
    ax.plot(t, np.cos(2 * np.pi * f * t / 1e3), color=FRONT, lw=2.4)
    ax.plot(t, np.cos(2 * np.pi * f * (t / 1e3 - dt)), color=FRONT, lw=2.4, ls=(0, (6, 3)))
    ax.text(t[-1] + 0.01, np.cos(2 * np.pi * f * t[-1] / 1e3), f"M{i}", va="center", fontsize=13)
    ax.text(t[-1] + 0.01, np.cos(2 * np.pi * f * (t[-1] / 1e3 - dt)), f"M{j}", va="center", fontsize=13)
    ax.annotate("", xy=(dt * 1e3, 1.12), xytext=(0, 1.12), arrowprops=dict(arrowstyle="<->", color=RIGHT, lw=2))
    ax.text(dt * 1e3 / 2, 1.2, f"Δτ = {fr(dt * 1e6, 0)} µs", ha="center", fontsize=14)
    ax.set_ylim(-1.3, 1.4)
    ax.set_yticks([])
    ax.set_xlabel("temps (ms)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Deux micros de la même carte", fontsize=15)
    caption(fig, 0.05, 0.13, f"Δφ = 2π · f · Δτ = 2π × {fr(f, 0)} Hz × {fr(dt * 1e6, 0)} µs = {fr(np.degrees(2 * np.pi * f * dt) % 360, 0)}°"
            + (" (modulo 360°)" if np.degrees(2 * np.pi * f * dt) >= 360 else ""), size=15, weight="bold")
    # Phasors
    axp = fig.add_axes([0.55, 0.20, 0.36, 0.62])
    axp.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRID, lw=1.5))
    rng = np.random.default_rng(args.seed)
    gains = rng.uniform(0.45, 1.0, len(tau))
    ph = -2 * np.pi * f * (tau - tau[i])
    labels = {}
    for m in range(len(tau)):
        axp.add_patch(FancyArrowPatch((0, 0), (gains[m] * np.cos(ph[m]), gains[m] * np.sin(ph[m])), arrowstyle="-|>",
                                      mutation_scale=14, color="#b5b5b5", lw=1.6, zorder=2))
        axp.add_patch(FancyArrowPatch((0, 0), (np.cos(ph[m]), np.sin(ph[m])), arrowstyle="-|>",
                                      mutation_scale=16, color=FRONT, lw=2.2, zorder=3))
        key = int(round(np.degrees(ph[m]) / 8.0)) % 45  # arrows closer than ~8 deg share one label
        labels.setdefault(key, []).append(m)
    for ms in labels.values():
        ang = float(np.angle(np.mean(np.exp(1j * ph[ms]))))
        axp.text(1.17 * np.cos(ang), 1.17 * np.sin(ang), ", ".join(f"M{m}" for m in ms), ha="center", va="center", fontsize=12.5)
    axp.set_xlim(-1.35, 1.35)
    axp.set_ylim(-1.35, 1.35)
    axp.set_aspect("equal")
    axp.axis("off")
    axp.set_title("Les 7 flèches (une par micro)", fontsize=15)
    caption(fig, 0.55, 0.15, "Gris : longueur = volume du micro (varie d'un micro à l'autre).\n"
            "Bleu : PHAT garde seulement l'angle (longueur 1).\n"
            "Seule la phase porte la direction.", size=14)
    footer(fig, "Simulation. Dans le programme : A_m = X_m / |X_m| (cross_array.py, _line_covariances).")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_steer(rig, args, path, bearings, maps_single_board):
    f, a = args.freq, rig.ids[0]
    src = rig.source(args.bearing, args.far_m)
    tau = rig.delays(a, src)
    fig = new_fig("4. Le beamforming : on « essaie » chaque direction",
                  "Pour une direction candidate, on avance ou retarde chaque micro du retard qu'elle prédit, puis on additionne")
    # the worst direction of this board's map, and the true one
    cands = [float(bearings[np.argmin(maps_single_board)]), args.bearing]
    t = np.linspace(0, 2.0 / f, 500)
    for k, cand in enumerate(cands):
        ax = fig.add_axes([0.04, 0.47 - k * 0.32, 0.29, 0.24])
        u = np.r_[bearing_to_vector(cand), 0.0]
        pred = -(rig.P[a] @ u) / rig.c
        total = np.zeros_like(t)
        for m in range(len(tau)):
            y = np.cos(2 * np.pi * f * (t - (tau[m] - tau.min()) + (pred[m] - pred.min())))
            total += y
            ax.plot(t * 1e3, y, color=FRONT, lw=1.0, alpha=0.55)
        ax.plot(t * 1e3, total / len(tau), color=INK, lw=2.8)
        good = k == 1
        ax.set_title(f"Essai {fr(cand, 0)}° : " + ("en phase → somme forte" if good else
                     "déphasés → somme ≈ 0"), fontsize=14, color=INK, loc="left")
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([])
        ax.set_xticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    caption(fig, 0.04, 0.115, "Bleu clair : les 7 micros après compensation.\nNoir : leur moyenne.", size=13.5, color=INK2)
    axp = polar_axes(fig, [0.42, 0.10, 0.34, 0.64], f"Puissance P(θ) de {rig.name[a]} seule")
    polar_curve(axp, bearings, maps_single_board, FRONT)
    mark_true(axp, args.bearing)
    mirror = rig.geo.mirror_bearing(a, args.bearing)
    axp.annotate("miroir !", xy=(np.radians(mirror), 0.98), xytext=(np.radians(mirror + 25), 1.35),
                 fontsize=14, color=RIGHT, weight="bold", ha="center", arrowprops=dict(arrowstyle="-|>", color=RIGHT, lw=1.8),
                 annotation_clip=False)
    n_pairs = len(rig.P[a]) * (len(rig.P[a]) - 1) // 2
    caption(fig, 0.80, 0.70, f"P = 1 : les {n_pairs} paires\nde micros sont d'accord\navec cette direction.\n\n"
            "Une carte debout ne\nsait pas si le son vient\nde devant ou de derrière :\n"
            f"{fr(args.bearing, 0)}° et {fr(mirror, 0)}° donnent\nla même puissance.", size=14, ha="left")
    footer(fig, "P(θ) = moyenne sur les paires i<j de Re[ C_ij · e^(+j2πf(τ_i − τ_j)) ], C_ij = moyenne de A_i·A_j*  "
                "(SRP-PHAT, comme cross_array.py). Simulation.")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_two_boards(rig, args, path, bearings, maps, combined, program_bearing):
    fig = new_fig("5. Deux cartes : le miroir disparaît",
                  "Chaque carte calcule sa puissance avec ses propres paires de micros (pas besoin de synchroniser les deux "
                  "cartes USB),\npuis on fait la moyenne des deux")
    titles = {rig.ids[0]: f"{rig.name[rig.ids[0]]} seule", rig.ids[1]: f"{rig.name[rig.ids[1]]} seule"}
    for k, a in enumerate(rig.ids):
        ax = polar_axes(fig, [0.04 + k * 0.33, 0.20, 0.25, 0.52], titles[a])
        polar_curve(ax, bearings, maps[a], rig.color[a])
        mark_true(ax, args.bearing, "")
    ax = polar_axes(fig, [0.70, 0.20, 0.25, 0.52], "Moyenne des deux")
    polar_curve(ax, bearings, combined, BOTH)
    mark_true(ax, args.bearing, "")
    found = float(bearings[np.argmax(combined)])
    fig.text(0.33, 0.60, "+", fontsize=46, color=INK2, ha="center", va="center")
    fig.text(0.665, 0.60, "=", fontsize=46, color=INK2, ha="center", va="center")
    m0 = rig.geo.mirror_bearing(rig.ids[0], args.bearing)
    m1 = rig.geo.mirror_bearing(rig.ids[1], args.bearing)
    caption(fig, 0.04, 0.19, f"{rig.name[rig.ids[0]]} : pics à {fr(args.bearing, 0)}° et {fr(m0, 0)}° (miroir).   "
            f"{rig.name[rig.ids[1]]} : pics à {fr(args.bearing, 0)}° et {fr(m1, 0)}° (son miroir à elle).", size=14.5)
    caption(fig, 0.04, 0.145, f"Seule la vraie direction est commune : la moyenne donne {fr(found, 0)}°.", size=14.5,
            weight="bold")
    caption(fig, 0.04, 0.10, f"Vérification : le programme (CrossArrayLocator), sur la même scène simulée, trouve "
            f"{fr(program_bearing, 1)}°.", size=14.5)
    footer(fig, f"Simulation : son pur {fr(args.freq, 0)} Hz à {fr(args.far_m, 0)} m, direction {fr(args.bearing, 0)}° ; "
                f"chaque carte garde sa meilleure élévation (−60° à +80°). Pointillé = vraie direction.")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_frequency(rig, args, path, bearings):
    a = rig.ids[0]
    ahead = float(rig.geo.arrays[a].orientation_deg)
    src = rig.source(ahead, args.far_m)
    freqs = [float(v) for v in args.lobe_freqs.split(",")]
    from cross_array import CrossArrayLocator
    alias = CrossArrayLocator.from_config(rig.geo).max_direction_freq_hz
    fig = new_fig("6. Grave ou aigu : la largeur du faisceau",
                  f"Une carte fait {fr(2 * rig.radius(a) * 100, 1)} cm de large : plus la longueur d'onde est courte devant la carte, "
                  "plus le pic est étroit")
    ax = polar_axes(fig, [0.05, 0.08, 0.42, 0.66], f"{rig.name[a]} seule, son droit devant ({fr(ahead, 0)}°)")
    rows = []
    for k, f in enumerate(freqs):
        tau = rig.delays(a, src)
        A = np.exp(-2j * np.pi * f * tau)
        cov = np.outer(A, A.conj())
        m = rig.board_map(a, cov, f, bearings, elevations=[0.0])
        col = BLUES[min(k, len(BLUES) - 1)]
        polar_curve(ax, bearings, m, col, fill=False, label=f"{fr(f, 0)} Hz")
        k0 = int(np.argmin(np.abs(wrap(bearings - ahead))))
        width = 0.0
        while width < 180 and m[(k0 + int(width) + 1) % len(m)] >= 0.5 and m[(k0 - int(width) - 1) % len(m)] >= 0.5:
            width += 1.0  # contiguous main lobe around the source (bearings every 1 deg)
        rows.append((f, rig.c / f * 100, width))
    mark_true(ax, ahead, "")
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), frameon=False, fontsize=13, title="fréquence", title_fontsize=13)
    y = 0.70
    caption(fig, 0.62, y + 0.06, "Fréquence   longueur d'onde   lobe (P ≥ 0,5)", size=14.5, weight="bold")
    for f, lam_cm, wd in rows:
        lobe = "tout le tour" if wd >= 180 else f"± {fr(wd, 0)}°"
        caption(fig, 0.62, y, f"{fr(f, 0):>6} Hz        {fr(lam_cm, 0):>3} cm             {lobe}", size=14.5)
        y -= 0.045
    caption(fig, 0.62, y - 0.03,
            "Un faisceau large n'est pas imprécis : on ne lit\n"
            "pas la largeur, on cherche le SOMMET. Avec un bon\n"
            "rapport signal/bruit et la moyenne sur 1 s, le\n"
            "sommet se place à 1 ou 2° près.\n\n"
            f"Trop aigu (au-delà de ≈ {fr(alias, 0)} Hz pour une carte\n"
            "debout), les micros sont trop loin les uns des\n"
            "autres pour la longueur d'onde : de faux pics\n"
            "apparaissent (repliement). Le programme n'utilise\n"
            "pas ces fréquences pour la direction.", size=14)
    caption(fig, 0.62, 0.15, f"Le lobe de derrière ({fr((ahead + 180) % 360, 0)}°) est le miroir\nde la carte debout (image 4).",
            size=13, color=INK2)
    footer(fig, "Calcul sans bruit, dans le plan horizontal. La limite de repliement est celle calculée par le programme "
                "(max_direction_freq_hz).")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_noise(rig, args, path, bearings):
    f = args.freq
    src = rig.source(args.bearing, args.far_m)
    n_frames = max(2, int(round(3 * rig.cov_s / rig.block_s)))
    best = None
    for seed in range(args.seed, args.seed + args.noise_tries):  # rule: the try where one frame errs most
        rng = np.random.default_rng(seed)
        fr_ = rig.frames(src, f, n_frames, args.noise_snr_db, rng)
        single, avg = rig.covariances(fr_, f)
        ms = np.mean([rig.board_map(a, single[a], f, bearings) for a in rig.ids], axis=0)
        ma = np.mean([rig.board_map(a, avg[a], f, bearings) for a in rig.ids], axis=0)
        err_s = abs(wrap(bearings[np.argmax(ms)] - args.bearing))
        err_a = abs(wrap(bearings[np.argmax(ma)] - args.bearing))
        if err_a <= args.ok_deg and (best is None or err_s > best[0]):
            best = (err_s, err_a, ms, ma, seed)
    if best is None:
        raise SystemExit("no try with a good averaged result: lower --noise-snr-db")
    err_s, err_a, ms, ma, seed = best
    fig = new_fig("7. Le bruit, et pourquoi on fait la moyenne sur 1 seconde",
                  f"Son faible ({fr(args.noise_snr_db, 0)} dB sous le bruit sur chaque micro) : une seule trame de "
                  f"{fr(rig.block_s, 1)} s se trompe, la moyenne de {fr(rig.cov_s, 0)} s retrouve la direction")
    for k, (m, ttl, err) in enumerate([(ms, f"1 trame ({fr(rig.block_s, 1)} s)", err_s),
                                       (ma, f"Moyenne glissante ({fr(rig.cov_s, 0)} s)", err_a)]):
        ax = polar_axes(fig, [0.06 + k * 0.48, 0.15, 0.36, 0.62], ttl)
        polar_curve(ax, bearings, m / max(m.max(), 1e-9), BOTH)
        mark_true(ax, args.bearing, "")
        pk = bearings[np.argmax(m)]
        ax.plot([np.radians(pk)], [1.0], marker="o", ms=11, color=INK, zorder=6)
        caption(fig, 0.24 + k * 0.48, 0.115, f"pic à {fr(pk, 0)}° (erreur {fr(err, 0)}°)", size=15, ha="center", weight="bold")
    footer(fig, f"Simulation (bruit blanc, essai n° {seed}) ; courbe normalisée à son maximum. "
                f"Moyenne : C ← (1 − α) C + α · C_trame, α = {fr(rig.block_s, 1)} / {fr(rig.cov_s, 0)} (cov_average_s). Point noir = pic trouvé.")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_distance(rig, args, path):
    fig = new_fig("8. La distance : là où les rayons des deux cartes se croisent",
                  f"Chaque carte donne une direction (un rayon). Les cartes sont à "
                  f"{fr(np.linalg.norm(np.subtract(*[rig.geo.arrays[a].center for a in rig.ids])) * 100, 0)} cm "
                  "l'une de l'autre : de loin, les rayons sont presque parallèles")
    err = args.ray_err_deg
    for k, dist in enumerate([args.ray_near_m, args.ray_far_m]):
        ax = fig.add_axes([0.07 + k * 0.48, 0.22, 0.40, 0.56])
        s = rig.source(args.bearing, dist)[:2]
        for a in rig.ids:
            c = np.asarray(rig.geo.arrays[a].center)
            b = vector_to_bearing(s - c)
            L = dist * 1.6
            pts = [c, c + L * bearing_to_vector(b - err), c + L * bearing_to_vector(b + err)]
            ax.add_patch(Polygon(pts, closed=True, color=rig.color[a], alpha=0.18, lw=0))
            ax.plot(*np.c_[c, c + L * bearing_to_vector(b)], color=rig.color[a], lw=2)
        ax.scatter(*s, s=240, marker="*", color=INK, zorder=8)
        draw_boards(ax, rig, labels=(k == 0), scale=0.9, label_offset=0.18 * max(1.0, dist / 6))
        pad = max(0.6, 0.25 * dist)
        xs = [0, s[0]] + [rig.geo.arrays[a].center[0] for a in rig.ids]
        ys = [0, s[1]] + [rig.geo.arrays[a].center[1] for a in rig.ids]
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(color=GRID, lw=0.6)
        # depth uncertainty from the cones' overlap: dd ~ d^2 * dtheta / B_perp
        base = np.subtract(*[rig.geo.arrays[a].center for a in rig.ids[::-1]])
        u = bearing_to_vector(args.bearing)
        b_perp = abs(base[0] * u[1] - base[1] * u[0])
        dd = dist ** 2 * np.radians(err) / max(b_perp, 1e-6)
        ax.set_title(f"Source à {fr(dist, 0)} m : distance connue à ± {fr(min(dd, 999), 1 if dd < 10 else 0)} m", fontsize=16)
    caption(fig, 0.04, 0.135, f"Cônes = ± {fr(err, 0)}° d'erreur sur chaque direction.  Erreur de distance ≈ d² · δθ / B⊥ "
            "(B⊥ : écart entre les cartes vu depuis la source).", size=14.5)
    caption(fig, 0.04, 0.09, f"C'est pourquoi le programme n'utilise les rayons que sous {fr(rig.geo.cfg.get('cross_array', {}).get('ray_bearing_below_m', 3.0), 0)} m "
            "(ray_bearing_below_m) ; plus loin, il donne la direction seule.", size=14.5, weight="bold")
    footer(fig, "Calcul géométrique avec les positions de la calibration du 08/12.")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def img_summary(rig, args, path):
    cfg = rig.geo.cfg
    td, ca, tr = cfg.get("target_detection", {}), cfg.get("cross_array", {}), cfg.get("tracking", {})
    n_mics = sum(len(p) for p in rig.P.values())
    n_pairs = sum(len(p) * (len(p) - 1) // 2 for p in rig.P.values())
    steps = [
        ("Micros", f"{len(rig.ids)} cartes UMA-8,\n{n_mics} micros à {fr(rig.fs / 1000, 1)} kHz,\nblocs de {fr(rig.block_s, 1)} s", "1, 2"),
        ("Détection", f"FFT (fenêtre de Hann) ;\nun son pur à f₀ s'il dépasse\nle bruit de {fr(td.get('snr_threshold_db', 12), 0)} dB", ""),
        ("Phase (PHAT)", "à f₀ : une flèche par\nmicro, longueur 1\n(seul l'angle compte)", "3"),
        ("Moyenne", f"covariance des phases\nmoyennée sur {fr(rig.cov_s, 0)} s", "7"),
        ("Beamforming", f"SRP-PHAT, {n_pairs} paires\ninternes ; cap tous les 2°,\nélévation par carte", "4, 6"),
        ("2 cartes", "moyenne des deux\ncartes : le miroir\ndisparaît", "5"),
        ("Résultat", f"cap (+ hauteur) ;\ndistance par les rayons\nsi < {fr(ca.get('ray_bearing_below_m', 3), 0)} m", "8"),
        ("Suivi", "filtre de Kalman :\n" + ("activé" if tr.get("enabled") else "désactivé (config)"), ""),
    ]
    fig = new_fig("Résumé : le parcours d'un son dans le programme",
                  "De la vibration de l'air jusqu'au cap affiché (réglages lus dans rig_config.json)")
    n = len(steps)
    cols = 4
    for k, (head, body, img) in enumerate(steps):
        r, cidx = divmod(k, cols)
        x = 0.04 + cidx * 0.24
        y = 0.56 - r * 0.29
        box = FancyBboxPatch((x, y), 0.20, 0.235, boxstyle="round,pad=0.008,rounding_size=0.015", transform=fig.transFigure,
                             fc="#f4f8fd", ec=FRONT if k < n - 1 else GRID, lw=1.6)
        fig.add_artist(box)
        fig.text(x + 0.012, y + 0.215, f"{k + 1}. {head}", fontsize=17, weight="bold", color=INK, va="top")
        fig.text(x + 0.012, y + 0.155, body, fontsize=13.5, color=INK, va="top", linespacing=1.45)
        if img:
            fig.text(x + 0.012, y + 0.012, ("images " if "," in img else "image ") + img, fontsize=12, color=INK2, va="bottom")
        if k < n - 1 and cidx < cols - 1:
            fig.add_artist(FancyArrowPatch((x + 0.203, y + 0.12), (x + 0.237, y + 0.12), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=18, color=INK2, lw=1.8))
    # row 1 -> row 2, in the gap between the rows
    fig.add_artist(FancyArrowPatch((0.04 + 3 * 0.24 + 0.10, 0.555), (0.04 + 0.10, 0.56 - 0.29 + 0.24), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=18, color=INK2, lw=1.6))
    caption(fig, 0.04, 0.17, "Les 3 formules à retenir :", size=15, weight="bold")
    caption(fig, 0.04, 0.125, "retard   τ_m = − (p_m · u) / c          phase   Δφ = 2π f Δτ          "
            "puissance   P(θ) = moyenne des paires de Re[ C_ij · e^(+j2πf(τ_i − τ_j)) ]", size=14.5)
    footer(fig, "Chaque étape a son image dans ce dossier (01 à 08).")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def program_bearing(geo, args):
    """Bearing found by the program itself (CrossArrayLocator) on the simulated rig, same scene."""
    from audio_manager import MultiDeviceAudioManager
    from cross_array import CrossArrayLocator
    rig = Rig(geo)
    mgr = MultiDeviceAudioManager(geo, simulate=True)
    mgr.sim_speed_rad_per_s = 0.0
    mgr.start(array_ids=list(geo.arrays))
    s = rig.source(args.bearing, args.far_m)
    mgr.sim_target_height_m = float(s[2])
    mgr.set_simulation_target(x=float(s[0]), y=float(s[1]), freq_hz=args.freq, snr_db=args.program_snr_db)
    loc = CrossArrayLocator.from_config(geo)
    loc.reset()
    res = None
    for _ in range(int(round(rig.cov_s / rig.block_s)) + 2):
        blocks, residual, _ = mgr.get_aligned_blocks()
        res = loc.estimate(blocks, args.freq, residual)
    mgr.stop()
    return float(res.bearing_deg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(ROOT, "rig_config.json"))
    p.add_argument("--out", default=os.path.join(HERE, "beamforming_fr"))
    p.add_argument("--freq", type=float, default=3000.0, help="tone of the examples (Hz)")
    p.add_argument("--bearing", type=float, default=60.0, help="direction of the example source (deg)")
    p.add_argument("--near-m", type=float, default=1.2, help="image 1: near source distance from the rig centre")
    p.add_argument("--far-m", type=float, default=20.0, help="far source distance (m)")
    p.add_argument("--view-m", type=float, default=1.3, help="image 1: half width of the view (m)")
    p.add_argument("--lobe-freqs", default="1000,1500,3000", help="image 6: frequencies compared")
    p.add_argument("--noise-snr-db", type=float, default=-34.0, help="image 7: per-mic SNR in the time domain")
    p.add_argument("--noise-tries", type=int, default=30, help="image 7: simulated tries to pick the example from")
    p.add_argument("--ok-deg", type=float, default=4.0, help="image 7: averaged result counted as right below this error")
    p.add_argument("--program-snr-db", type=float, default=15.0, help="image 5: SNR of the program check")
    p.add_argument("--ray-near-m", type=float, default=2.0)
    p.add_argument("--ray-far-m", type=float, default=30.0)
    p.add_argument("--ray-err-deg", type=float, default=2.0, help="image 8: bearing error of each board (deg)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    geo = RigGeometry(args.config)
    rig = Rig(geo)
    os.makedirs(args.out, exist_ok=True)
    bearings = np.arange(0.0, 360.0, 1.0)
    src = rig.source(args.bearing, args.far_m)
    rng = np.random.default_rng(args.seed)
    n_frames = int(round(rig.cov_s / rig.block_s))
    frames = rig.frames(src, args.freq, n_frames, args.program_snr_db, rng)
    _, avg = rig.covariances(frames, args.freq)
    maps = {a: rig.board_map(a, avg[a], args.freq, bearings) for a in rig.ids}
    combined = np.mean([maps[a] for a in rig.ids], axis=0)
    prog = program_bearing(geo, args)

    out = lambda name: os.path.join(args.out, name)  # noqa: E731
    img_waves(rig, args, out("01_onde.png"))
    img_delays(rig, args, out("02_retards.png"))
    img_phase(rig, args, out("03_phase.png"))
    img_steer(rig, args, out("04_beamforming.png"), bearings, maps[rig.ids[0]])
    img_two_boards(rig, args, out("05_deux_cartes.png"), bearings, maps, combined, prog)
    img_frequency(rig, args, out("06_frequence.png"), bearings)
    img_noise(rig, args, out("07_bruit_moyenne.png"), bearings)
    img_distance(rig, args, out("08_distance.png"))
    img_summary(rig, args, out("00_resume.png"))
    print(f"combined map peak {bearings[np.argmax(combined)]:.0f} deg, program {prog:.1f} deg, true {args.bearing:.0f} deg")
    print("images in", args.out)


if __name__ == "__main__":
    main()
