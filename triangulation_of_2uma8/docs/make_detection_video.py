#!/usr/bin/env python3
"""Vidéo explicative en français : propagation de l'onde, arrivée aux micros, détection et
localisation avec les deux UMA-8, avec les équations.

La géométrie (position, orientation, rotation, hauteur des cartes) est lue dans rig_config.json,
comme le programme de détection. Le son d'exemple (fréquence, direction, distance, hauteur) se
règle par les options.

    python3 docs/make_detection_video.py [--out docs/video_detection_fr.mp4] [--freq 1500]
                                         [--bearing 40] [--distance 2] [--height 0.6] [--preview]

--preview écrit seulement une image du milieu de chaque scène (docs/video_preview/), pour vérifier.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import textwrap
from multiprocessing import Pool

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from geometry import RigGeometry, bearing_to_vector  # noqa: E402
from target_detector import TargetDetector  # noqa: E402
from tracking import BearingKalman  # noqa: E402

W, H = 1280, 720
BG, PANEL, FG, MUTED = "#0d1117", "#161b22", "#e6edf3", "#8b949e"
COL = {"front": "#3fb950", "left": "#58a6ff"}
NAME = {"front": "UMA-8 avant", "left": "UMA-8 gauche"}
SRC, ACC, YEL, RED = "#ff7b72", "#d2a8ff", "#e3b341", "#f85149"
WAVE = LinearSegmentedColormap.from_list("wave", ["#1f6feb", "#0d1117", "#f0883e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
TOTAL = 10


# --------------------------------------------------------------------------------------------
# Context: rig geometry from rig_config.json and the example source
# --------------------------------------------------------------------------------------------
def make_ctx(opts):
    geo = RigGeometry(os.path.join(ROOT, "rig_config.json"))
    ids = [a for a in ("front", "left") if a in geo.arrays]
    chans = {a: sorted(geo.arrays[a].mic_positions) for a in ids}
    mics = {a: np.array([geo.mic_position_3d(a, ch) for ch in chans[a]]) for a in ids}
    b = np.deg2rad(opts["bearing"])
    src = np.array([opts["distance"] * np.sin(b), opts["distance"] * np.cos(b), opts["height"]])
    c = geo.sound_speed
    tau = {a: np.linalg.norm(mics[a] - src, axis=1) / c for a in ids}
    n_mic = {a: len(chans[a]) for a in ids}
    n_pair = {a: n * (n - 1) // 2 for a, n in n_mic.items()}
    fs = int(geo.cfg.get("sample_rate", 44100))
    det = TargetDetector.from_config(geo.cfg, fs)
    cov_s = float(geo.cfg.get("cross_array", {}).get("cov_average_s", 0.0) or 0.0)
    return dict(geo=geo, ids=ids, chans=chans, mics=mics, src=src, f0=opts["freq"], c=c, tau=tau,
                lam=c / opts["freq"], fps=opts["fps"], opts=opts, n_mic=n_mic, n_pair=n_pair,
                n_all=sum(n_mic.values()), pairs_all=sum(n_pair.values()), fs=fs, det=det, cov_s=cov_s)


def fr(x, nd=1):
    """Number with a French decimal comma."""
    return f"{x:.{nd}f}".replace(".", ",")


def nbsp(text):
    """French spacing: the space before ; : ? ! and inside « » never breaks a line."""
    for a, b in ((" ;", "\u00a0;"), (" :", "\u00a0:"), (" ?", "\u00a0?"), (" !", "\u00a0!"),
                 ("« ", "«\u00a0"), (" »", "\u00a0»")):
        text = text.replace(a, b)
    return text


def ease(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3 - 2 * x)


def appear(t, t0, dur=0.6):
    return ease((t - t0) / dur)


# --------------------------------------------------------------------------------------------
# Frame writer and common layout
# --------------------------------------------------------------------------------------------
class Video:
    def __init__(self, path, fps):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
             "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)

    def add(self, fig):
        fig.canvas.draw()
        self.p.stdin.write(fig.canvas.buffer_rgba().tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class Scene:
    def __init__(self, ctx, num, title, caption, duration, total=None):
        self.ctx, self.duration = ctx, duration
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        f = self.fig
        f.text(0.03, 0.945, f"{num}/{total or TOTAL}", color=ACC, size=17, weight="bold", va="center")
        f.text(0.1, 0.945, title, color=FG, size=21, weight="bold", va="center")
        f.add_artist(Rectangle((0.03, 0.905), 0.94, 0.002, transform=f.transFigure, color="#30363d"))
        f.add_artist(FancyBboxPatch((0.03, 0.018), 0.94, 0.105, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    transform=f.transFigure, facecolor=PANEL, edgecolor="#30363d", zorder=-5))
        self.caption = f.text(0.045, 0.07, "\n".join(textwrap.wrap(nbsp(caption), 118)), color=FG, size=14,
                              va="center", linespacing=1.35)
        self.fade = f.add_artist(Rectangle((0, 0), 1, 1, transform=f.transFigure, color="black", zorder=1000))

    def eq_panel(self, items, x0=0.615, y0=0.15, w=0.365, h=0.74, title="Équations", size=16, gap=None):
        """Right-hand panel: list of (start_time, text) lines that fade in."""
        f = self.fig
        f.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    transform=f.transFigure, facecolor=PANEL, edgecolor="#30363d", zorder=-5))
        f.text(x0 + 0.015, y0 + h - 0.035, title, color=ACC, size=15, weight="bold", va="center")
        gap = gap or (h - 0.09) / max(1, len(items))
        arts = []
        for k, (t0, txt, *style) in enumerate(items):
            st = dict(color=FG, size=size)
            if style:
                st.update(style[0])
            a = f.text(x0 + 0.02, y0 + h - 0.09 - k * gap, txt, va="center", **st)
            arts.append((t0, a))
        return arts

    def run(self, path, update, fps, preview_t=None):
        if preview_t is not None:
            update(preview_t)
            self.fade.set_alpha(0.0)
            self.fig.savefig(path, facecolor=BG)
            plt.close(self.fig)
            return
        n = int(round(self.duration * fps))
        vid = Video(path, fps)
        for k in range(n):
            t = k / fps
            update(t)
            self.fade.set_alpha(max(0.0, 1.0 - t / 0.45, 1.0 - (self.duration - t) / 0.35))
            vid.add(self.fig)
        vid.close()
        plt.close(self.fig)


def fade_items(arts, t):
    for t0, a in arts:
        a.set_alpha(appear(t, t0))


def draw_rig(ax, ctx, lw=3.0, ms=26, labels=True, normals=0.12, label_size=11, label_off=None):
    """Top view of both standing boards: segment, projected mics and face normal."""
    geo, out = ctx["geo"], {}
    for a in ctx["ids"]:
        arr = geo.arrays[a]
        r = float(geo.cfg["arrays"][a].get("radius_m", 0.04275))
        ori = np.deg2rad(arr.orientation_deg)
        u = np.array([np.cos(ori), -np.sin(ori)])
        c = np.asarray(arr.center, float)
        ax.plot(*np.c_[c - r * u, c + r * u], color=COL[a], lw=lw, solid_capstyle="round", zorder=5)
        pts = ctx["mics"][a][:, :2]
        sc = ax.scatter(pts[:, 0], pts[:, 1], s=ms, color=COL[a], edgecolor="white", linewidth=0.6, zorder=6)
        if normals:
            n = bearing_to_vector(arr.orientation_deg)
            ax.annotate("", xy=c + normals * n, xytext=c, zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=COL[a], lw=1.6, alpha=0.8))
        if labels:
            off = {"front": (0.02, 0.05), "left": (-0.03, 0.07), **(label_off or {})}[a]
            ax.text(c[0] + off[0], c[1] + off[1], NAME[a], color=COL[a], size=label_size, weight="bold",
                    ha="center" if a == "left" else "left", zorder=7)
        out[a] = sc
    return out


def map_axes(fig, rect, xlim, ylim, grid=True, bottom=0.2):
    x, y, w, h = rect
    if y < bottom:  # keep the x label above the caption box
        y, h = bottom, h - (bottom - y)
    ax = fig.add_axes([x, y, w, h], facecolor=BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_color("#30363d")
    ax.tick_params(colors=MUTED, labelsize=9)
    if grid:
        ax.grid(color="#21262d", lw=0.8)
    ax.set_xlabel("x (m)  → droite", color=MUTED, size=10)
    ax.set_ylabel("y (m)  → avant (0°)", color=MUTED, size=10)
    return ax


# --------------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------------
def scene_intro(ctx, path, preview):
    sc = Scene(ctx, 1, "Localiser un son avec deux UMA-8",
               "Cette vidéo suit le son du téléphone : comment l'onde voyage dans l'air, comment elle atteint "
               f"les {ctx['n_all']} micros, et comment le programme en déduit la direction (avec les équations).", 7.0)
    f = sc.fig
    f.text(0.5, 0.80, "De l'onde dans l'air jusqu'à la direction affichée", color=FG, size=26, weight="bold",
           ha="center")
    steps = ["L'onde sonore se propage dans l'espace", f"Elle atteint les {ctx['n_all']} micros à des instants différents",
             "Détection : un pic au-dessus du bruit", "Les phases entre micros d'une même carte",
             "La carte de puissance de chaque UMA-8", "Les rayons des deux cartes se croisent",
             "Le suivi dans le temps (filtre de Kalman)", "Les limites à connaître", "Résumé"]
    arts = []
    for k, s in enumerate(steps):
        arts.append((0.8 + 0.4 * k, f.text(0.30, 0.68 - k * 0.058, f"{k + 2}.  {s}", color=FG, size=17)))
    note = f.text(0.5, 0.16, "Montage réel : deux UMA-8 debout, géométrie de rig_config.json (calibration par claps)",
                  color=MUTED, size=13, ha="center")

    def update(t):
        fade_items(arts, t)
        note.set_alpha(appear(t, 4.5))
    sc.run(path, update, ctx["fps"], preview)


def scene_rig(ctx, path, preview):
    geo = ctx["geo"]
    fa, la = geo.arrays["front"], geo.arrays["left"]
    sc = Scene(ctx, 2, "Le montage : deux UMA-8 debout",
               "Chaque UMA-8 a 7 micros : 1 au centre et 6 sur un cercle de rayon r = 4,3 cm. Les cartes sont "
               "debout : vues de dessus, leurs micros sont alignés sur un petit segment. Les positions viennent "
               "de la calibration par claps.", 12.0)
    f = sc.fig
    ax = map_axes(f, [0.06, 0.17, 0.52, 0.7], (-0.45, 0.25), (-0.38, 0.22))
    draw_rig(ax, ctx, normals=0.13)
    ax.annotate("", xy=(0.0, 0.2), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, ls="--"))
    ax.text(0.006, 0.19, "0° (avant)", color=MUTED, size=10)
    ax.annotate("", xy=(0.22, 0.0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, ls="--"))
    ax.text(0.17, 0.012, "90°", color=MUTED, size=10)
    txt_f = ax.text(0.03, -0.09, f"centre (0 ; 0)\nH = {fr(fa.mic_heights[0], 2)} m\nface → {fr(fa.orientation_deg)}°",
                    color=COL["front"], size=10)
    txt_l = ax.text(la.center[0] - 0.17, la.center[1] - 0.15,
                    f"centre ({fr(la.center[0], 2)} ; {fr(la.center[1], 2)}) m\nH = {fr(la.mic_heights[0], 2)} m\n"
                    f"face → {fr(la.orientation_deg)}°", color=COL["left"], size=10)
    # Right panel: one board seen from the front, then the equations
    f.add_artist(FancyBboxPatch((0.615, 0.15), 0.365, 0.74, boxstyle="round,pad=0.004,rounding_size=0.012",
                                transform=f.transFigure, facecolor=PANEL, edgecolor="#30363d", zorder=-5))
    f.text(0.63, 0.855, "Une carte vue de face (debout)", color=ACC, size=15, weight="bold", va="center")
    bx = f.add_axes([0.64, 0.46, 0.3, 0.36], facecolor=PANEL)
    bx.set_aspect("equal")
    bx.axis("off")
    r = float(geo.cfg["arrays"]["front"].get("radius_m", 0.04275))
    roll = float(geo.cfg["arrays"]["front"].get("roll_deg", 0.0))
    bx.add_patch(Circle((0, 0), r * 1.45, facecolor="#1c2128", edgecolor="#30363d", lw=2))
    angles = {4: 10.0, 5: 70.0, 6: 130.0, 1: 190.0, 2: 250.0, 3: 310.0}
    for ch, a in angles.items():
        p = r * np.array([np.cos(np.deg2rad(a - roll)), np.sin(np.deg2rad(a - roll))])
        bx.add_patch(Circle(p, r * 0.12, color=COL["front"]))
        bx.text(*(p * 1.28), f"{ch}", color=FG, size=9, ha="center", va="center")
    bx.add_patch(Circle((0, 0), r * 0.12, color=COL["front"]))
    bx.plot([-r * 1.7, r * 1.7], [0, 0], color=MUTED, lw=0.8, ls="--")
    bx.text(r * 1.72, 0, " horizontale (h)", color=MUTED, size=9, va="center")
    bx.annotate("", xy=(0, r * 1.75), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    bx.text(0, r * 1.8, "haut (z)", color=MUTED, size=9, ha="center")
    bx.set_xlim(-r * 2.6, r * 2.9)
    bx.set_ylim(-r * 1.9, r * 2.1)
    eqs = [(3.0, r"$h_m = r\,\cos(\alpha_m-\rho)$"), (4.0, r"$z_m = H + r\,\sin(\alpha_m-\rho)$"),
           (5.0, r"$\mathbf{p}_m = \mathbf{c} + h_m\,\mathbf{u} + z_m\,\mathbf{e}_z$"),
           (6.5, r"$\alpha_m$ : angle du micro sur le cercle,  $\rho$ : rotation", {"size": 11, "color": MUTED}),
           (6.5, r"$\mathbf{u}$ : axe horizontal de la carte,  $\mathbf{c}$ : son centre", {"size": 11, "color": MUTED})]
    arts = []
    for k, (t0, txt, *st) in enumerate(eqs):
        s = dict(color=FG, size=16)
        if st:
            s.update(st[0])
        arts.append((t0, f.text(0.635, 0.40 - k * 0.055, txt, va="center", **s)))

    def update(t):
        fade_items(arts, t)
        txt_f.set_alpha(appear(t, 1.5))
        txt_l.set_alpha(appear(t, 2.0))
    sc.run(path, update, ctx["fps"], preview)


def wave_field(ctx, X, Y, front, z_plane, lead=True, spread=True):
    s, lam = ctx["src"], ctx["lam"]
    R = np.sqrt((X - s[0]) ** 2 + (Y - s[1]) ** 2 + (z_plane - s[2]) ** 2)
    val = np.sin(2 * np.pi * (front - R) / lam)
    amp = np.minimum(1.0, 0.45 / np.maximum(R, 1e-3)) if spread else 1.0
    if lead:
        val = val * np.clip((front - R) / (0.6 * lam), 0.0, 1.0)
    return val * amp


def scene_propagation(ctx, path, preview):
    c, lam, f0, s = ctx["c"], ctx["lam"], ctx["f0"], ctx["src"]
    sc = Scene(ctx, 3, "L'onde se propage dans l'espace",
               f"Le téléphone émet un son pur à {fr(f0, 0)} Hz. L'onde part en sphères autour de lui à {fr(c, 0)} m/s ; "
               "son amplitude diminue en 1/r. Ici le temps est ralenti environ 1000 fois.", 13.0)
    f = sc.fig
    xl, yl = (-0.7, 2.3), (-0.55, 2.15)
    ax = map_axes(f, [0.05, 0.15, 0.55, 0.74], xl, yl, grid=False)
    nx, ny = 460, 414
    X, Y = np.meshgrid(np.linspace(*xl, nx), np.linspace(*yl, ny))
    z_plane = float(np.mean(np.concatenate([m[:, 2] for m in ctx["mics"].values()])))
    img = ax.imshow(np.zeros((ny, nx)), extent=(*xl, *yl), origin="lower", cmap=WAVE, vmin=-1, vmax=1,
                    interpolation="bilinear", zorder=1)
    dots = draw_rig(ax, ctx, lw=2.5, ms=10, normals=0.18, label_size=10)
    ax.scatter([s[0]], [s[1]], marker="*", s=260, color=SRC, edgecolor="white", zorder=8)
    ax.text(s[0] + 0.07, s[1] + 0.06, f"téléphone\n$f_0$ = {fr(f0, 0)} Hz", color=SRC, size=11, zorder=8,
            bbox=dict(facecolor=BG, edgecolor="none", alpha=0.75, pad=2))
    d = np.linalg.norm(s[:2])
    v = d / 6.5  # the front reaches the rig after 6.5 s of video
    slow = c / v
    timer = ax.text(xl[0] + 0.05, yl[1] - 0.12, "", color=FG, size=11, zorder=9,
                    bbox=dict(facecolor=BG, edgecolor="#30363d", alpha=0.8))
    # wavelength bracket, away from the rig
    dirn = np.array([np.sin(np.deg2rad(150)), np.cos(np.deg2rad(150))])
    p1, p2 = s[:2] + 0.25 * dirn, s[:2] + (0.25 + lam) * dirn
    lam_arr = ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<->", color=YEL, lw=1.6), zorder=9)
    lam_txt = ax.text(*(0.5 * (p1 + p2) + np.array([0.07, 0.0])), f"λ = {fr(lam * 100)} cm", color=YEL, size=11,
                      ha="left", va="center", zorder=9)
    dist_m = {a: np.linalg.norm(ctx["mics"][a] - s, axis=1) for a in ctx["ids"]}
    arts = sc.eq_panel([(1.0, r"$s(t) = A\,\sin(2\pi f_0\, t)$"),
                        (2.5, r"$p(\mathbf{x},t) = \dfrac{A}{r}\,\sin\!\left(2\pi f_0\left(t-\dfrac{r}{c}\right)\right)$"),
                        (3.5, r"$r = \|\mathbf{x}-\mathbf{x}_s\|$   (distance à la source)", {"size": 14}),
                        (5.0, rf"$c = {c:.0f}$ m/s"),
                        (6.0, rf"$\lambda = c/f_0 = {fr(lam * 100).replace(',', '{,}')}$ cm"),
                        (8.0, "Un front d'onde = points de même phase :", {"size": 12, "color": MUTED}),
                        (8.0, "le son arrive à chaque micro au temps r/c", {"size": 12, "color": MUTED})])

    def update(t):
        front = v * t
        img.set_data(wave_field(ctx, X, Y, front, z_plane))
        timer.set_text(nbsp(f"temps réel : {fr(front / c * 1000, 2)} ms   (ralenti ×{slow:.0f})"))
        for a, sct in dots.items():
            hit = dist_m[a] < front
            sct.set_facecolor([YEL if h else COL[a] for h in hit])
            sct.set_sizes([40 if h else 10 for h in hit])
        lam_arr.set_alpha(appear(t, 4.0))
        lam_txt.set_alpha(appear(t, 4.0))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_arrival(ctx, path, preview):
    c, lam, f0, s, tau = ctx["c"], ctx["lam"], ctx["f0"], ctx["src"], ctx["tau"]
    geo = ctx["geo"]
    r = float(geo.cfg["arrays"]["front"].get("radius_m", 0.04275))
    sc = Scene(ctx, 4, "L'onde atteint les micros",
               "L'onde n'atteint pas tous les micros en même temps. Ces retards, de quelques dizaines à quelques "
               "centaines de microsecondes, contiennent la direction de la source.", 15.0)
    f = sc.fig
    xl, yl = (-0.42, 0.2), (-0.36, 0.16)
    ax = map_axes(f, [0.05, 0.15, 0.53, 0.74], xl, yl, grid=False)
    nx, ny = 420, 352
    X, Y = np.meshgrid(np.linspace(*xl, nx), np.linspace(*yl, ny))
    z_plane = float(np.mean(np.concatenate([m[:, 2] for m in ctx["mics"].values()])))
    img = ax.imshow(np.zeros((ny, nx)), extent=(*xl, *yl), origin="lower", cmap=WAVE, vmin=-1.2, vmax=1.2,
                    interpolation="bilinear", zorder=1, alpha=0.9)
    dots = draw_rig(ax, ctx, lw=3, ms=60, normals=0.08)
    dirn = s[:2] / np.linalg.norm(s[:2])
    tail = np.array([xl[0] + 0.3 * (xl[1] - xl[0]), yl[0] + 0.62 * (yl[1] - yl[0])])
    head = tail + 0.12 * dirn
    ax.annotate("", xy=head, xytext=tail, arrowprops=dict(arrowstyle="-|>", color=SRC, lw=2), zorder=9)
    ax.text(head[0], head[1] + 0.012, f"vers la source ({fr(ctx['opts']['bearing'], 0)}°, "
            f"{fr(ctx['opts']['distance'])} m)", color=SRC, size=10, ha="center", va="bottom", zorder=9,
            bbox=dict(facecolor=BG, edgecolor="none", alpha=0.7, pad=1.5))
    v = 0.05  # crest speed in the video (m/s)
    slow = c / v
    # three microphones to compare: east and west ends of the front board, centre of the left one
    fm = ctx["mics"]["front"]
    i_e, i_w = int(np.argmax(fm[:, 0])), int(np.argmin(fm[:, 0]))
    sel = [("front", i_e, "avant, bout est"), ("front", i_w, "avant, bout ouest"), ("left", 0, "gauche, centre")]
    ring = ax.scatter([ctx["mics"][a][i, 0] for a, i, _ in sel], [ctx["mics"][a][i, 1] for a, i, _ in sel], s=260,
                      facecolor="none", edgecolor=[YEL, ACC, "#ffa657"], linewidth=2, zorder=8)
    # signals panel (real time, microseconds)
    f.add_artist(FancyBboxPatch((0.615, 0.15), 0.365, 0.74, boxstyle="round,pad=0.004,rounding_size=0.012",
                                transform=f.transFigure, facecolor=PANEL, edgecolor="#30363d", zorder=-5))
    sx = f.add_axes([0.735, 0.585, 0.23, 0.245], facecolor=PANEL)
    sx.tick_params(colors=MUTED, labelsize=8)
    for sp in sx.spines.values():
        sp.set_color("#30363d")
    T = 1.0 / f0
    tt = np.linspace(0, 1.5 * T, 600)
    t_ref = min(tau[a][i] for a, i, _ in sel)
    cols = [YEL, ACC, "#ffa657"]
    crest = []
    for k, (a, i, lab) in enumerate(sel):
        dt = tau[a][i] - t_ref
        sx.plot(tt * 1e6, np.sin(2 * np.pi * f0 * (tt - dt)) + 2.4 * (2 - k), color=cols[k], lw=1.6)
        tc = dt + T / 4  # first crest
        crest.append(tc)
        sx.plot([tc * 1e6] * 2, [2.4 * (2 - k) - 1.1, 2.4 * (2 - k) + 1.1], color=cols[k], lw=1, ls="--")
    sx.set_yticks([2.4 * (2 - k) for k in range(len(sel))], [lab for _, _, lab in sel], size=9)
    for k, tl in enumerate(sx.get_yticklabels()):
        tl.set_color(cols[k])
    sx.set_xlim(0, 1.5 * T * 1e6)
    sx.set_xlabel("temps réel (µs)", color=MUTED, size=9)
    cursor = sx.axvline(0, color=FG, lw=1)
    d1 = (crest[1] - crest[0]) * 1e6
    d2 = (crest[2] - crest[0]) * 1e6
    f.text(0.63, 0.865, "Signal reçu par 3 micros", color=ACC, size=14, weight="bold", va="center")
    dtxt = f.text(0.635, 0.485, f"Δτ (est → ouest, carte avant) = {d1:+.0f} µs\n"
                                f"Δτ (est avant → centre gauche) = {d2:+.0f} µs", color=FG, size=11, va="center")
    eqs = [(2.0, r"$\tau_m = \dfrac{\|\mathbf{x}_s-\mathbf{p}_m\|}{c}$"),
           (3.5, r"$\Delta\tau_{ij} = \tau_i-\tau_j \approx -\dfrac{(\mathbf{p}_i-\mathbf{p}_j)\cdot\mathbf{u}(\theta,\varphi)}{c}$"),
           (5.0, r"$\mathbf{u} = (\sin\theta\cos\varphi,\ \cos\theta\cos\varphi,\ \sin\varphi)$"),
           (6.5, rf"dans une carte : $|\Delta\tau_{{ij}}| \leq 2r/c = {2 * r / c * 1e6:.0f}$ µs", {"size": 13})]
    arts = []
    for k, (t0, txt, *st) in enumerate(eqs):
        stl = dict(color=FG, size=15)
        if st:
            stl.update(st[0])
        arts.append((t0, f.text(0.635, 0.40 - k * 0.07, txt, va="center", **stl)))
    dist_m = {a: np.linalg.norm(ctx["mics"][a] - s, axis=1) for a in ctx["ids"]}

    def update(t):
        front = v * t + np.linalg.norm(s[:2]) + 0.6  # the wave already fills the view
        img.set_data(wave_field(ctx, X, Y, front, z_plane, lead=False, spread=False))
        for a, sct in dots.items():
            val = np.sin(2 * np.pi * (front - dist_m[a]) / lam)
            sct.set_facecolor([YEL if x > 0.85 else COL[a] for x in val])
            sct.set_sizes([150 if x > 0.85 else 60 for x in val])
        t_real = (front / c) % (1.5 * T)
        cursor.set_xdata([t_real * 1e6] * 2)
        ring.set_alpha(appear(t, 6.0))
        dtxt.set_alpha(appear(t, 7.0))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_detection(ctx, path, preview):
    geo, f0 = ctx["geo"], ctx["f0"]
    band = geo.cfg.get("default_detection", {})
    lo, hi = float(band.get("target_low_hz", 1000.0)), float(band.get("target_high_hz", 4000.0))
    det = ctx["det"]
    thr = det.snr_threshold_db
    sc = Scene(ctx, 5, "Détection : y a-t-il un son à suivre ?",
               f"On fait la moyenne du spectre des {ctx['n_all']} micros. Un son est détecté quand un pic dépasse le bruit autour "
               f"de lui d'au moins {fr(thr, 0)} dB ; le programme se verrouille alors sur sa fréquence.", 12.0)
    f = sc.fig
    ax = f.add_axes([0.07, 0.2, 0.51, 0.66], facecolor=BG)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("fréquence (Hz)", color=MUTED)
    ax.set_ylabel("puissance moyenne (dB)", color=MUTED)
    fs = ctx["fs"]
    n = int(round(fs * float(geo.cfg.get("target_detection", {}).get("integration_s", 0.2))))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    m = (freqs > 300) & (freqs < 4600)
    fx = freqs[m]
    rng = np.random.default_rng(3)
    base = -95 - 8 * np.log10(fx / 300)
    for hz in (600, 700, 900, 1000, 1100, 2700):
        base = base + 9 * np.exp(-0.5 * ((fx - hz) / 6) ** 2)
    ax.axvspan(lo, hi, color="#1f6feb", alpha=0.08)
    ax.text(lo + 20, -52, f"bande surveillée {fr(lo, 0)}–{fr(hi, 0)} Hz", color="#58a6ff", size=10)
    ax.set_xlim(300, 4600)
    ax.set_ylim(-110, -50)
    line, = ax.plot(fx, base, color=FG, lw=1)
    floor_l, = ax.plot([], [], color="#a5d6ff", lw=1.6, ls="--", zorder=4)
    thr_l, = ax.plot([], [], color=YEL, lw=1.2, ls=":")
    peak = ax.scatter([], [], s=80, color=SRC, zorder=5)
    lab = ax.text(0, 0, "", color=SRC, size=11, weight="bold")
    lock = ax.text(0.98, 0.95, "", transform=ax.transAxes, ha="right", va="top", size=14, weight="bold",
                   bbox=dict(facecolor=BG, edgecolor="#30363d"))
    ax.legend([line, floor_l, thr_l], ["spectre moyen", "bruit local (médiane)", f"seuil = bruit + {thr:.0f} dB"],
              loc="lower left", facecolor=PANEL, edgecolor="#30363d", labelcolor=FG, fontsize=9)
    arts = sc.eq_panel([(1.0, r"$X_m(f) = \sum_n x_m[n]\,w[n]\,e^{-j2\pi f n/F_s}$"),
                        (2.5, rf"$P(f) = \dfrac{{1}}{{{ctx['n_all']}}}\sum_{{m=1}}^{{{ctx['n_all']}}}|X_m(f)|^2$"),
                        (4.0, rf"$\mathrm{{SNR}} = 10\,\log_{{10}}\dfrac{{P(f_0)}}{{\mathrm{{med}}\,P(f_0\pm {det.noise_hz:g}\ \mathrm{{Hz}})}}$",
                         {"size": 14}),
                        (5.5, rf"détecté si $\mathrm{{SNR}} \geq {thr:g}$ dB, {det.lock_frames} fois de suite", {"size": 14}),
                        (7.0, rf"verrouillé : recherche limitée à $f_0 \pm {det.track_hz:g}$ Hz", {"size": 14}),
                        (8.5, rf"$w[n]$ : fenêtre de Hann,  $F_s$ = {fs:,} Hz".replace(",", " "), {"size": 12, "color": MUTED})])
    state = {"avg": None, "k": -1, "hits": 0}
    i0 = int(np.argmin(abs(fx - f0)))
    df = fx[1] - fx[0]
    guard, reach = int(np.ceil(det.guard_hz / df)), int(np.ceil(det.noise_hz / df))

    def spectrum(k):
        noise = base + 10 * np.log10(rng.exponential(1.0, len(fx)) + 1e-3)
        amp = -70.0 if k >= 12 else -200.0
        tone = amp + 0 * fx - 0.5 * ((fx - f0) / 3.0) ** 2 * 3
        return 10 * np.log10(10 ** (noise / 10) + 10 ** (np.maximum(tone, -200) / 10))

    def update(t):
        k = int(t * 5)  # one detector frame every 0.2 s
        while state["k"] < k:
            state["k"] += 1
            p = 10 ** (spectrum(state["k"]) / 10)
            state["avg"] = p if state["avg"] is None else (2 / 3) * state["avg"] + (1 / 3) * p
            pdb = 10 * np.log10(state["avg"])
            sel = (fx >= lo) & (fx <= hi)
            idx = np.flatnonzero(sel)
            j = idx[np.argmax(pdb[idx])]
            nb = np.r_[state["avg"][max(0, j - reach):j - guard], state["avg"][j + guard + 1:j + reach + 1]]
            snr = 10 * np.log10(state["avg"][j] / np.median(nb))
            state["hits"] = state["hits"] + 1 if snr >= thr else 0  # lock after det.lock_frames hits
            state.update(pdb=pdb, j=j, snr=snr)
            fl = np.array([np.median(np.r_[state["avg"][max(0, i - reach):max(0, i - guard)],
                                           state["avg"][i + guard + 1:i + reach + 1]]) for i in range(0, len(fx), 8)])
            state["floor"] = (fx[::8], 10 * np.log10(fl))
        line.set_ydata(state["pdb"])
        xf, yf = state["floor"]
        floor_l.set_data(xf, yf)
        thr_l.set_data(xf, yf + thr)
        thr_l.set_alpha(appear(t, 1.0))
        floor_l.set_alpha(appear(t, 1.0))
        j = state["j"]
        peak.set_offsets([[fx[j], state["pdb"][j]]])
        lab.set_position((fx[j] + 40, state["pdb"][j] + 1.5))
        lab.set_text(f"{fx[j]:.0f} Hz   SNR = {state['snr']:.0f} dB")
        if state["hits"] >= det.lock_frames:
            lock.set_text(f"VERROUILLÉ : {fx[j]:.0f} Hz")
            lock.set_color("#3fb950")
        else:
            lock.set_text("RECHERCHE…")
            lock.set_color(MUTED)
        fade_items(arts, t)
    _ = i0
    sc.run(path, update, ctx["fps"], preview)


def scene_phase(ctx, path, preview):
    geo, f0, tau = ctx["geo"], ctx["f0"], ctx["tau"]
    sc = Scene(ctx, 6, "Les phases entre micros d'une même carte",
               "À la fréquence détectée, chaque micro voit la même sinusoïde, seulement décalée en phase. En multipliant "
               f"les micros deux à deux ({ctx['n_pair']['front']} paires par carte, {ctx['pairs_all']} en tout), on garde uniquement ces décalages. Les deux "
               "cartes ont chacune leur horloge : on ne compare que des micros d'une même carte.", 13.0)
    f = sc.fig
    angles = {4: 10.0, 5: 70.0, 6: 130.0, 1: 190.0, 2: 250.0, 3: 310.0}
    boards = {}
    for k, a in enumerate(ctx["ids"]):
        bx = f.add_axes([0.04 + k * 0.29, 0.2, 0.27, 0.62], facecolor=BG)
        bx.set_aspect("equal")
        bx.axis("off")
        r = float(geo.cfg["arrays"][a].get("radius_m", 0.04275))
        roll = float(geo.cfg["arrays"][a].get("roll_deg", 0.0))
        bx.add_patch(Circle((0, 0), r * 1.5, facecolor="#161b22", edgecolor=COL[a], lw=2))
        pos = []
        for ch in ctx["chans"][a]:
            if ch == 0:
                p = np.zeros(2)
            else:
                ang = np.deg2rad(angles[ch] - roll)
                p = r * np.array([np.cos(ang), np.sin(ang)])
            pos.append(p)
        pos = np.array(pos)
        lines = []
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                ln, = bx.plot(*np.c_[pos[i], pos[j]], color=COL[a], lw=0.8, alpha=0.0)
                lines.append(ln)
        bx.scatter(pos[:, 0], pos[:, 1], s=90, color=COL[a], edgecolor="white", zorder=5)
        arrows = [bx.annotate("", xy=p, xytext=p, arrowprops=dict(arrowstyle="-|>", color=YEL, lw=1.8), zorder=6)
                  for p in pos]
        bx.set_xlim(-r * 1.9, r * 1.9)
        bx.set_ylim(-r * 1.9, r * 2.1)
        bx.text(0, r * 1.75, NAME[a], color=COL[a], size=13, weight="bold", ha="center")
        i, j = int(np.argmax(pos[:, 0])), int(np.argmin(pos[:, 0]))
        dphi = (360.0 * f0 * (tau[a][i] - tau[a][j]) + 180) % 360 - 180
        info = bx.text(0, -r * 1.75, f"{ctx['n_pair'][a]} paires — ex. Δφ = {dphi:+.0f}°", color=FG, size=11, ha="center")
        boards[a] = (pos, arrows, lines, info, r)
    arts = sc.eq_panel([(1.0, r"$X_m(f_0) = S(f_0)\,e^{-j2\pi f_0\tau_m}$"),
                        (2.5, r"$R_{ij} = X_i\,X_j^{*} = |S|^2\,e^{-j2\pi f_0\,\Delta\tau_{ij}}$"),
                        (4.0, r"$\Delta\varphi_{ij} = 2\pi f_0\,\Delta\tau_{ij}$"),
                        (5.5, r"$\hat{R}_{ij} = \dfrac{\langle R_{ij}\rangle}{|\langle R_{ij}\rangle|}$   (PHAT)"),
                        (7.0, rf"$\langle\,\cdot\,\rangle$ : moyenne sur {fr(ctx['cov_s'], 1).rstrip('0').rstrip(',')} s",
                         {"size": 13, "color": MUTED}),
                        (8.0, "La flèche jaune = phase du signal de chaque micro", {"size": 12, "color": MUTED})])

    def update(t):
        ph_now = 2 * np.pi * 0.45 * t  # 0.45 turn per second of video
        for a, (pos, arrows, lines, info, r) in boards.items():
            for k, (p, ar) in enumerate(zip(pos, arrows)):
                ang = ph_now - 2 * np.pi * f0 * tau[a][k]
                ar.xy = (p[0] + 0.7 * r * np.cos(ang), p[1] + 0.7 * r * np.sin(ang))
                ar.set_position(p)
            for k, ln in enumerate(lines):
                ln.set_alpha(0.35 * appear(t, 2.5 + 0.08 * k, 0.4))
            info.set_alpha(appear(t, 5.0))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def board_maps(ctx, bearings, snr_db=20.0, seed=1):
    """SRP-PHAT map of each board over global bearings (far field, horizontal), from simulated
    snapshots of the example source (exact near-field delays)."""
    rng = np.random.default_rng(seed)
    f0, c = ctx["f0"], ctx["c"]
    out = {}
    for a in ctx["ids"]:
        P = ctx["mics"][a]
        n = len(P)
        snaps = []
        for _ in range(5):
            x = np.exp(-2j * np.pi * f0 * ctx["tau"][a]) * np.exp(2j * np.pi * rng.random())
            x = x + (rng.normal(size=n) + 1j * rng.normal(size=n)) * 10 ** (-snr_db / 20) / np.sqrt(2)
            snaps.append(x)
        X = np.array(snaps)
        R = np.einsum("si,sj->ij", X, X.conj())
        R = R / (np.abs(R) + 1e-12)
        b = np.deg2rad(bearings)
        u = np.stack([np.sin(b), np.cos(b), np.zeros_like(b)], 1)
        tau_th = -(u @ (P - P.mean(0)).T) / c  # (B, M)
        A = np.exp(-2j * np.pi * f0 * tau_th)
        iu, ju = np.triu_indices(n, 1)
        val = np.real(R[iu, ju][None, :] * A[:, iu].conj() * A[:, ju]).mean(1)
        out[a] = val
    return out


def scene_srp(ctx, path, preview):
    geo = ctx["geo"]
    th = np.arange(0, 360.5, 0.5)
    maps = board_maps(ctx, th)
    comb = np.mean([maps[a] for a in ctx["ids"]], axis=0)
    true_b = ctx["opts"]["bearing"]
    sc = Scene(ctx, 7, "La carte de puissance de chaque UMA-8 (SRP-PHAT)",
               "Pour chaque direction possible, on prédit les décalages et on mesure l'accord avec les phases mesurées. "
               "Une carte debout seule voit deux directions (la vraie et son reflet). Les deux cartes, tournées de 90°, "
               f"n'ont qu'une direction en commun : {fr(true_b, 0)}°.", 16.0)
    f = sc.fig
    panels = [("front", maps["front"], COL["front"], NAME["front"]), ("left", maps["left"], COL["left"], NAME["left"]),
              ("comb", comb, SRC, "les deux ensemble")]
    axes = []
    for k, (key, val, col, name) in enumerate(panels):
        ax = f.add_axes([0.05 + k * 0.32, 0.37, 0.25, 0.42], projection="polar", facecolor=BG)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1.08)
        ax.set_yticklabels([])
        ax.set_thetagrids([0, 90, 180, 270])  # fewer labels: room for the peak names
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color="#30363d")
        ax.spines["polar"].set_color("#30363d")
        f.text(0.175 + k * 0.32, 0.865, name, color=col, size=14, weight="bold", ha="center", va="center")
        rr = (val - val.min()) / (val.max() - val.min() + 1e-12)
        ln, = ax.plot([], [], color=col, lw=2)
        beam, = ax.plot([], [], color=FG, lw=1, alpha=0.6)
        axes.append((key, ax, rr, ln, beam, col))
    # peaks: true direction and the mirror of each standing board
    mirror = {a: geo.mirror_bearing(a, true_b) for a in ctx["ids"]}
    marks = []
    for key, ax, rr, ln, beam, col in axes:
        cand = [true_b] + ([mirror[key]] if key in mirror else [])
        for k, b in enumerate(cand):
            i = int(np.argmin(abs(((th - b) + 180) % 360 - 180)))
            j = max(range(max(0, i - 30), min(len(th), i + 31)), key=lambda q: rr[q])
            txt = (f"{th[j]:.0f}° vraie" if k == 0 else f"{th[j]:.0f}° reflet")
            col2 = SRC if k == 0 else MUTED
            m1 = ax.scatter([np.deg2rad(th[j])], [rr[j]], s=70, color=col2, zorder=5)
            m2 = ax.text(np.deg2rad(th[j]), 1.22, txt, color=col2, size=10, ha="center", weight="bold")
            marks.append((7.0 + 0.5 * k, m1, m2))
    eqs = [(1.0, rf"$P_a(\theta) = \dfrac{{1}}{{{ctx['n_pair']['front']}}}" + r"\sum_{i<j}\mathrm{Re}\{\hat{R}_{ij}\,e^{+j2\pi f_0\,\Delta\tau_{ij}(\theta)}\}$"),
           (3.0, r"$\hat{\theta} = \arg\max_{\theta}\ \left[P_{avant}(\theta)+P_{gauche}(\theta)\right]$"),
           (5.0, r"reflet d'une carte debout : $\theta' = 2\,\theta_{face} + 180^\circ - \theta$")]
    arts = []
    for k, (t0, txt) in enumerate(eqs):
        arts.append((t0, f.text(0.05 + (k % 2) * 0.47, 0.27 - (k // 2) * 0.075, txt, color=FG, size=15, va="center")))

    def update(t):
        sweep = 360.0 * np.clip((t - 0.5) / 5.5, 0, 1)
        n = int(sweep / 0.5) + 1
        for key, ax, rr, ln, beam, col in axes:
            ln.set_data(np.deg2rad(th[:n]), rr[:n])
            if 0 < sweep < 360:
                beam.set_data([np.deg2rad(sweep)] * 2, [0, 1.08])
            else:
                beam.set_data([], [])
        for t0, m1, m2 in marks:
            m1.set_alpha(appear(t, t0))
            m2.set_alpha(appear(t, t0))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_rays(ctx, path, preview):
    geo, s = ctx["geo"], ctx["src"]
    ca = geo.cfg.get("cross_array", {})
    below, hold = float(ca.get("ray_bearing_below_m", 0) or 0), float(ca.get("ray_hold_s", 0) or 0)
    sc = Scene(ctx, 8, "Les rayons des deux cartes se croisent",
               "Chaque carte trace son propre rayon depuis son centre. Leur croisement donne la position, la distance et, "
               "avec l'angle vertical, la hauteur. " + (
                   f"Quand les rayons se croisent à moins de {fr(below, 0)} m, c'est ce croisement qui donne la direction "
                   f"affichée ; sans croisement, la mesure est ignorée pendant {fr(hold, 0)} s." if below > 0 else ""), 13.0)
    f = sc.fig
    xl, yl = (-0.7, 2.3), (-0.55, 2.15)
    ax = map_axes(f, [0.05, 0.15, 0.55, 0.74], xl, yl)
    draw_rig(ax, ctx, lw=2.5, ms=10, normals=0.18, label_size=10, label_off={"left": (0.0, -0.14), "front": (0.07, -0.1)})
    rays = {}
    for a in ctx["ids"]:
        c = np.asarray(geo.arrays[a].center, float)
        b = float(np.rad2deg(np.arctan2(s[0] - c[0], s[1] - c[1])) % 360)
        bm = geo.mirror_bearing(a, b)
        ln, = ax.plot([], [], color=COL[a], lw=2.2, zorder=6)
        lm, = ax.plot([], [], color=COL[a], lw=1.2, ls="--", alpha=0.0, zorder=5)
        k = ctx["ids"].index(a)
        lab = ax.text(0.97, 0.13 - 0.06 * k, f"━  rayon {NAME[a].split()[-1]} : {fr(b)}°", transform=ax.transAxes,
                      color=COL[a], size=11, ha="right", alpha=0.0)
        rays[a] = (c, b, bm, ln, lm, lab)
    # crossing of the two rays: c_A + t_A u_A = c_B + t_B u_B
    (cA, bA, *_), (cB, bB, *_) = rays["front"], rays["left"]
    M = np.c_[bearing_to_vector(bA), -bearing_to_vector(bB)]
    tA, tB = np.linalg.solve(M, cB - cA)
    P = cA + tA * bearing_to_vector(bA)
    theta = float(np.rad2deg(np.arctan2(P[0], P[1])) % 360)
    d = float(np.hypot(*P))
    cross = ax.scatter([P[0]], [P[1]], s=200, color=SRC, edgecolor="white", zorder=9)
    res = ax.text(xl[0] + 0.3 * (xl[1] - xl[0]), yl[0] + 0.88 * (yl[1] - yl[0]), f"x = {fr(P[0], 2)} m, y = {fr(P[1], 2)} m\n"
                                             f"θ = {fr(theta)}°,  d = {fr(d, 2)} m,  z = {fr(s[2], 2)} m",
                  color=SRC, size=11, ha="center", weight="bold", zorder=9,
                  bbox=dict(facecolor=BG, edgecolor="#30363d", alpha=0.85))
    arts = sc.eq_panel([(1.0, r"$\mathbf{c}_A + t_A\,\mathbf{u}(\theta_A) = \mathbf{c}_B + t_B\,\mathbf{u}(\theta_B)$"),
                        (2.0, "2 équations, 2 inconnues ($t_A$, $t_B$)", {"size": 13, "color": MUTED}),
                        (4.5, r"$\theta = \mathrm{atan2}(x,\,y)$,   $d = \sqrt{x^2+y^2}$"),
                        (6.0, r"$z = H_A + d_A\,\tan\varphi_A$"),
                        (7.5, r"$\varphi_A$ : angle vertical vu par la carte A", {"size": 12, "color": MUTED}),
                        (8.5, "Les reflets (tirets) ne se croisent pas au bon", {"size": 12, "color": MUTED}),
                        (8.5, "endroit : seul le vrai croisement est retenu.", {"size": 12, "color": MUTED})])

    def update(t):
        grow = 2.6 * ease((t - 0.5) / 3.0)
        for a, (c, b, bm, ln, lm, lab) in rays.items():
            e = c + grow * bearing_to_vector(b)
            ln.set_data([c[0], e[0]], [c[1], e[1]])
            em = c + grow * 0.6 * bearing_to_vector(bm)
            lm.set_data([c[0], em[0]], [c[1], em[1]])
            lm.set_alpha(0.6 * appear(t, 1.0) * (1 - appear(t, 8.5)))
            lab.set_alpha(appear(t, 3.0))
        cross.set_alpha(appear(t, 4.0))
        res.set_alpha(appear(t, 4.6))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_kalman(ctx, path, preview):
    geo = ctx["geo"]
    trk_cfg = dict(geo.cfg.get("tracking", {}))
    trk_cfg["enabled"] = True
    kf = BearingKalman.from_config({"tracking": trk_cfg})
    rng = np.random.default_rng(5)
    ts = np.arange(0, 12.0, 0.2)
    true = np.interp(ts, [0, 3, 6, 8, 10, 12], [40, 40, 80, 80, 60, 60])
    meas = true + rng.normal(0, 4, len(ts))
    for k, v in ((10, 140.0), (26, 132.0), (45, 145.0), (46, 143.0)):
        meas[k] = v  # isolated echoes / mirror images
    est, used = [], []
    for t, z in zip(ts, meas):
        b, rate, u = kf.update(t, z)
        est.append(b)
        used.append(u)
    est, used = np.array(est), np.array(used)
    sc = Scene(ctx, 9, "Le suivi dans le temps (filtre de Kalman)",
               "Le filtre de Kalman lisse la direction, estime sa vitesse de rotation et rejette les mesures isolées "
               "aberrantes (échos, reflet). Un vrai déplacement est accepté s'il dure.", 14.0)
    f = sc.fig
    ax = f.add_axes([0.07, 0.2, 0.51, 0.66], facecolor=BG)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlim(0, 12)
    ax.set_ylim(20, 160)
    ax.set_xlabel("temps (s)", color=MUTED)
    ax.set_ylabel("direction (°)", color=MUTED)
    ax.grid(color="#21262d")
    ax.plot(ts, true, color=MUTED, lw=1, ls="--", label="vraie direction")
    ok_sc = ax.scatter([], [], s=18, color="#58a6ff", label="mesures utilisées")
    bad_sc = ax.scatter([], [], s=60, marker="x", color=RED, label="mesures rejetées")
    est_l, = ax.plot([], [], color=SRC, lw=2.4, label="direction affichée (Kalman)")
    ax.legend(loc="upper left", facecolor=PANEL, edgecolor="#30363d", labelcolor=FG, fontsize=9)
    arts = sc.eq_panel([(1.0, r"$\mathbf{x}_k = [\,\theta_k,\ \dot{\theta}_k\,]^T$"),
                        (2.0, r"$\theta_{k|k-1} = \theta_{k-1} + \dot{\theta}_{k-1}\,\Delta t$"),
                        (3.0, r"$\nu_k = z_k - \theta_{k|k-1}$   (innovation)"),
                        (4.0, r"$S_k = P_{k|k-1}^{(\theta\theta)} + \sigma_z^2$"),
                        (5.0, rf"rejet si $|\nu_k| > {kf.gate:g}\sqrt{{S_k}}$"),
                        (6.0, r"$\mathbf{x}_k = \mathbf{x}_{k|k-1} + \mathbf{K}_k\,\nu_k$,  $\mathbf{K}_k = \mathbf{P}\,\mathbf{H}^T/S_k$"),
                        (7.5, rf"$\sigma_z$ = {trk_cfg.get('bearing_sigma_deg', 15):g}°, saut accepté après "
                              rf"{fr(trk_cfg.get('confirm_s', 0.5), 1)} s", {"size": 12, "color": MUTED})])

    def update(t):
        tn = 12.0 * np.clip((t - 0.5) / 12.0, 0, 1)
        m = ts <= tn
        ok_sc.set_offsets(np.c_[ts[m & used], meas[m & used]] if (m & used).any() else np.empty((0, 2)))
        bad_sc.set_offsets(np.c_[ts[m & ~used], meas[m & ~used]] if (m & ~used).any() else np.empty((0, 2)))
        est_l.set_data(ts[m], est[m])
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_summary(ctx, path, preview):
    c = ctx["c"]
    r = float(ctx["geo"].cfg["arrays"]["front"].get("radius_m", 0.04275))
    fmax = c / (2 * r)
    sc = Scene(ctx, 10, "Limites et résumé",
               "Pour un test fiable : téléphone posé à au moins 1,5 m, fréquence sous la limite de repliement, "
               "personne juste à côté des cartes.", 13.0)
    f = sc.fig
    items = [(0.8, "Limites", {"color": ACC, "size": 17, "weight": "bold"}),
             (1.5, r"Repliement spatial : $d < \lambda/2\ \Rightarrow\ f_0 < \dfrac{c}{2d} = "
                   rf"\dfrac{{{c:.0f}}}{{2\times{fr(r, 4).replace(',', '{,}')}}} \approx {fmax:.0f}$ Hz", {"size": 15}),
             (3.0, "Source très proche (< 0,5 m) : les 2 cartes la voient sous des angles", {"size": 14}),
             (3.0, "très différents → on suit le croisement des rayons", {"size": 14}),
             (4.5, "Réflexions (murs, corps de l'opérateur) : erreurs de quelques degrés", {"size": 14}),
             (6.0, "Câbles USB inversés = cartes inversées : refaire les claps", {"size": 14})]
    arts = []
    for k, (t0, txt, st) in enumerate(items):
        arts.append((t0, f.text(0.05, 0.85 - k * 0.066, nbsp(txt), va="center", **{"color": FG, **st})))
    det = ctx["det"]
    steps = ["Onde sonore  $p = \\frac{A}{r}\\sin(2\\pi f_0(t - r/c))$", f"{ctx['n_all']} micros : retards $\\tau_m$",
             f"Détection : pic ≥ {det.snr_threshold_db:g} dB",
             f"Phases : {ctx['pairs_all']} paires, PHAT, {fr(ctx['cov_s'], 1).rstrip('0').rstrip(',')} s",
             "Carte SRP de chaque UMA-8",
             "Croisement des rayons", "Kalman", "Direction affichée"]
    boxes = []
    for k, s in enumerate(steps):
        x = 0.05 + (k % 4) * 0.235
        y = 0.31 if k < 4 else 0.17
        b = FancyBboxPatch((x, y), 0.21, 0.08, boxstyle="round,pad=0.004,rounding_size=0.01", transform=f.transFigure,
                           facecolor=PANEL, edgecolor=ACC if k < 7 else SRC, lw=1.5)
        f.add_artist(b)
        tx = f.text(x + 0.105, y + 0.04, nbsp(s), color=FG, size=11, ha="center", va="center")
        boxes.append((7.0 + 0.45 * k, b, tx))

    def update(t):
        fade_items(arts, t)
        for t0, b, tx in boxes:
            b.set_alpha(appear(t, t0))
            tx.set_alpha(appear(t, t0))
    sc.run(path, update, ctx["fps"], preview)


SCENES = [scene_intro, scene_rig, scene_propagation, scene_arrival, scene_detection, scene_phase, scene_srp,
          scene_rays, scene_kalman, scene_summary]
PREVIEW_T = [5.0, 8.0, 7.5, 9.0, 8.0, 9.0, 10.0, 9.0, 11.0, 11.0]


def render(job):
    k, opts, path, preview = job
    ctx = make_ctx(opts)
    SCENES[k](ctx, path, PREVIEW_T[k] if preview else None)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "video_detection_fr.mp4"))
    ap.add_argument("--freq", type=float, default=1500.0, help="fréquence du son d'exemple (Hz)")
    ap.add_argument("--bearing", type=float, default=40.0, help="direction de la source d'exemple (°)")
    ap.add_argument("--distance", type=float, default=2.0, help="distance de la source au centre avant (m)")
    ap.add_argument("--height", type=float, default=0.6, help="hauteur de la source (m)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--preview", action="store_true", help="une image par scène dans docs/video_preview/")
    args = ap.parse_args()
    opts = dict(freq=args.freq, bearing=args.bearing, distance=args.distance, height=args.height, fps=args.fps)
    if args.preview:
        out_dir = os.path.join(HERE, "video_preview")
        os.makedirs(out_dir, exist_ok=True)
        jobs = [(k, opts, os.path.join(out_dir, f"scene_{k + 1:02d}.png"), True) for k in range(len(SCENES))]
    else:
        tmp = tempfile.mkdtemp(prefix="video_scenes_")
        jobs = [(k, opts, os.path.join(tmp, f"scene_{k + 1:02d}.mp4"), False) for k in range(len(SCENES))]
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        paths = pool.map(render, jobs)
    if args.preview:
        print("\n".join(paths))
        return
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{p}'\n" for p in paths)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    args.out], check=True)
    print(args.out)


if __name__ == "__main__":
    main()
