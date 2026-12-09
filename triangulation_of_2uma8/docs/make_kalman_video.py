#!/usr/bin/env python3
"""Vidéo 3D en français : à quoi sert le filtre de Kalman de direction, et quand l'activer.

Un drone passe devant les deux UMA-8. On montre :
  1. ce qui compte n'est pas la vitesse du drone mais la vitesse de rotation de sa direction ;
  2. les mesures de direction : bruit + reflets ;
  3. la moyenne sur 1 s : calme le bruit mais prend du retard et se fait tirer par les reflets ;
  4. le filtre de Kalman pas à pas : prédire, vérifier (porte), corriger ;
  5. la comparaison, puis le tableau de simulation et la conclusion.

Le filtre est le vrai `BearingKalman` (tracking.py) avec les réglages de rig_config.json ; la
géométrie des cartes, la période des mesures et la durée de moyenne viennent aussi de ce fichier.
Le bruit et le taux de reflets sont des hypothèses de simulation, réglables par les options.

    python3 docs/make_kalman_video.py [--out docs/video_kalman_fr.mp4] [--speed 15] [--distance 20]
        [--far 100] [--height 10] [--noise-deg 5] [--reflect 0.05] [--preview]
"""

import argparse
import copy
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_detection_video import (ACC, BG, COL, FG, MUTED, PANEL, RED, ROOT, SRC, YEL, Scene,  # noqa: E402
                                  appear, ease, fade_items, fr, nbsp)
import matplotlib.pyplot as plt  # noqa: E402,F401  (backend already set to Agg)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from geometry import RigGeometry  # noqa: E402
from tracking import BearingKalman, wrap180  # noqa: E402

TOTAL = 7
GRID = "#21262d"
MEAS, AVG, KF, PRED, TRUE = "#79c0ff", "#ffa657", SRC, ACC, FG
NAMES = {"raw": "mesure brute", "avg": "moyenne", "kf": "Kalman"}


# --------------------------------------------------------------------------------------------
# Simulation (same model as the table of the previous answer)
# --------------------------------------------------------------------------------------------
def simulate(ctx, d, v, seed, detail=True):
    """Drone flying straight at speed v, closest distance d, crossing in front at mid time.
    One bearing every dt with Gaussian noise and a fraction of reflections; filtered by the real
    BearingKalman and by a circular mean over the averaging time."""
    o = ctx["opts"]
    rng = np.random.default_rng(seed)
    ts = np.arange(0.0, o["sim_s"], ctx["dt"])
    x = v * (ts - o["sim_s"] / 2)
    true = np.rad2deg(np.arctan2(x, d)) % 360
    z = true + rng.normal(0, o["noise_deg"], len(ts))
    out = rng.random(len(ts)) < o["reflect"]
    z[out] = true[out] + rng.uniform(o["reflect_min_deg"], 180.0, out.sum()) * rng.choice([-1, 1], out.sum())
    z %= 360
    kf = BearingKalman.from_config({"tracking": ctx["trk"]})
    n = max(1, int(round(ctx["t_avg"] / ctx["dt"])))
    prior, S, half, post, rate, used, avg = [], [], [], [], [], [], []
    for k, (t, zk) in enumerate(zip(ts, z)):
        if detail:
            if kf.x is None:
                prior.append(zk), S.append(kf.r), half.append(180.0)
            else:
                probe = copy.deepcopy(kf)
                probe._predict(t)
                s = probe.P[0, 0] + probe.r
                reach = probe.max_rate * (t - probe.t_used) + probe.gate * np.sqrt(probe.r)
                prior.append(probe.x[0]), S.append(s), half.append(min(probe.gate * np.sqrt(s), reach))
        b, r, u = kf.update(t, zk)
        post.append(b), rate.append(r), used.append(u)
        w = np.deg2rad(z[max(0, k - n + 1):k + 1])
        avg.append(np.rad2deg(np.angle(np.mean(np.exp(1j * w)))) % 360)
    return dict(ts=ts, x=x, d=d, v=v, true=true, z=z, out=out, prior=np.array(prior), S=np.array(S),
                half=np.array(half), kf=np.array(post), rate=np.array(rate), used=np.array(used),
                avg=np.array(avg), r=kf.r, gate=kf.gate)


def view_window(ctx, sim, xw):
    """Indices of the frames where the drone is inside the 3D view (|x| <= xw)."""
    idx = np.flatnonzero(np.abs(sim["x"]) <= xw)
    return idx[0], idx[-1]


def pick_seed(ctx, xw):
    """First seed with reflections inside the view, one of them near the closest approach and
    rejected by the filter (for the step-by-step scene). Chosen by rule, not by hand."""
    o = ctx["opts"]
    for seed in range(o["seed"], o["seed"] + 2000):
        sim = simulate(ctx, o["distance"], o["speed"], seed)
        k0, k1 = view_window(ctx, sim, xw)
        win = np.zeros(len(sim["ts"]), bool)
        win[k0:k1 + 1] = True
        rej = np.flatnonzero(win & sim["out"] & ~sim["used"])
        if (win & sim["out"]).sum() >= 2 and len(rej) and np.min(np.abs(sim["x"][rej])) < o["distance"]:
            return seed, sim
    raise RuntimeError("no seed with reflections in view; raise --reflect")


def run_stats(ctx, d, v, trials):
    errs = {k: [] for k in NAMES}
    warm = 2 * ctx["t_avg"]
    for seed in range(trials):
        s = simulate(ctx, d, v, 10_000 + seed, detail=False)
        m = s["ts"] >= warm
        errs["raw"].append(np.abs(wrap180(s["z"] - s["true"]))[m])
        errs["avg"].append(np.abs(wrap180(s["avg"] - s["true"]))[m])
        errs["kf"].append(np.abs(wrap180(s["kf"] - s["true"]))[m])
    bad = ctx["opts"]["bad_deg"]
    return {k: (float(np.median(np.concatenate(e))), 100.0 * float(np.mean(np.concatenate(e) > bad)))
            for k, e in errs.items()}


def make_ctx(opts):
    geo = RigGeometry(os.path.join(ROOT, "rig_config.json"))
    cfg = geo.cfg
    trk = dict(cfg.get("tracking", {}))
    trk_on = bool(trk.get("enabled", True))
    trk["enabled"] = True  # shown even when switched off in the GUI
    ctx = dict(geo=geo, ids=[a for a in ("front", "left") if a in geo.arrays], trk=trk, trk_on=trk_on,
               dt=float(cfg.get("target_detection", {}).get("integration_s", 0.2)),
               t_avg=float(cfg.get("cross_array", {}).get("cov_average_s", 1.0) or 1.0),
               c=float(geo.sound_speed), opts=opts, fps=opts["fps"])
    ctx["kf"] = BearingKalman.from_config({"tracking": trk})
    d = opts["distance"]
    ctx["xv"] = 1.55 * d  # half width of the near 3D view
    ctx["xw"] = 0.97 * ctx["xv"]  # the drone is followed while it is inside the view (|x| <= xw)
    ctx["seed"], ctx["sim"] = pick_seed(ctx, ctx["xw"])
    return ctx


# --------------------------------------------------------------------------------------------
# 3D helpers
# --------------------------------------------------------------------------------------------
def u2(th):
    """Horizontal unit vector(s) of bearing th (deg; 0 = +y ahead, 90 = +x right)."""
    th = np.deg2rad(np.asarray(th, float))
    return np.stack([np.sin(th), np.cos(th)], -1)


def flat(p, z):
    p = np.atleast_2d(p)
    return np.c_[p, np.full(len(p), z)]


def arc(th1, th2, r, n=40):
    return r * u2(th1 + np.linspace(0.0, float(wrap180(th2 - th1)), n))


def pie(th1, th2, r, z):
    return flat(np.r_[[[0.0, 0.0]], arc(th1, th2, r)], z)


def band(th, half, r1, r2, z):
    ths = th + np.linspace(-half, half, 50)
    return flat(np.r_[r2 * u2(ths), r1 * u2(ths[::-1])], z)


class World:
    """3D axes drawn as a dark ground with a grid; artists drawn in zorder order."""

    def __init__(self, fig, rect, xlim, ylim, zlim, grid, elev=30, azim=-100, dist=7.0):
        ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
        ax.set_facecolor(BG)
        ax.set_axis_off()
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
        self.dist = dist
        ax.view_init(elev, azim)
        ax.dist = dist
        for gx in np.arange(np.ceil(xlim[0] / grid) * grid, xlim[1] + 1e-9, grid):
            ax.plot([gx, gx], ylim, [0, 0], color=GRID, lw=0.7, zorder=0)
        for gy in np.arange(np.ceil(ylim[0] / grid) * grid, ylim[1] + 1e-9, grid):
            ax.plot(xlim, [gy, gy], [0, 0], color=GRID, lw=0.7, zorder=0)
        self.ax = ax

    def view(self, elev, azim):
        self.ax.view_init(elev, azim)
        self.ax.dist = self.dist  # view_init resets the camera distance (matplotlib < 3.6)

    def poly(self, color, alpha, zorder, edge=None):
        pc = Poly3DCollection([np.zeros((3, 3))], facecolor=color, edgecolor=edge or "none", linewidths=1.0,
                              alpha=alpha, zorder=zorder)
        self.ax.add_collection3d(pc)
        return pc

    def info(self, x=0.02, y=0.97, size=12):
        return self.ax.text2D(x, y, "", transform=self.ax.transAxes, color=FG, size=size, va="top",
                              bbox=dict(facecolor=BG, edgecolor="#30363d", alpha=0.85, pad=5), zorder=20)


def draw_rig3d(world, ctx, size, label=True):
    """Both UMA-8 standing, enlarged so the rig spans `size` m (not to scale)."""
    ax, geo = world.ax, ctx["geo"]
    cen = {a: np.asarray(geo.arrays[a].center, float) for a in ctx["ids"]}
    span = max([np.linalg.norm(cen[a] - cen[b]) for a in cen for b in cen] + [1e-3])
    k = size / span
    rr, z0 = 0.2 * size, 0.5 * size
    ang = np.linspace(0, 2 * np.pi, 32)
    for a in ctx["ids"]:
        ori = np.deg2rad(geo.arrays[a].orientation_deg)
        uh = np.array([np.cos(ori), -np.sin(ori)])  # horizontal axis of the board face
        c = cen[a] * k
        pts = np.c_[c[0] + rr * np.cos(ang) * uh[0], c[1] + rr * np.cos(ang) * uh[1], z0 + rr * np.sin(ang)]
        ax.add_collection3d(Poly3DCollection([pts], facecolor=COL[a], edgecolor="white", linewidths=0.8,
                                             alpha=0.95, zorder=8))
        ax.plot([c[0]] * 2, [c[1]] * 2, [0, z0 - rr], color=MUTED, lw=1.5, zorder=8)
    if label:
        ax.text(0.0, -2.2 * size, 0.0, "2 UMA-8 (agrandies)", color=MUTED, size=10, ha="center", zorder=9)
    return z0


class Drone:
    def __init__(self, world, span, color=FG):
        ax = world.ax
        self.s = span / 2
        self.arms = [ax.plot([], [], [], color=color, lw=2.2, zorder=10)[0] for _ in range(2)]
        self.rot = [ax.plot([], [], [], color=color, lw=1.2, zorder=10)[0] for _ in range(4)]
        self.bl = [ax.plot([], [], [], color=YEL, lw=1.6, zorder=11)[0] for _ in range(4)]
        self.limit = None  # |x| beyond which the drone is out of the view

    def set(self, p, t, ray=None, z0=0.0):
        """Place the drone (hidden outside the view); `ray` is a line from the rig to it."""
        vis = self.limit is None or abs(p[0]) <= self.limit
        for ln in self.arms + self.rot + self.bl + ([ray] if ray is not None else []):
            ln.set_visible(vis)
        if ray is not None:
            ray.set_data_3d([0, p[0]], [0, p[1]], [z0, p[2]])
        s = self.s
        ends = [np.asarray(p, float) + s * np.array([np.cos(a), np.sin(a), 0.0]) for a in np.deg2rad([45, 135, 225, 315])]
        for i, ln in enumerate(self.arms):
            a, b = ends[i], ends[i + 2]
            ln.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
        ang = np.linspace(0, 2 * np.pi, 24)
        for i, e in enumerate(ends):
            r = 0.42 * s
            self.rot[i].set_data_3d(e[0] + r * np.cos(ang), e[1] + r * np.sin(ang), np.full(24, e[2]))
            phi = 2 * np.pi * 3.0 * t + i
            self.bl[i].set_data_3d([e[0] - r * np.cos(phi), e[0] + r * np.cos(phi)],
                                   [e[1] - r * np.sin(phi), e[1] + r * np.sin(phi)], [e[2]] * 2)


class GroundArrow:
    """Bearing shown as an arrow on the ground, from the rig to the compass ring."""

    def __init__(self, world, R, color, lw=2.6, z=0.05, ls="-", zorder=5):
        self.R, self.z = R, z
        self.ln, = world.ax.plot([], [], [], color=color, lw=lw, ls=ls, zorder=zorder)
        self.head = world.poly(color, 1.0, zorder)

    def set(self, th, alpha=1.0):
        u = u2(th)
        p = np.array([u[1], -u[0]])
        hl, hw = 0.14 * self.R, 0.06 * self.R
        tip, base = self.R * u, (self.R - hl) * u
        self.ln.set_data_3d([0, base[0]], [0, base[1]], [self.z, self.z])
        self.head.set_verts([flat(np.array([tip, base + hw * p, base - hw * p]), self.z)])
        self.ln.set_alpha(alpha)
        self.head.set_alpha(alpha)


def compass(world, R, z=0.02, labels=True):
    ax = world.ax
    ring = R * u2(np.linspace(0.0, 360.0, 241))
    ax.plot(ring[:, 0], ring[:, 1], np.full(len(ring), z), color="#484f58", lw=1.4, zorder=3)
    for th in range(0, 360, 30):
        a, b = 0.95 * R * u2(th), 1.03 * R * u2(th)
        ax.plot([a[0], b[0]], [a[1], b[1]], [z, z], color="#484f58", lw=1.2, zorder=3)
    if labels:
        for th, s in ((0, "0°"), (90, "90°"), (270, "270°")):
            p = 1.14 * R * u2(th)
            ax.text(p[0], p[1], z, s, color=MUTED, size=9, ha="center", va="center", zorder=3)


class Dots:
    """Measurements on the compass ring, fading with age (scatter rebuilt each frame)."""

    def __init__(self, world, R, keep):
        self.ax, self.R, self.keep, self.sc = world.ax, R, keep, None

    def set(self, z_deg, bad, ages):
        if self.sc is not None:
            self.sc.remove()
            self.sc = None
        if not len(z_deg):
            return
        p = 1.0 * self.R * u2(z_deg)
        a = np.clip(1.0 - np.asarray(ages) / self.keep, 0.0, 1.0)
        rgba = np.array([[*_rgb(RED if b else MEAS), al] for b, al in zip(bad, a)])
        size = np.where(bad, 90, 40)
        self.sc = self.ax.scatter(p[:, 0], p[:, 1], np.full(len(p), 0.08), s=size, c=rgba, depthshade=False,
                                  edgecolors="none", zorder=6)


def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def series_axes(fig, rect, xlim, ylim, ylabel, xlabel="temps réel (s)"):
    ax = fig.add_axes(rect, facecolor=PANEL)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(color="#21262d", lw=0.7)
    ax.set_xlabel(xlabel, color=MUTED, size=9)
    ax.set_ylabel(ylabel, color=MUTED, size=9)
    return ax


def right_panel(fig, x0=0.615, y0=0.15, w=0.365, h=0.74):
    from matplotlib.patches import FancyBboxPatch
    fig.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                  transform=fig.transFigure, facecolor=PANEL, edgecolor="#30363d", zorder=-5))


def lines_at(fig, items, x, y0, gap, size=14):
    """Text lines (start_time, text[, style]) that fade in."""
    arts = []
    for k, (t0, txt, *st) in enumerate(items):
        s = dict(color=FG, size=size)
        if st:
            s.update(st[0])
        arts.append((t0, fig.text(x, y0 - k * gap, nbsp(txt), va="center", **s)))
    return arts


def near_world(fig, ctx, rect=(0.0, 0.13, 0.61, 0.78), elev=34, azim=-100, dist=5.0):
    d, h = ctx["opts"]["distance"], ctx["opts"]["height"]
    xv = ctx["xv"]
    w = World(fig, list(rect), (-xv, xv), (-0.8 * d, 1.15 * d), (0, 1.2 * h), grid=d / 4, elev=elev, azim=azim,
              dist=dist)
    z0 = draw_rig3d(w, ctx, 0.12 * d)
    R = 0.7 * d
    compass(w, R)
    return w, R, z0


def sim_clock(ctx, tau, lead, play):
    """Simulation time shown at video time tau (playback `play` x real time) inside the view."""
    sim = ctx["sim"]
    k0, k1 = view_window(ctx, sim, ctx["xw"])
    t = sim["ts"][k0] + max(0.0, tau - lead) * play
    return min(t, sim["ts"][k1]), k0, k1


# --------------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------------
def scene_intro(ctx, path, preview):
    o = ctx["opts"]
    sc = Scene(ctx, 1, "Pourquoi un filtre de Kalman ?",
               "Un drone passe devant les deux UMA-8. Son bruit arrive aux micros et le programme mesure sa direction "
               "plusieurs fois par seconde. Ces mesures tremblent et sautent parfois : faut-il les filtrer, et comment ? "
               "(Dessin pas à l'échelle : cartes et drone agrandis.)", 10.0, total=TOTAL)
    f = sc.fig
    w, R, z0 = near_world(f, ctx, elev=34, azim=-115)
    d, h = o["distance"], o["height"]
    drone = Drone(w, 0.12 * d)
    drone.limit = 0.97 * ctx["xv"]
    ray, = w.ax.plot([], [], [], color=TRUE, lw=1.2, ls="--", zorder=7)
    waves = [(w.ax.plot([], [], [], color="#f0883e", lw=1.4, zorder=4)[0],
              w.ax.plot([], [], [], color="#f0883e", lw=1.4, zorder=4)[0]) for _ in range(4)]
    right_panel(f)
    f.text(0.63, 0.855, "Trois questions", color=ACC, size=15, weight="bold", va="center")
    arts = lines_at(f, [(1.5, "1. Quelle vitesse compte vraiment ?"),
                        (1.5, "    (pas 500 m/s : plus vite que le son !)", {"size": 12, "color": MUTED}),
                        (3.0, "2. Sans Kalman, la direction"),
                        (3.0, "    est-elle stable ?"),
                        (4.5, "3. Qu'apporte le filtre,"),
                        (4.5, "    et quand l'activer ?")], 0.635, 0.77, 0.07, size=16)
    lam_vis = 0.15 * d  # spacing of the drawn wavefronts (slowed down)

    def update(t):
        x = -0.6 * ctx["xw"] + 0.9 * t
        p = np.array([x, d, h])
        drone.set(p, t, ray, z0)
        dirn = -p[:2] / np.linalg.norm(p[:2])
        for j, (l1, l2) in enumerate(waves):
            r = (0.4 * d * t + j * lam_vis) % (4 * lam_vis) + 0.3
            ang = np.linspace(0, 2 * np.pi, 60)
            l1.set_data_3d(p[0] + r * np.cos(ang), p[1] + r * np.sin(ang), np.full(60, p[2]))
            l2.set_data_3d(p[0] + r * np.cos(ang) * dirn[0], p[1] + r * np.cos(ang) * dirn[1], p[2] + r * np.sin(ang))
            a = max(0.0, 1.0 - r / (4 * lam_vis)) * appear(t, 0.5)
            l1.set_alpha(a)
            l2.set_alpha(a)
        w.view(34, -115 + 2.0 * t)
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_rate(ctx, path, preview):
    o, c = ctx["opts"], ctx["c"]
    v, dn, dfar, h = o["speed"], o["distance"], o["far"], o["height"]
    trk = ctx["trk"]
    rate = lambda d: float(np.rad2deg(v / d))  # noqa: E731  max angular rate, at closest approach
    vmax, near = float(trk["max_speed_mps"]), float(trk["near_range_m"])
    sc = Scene(ctx, 2, "Ce qui compte : la vitesse de rotation de la direction",
               f"Deux drones à la même vitesse ({fr(v, 0)} m/s). Vu des cartes, le plus proche tourne bien plus vite : "
               f"sa direction balaie {fr(rate(dn), 0)}° par seconde, contre {fr(rate(dfar), 1)}° pour celui à "
               f"{fr(dfar, 0)} m. Les secteurs colorés montrent l'angle balayé pendant la dernière seconde.", 16.0,
               total=TOTAL)
    f = sc.fig
    w = World(f, [0.0, 0.13, 0.61, 0.78], (-dfar, dfar), (-0.15 * dfar, 1.15 * dfar), (0, 0.3 * dfar),
              grid=dfar / 5, elev=30, azim=-98, dist=5.0)
    z0 = draw_rig3d(w, ctx, 0.07 * dfar)
    drones = [(dn, YEL, Drone(w, 0.06 * dfar, YEL), 0.2 * dfar), (dfar, PRED, Drone(w, 0.06 * dfar, PRED), 0.5 * dfar)]
    arts3d = []
    for d, col, dr, rw in drones:
        ray, = w.ax.plot([], [], [], color=col, lw=1.4, ls="--", zorder=7)
        wedge = w.poly(col, 0.35, 2, edge=col)
        lab = w.ax.text(0, 0, 0, "", color=col, size=10, weight="bold", zorder=12)
        dr.limit = None  # the flight stays inside the view
        arts3d.append((d, col, dr, rw, ray, wedge, lab))
    info = w.info()
    right_panel(f)
    f.text(0.63, 0.855, "Équations", color=ACC, size=15, weight="bold", va="center")
    arts = lines_at(f, [
        (1.0, r"$\theta(t) = \mathrm{atan2}(x(t),\ d)$"),
        (2.5, r"$\dot{\theta} = \dfrac{v\,d}{d^2+x^2} \leq \dfrac{v}{d}$   (rad/s)"),
        (5.0, f"{fr(v, 0)} m/s à {fr(dn, 0)} m → {fr(rate(dn), 0)} °/s", {"size": 14, "color": YEL}),
        (6.0, f"{fr(v, 0)} m/s à {fr(dfar, 0)} m → {fr(rate(dfar), 1)} °/s", {"size": 14, "color": PRED}),
        (7.0, f"{fr(v, 0)} m/s à {fr(5 * dfar, 0)} m → {fr(rate(5 * dfar), 1)} °/s", {"size": 14, "color": MUTED}),
        (9.0, f"500 m/s > c = {fr(c, 0)} m/s : impossible,", {"size": 13, "color": RED}),
        (9.0, "le drone arriverait avant son propre bruit", {"size": 13, "color": RED}),
        (11.0, rf"réglage : $v_{{max}}$ = {fr(vmax, 0)} m/s, $d_{{proche}}$ = {fr(near, 0)} m", {"size": 13}),
        (11.0, rf"→ $\dot{{\theta}}_{{max}}$ = {fr(np.rad2deg(vmax / near), 0)} °/s", {"size": 13})],
        0.635, 0.78, 0.075, size=16)
    x0 = -0.4 * dfar  # flight from x0 to -x0, then hovering
    lead = 1.5

    def update(t):
        ts = max(0.0, t - lead)
        txt = []
        for d, col, dr, rw, ray, wedge, lab in arts3d:
            pos = lambda tt: min(x0 + v * max(0.0, tt), -x0)  # noqa: E731
            x = pos(ts)
            p = np.array([x, d, h])
            dr.set(p, t, ray, z0)
            th_now = np.rad2deg(np.arctan2(x, d))
            th_ago = np.rad2deg(np.arctan2(pos(ts - 1.0), d))
            wedge.set_verts([pie(th_ago, th_now, rw, 0.03)])
            wedge.set_alpha(0.35 * appear(t, lead + 0.5))
            now_rate = np.rad2deg(v * d / (d * d + x * x)) if x < -x0 else 0.0
            lab.set_position((p[0], p[1]))
            lab.set_3d_properties(p[2] + 0.06 * dfar, None)
            lab.set_text(f"{fr(d, 0)} m")
            txt.append(f"drone à {fr(d, 0)} m : {fr(now_rate, 1)} °/s")
        info.set_text("vitesse de rotation actuelle\n" + "\n".join(txt))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_measure(ctx, path, preview):
    o, sim = ctx["opts"], ctx["sim"]
    sc = Scene(ctx, 3, "Ce que donnent les micros : du bruit et des reflets",
               f"Une direction mesurée toutes les {fr(ctx['dt'], 1)} s (points bleus). Hypothèse de simulation : bruit de "
               f"{fr(o['noise_deg'], 0)}° et {fr(100 * o['reflect'], 0)} % de reflets (points rouges), qui donnent une "
               "direction complètement fausse. Ligne pointillée : la vraie direction du drone.", 13.0, total=TOTAL)
    f = sc.fig
    w, R, z0 = near_world(f, ctx)
    d, h = o["distance"], o["height"]
    drone = Drone(w, 0.12 * d)
    drone.limit = 0.97 * ctx["xv"]
    ray, = w.ax.plot([], [], [], color=TRUE, lw=1.2, ls="--", zorder=7)
    true_arrow = GroundArrow(w, R, TRUE, lw=1.4, ls="--")
    dots = Dots(w, R, keep=2.0)
    info = w.info()
    right_panel(f)
    lead, play = 1.0, 0.7
    _, k0, k1 = sim_clock(ctx, 0, lead, play)
    sx = series_axes(f, [0.665, 0.52, 0.3, 0.33], (sim["ts"][k0], sim["ts"][k1]), (-180, 180), "direction (°)")
    sx.set_yticks([-180, -90, 0, 90, 180])
    f.text(0.63, 0.87, "Directions mesurées", color=ACC, size=14, weight="bold", va="center")
    m = slice(k0, k1 + 1)
    sx.plot(sim["ts"][m], wrap180(sim["true"][m]), color=TRUE, lw=1, ls="--")
    ok_sc = sx.scatter([], [], s=12, color=MEAS)
    bad_sc = sx.scatter([], [], s=40, marker="x", color=RED)
    arts = lines_at(f, [(1.5, r"$z_k = \theta_k + v_k$"),
                        (3.0, rf"$v_k \sim \mathcal{{N}}(0,\ \sigma^2)$,  $\sigma$ = {fr(o['noise_deg'], 0)}° (hypothèse)",
                         {"size": 13}),
                        (5.0, f"+ {fr(100 * o['reflect'], 0)} % de reflets : erreur de {fr(o['reflect_min_deg'], 0)}° à 180°",
                         {"size": 13}),
                        (7.0, "Une mesure seule n'est pas fiable", {"size": 13, "color": MUTED})],
                    0.635, 0.41, 0.075, size=16)

    def update(t):
        ts, _, _ = sim_clock(ctx, t, lead, play)
        x = sim["v"] * (ts - o["sim_s"] / 2)
        p = np.array([x, d, h])
        drone.set(p, t, ray, z0)
        true_arrow.set(np.rad2deg(np.arctan2(x, d)), 0.8)
        k = int(np.searchsorted(sim["ts"], ts, side="right")) - 1
        sel = np.arange(max(k0, k - 9), k + 1) if t >= lead else np.arange(0)
        dots.set(sim["z"][sel], sim["out"][sel], ts - sim["ts"][sel])
        shown = np.arange(k0, k + 1) if t >= lead else np.arange(0)
        good, bad = shown[~sim["out"][shown]], shown[sim["out"][shown]]
        ok_sc.set_offsets(np.c_[sim["ts"][good], wrap180(sim["z"][good])] if len(good) else np.empty((0, 2)))
        bad_sc.set_offsets(np.c_[sim["ts"][bad], wrap180(sim["z"][bad])] if len(bad) else np.empty((0, 2)))
        last = f"{fr(wrap180(sim['z'][k]), 0)}°" if t >= lead else "–"
        info.set_text(f"temps réel : {fr(ts - sim['ts'][k0], 1)} s\nvraie direction : "
                      f"{fr(np.rad2deg(np.arctan2(x, d)), 0)}°\ndernière mesure : {last}")
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_average(ctx, path, preview):
    o, sim = ctx["opts"], ctx["sim"]
    n = max(1, int(round(ctx["t_avg"] / ctx["dt"])))
    rmax = np.rad2deg(o["speed"] / o["distance"])
    sc = Scene(ctx, 4, f"Solution simple : moyenner sur {fr(ctx['t_avg'], 1).rstrip('0').rstrip(',')} s",
               "La moyenne (flèche orange) calme le bruit, mais elle reste en retard sur un drone qui tourne vite (secteur "
               "orange) et un reflet la tire pendant toute la durée de la moyenne. Le programme, lui, moyenne les produits "
               "entre micros avant de calculer la direction, ce qui résiste mieux aux reflets que ce schéma.", 14.0,
               total=TOTAL)
    f = sc.fig
    w, R, z0 = near_world(f, ctx)
    d, h = o["distance"], o["height"]
    drone = Drone(w, 0.12 * d)
    drone.limit = 0.97 * ctx["xv"]
    ray, = w.ax.plot([], [], [], color=TRUE, lw=1.2, ls="--", zorder=7)
    true_arrow = GroundArrow(w, R, TRUE, lw=1.4, ls="--")
    avg_arrow = GroundArrow(w, 0.92 * R, AVG, lw=3.0, zorder=6)
    lag = w.poly(AVG, 0.3, 2, edge=AVG)
    dots = Dots(w, R, keep=ctx["t_avg"])
    info = w.info()
    right_panel(f)
    lead, play = 1.0, 0.7
    _, k0, k1 = sim_clock(ctx, 0, lead, play)
    sx = series_axes(f, [0.665, 0.52, 0.3, 0.33], (sim["ts"][k0], sim["ts"][k1]), (-180, 180), "direction (°)")
    sx.set_yticks([-180, -90, 0, 90, 180])
    f.text(0.63, 0.87, "Vraie direction et moyenne", color=ACC, size=14, weight="bold", va="center")
    m = slice(k0, k1 + 1)
    sx.plot(sim["ts"][m], wrap180(sim["true"][m]), color=TRUE, lw=1, ls="--")
    avg_l, = sx.plot([], [], color=AVG, lw=2)
    arts = lines_at(f, [
        (1.5, rf"$\bar{{\theta}}_k = \mathrm{{arg}}\,\sum_{{i=0}}^{{N-1}} e^{{\,j z_{{k-i}}}}$,   N = {n}"),
        (3.5, r"retard $\approx \dot{\theta}\cdot T/2$", {"size": 15}),
        (5.0, f"à {fr(o['distance'], 0)} m : {fr(rmax, 0)} °/s × {fr(ctx['t_avg'] / 2, 1)} s ≈ "
              f"{fr(rmax * ctx['t_avg'] / 2, 0)}°", {"size": 14, "color": AVG}),
        (7.0, f"un reflet pèse 1/{n} pendant {fr(ctx['t_avg'], 1).rstrip('0').rstrip(',')} s", {"size": 14})],
        0.635, 0.41, 0.075, size=16)

    def update(t):
        ts, _, _ = sim_clock(ctx, t, lead, play)
        x = sim["v"] * (ts - o["sim_s"] / 2)
        p = np.array([x, d, h])
        th = np.rad2deg(np.arctan2(x, d))
        drone.set(p, t, ray, z0)
        true_arrow.set(th, 0.8)
        k = int(np.searchsorted(sim["ts"], ts, side="right")) - 1
        on = t >= lead
        sel = np.arange(max(0, k - n + 1), k + 1) if on else np.arange(0)
        dots.set(sim["z"][sel], sim["out"][sel], ts - sim["ts"][sel])
        a = sim["avg"][k]
        avg_arrow.set(a, appear(t, lead))
        lag.set_verts([pie(a, th, 0.6 * R, 0.03)])
        lag.set_alpha(0.3 * appear(t, lead))
        shown = np.arange(k0, k + 1) if on else np.arange(0)
        avg_l.set_data(sim["ts"][shown], wrap180(sim["avg"][shown]))
        info.set_text(f"temps réel : {fr(ts - sim['ts'][k0], 1)} s\nécart moyenne – vraie : "
                      f"{fr(abs(wrap180(a - th)), 0)}°")
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_steps(ctx, path, preview):
    o, sim, kf = ctx["opts"], ctx["sim"], ctx["kf"]
    k0, k1 = view_window(ctx, sim, ctx["xw"])
    rej = [k for k in range(k0, k1 + 1) if sim["out"][k] and not sim["used"][k]]
    k_out = min(rej, key=lambda k: abs(sim["x"][k]))
    ks = list(range(k_out - 3, k_out + 4))
    step, lead = 1.9, 1.0
    sig_a = np.sqrt(kf.q)
    sc = Scene(ctx, 5, "Le filtre de Kalman, pas à pas : prédire, vérifier, corriger",
               "À chaque mesure : 1) il prédit la direction grâce à la vitesse de rotation estimée (flèche violette) ; "
               "2) il ouvre une porte autour de la prédiction (secteur violet) ; 3) une mesure dans la porte corrige "
               "l'estimation (flèche rouge), une mesure hors de la porte, comme ce reflet, est ignorée.",
               lead + step * len(ks) + 1.5, total=TOTAL)
    f = sc.fig
    w, R, z0 = near_world(f, ctx, elev=48, azim=-96, dist=6.2)
    d, h = o["distance"], o["height"]
    drone = Drone(w, 0.12 * d)
    drone.limit = 0.97 * ctx["xv"]
    ray, = w.ax.plot([], [], [], color=TRUE, lw=1.2, ls="--", zorder=7)
    true_arrow = GroundArrow(w, R, TRUE, lw=1.2, ls="--")
    gate = w.poly(PRED, 0.25, 2, edge=PRED)
    pred = GroundArrow(w, 0.85 * R, PRED, lw=2.4, ls="--", zorder=6)
    est = GroundArrow(w, 0.78 * R, KF, lw=3.2, zorder=7)
    dots = Dots(w, R, keep=step * 4)
    info = w.info(size=12)
    verdict = w.ax.text2D(0.5, 0.06, "", transform=w.ax.transAxes, size=15, weight="bold", ha="center", zorder=20,
                          bbox=dict(facecolor=BG, edgecolor="#30363d", alpha=0.85, pad=5))
    right_panel(f)
    f.text(0.63, 0.855, "Équations (vrai code)", color=ACC, size=15, weight="bold", va="center")
    g = kf.gate
    arts = lines_at(f, [
        (0.5, "1. prédire", {"color": PRED, "weight": "bold", "size": 14}),
        (0.5, r"$\theta^- = \theta + \dot{\theta}\,\Delta t$,   $P^- = F P F^T + Q$"),
        (1.5, "2. vérifier", {"color": PRED, "weight": "bold", "size": 14}),
        (1.5, r"$\nu = z - \theta^-$,   $S = P^-_{\theta\theta} + \sigma_z^2$"),
        (1.5, rf"utilisée si $|\nu| \leq {g:g}\sqrt{{S}}$"),
        (2.5, "3. corriger", {"color": KF, "weight": "bold", "size": 14}),
        (2.5, r"$K = P^- H^T / S$,   $x = x^- + K\,\nu$"),
        (2.5, r"$P = (I - K H)\,P^-$"),
        (3.5, rf"$\sigma_z$ = {fr(np.sqrt(kf.r), 0)}°,  $\sigma_a$ = {fr(sig_a, 1)} °/s²,  $\Delta t$ = {fr(ctx['dt'], 1)} s",
         {"size": 12, "color": MUTED})], 0.635, 0.79, 0.071, size=15)

    def update(t):
        i = int(np.clip((t - lead) // step, 0, len(ks) - 1))
        ph = float(np.clip((t - lead - i * step) / step, 0, 1)) if t >= lead else 0.0
        k = ks[i]
        prev = sim["kf"][k - 1]
        tt = sim["ts"][k - 1] + (sim["ts"][k] - sim["ts"][k - 1]) * ease(ph / 0.3)
        x = sim["v"] * (tt - o["sim_s"] / 2)
        th = np.rad2deg(np.arctan2(x, d))
        drone.set(np.array([x, d, h]), t, ray, z0)
        true_arrow.set(th, 0.7)
        p_th = sim["prior"][k]
        pred_now = prev + wrap180(p_th - prev) * ease(ph / 0.3)
        pred.set(pred_now, appear(t, lead, 0.3))
        half = sim["half"][k]
        gate.set_verts([band(p_th, half, 0.55 * R, 1.08 * R, 0.02)])
        gate.set_alpha(0.25 * ease((ph - 0.3) / 0.2) if t >= lead else 0.0)
        show_meas = ph >= 0.5 and t >= lead
        sel = [j for j in ks[:i] if j >= ks[0]] + ([k] if show_meas else [])
        dots.set(sim["z"][sel], sim["out"][sel] & ~sim["used"][sel] if len(sel) else [],
                 [(i - ks.index(j)) * step + max(0.0, ph - 0.5) * step for j in sel])
        used = bool(sim["used"][k])
        target = sim["kf"][k]
        e_now = prev + wrap180(target - prev) * ease((ph - 0.68) / 0.27) if t >= lead else prev
        est.set(e_now)
        nu = float(wrap180(sim["z"][k] - p_th))
        K0 = (sim["S"][k] - sim["r"]) / sim["S"][k]
        info.set_text(f"mesure n° {i + 1}/{len(ks)}\nν = {fr(nu, 0)}°\nporte = ±{fr(half, 0)}°\nK = {fr(K0, 2)}")
        if not show_meas:
            verdict.set_text("1. prédire" if ph < 0.3 else "2. ouvrir la porte")
            verdict.set_color(PRED)
        elif used:
            verdict.set_text("mesure dans la porte → utilisée, on corrige")
            verdict.set_color("#3fb950")
        else:
            verdict.set_text("hors de la porte → rejetée (reflet), on garde la prédiction")
            verdict.set_color(RED)
        verdict.set_alpha(appear(t, lead, 0.3))
        fade_items(arts, t)
    sc.run(path, update, ctx["fps"], preview)


def scene_compare(ctx, path, preview):
    o, sim = ctx["opts"], ctx["sim"]
    sc = Scene(ctx, 6, "Comparaison : moyenne contre Kalman",
               "Même passage du drone, mêmes mesures. La moyenne (orange) traîne derrière et se fait tirer par les reflets ; "
               "le filtre de Kalman (rouge) reste sur le drone, sans retard, et ignore les reflets. En bas à droite : "
               "l'erreur de chacun au cours du temps.", 14.0, total=TOTAL)
    f = sc.fig
    w, R, z0 = near_world(f, ctx)
    d, h = o["distance"], o["height"]
    drone = Drone(w, 0.12 * d)
    drone.limit = 0.97 * ctx["xv"]
    ray, = w.ax.plot([], [], [], color=TRUE, lw=1.2, ls="--", zorder=7)
    true_arrow = GroundArrow(w, R, TRUE, lw=1.4, ls="--")
    avg_arrow = GroundArrow(w, 0.92 * R, AVG, lw=3.0, zorder=6)
    kf_arrow = GroundArrow(w, 0.8 * R, KF, lw=3.2, zorder=7)
    dots = Dots(w, R, keep=1.0)
    info = w.info()
    right_panel(f)
    lead, play = 1.0, 0.8
    _, k0, k1 = sim_clock(ctx, 0, lead, play)
    f.text(0.63, 0.87, "Direction", color=ACC, size=14, weight="bold", va="center")
    sx = series_axes(f, [0.665, 0.56, 0.3, 0.28], (sim["ts"][k0], sim["ts"][k1]), (-100, 100), "direction (°)",
                     xlabel="")
    m = slice(k0, k1 + 1)
    sx.plot(sim["ts"][m], wrap180(sim["true"][m]), color=TRUE, lw=1, ls="--")
    a_l, = sx.plot([], [], color=AVG, lw=1.8)
    k_l, = sx.plot([], [], color=KF, lw=2.2)
    f.text(0.63, 0.49, "Erreur", color=ACC, size=14, weight="bold", va="center")
    ex = series_axes(f, [0.665, 0.2, 0.3, 0.26], (sim["ts"][k0], sim["ts"][k1]), (0, 40), "erreur (°)")
    ea, = ex.plot([], [], color=AVG, lw=1.6, label="moyenne")
    ek, = ex.plot([], [], color=KF, lw=2.0, label="Kalman")
    ex.legend(loc="upper right", facecolor=PANEL, edgecolor="#30363d", labelcolor=FG, fontsize=8)
    err_a = np.abs(wrap180(sim["avg"] - sim["true"]))
    err_k = np.abs(wrap180(sim["kf"] - sim["true"]))

    def update(t):
        ts, _, _ = sim_clock(ctx, t, lead, play)
        x = sim["v"] * (ts - o["sim_s"] / 2)
        th = np.rad2deg(np.arctan2(x, d))
        drone.set(np.array([x, d, h]), t, ray, z0)
        true_arrow.set(th, 0.8)
        k = int(np.searchsorted(sim["ts"], ts, side="right")) - 1
        on = t >= lead
        sel = np.arange(max(0, k - 4), k + 1) if on else np.arange(0)
        dots.set(sim["z"][sel], sim["out"][sel], ts - sim["ts"][sel])
        avg_arrow.set(sim["avg"][k], appear(t, lead))
        kf_arrow.set(sim["kf"][k], appear(t, lead))
        shown = np.arange(k0, k + 1) if on else np.arange(0)
        a_l.set_data(sim["ts"][shown], wrap180(sim["avg"][shown]))
        k_l.set_data(sim["ts"][shown], wrap180(sim["kf"][shown]))
        ea.set_data(sim["ts"][shown], np.minimum(err_a[shown], 39.5))
        ek.set_data(sim["ts"][shown], np.minimum(err_k[shown], 39.5))
        info.set_text(f"temps réel : {fr(ts - sim['ts'][k0], 1)} s\nerreur moyenne : {fr(err_a[k], 0)}°\n"
                      f"erreur Kalman : {fr(err_k[k], 0)}°")
    sc.run(path, update, ctx["fps"], preview)


def scene_when(ctx, path, preview):
    o = ctx["opts"]
    v = o["speed"]
    cases = [(f"drone {fr(v, 0)} m/s à {fr(dd, 0)} m", dd, v) for dd in o["table_distances"]]
    cases.append((f"téléphone posé à {fr(o['phone_distance'], 0)} m", o["phone_distance"], 0.0))
    stats = [(name, run_stats(ctx, dd, vv, o["trials"])) for name, dd, vv in cases]
    confirm = float(ctx["trk"].get("confirm_s", 0.5))
    sc = Scene(ctx, 7, "Résultats et quand l'activer",
               f"Simulation ({o['trials']} essais par cas, bruit {fr(o['noise_deg'], 0)}° et "
               f"{fr(100 * o['reflect'], 0)} % de reflets supposés). Les erreurs typiques se ressemblent ; le filtre fait "
               "la différence sur les pires cas (reflets) et sur un drone proche qui tourne vite.", 15.0, total=TOTAL)
    f = sc.fig
    d = o["distance"]
    w = World(f, [0.0, 0.16, 0.38, 0.72], (-d, d), (-d, d), (0, 0.6 * d), grid=d / 4, elev=30, azim=-60, dist=5.2)
    draw_rig3d(w, ctx, 0.12 * d, label=False)
    R = 0.45 * d
    compass(w, R, labels=False)
    drone = Drone(w, 0.12 * d)
    kf_arrow = GroundArrow(w, 0.85 * R, KF, lw=3.0)
    # table
    x_cols = [0.40, 0.65, 0.76, 0.87]
    f.text(x_cols[0], 0.86, f"Erreur médiane  /  temps avec une erreur > {fr(o['bad_deg'], 0)}°", color=ACC, size=14,
           weight="bold", va="center")
    hdr = [f.text(x, 0.80, s, color=c, size=12, weight="bold", va="center")
           for x, s, c in zip(x_cols[1:], ["brute", "moyenne", "Kalman"], [MEAS, AVG, KF])]
    rows = []
    for r, (name, st) in enumerate(stats):
        y = 0.74 - r * 0.055
        rows.append(f.text(x_cols[0], y, name, color=FG, size=12, va="center"))
        for x, key in zip(x_cols[1:], ("raw", "avg", "kf")):
            med, share = st[key]
            rows.append(f.text(x, y, f"{fr(med, 1)}°  /  {fr(share, 1)} %", color=FG, size=12, va="center",
                               weight="bold" if key == "kf" else "normal"))
    concl = lines_at(f, [
        (6.0, "Téléphone posé : Kalman facultatif. La stabilité vient de la détection,", {"size": 13}),
        (6.0, "de la moyenne des produits entre micros, des 2 cartes et des rayons.", {"size": 13}),
        (8.0, "Drone en vol, surtout proche : activer KALMAN", {"size": 13, "color": "#3fb950", "weight": "bold"}),
        (8.0, "(rejette les reflets, sans retard).", {"size": 13, "color": "#3fb950"}),
        (10.0, f"Contrepartie : un vrai saut n'est accepté qu'après {fr(confirm, 1)} s.", {"size": 13}),
        (11.5, "État actuel de rig_config.json : Kalman " + ("activé" if ctx["trk_on"] else "désactivé") + ".",
         {"size": 13, "color": MUTED})], 0.40, 0.47, 0.05)

    def update(t):
        ang = np.deg2rad(20.0 * t)
        x, y = 0.6 * d * np.sin(ang), 0.6 * d * np.cos(ang)
        drone.set(np.array([x, y, 0.35 * d]), t)
        kf_arrow.set(np.rad2deg(np.arctan2(x, y)))
        w.view(30, -60 + 4.0 * t)
        a = appear(t, 1.5)
        for h_ in hdr:
            h_.set_alpha(a)
        for j, r_ in enumerate(rows):
            r_.set_alpha(appear(t, 2.0 + 0.6 * (j // 4)))
        fade_items(concl, t)
    sc.run(path, update, ctx["fps"], preview)


SCENES = [scene_intro, scene_rate, scene_measure, scene_average, scene_steps, scene_compare, scene_when]
PREVIEW_T = [6.0, 9.0, 9.0, 10.0, 1.0 + 1.9 * 3 + 1.2, 10.0, 13.0]


def render(job):
    k, opts, path, preview = job
    ctx = make_ctx(opts)
    SCENES[k](ctx, path, PREVIEW_T[k] if preview else None)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "video_kalman_fr.mp4"))
    ap.add_argument("--speed", type=float, default=15.0, help="vitesse du drone (m/s)")
    ap.add_argument("--distance", type=float, default=20.0, help="distance du drone proche (m)")
    ap.add_argument("--far", type=float, default=100.0, help="distance du drone lointain, scène 2 (m)")
    ap.add_argument("--height", type=float, default=10.0, help="hauteur de vol (m)")
    ap.add_argument("--noise-deg", type=float, default=5.0, help="bruit d'une mesure de direction (hypothèse, °)")
    ap.add_argument("--reflect", type=float, default=0.05, help="part des mesures qui sont des reflets (hypothèse)")
    ap.add_argument("--reflect-min-deg", type=float, default=60.0, help="erreur minimale d'un reflet (°)")
    ap.add_argument("--sim-s", type=float, default=20.0, help="durée simulée du passage (s)")
    ap.add_argument("--table-distances", default="20,100,500", help="distances du tableau final (m)")
    ap.add_argument("--phone-distance", type=float, default=5.0, help="téléphone posé, tableau final (m)")
    ap.add_argument("--trials", type=int, default=50, help="essais par cas du tableau")
    ap.add_argument("--bad-deg", type=float, default=20.0, help="erreur comptée comme grosse dans le tableau (°)")
    ap.add_argument("--only", default="", help="scènes à produire seulement (ex. 3,5), pour les aperçus")
    ap.add_argument("--seed", type=int, default=0, help="première graine essayée pour le passage montré")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--preview", action="store_true", help="une image par scène dans docs/video_preview_kalman/")
    a = ap.parse_args()
    opts = dict(speed=a.speed, distance=a.distance, far=a.far, height=a.height, noise_deg=a.noise_deg,
                reflect=a.reflect, reflect_min_deg=a.reflect_min_deg, sim_s=a.sim_s, seed=a.seed, fps=a.fps,
                table_distances=[float(x) for x in a.table_distances.split(",") if x.strip()],
                phone_distance=a.phone_distance, trials=a.trials, bad_deg=a.bad_deg)
    only = [int(x) - 1 for x in a.only.split(",") if x.strip()] or list(range(len(SCENES)))
    if a.preview:
        out_dir = os.path.join(HERE, "video_preview_kalman")
        os.makedirs(out_dir, exist_ok=True)
        jobs = [(k, opts, os.path.join(out_dir, f"scene_{k + 1:02d}.png"), True) for k in only]
    else:
        tmp = tempfile.mkdtemp(prefix="video_kalman_")
        jobs = [(k, opts, os.path.join(tmp, f"scene_{k + 1:02d}.mp4"), False) for k in only]
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        paths = pool.map(render, jobs)
    if a.preview:
        print("\n".join(paths))
        return
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{p}'\n" for p in paths)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    a.out], check=True)
    print(a.out)


if __name__ == "__main__":
    main()
