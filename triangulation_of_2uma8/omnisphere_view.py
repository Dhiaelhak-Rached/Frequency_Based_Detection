#!/usr/bin/env python3
"""Omnisphere: live 3D view of the located source around the rig.

The wireframe sphere is centred on the rig (mean microphone height) with the radius of the current
distance to the source, so the source sits on it: its parallels read the elevation, its meridians
the azimuth, and its equator is the arrays' height. The source is a shaded ball coloured by its
height z, on a stem down to its shadow on the ground; a trail keeps its recent positions, so moving
shows how z changes. A direction without distance (one array alone) is a ray ending on the sphere.
In simulation the true source is drawn as a dashed ball.

Drag to rotate, mouse wheel to zoom, double-click to reset the view.
"""

import time
import tkinter as tk
from collections import deque

import numpy as np

BG = "#0d1117"
GRID = "#262f3a"
FG = "#e6edf3"
MUTED = "#8b949e"
TRUTH = "#d2a8ff"
RAY = "#f0883e"
SPHERE = (88, 166, 255)  # wireframe colour, faded with depth
ARRAY_COLORS = {"front": "#3fb950", "left": "#58a6ff"}  # same colours as the 2D map
HEIGHT_STOPS = [(0.0, (59, 130, 246)), (0.35, (16, 185, 129)), (0.65, (250, 204, 21)), (1.0, (239, 68, 68))]


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(np.clip(c, 0, 255)) for c in rgb)


def height_rgb(t: float):
    """Colour of a height: 0 = ground (blue) ... 1 = top of the scene (red)."""
    t = float(np.clip(t, 0.0, 1.0))
    for (t0, c0), (t1, c1) in zip(HEIGHT_STOPS, HEIGHT_STOPS[1:]):
        if t <= t1:
            a = (t - t0) / (t1 - t0)
            return tuple(c0[i] + a * (c1[i] - c0[i]) for i in range(3))
    return HEIGHT_STOPS[-1][1]


def _nice_step(span: float) -> float:
    """Ring spacing of the ground grid: 1, 2 or 5 x 10^k metres, ~4-8 rings in the view."""
    raw = max(span, 1e-3) / 5.0
    k = 10.0 ** np.floor(np.log10(raw))
    return float(min((m * k for m in (1.0, 2.0, 5.0, 10.0)), key=lambda s: abs(s - raw)))


class OmnisphereView:
    """Toplevel window that redraws the 3D scene from the tracker's latest estimate (`gui.last_fix`)."""

    def __init__(self, root: tk.Misc, gui, period_ms: int = 100, trail_s: float = 15.0,
                 min_radius_m: float = 1.5, yaw_deg: float = 205.0, pitch_deg: float = 25.0,
                 size=(760, 600)):
        self.gui = gui
        self.period_ms = period_ms
        self.trail_s = trail_s
        self.min_radius_m = min_radius_m
        self.default_view = (yaw_deg, pitch_deg)
        self.yaw, self.pitch = self.default_view
        self.zoom = 1.0
        self.trail = deque()  # (time, xyz)
        geo = gui.geo
        self.array_z = {a: float(np.mean(list(arr.mic_heights.values()) or [0.0])) for a, arr in geo.arrays.items()}
        self.centre = np.array([0.0, 0.0, float(np.mean(list(self.array_z.values())))])  # rig origin, arrays' height
        el_range = geo.cfg.get("cross_array", {}).get("elevation_range_deg", (-60.0, 80.0))
        self.parallels = [e for e in range(-75, 90, 15) if el_range[0] - 1e-9 <= e <= el_range[1] + 1e-9]
        self.scene_r = 2.0 * min_radius_m
        self.is_open = True

        self.win = tk.Toplevel(root)
        self.win.title("Omnisphère 3D — position et hauteur z")
        self.win.configure(bg=BG)
        self.canvas = tk.Canvas(self.win, width=size[0], height=size[1], bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        tk.Label(self.win, text="Glisser : tourner   |   molette : zoom   |   double-clic : vue par défaut",
                 bg=BG, fg=MUTED, font=("Helvetica", 9)).pack(fill="x")
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<Double-Button-1>", lambda e: self.reset_view())
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom_by(1.1 if e.delta > 0 else 1 / 1.1))
        self.canvas.bind("<Button-4>", lambda e: self.zoom_by(1.1))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_by(1 / 1.1))
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self._drag_from = None
        self._tick()

    # View control --------------------------------------------------------------------------------
    def rotate(self, d_yaw: float = 0.0, d_pitch: float = 0.0):
        self.yaw = (self.yaw + d_yaw) % 360.0
        self.pitch = float(np.clip(self.pitch + d_pitch, 2.0, 88.0))

    def zoom_by(self, factor: float):
        self.zoom = float(np.clip(self.zoom * factor, 0.2, 8.0))

    def reset_view(self):
        self.yaw, self.pitch = self.default_view
        self.zoom = 1.0

    def _press(self, e):
        self._drag_from = (e.x, e.y)

    def _drag(self, e):
        if self._drag_from is not None:
            self.rotate(-(e.x - self._drag_from[0]) * 0.4, (e.y - self._drag_from[1]) * 0.3)
            self._drag_from = (e.x, e.y)

    def close(self):
        self.is_open = False
        self.win.destroy()

    # Projection ----------------------------------------------------------------------------------
    def _set_camera(self, w, h):
        yaw, pitch = np.deg2rad(self.yaw), np.deg2rad(self.pitch)
        back = np.array([np.cos(pitch) * np.sin(yaw), np.cos(pitch) * np.cos(yaw), np.sin(pitch)])
        fwd = -back
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        s = self.scene_r / self.zoom
        self._cam = dict(right=right, up=up, fwd=fwd, d=3.0 * s, f=0.42 * min(w, h) * 3.0, cx=w / 2.0, cy=h * 0.55)

    def _proj(self, p):
        """World point(s) (..., 3) -> screen x, screen y, depth."""
        c = self._cam
        q = np.asarray(p, dtype=float) - self.centre
        depth = np.maximum(c["d"] + q @ c["fwd"], 0.05 * c["d"])
        return c["cx"] + c["f"] * (q @ c["right"]) / depth, c["cy"] - c["f"] * (q @ c["up"]) / depth, depth

    def _polyline(self, pts, fill, width=1, dash=None):
        x, y, _ = self._proj(pts)
        coords = np.column_stack([x, y]).ravel().tolist()
        if len(coords) >= 4:
            self.canvas.create_line(*coords, fill=fill, width=width, dash=dash)

    # Estimate ------------------------------------------------------------------------------------
    def _estimate(self):
        """Latest estimate as (xyz or None, direction (origin, unit vector) or None, label)."""
        fix = self.gui.last_fix
        if not fix:
            return None, None, "en attente d'une détection"
        method = fix.get("method", "")
        origin = np.asarray(fix.get("origin", (0.0, 0.0)), dtype=float)
        z = fix.get("z")
        xy = None
        if fix.get("x") is not None and fix.get("y") is not None:
            xy = np.array([fix["x"], fix["y"]], dtype=float)
        elif fix.get("range") and z is not None:
            b = np.deg2rad(fix["bearing"])
            xy = origin + fix["range"] * np.array([np.sin(b), np.cos(b)])
        if xy is not None:
            return np.array([xy[0], xy[1], z if z is not None else np.nan]), None, method
        el = fix.get("elevation")
        b, e = np.deg2rad(fix["bearing"]), np.deg2rad(el if el is not None else 0.0)
        o3 = np.array([origin[0], origin[1], fix.get("origin_z", self.centre[2])])
        return None, (o3, np.array([np.cos(e) * np.sin(b), np.cos(e) * np.cos(b), np.sin(e)]), el is not None), method

    # Drawing -------------------------------------------------------------------------------------
    def _tick(self):
        if not self.is_open:
            return
        try:
            self.draw()
        except tk.TclError:
            self.is_open = False
            return
        except Exception:  # the view must never stop the tracker
            import traceback
            traceback.print_exc()
        self.win.after(self.period_ms, self._tick)

    def draw(self):
        cv = self.canvas
        w, h = cv.winfo_width(), cv.winfo_height()
        if w < 10:
            w, h = int(cv.cget("width")), int(cv.cget("height"))
        truth_key = None
        if self.gui.simulate:
            m = self.gui.audio_mgr
            truth_key = (tuple(np.round(m._simulation_state()[0], 3)), round(m.sim_target_height_m, 3))
        # Redraw only when something changed: a new estimate, the view, the simulated source
        key = (id(self.gui.last_fix), self.yaw, self.pitch, self.zoom, w, h, truth_key)
        if key == getattr(self, "_drawn", None):
            return
        self._drawn = key
        cv.delete("all")
        pos, direction, method = self._estimate()
        now = time.time()
        if method != getattr(self, "_method", None) and (pos is not None or direction is not None):
            self.trail.clear()  # another method: its track starts afresh
            self._method = method

        truth = None
        if self.gui.simulate:
            mgr = self.gui.audio_mgr
            txy = np.asarray(mgr._simulation_state()[0], dtype=float)
            truth = np.array([txy[0], txy[1], mgr.sim_target_height_m])
        if pos is not None and np.isfinite(pos[2]):
            self.trail.append((now, pos.copy()))
        while self.trail and now - self.trail[0][0] > self.trail_s:
            self.trail.popleft()

        # Scene size follows the source (smoothly), never below min_radius_m
        dist = float(np.linalg.norm(np.nan_to_num(pos - self.centre))) if pos is not None else 0.0
        reach = max([self.min_radius_m, dist] + ([float(np.linalg.norm(truth - self.centre))] if truth is not None else []))
        self.scene_r += 0.2 * (1.25 * reach - self.scene_r)
        self._set_camera(w, h)
        top = self.centre[2] + self.scene_r  # height that maps to the top of the colour scale

        self._draw_ground()
        radius = dist if pos is not None and dist > 0.2 else 0.8 * self.scene_r
        self._draw_sphere(radius)
        self._draw_arrays()
        self._draw_trail(top)
        if truth is not None:
            self._draw_ball(truth, None, top, outline_only=True)
        if pos is not None:
            self._draw_ball(pos, method, top)
        elif direction is not None:
            o3, u, has_el = direction
            end = o3 + u * radius
            self._polyline(np.array([o3, end]), RAY, width=3)
            x, y, _ = self._proj(end)
            cv.create_oval(x - 7, y - 7, x + 7, y + 7, outline=RAY, width=3)
            el_txt = f"El {np.rad2deg(np.arcsin(u[2])):+.0f}°" if has_el else "El ?"
            cv.create_text(x + 12, y, text=f"direction seule ({el_txt}) : pas de distance, donc pas de z",
                           fill=RAY, anchor="w", font=("Helvetica", 9, "bold"))
        self._draw_gauge(w, h, top, pos, truth)
        self._draw_hud(pos, direction, method, truth)

    def _draw_ground(self):
        span = self.scene_r / self.zoom
        step = _nice_step(span)
        n = int(np.ceil(span / step))
        a = np.linspace(0.0, 2.0 * np.pi, 73)
        for k in range(1, n + 1):
            r = k * step
            self._polyline(np.column_stack([r * np.sin(a), r * np.cos(a), np.zeros_like(a)]), GRID)
            x, y, _ = self._proj([0.0, r, 0.0])
            self.canvas.create_text(x + 3, y, text=f"{r:g} m", fill=MUTED, anchor="w", font=("Monospace", 7))
        for b in range(0, 360, 30):
            rb = np.deg2rad(b)
            self._polyline(np.array([[0.0, 0.0, 0.0], [n * step * np.sin(rb), n * step * np.cos(rb), 0.0]]), GRID)
        x0, y0, _ = self._proj([0.0, 0.0, 0.0])
        x1, y1, _ = self._proj([0.0, n * step, 0.0])
        self.canvas.create_line(x0, y0, x1, y1, fill=MUTED, arrow="last", width=2)
        self.canvas.create_text(x1, y1 - 10, text="AVANT (+Y)", fill=MUTED, font=("Helvetica", 8, "bold"))

    def _draw_sphere(self, radius):
        """Parallels (elevation) and meridians (azimuth), fainter at the back, none below ground."""
        segments = []
        a = np.deg2rad(np.arange(0.0, 360.1, 7.5))
        for e in self.parallels:
            er = np.deg2rad(e)
            pts = self.centre + radius * np.column_stack([np.cos(er) * np.sin(a), np.cos(er) * np.cos(a),
                                                          np.full_like(a, np.sin(er))])
            segments.append((pts, 2 if e == 0 else 1))
        lo, hi = np.deg2rad(min(self.parallels)), np.deg2rad(max(self.parallels))
        el = np.linspace(lo, hi, 25)
        for b in range(0, 360, 30):
            rb = np.deg2rad(b)
            pts = self.centre + radius * np.column_stack([np.cos(el) * np.sin(rb), np.cos(el) * np.cos(rb), np.sin(el)])
            segments.append((pts, 1))
        d_ref = self._cam["d"]
        for pts, width in segments:
            x, y, depth = self._proj(pts)
            for i in range(len(pts) - 1):
                if pts[i, 2] < 0.0 and pts[i + 1, 2] < 0.0:
                    continue
                front = float(np.clip((d_ref - 0.5 * (depth[i] + depth[i + 1])) / radius, -1.0, 1.0))
                shade = 0.25 + 0.45 * (front + 1.0) / 2.0
                self.canvas.create_line(x[i], y[i], x[i + 1], y[i + 1], width=width,
                                        fill=_hex(tuple(c * shade for c in SPHERE)))
        x, y, _ = self._proj(self.centre + [0.0, 0.0, radius])
        self.canvas.create_text(x, y - 10, text=f"omnisphère r = {radius:.2f} m", fill=_hex(SPHERE), font=("Helvetica", 8))

    def _draw_arrays(self):
        geo = self.gui.geo
        for a, arr in geo.arrays.items():
            colour = ARRAY_COLORS.get(a, RAY)
            c = np.array([arr.center[0], arr.center[1], self.array_z[a]])
            o = np.deg2rad(arr.orientation_deg)
            axis = np.array([np.cos(o), -np.sin(o), 0.0])  # along the board, horizontal
            local = np.array([np.dot(np.r_[p, 0.0] - np.r_[arr.center, 0.0], axis) for p in arr.mic_positions.values()])
            half_w = max(float(np.max(np.abs(local))), 0.02) + 0.01
            heights = np.array(list(arr.mic_heights.values()) or [self.array_z[a]])
            half_h = max(float(np.max(np.abs(heights - self.array_z[a]))), 0.02) + 0.01
            up = np.array([0.0, 0.0, 1.0])
            quad = np.array([c - half_w * axis - half_h * up, c + half_w * axis - half_h * up,
                             c + half_w * axis + half_h * up, c - half_w * axis + half_h * up])
            x, y, _ = self._proj(quad)
            self.canvas.create_polygon(*np.column_stack([x, y]).ravel().tolist(), fill=colour, outline="#ffffff")
            self._polyline(np.array([[c[0], c[1], 0.0], c - half_h * up]), MUTED, dash=(2, 2))
            normal = c + 0.25 * np.array([np.sin(o), np.cos(o), 0.0])  # face normal: where the board looks
            self._polyline(np.array([c, normal]), colour, width=2)
            xl, yl, _ = self._proj(c + (half_h + 0.05) * up)
            self.canvas.create_text(xl, yl - 6, text=arr.name.split()[0], fill=colour, font=("Helvetica", 8, "bold"))

    def _draw_trail(self, top):
        pts = [p for _, p in self.trail]
        if len(pts) < 2:
            return
        x, y, _ = self._proj(np.array(pts))
        n = len(pts)
        for i in range(n - 1):
            fade = 0.3 + 0.7 * (i + 1) / n
            rgb = height_rgb((pts[i][2] - 0.0) / max(top, 1e-6))
            self.canvas.create_line(x[i], y[i], x[i + 1], y[i + 1], width=2, fill=_hex(tuple(c * fade for c in rgb)))

    def _draw_ball(self, p, method, top, outline_only=False):
        cv = self.canvas
        z_known = np.isfinite(p[2])
        pz = p if z_known else np.array([p[0], p[1], self.centre[2]])
        ground = np.array([pz[0], pz[1], 0.0])
        gx, gy, _ = self._proj(ground)
        x, y, depth = self._proj(pz)
        r = max(5.0, self._cam["f"] * 0.06 * self.scene_r / float(depth))
        if outline_only:
            cv.create_oval(x - r - 3, y - r - 3, x + r + 3, y + r + 3, outline=TRUTH, width=2, dash=(4, 3))
            cv.create_line(gx, gy, x, y + r, fill=TRUTH, dash=(2, 3))
            cv.create_text(x - r - 6, y, text=f"vraie z {p[2]:+.2f}", fill=TRUTH, anchor="e", font=("Helvetica", 8, "bold"))
            return
        rgb = height_rgb(pz[2] / max(top, 1e-6)) if z_known else (139, 148, 158)
        cv.create_oval(gx - r, gy - 0.35 * r, gx + r, gy + 0.35 * r, fill="#000000", outline="")  # shadow
        cv.create_line(gx, gy, x, y + r, fill=_hex(rgb), width=2, dash=(4, 2))
        self._polyline(np.array([self.centre, pz]), RAY, width=2)
        for k in range(6, 0, -1):  # shaded ball, light from the top left
            rr = r * k / 6.0
            off = (1.0 - k / 6.0) * r * 0.45
            light = 0.55 + 0.75 * (1.0 - k / 6.0)
            cv.create_oval(x - off - rr, y - off - rr, x - off + rr, y - off + rr, outline="",
                           fill=_hex(tuple(min(255, c * light) for c in rgb)))
        cv.create_oval(x - r, y - r, x + r, y + r, outline="#ffffff", width=1)
        label = f"z {p[2]:+.2f} m" if z_known else "z ?"
        cv.create_text(x + r + 8, y - 4, text=label, fill=_hex(rgb), anchor="w", font=("Helvetica", 12, "bold"))

    def _draw_gauge(self, w, h, top, pos, truth):
        """Vertical height scale on the right: 0 (ground) to the top of the scene."""
        cv = self.canvas
        x0, x1, y_bot, y_top = w - 46, w - 30, h - 40, 50
        n = 30
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            cv.create_rectangle(x0, y_bot - t1 * (y_bot - y_top), x1, y_bot - t0 * (y_bot - y_top),
                                fill=_hex(height_rgb((t0 + t1) / 2)), outline="")
        step = _nice_step(top)
        for k in range(int(top / step) + 1):
            yv = y_bot - k * step / top * (y_bot - y_top)
            cv.create_line(x0 - 4, yv, x0, yv, fill=MUTED)
            cv.create_text(x0 - 6, yv, text=f"{k * step:g}", fill=MUTED, anchor="e", font=("Monospace", 7))
        cv.create_text((x0 + x1) / 2, y_top - 14, text="z (m)", fill=FG, font=("Helvetica", 8, "bold"))
        for a, za in self.array_z.items():
            yv = y_bot - za / top * (y_bot - y_top)
            cv.create_line(x1, yv, x1 + 6, yv, fill=ARRAY_COLORS.get(a, RAY), width=2)
        if truth is not None:
            yv = y_bot - np.clip(truth[2] / top, 0, 1) * (y_bot - y_top)
            cv.create_polygon(x1 + 2, yv, x1 + 12, yv - 6, x1 + 12, yv + 6, fill=TRUTH, outline="")
        if pos is not None and np.isfinite(pos[2]):
            yv = y_bot - np.clip(pos[2] / top, 0, 1) * (y_bot - y_top)
            cv.create_polygon(x0 - 2, yv, x0 - 14, yv - 7, x0 - 14, yv + 7, fill=FG, outline="")
            cv.create_text(x0 - 18, yv, text=f"{pos[2]:+.2f}", fill=FG, anchor="e", font=("Helvetica", 10, "bold"))

    def _draw_hud(self, pos, direction, method, truth):
        cv = self.canvas
        lines = [f"Méthode : {method}"]
        if pos is not None:
            d_h = float(np.hypot(pos[0], pos[1]))
            az = float(np.rad2deg(np.arctan2(pos[0], pos[1])) % 360.0)
            if np.isfinite(pos[2]):
                el = float(np.rad2deg(np.arctan2(pos[2] - self.centre[2], d_h)))
                lines.append(f"Az {az:5.1f}°   El {el:+5.1f}°   d {d_h:5.2f} m   z {pos[2]:+.2f} m")
            else:
                lines.append(f"Az {az:5.1f}°   d {d_h:5.2f} m   z : pas encore")
        elif direction is not None:
            o3, u, has_el = direction
            az = float(np.rad2deg(np.arctan2(u[0], u[1])) % 360.0)
            lines.append(f"Az {az:5.1f}°   El {np.rad2deg(np.arcsin(u[2])):+5.1f}°" if has_el else f"Az {az:5.1f}°")
        if truth is not None:
            lines.append(f"Simulation, vraie source : X {truth[0]:+.2f}  Y {truth[1]:+.2f}  z {truth[2]:+.2f} m")
            if pos is not None and np.isfinite(pos[2]):
                lines.append(f"Erreur : position {np.hypot(pos[0] - truth[0], pos[1] - truth[1]):.2f} m, "
                             f"hauteur {pos[2] - truth[2]:+.2f} m")
        for i, text in enumerate(lines):
            cv.create_text(12, 14 + 18 * i, text=text, fill=FG if i else "#ffffff", anchor="w",
                           font=("Helvetica", 10, "bold" if i < 2 else "normal"))
