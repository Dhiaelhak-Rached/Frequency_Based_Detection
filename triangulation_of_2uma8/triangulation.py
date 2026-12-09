#!/usr/bin/env python3
"""Acoustic Line-of-Bearing (LoB) 2D triangulation solver using weighted least squares.

Fuses directional bearings from multiple microphone arrays, weights each array
by its spectral prominence/confidence, and computes the 2D intersection point,
target range, and residual geometric error.
"""

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np

from geometry import RigGeometry, vector_to_bearing


@dataclass
class TriangulationResult:
    success: bool
    x: Optional[float]  # meters
    y: Optional[float]  # meters
    range_m: Optional[float]  # distance from rig origin (m)
    bearing_deg: Optional[float]  # global bearing from rig origin (deg)
    residual_error_m: float  # geometric residual error (m)
    active_rays: int
    rays: Dict[str, Tuple[np.ndarray, float]]  # array_id -> (origin [x, y], bearing_deg)


class Triangulator:
    """Overdetermined weighted least-squares 2D ray intersection engine."""

    def __init__(
        self,
        geometry: RigGeometry,
        min_prominence: float = 1.4,
        max_residual_m: float = 0.25,
        max_relative_residual: float = 0.1,
        min_crossing_deg: Optional[float] = None,
    ):
        self.geo = geometry
        self.min_prominence = min_prominence
        self.max_residual_m = max_residual_m
        self.max_relative_residual = max_relative_residual
        # Rays that cross at less than the bearing uncertainty do not define a position
        # (`triangulation.min_crossing_deg` of rig_config.json, default 5).
        if min_crossing_deg is None:
            min_crossing_deg = float(geometry.cfg.get("triangulation", {}).get("min_crossing_deg", 5.0))
        self.min_crossing_deg = min_crossing_deg

    def triangulate(
        self,
        bearings: Dict[str, Optional[float]],
        prominences: Dict[str, float],
        stable: Optional[Dict[str, bool]] = None,
    ) -> TriangulationResult:
        """Intersect bearing rays from arrays with valid detections.

        bearings: {array_id: global_bearing_deg}
        prominences: {array_id: prominence_score}
        stable: {array_id: temporally stable despite lower prominence}

        The returned rays hold the bearing actually used for each array, which for a vertical
        array may be the mirror image of the measured one.
        """
        ids = []
        origins = []
        angles = []
        weights = []

        for arr_id, angle in bearings.items():
            if angle is None or arr_id not in self.geo.arrays:
                continue
            prom = prominences.get(arr_id, 1.0)
            is_stable = stable is not None and stable.get(arr_id, False)
            if prom < self.min_prominence and not is_stable:
                continue

            ids.append(arr_id)
            origins.append(self.geo.arrays[arr_id].center)
            angles.append(angle)
            weights.append(prom)

        # A vertical array cannot tell a source from its mirror image behind the board, so each
        # one contributes two candidate rays. The other arrays resolve it: keep the combination
        # whose rays actually cross in front of every ray, preferring the fewest mirrored rays.
        options = []
        for arr_id, angle in zip(ids, angles):
            if self.geo.arrays[arr_id].mount == "vertical":
                options.append((angle, self.geo.mirror_bearing(arr_id, angle)))
            else:
                options.append((angle,))

        # Rays crossing flatter than min_crossing_deg (a distant source) are a candidate too, one
        # that gives no position: it must not be replaced by a mirrored ray that happens to cross
        # steeply near the rig, which would report a false position.
        direct = None
        best = None
        best_key = None
        for combo in product(*options):
            combo = list(combo)
            n_mirrored = sum(1 for used, measured in zip(combo, angles) if used != measured)
            same_way = all(abs((c - combo[0] + 180.0) % 360.0 - 180.0) < 90.0 for c in combo[1:])
            if len(combo) >= 2 and same_way and self._crossing_deg(combo) < self.min_crossing_deg:
                result = self._failed(dict(zip(ids, ((o.copy(), a) for o, a in zip(origins, combo)))), len(combo))
                key = (n_mirrored, np.inf)
            else:
                result = self._intersect(ids, origins, combo, weights)
                if not result.success:
                    if direct is None:
                        direct = result
                    continue
                key = (n_mirrored, result.residual_error_m)
            if direct is None:
                direct = result  # first combination = bearings exactly as measured
            if best_key is None or key < best_key:
                best, best_key = result, key
        return best if best is not None else direct

    @staticmethod
    def _crossing_deg(angles) -> float:
        """Largest acute angle between two of the rays (deg)."""
        crossing = 0.0
        for i in range(len(angles)):
            for j in range(i + 1, len(angles)):
                crossing = max(crossing, abs((angles[i] - angles[j] + 90.0) % 180.0 - 90.0))
        return crossing

    @staticmethod
    def _failed(rays, n_rays, residual=999.0) -> "TriangulationResult":
        return TriangulationResult(success=False, x=None, y=None, range_m=None, bearing_deg=None,
                                   residual_error_m=residual, active_rays=n_rays, rays=rays)

    def _intersect(
        self,
        ids: List[str],
        origins: List[np.ndarray],
        angles: List[float],
        weights: List[float],
    ) -> TriangulationResult:
        """Weighted least-squares intersection of one fixed set of rays."""
        ray_dict = {
            arr_id: (orig.copy(), angle) for arr_id, orig, angle in zip(ids, origins, angles)
        }
        n_rays = len(origins)
        if n_rays < 2:
            return TriangulationResult(
                success=False,
                x=None,
                y=None,
                range_m=None,
                bearing_deg=None,
                residual_error_m=0.0,
                active_rays=n_rays,
                rays=ray_dict,
            )

        # Formulate line equations: cos(alpha)*x - sin(alpha)*y = x0*cos(alpha) - y0*sin(alpha)
        A = np.zeros((n_rays, 2), dtype=float)
        b = np.zeros(n_rays, dtype=float)

        for i, (orig, alpha_deg) in enumerate(zip(origins, angles)):
            rad = np.deg2rad(alpha_deg)
            c = np.cos(rad)
            s = np.sin(rad)
            A[i, 0] = c
            A[i, 1] = -s
            b[i] = orig[0] * c - orig[1] * s

        # Weighted least squares: (A.T @ W @ A) p = A.T @ W @ b
        W = np.diag(weights)
        AtW = A.T @ W
        AtWA = AtW @ A
        AtWb = AtW @ b

        crossing = self._crossing_deg(angles)

        cond = np.linalg.cond(AtWA)
        if cond > 1e4 or np.isnan(cond) or crossing < self.min_crossing_deg:
            # Rays are nearly parallel (cannot intersect reliably)
            return TriangulationResult(
                success=False,
                x=None,
                y=None,
                range_m=None,
                bearing_deg=None,
                residual_error_m=999.0,
                active_rays=n_rays,
                rays=ray_dict,
            )

        try:
            sol = np.linalg.solve(AtWA, AtWb)
            x_est, y_est = float(sol[0]), float(sol[1])

            # Forward check: verify the intersection is along the positive ray direction
            forward_votes = 0
            for orig, alpha_deg in zip(origins, angles):
                rad = np.deg2rad(alpha_deg)
                u = np.array([np.sin(rad), np.cos(rad)])  # unit ray direction
                vec_to_point = sol - orig
                if np.dot(u, vec_to_point) > 0:
                    forward_votes += 1

            # A crossing point inside an array's own span is not a far-field source: every
            # bearing from that array passes through it, so it constrains nothing.
            inside_array = False
            for arr_id, orig in zip(ids, origins):
                mics = np.array(list(self.geo.arrays[arr_id].mic_positions.values()))
                aperture = float(np.max(np.linalg.norm(mics[:, None, :] - mics[None, :, :], axis=2)))
                if np.linalg.norm(sol - orig) < aperture:
                    inside_array = True

            if forward_votes != n_rays or inside_array:
                return TriangulationResult(
                    success=False,
                    x=None,
                    y=None,
                    range_m=None,
                    bearing_deg=None,
                    residual_error_m=999.0,
                    active_rays=n_rays,
                    rays=ray_dict,
                )

            residuals = np.abs(A @ sol - b)
            avg_residual = float(np.average(residuals, weights=weights))
            range_m = float(np.sqrt(x_est ** 2 + y_est ** 2))
            residual_limit = max(self.max_residual_m, self.max_relative_residual * range_m)
            if not np.isfinite(range_m) or range_m <= 0.0 or avg_residual > residual_limit:
                return TriangulationResult(
                    success=False,
                    x=None,
                    y=None,
                    range_m=None,
                    bearing_deg=None,
                    residual_error_m=avg_residual,
                    active_rays=n_rays,
                    rays=ray_dict,
                )

            bearing_deg = vector_to_bearing(sol)
            return TriangulationResult(
                success=True,
                x=x_est,
                y=y_est,
                range_m=range_m,
                bearing_deg=bearing_deg,
                residual_error_m=avg_residual,
                active_rays=n_rays,
                rays=ray_dict,
            )

        except np.linalg.LinAlgError:
            return TriangulationResult(
                success=False,
                x=None,
                y=None,
                range_m=None,
                bearing_deg=None,
                residual_error_m=999.0,
                active_rays=n_rays,
                rays=ray_dict,
            )
