#!/usr/bin/env python3
"""Rig geometry and spatial coordinate transformations for dual-array acoustic localization.

Coordinate System:
  * Origin (0, 0, 0): Center of front UMA-8 circular array.
  * +Y axis: Forward (Nose direction, 0 deg bearing).
  * +X axis: Right (+90 deg bearing).
  * -X axis: Left (270 / -90 deg bearing).
  * -Y axis: Rear (180 deg bearing).
  * Bearing theta: Clockwise from +Y (0 deg = Forward, 90 deg = Right).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SOUND_SPEED = 343.0  # m/s


def array_type_of(array_id: str, array_cfg: dict) -> str:
    """Board type of one entry of rig_config.json "arrays": its "type", else the historical
    layout ("front" = UMA-8, "left"/"right" = UMA-16)."""
    return str(array_cfg.get("type", "uma8" if array_id == "front" else "uma16")).lower()


@dataclass
class ArrayGeometry:
    array_id: str
    name: str
    array_type: str  # "uma8" or "uma16"
    center: np.ndarray  # shape (2,) [x, y] in meters
    orientation_deg: float  # flat rotation, or acoustic-face normal when vertical (deg)
    local_mics: Dict[int, np.ndarray] = field(default_factory=dict)  # ch -> [lx, ly] in local array frame
    mic_positions: Dict[int, np.ndarray] = field(default_factory=dict)  # ch -> [gx, gy] in global coords
    mount: str = "flat"
    # ch -> height (m) relative to the rig reference plane. For a vertical board the mics sit at
    # different heights; height_m places the board centre and vertical_flip turns it upside down.
    mic_heights: Dict[int, float] = field(default_factory=dict)


class RigGeometry:
    """Unified dual-array coordinate system and mic placement manager."""

    def __init__(self, config_path: str = None, cfg: dict = None):
        """Build from rig_config.json, or from an already loaded config dict (cfg).

        cfg lets callers evaluate candidate geometries (e.g. the geometry calibration) with
        exactly the same conventions, without writing a file.
        """
        if config_path is None:
            config_path = str(Path(__file__).parent / "rig_config.json")
        self.config_path = config_path
        if cfg is None:
            with open(config_path, "r") as f:
                cfg = json.load(f)
        self.cfg = cfg

        self.sound_speed = float(self.cfg.get("sound_speed", 343.0))
        self.sample_rate = int(self.cfg.get("sample_rate", 44100))
        self.arrays: Dict[str, ArrayGeometry] = {}
        self._build_geometry()

    def _build_geometry(self):
        """Every array of the config, built from its type ("uma8" or "uma16").

        Without a "type", the historical layout applies: "front" is a UMA-8 and "left"/"right"
        are UMA-16 boards, so older configs give the same rig as before.
        """
        arr_cfgs = self.cfg.get("arrays", {})
        for arr_id in ("front", "left", "right"):
            if arr_id != "front" and arr_id not in arr_cfgs:
                continue
            acfg = arr_cfgs.get(arr_id, {})
            kind = array_type_of(arr_id, acfg)
            if kind == "uma8":
                self.arrays[arr_id] = self._build_uma8(arr_id, acfg)
            elif kind == "uma16":
                self.arrays[arr_id] = self._build_uma16(arr_id, acfg)
            else:
                raise ValueError(f"Unsupported array type for {arr_id!r}: {kind!r}")

    @staticmethod
    def _build_uma8(arr_id: str, cfg: dict) -> ArrayGeometry:
        """UMA-8: centre mic + 6 mics on a ring, flat or standing vertically."""
        c_front = np.array(cfg.get("center", [0.0, 0.0]), dtype=float)
        rot_front = float(cfg.get("orientation_deg", 0.0))
        front_mount = cfg.get("mount", "flat")
        if front_mount not in ("flat", "vertical"):
            raise ValueError(f"Unsupported UMA-8 mount: {front_mount!r}")
        radius = float(cfg.get("radius_m", 0.0855))
        mics_local_front = {}
        mics_global_front = {}
        height_front = float(cfg.get("height_m", 0.0))
        flip_front = -1.0 if cfg.get("vertical_flip", False) else 1.0
        heights_front = {0: height_front}

        # Default UMA-8 calibrated perimeter angles (degrees from reference axis)
        # ch0=center, ch4=10°, ch5=70°, ch6=130°, ch1=190°, ch2=250°, ch3=310°
        mics_local_front[0] = np.array([0.0, 0.0])
        mics_global_front[0] = c_front.copy()
        perimeter_map = {
            4: 10.0,
            5: 70.0,
            6: 130.0,
            1: 190.0,
            2: 250.0,
            3: 310.0,
        }
        rot_rad = np.deg2rad(rot_front)
        u_short = np.array([np.cos(rot_rad), -np.sin(rot_rad)])
        # Vertical mount: roll_deg is the perimeter angle that lies along the horizontal
        # (the array's right-hand side when looking out along the face normal). It records
        # how the round board is turned in its own plane; only the horizontal offset of each
        # microphone steers azimuth.
        roll_rad = np.deg2rad(float(cfg.get("roll_deg", 0.0)))
        for ch, deg in perimeter_map.items():
            ang = np.deg2rad(deg)
            lx = radius * np.cos(ang)
            ly = radius * np.sin(ang)
            if front_mount == "vertical":
                horizontal = radius * np.cos(ang - roll_rad)
                mics_local_front[ch] = np.array([0.0, horizontal])
                mics_global_front[ch] = c_front + horizontal * u_short
                # Perimeter angles increase counter-clockwise on the acoustic face: +90 deg from
                # the horizontal right-hand side is up.
                heights_front[ch] = height_front + flip_front * radius * np.sin(ang - roll_rad)
            else:
                heights_front[ch] = height_front
                mics_local_front[ch] = np.array([lx, ly])
                ang_global = np.deg2rad(rot_front + deg)
                gx = c_front[0] + radius * np.sin(ang_global)
                gy = c_front[1] + radius * np.cos(ang_global)
                mics_global_front[ch] = np.array([gx, gy])

        return ArrayGeometry(
            array_id=arr_id,
            name=cfg.get("name", "UMA-8 Apex" if arr_id == "front" else f"UMA-8 {arr_id.capitalize()}"),
            array_type="uma8",
            center=c_front,
            orientation_deg=rot_front,
            local_mics=mics_local_front,
            mic_positions=mics_global_front,
            mount=front_mount,
            mic_heights=heights_front,
        )

    @staticmethod
    def _build_uma16(side: str, cfg: dict) -> ArrayGeometry:
        """UMA-16: 4 x 4 grid. Channel N corresponds to PCB MIC N+1.
        Rows run from the far end (0) to the USB end (3); columns run left to right."""
        uma16_mic_layout = {
            0: (3, 1), 1: (3, 0), 2: (2, 1), 3: (2, 0),
            4: (1, 1), 5: (1, 0), 6: (0, 1), 7: (0, 0),
            8: (0, 3), 9: (0, 2), 10: (1, 3), 11: (1, 2),
            12: (2, 3), 13: (2, 2), 14: (3, 3), 15: (3, 2),
        }
        default_xmos = [-0.295598291, -0.214118310] if side == "left" else [0.289401709, -0.214118310]
        xmos_center = np.array(cfg.get("xmos_center", cfg.get("center", default_xmos)), dtype=float)
        rot_deg = float(cfg.get("orientation_deg", -90.0 if side == "left" else 90.0))
        grid_m = float(cfg.get("grid_m", 0.042))
        mount = cfg.get("mount", "flat")
        if mount not in ("flat", "vertical"):
            raise ValueError(f"Unsupported UMA-16 mount: {mount!r}")
        center_offset = np.array(cfg.get("mic_center_offset_local_m", [0.0, 0.0]), dtype=float)
        active_channels = set(cfg.get("active_channels", range(16)))
        # The column order as seen from the acoustic side depends on which face of the
        # board looks along orientation_deg. Set when column 0 is on the array's right.
        column_sign = -1.0 if cfg.get("columns_reversed", False) else 1.0
        rot_rad = np.deg2rad(rot_deg)

        # Flat: u_long runs USB end -> far end. Vertical: u_long is the acoustic-face normal.
        # u_short points to the viewer's right on the acoustic face; column 0 is viewer-left.
        u_long = np.array([np.sin(rot_rad), np.cos(rot_rad)])
        u_short = np.array([np.cos(rot_rad), -np.sin(rot_rad)])
        acoustic_center = xmos_center + center_offset[0] * u_long + center_offset[1] * u_short

        mics_local = {}
        mics_global = {}
        heights = {}
        height = float(cfg.get("height_m", 0.0))
        flip = -1.0 if cfg.get("vertical_flip", False) else 1.0
        for ch, (row, col) in uma16_mic_layout.items():
            if ch not in active_channels:
                continue
            column_offset = column_sign * (col - 1.5) * grid_m
            if mount == "vertical":
                grid_local = np.array([0.0, column_offset])
            else:
                grid_local = np.array([(1.5 - row) * grid_m, column_offset])
            mics_local[ch] = grid_local - center_offset
            mics_global[ch] = xmos_center + grid_local[0] * u_long + grid_local[1] * u_short
            # Vertical board: row 0 (far end) is the top row unless vertical_flip is set
            heights[ch] = height + (flip * (1.5 - row) * grid_m if mount == "vertical" else 0.0)

        return ArrayGeometry(
            array_id=side,
            name=cfg.get("name", f"UMA-16 {side.capitalize()}"),
            array_type="uma16",
            center=acoustic_center,
            orientation_deg=rot_deg,
            local_mics=mics_local,
            mic_positions=mics_global,
            mount=mount,
            mic_heights=heights,
        )

    def all_mics(self, array_ids: List[str] = None) -> List[Tuple[str, int, np.ndarray]]:
        """Every active microphone of the selected arrays as (array_id, channel, global [x, y]).

        Vertical arrays are already projected onto the horizontal plane, so the list describes
        the rig as one combined horizontal array.
        """
        ids = list(self.arrays) if array_ids is None else array_ids
        return [
            (arr_id, ch, self.arrays[arr_id].mic_positions[ch])
            for arr_id in ids
            for ch in sorted(self.arrays[arr_id].mic_positions)
        ]

    def mic_position_3d(self, array_id: str, ch: int) -> np.ndarray:
        arr = self.arrays[array_id]
        return np.array([*arr.mic_positions[ch], arr.mic_heights.get(ch, 0.0)])

    def local_to_global_bearing(self, array_id: str, local_bearing_deg: float) -> float:
        """Convert local array bearing angle to global rig bearing (0 deg = forward)."""
        if array_id not in self.arrays:
            return local_bearing_deg
        arr = self.arrays[array_id]
        return (local_bearing_deg + arr.orientation_deg) % 360.0

    def mirror_bearing(self, array_id: str, global_bearing_deg: float) -> float:
        """Reflect a global bearing through the plane of a vertical array.

        A vertical array only measures the horizontal offset of its microphones, so a source
        behind the board produces exactly the same phases as its mirror image in front.
        """
        arr = self.arrays[array_id]
        return (2.0 * arr.orientation_deg + 180.0 - global_bearing_deg) % 360.0

    def global_to_local_bearing(self, array_id: str, global_bearing_deg: float) -> float:
        """Convert global rig bearing to local array angle."""
        if array_id not in self.arrays:
            return global_bearing_deg
        arr = self.arrays[array_id]
        return (global_bearing_deg - arr.orientation_deg) % 360.0


def bearing_to_vector(bearing_deg: float) -> np.ndarray:
    """Convert bearing angle (0 deg = +Y, 90 deg = +X) to 2D unit vector."""
    rad = np.deg2rad(bearing_deg)
    return np.array([np.sin(rad), np.cos(rad)], dtype=float)


def vector_to_bearing(vec: np.ndarray) -> float:
    """Convert 2D vector [x, y] to bearing angle in [0, 360) deg."""
    rad = np.arctan2(vec[0], vec[1])
    return float(np.rad2deg(rad) % 360.0)
