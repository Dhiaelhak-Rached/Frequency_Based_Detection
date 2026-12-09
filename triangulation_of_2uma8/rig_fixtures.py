"""Rig set-ups pinned for the tests, independent of the boards mounted today.

The live rig_config.json of this folder describes two vertical UMA-8 boards. The tests of the
UMA-16 code path (and the older tests written for the UMA-8 + UMA-16 rig) use the set-up frozen
here instead, so they keep testing what they were written for. The rest of the config (sample rate,
bands, sync, tracking...) still comes from rig_config.json.
"""

import copy

from geometry import RigGeometry

# UMA-8 standing vertically, facing north (calibrated with claps, 2026-11-20)
UMA8_FRONT_VERTICAL = {'name': 'UMA-8 Apex',
 'type': 'uma8',
 'center': [0.0, 0.0],
 'orientation_deg': 0.0,
 'mount': 'vertical',
 'roll_deg': 1.856,
 'radius_m': 0.04275,
 'channels': 8,
 'active_channels': [0, 1, 2, 3, 4, 5, 6],
 'device_index': 9,
 'device_hint': 'miniDSP micArray',
 'height_m': 0.57,
 'vertical_flip': False}

# UMA-16 standing vertically on the left (calibrated with claps, 2026-11-20), before it was
# replaced by a second UMA-8
UMA16_LEFT_VERTICAL = {'name': 'UMA-16 Left',
 'type': 'uma16',
 'xmos_center': [-0.31339, -0.21069],
 'mic_center_offset_local_m': [0.0, 0.0],
 'orientation_deg': 280.688,
 'mount': 'vertical',
 'columns_reversed': True,
 'grid_m': 0.042,
 'channels': 16,
 'active_channels': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
 'device_index': 10,
 'device_hint': '5- MCHStreamer',
 'cable': 'black USB',
 'height_m': 0.26883,
 'vertical_flip': False}


# UMA-16 alone, lying flat at the origin, MIC labels up (the array planned for the drone)
UMA16_FLAT_ALONE = {"name": "UMA-16 (drone)", "type": "uma16", "xmos_center": [0.0, 0.0],
                    "mic_center_offset_local_m": [0.0, 0.0], "orientation_deg": 0.0, "mount": "flat",
                    "columns_reversed": False, "grid_m": 0.042, "channels": 16,
                    "active_channels": list(range(16)), "height_m": 0.0}


def rig_cfg(arrays: dict) -> dict:
    """Live config with its "arrays" section replaced by the given boards."""
    cfg = copy.deepcopy(RigGeometry().cfg)
    cfg["arrays"] = copy.deepcopy(arrays)
    return cfg


def uma8_uma16_cfg() -> dict:
    """The UMA-8 + UMA-16 rig (both vertical) as it was calibrated on 2026-11-20."""
    return rig_cfg({"front": UMA8_FRONT_VERTICAL, "left": UMA16_LEFT_VERTICAL})


def uma8_uma16_geometry() -> RigGeometry:
    return RigGeometry(cfg=uma8_uma16_cfg())


def uma16_flat_alone_cfg() -> dict:
    """A single flat UMA-16 (as "front", the reference array), e.g. to compare processing chains."""
    return rig_cfg({"front": UMA16_FLAT_ALONE})
