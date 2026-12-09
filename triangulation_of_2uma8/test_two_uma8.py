"""The rig of this folder: two UMA-8 boards (front = origin, standing; left = in place of the UMA-16,
mounted as rig_config.json says: standing since 2026-12-03, lying flat 2026-11-24 to 12-03).

Geometry built from the board type, pair counts and frequency limits, mirror resolution by the two
boards, height from both boards, binding of two identical USB devices, and the identification
window's decision and saving.
"""
import copy
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from audio_manager import bind_devices, usb_port_of
from cross_array import CrossArrayLocator
from geometry import RigGeometry, bearing_to_vector, vector_to_bearing
from identify_arrays import pick_device, save_assignment
from rig_fixtures import UMA16_LEFT_VERTICAL
from test_cross_array import angle_error, locate, simulator

UMA8_ANGLES = {4: 10.0, 5: 70.0, 6: 130.0, 1: 190.0, 2: 250.0, 3: 310.0}


class TwoUma8GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = RigGeometry()
        cls.cfg = cls.geo.cfg

    def test_left_uma8_follows_its_mount(self):
        """Microphone positions of the left UMA-8 from its config, flat or standing."""
        left, acfg = self.geo.arrays["left"], self.cfg["arrays"]["left"]
        self.assertEqual(left.array_type, "uma8")
        self.assertEqual(left.mount, acfg.get("mount", "flat"))
        self.assertEqual(sorted(left.mic_positions), sorted(acfg["active_channels"]))
        centre = np.array(acfg["center"], float)
        r, h, rot = acfg["radius_m"], acfg.get("height_m", 0.0), acfg["orientation_deg"]
        np.testing.assert_allclose(left.mic_positions[0], centre, atol=1e-12)
        for ch, deg in UMA8_ANGLES.items():
            if left.mount == "flat":
                # Seen from above, channel ch sits at bearing orientation + deg from the centre
                expected, height = centre + r * bearing_to_vector(rot + deg), h
            else:
                a, roll = np.deg2rad(deg), np.deg2rad(acfg.get("roll_deg", 0.0))
                expected = centre + r * np.cos(a - roll) * bearing_to_vector(rot + 90.0)
                height = h + r * np.sin(a - roll)
            np.testing.assert_allclose(left.mic_positions[ch], expected, atol=1e-12)
            self.assertAlmostEqual(left.mic_heights[ch], height, places=12)

    def test_only_vertical_boards_give_the_height(self):
        loc = CrossArrayLocator.from_config(self.geo, pairs="intra")
        vertical = [a for a, arr in self.geo.arrays.items() if arr.mount == "vertical"]
        self.assertEqual(loc.height_arrays, vertical)

    def test_config_without_type_keeps_the_uma16_layout(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["arrays"]["left"] = {k: v for k, v in UMA16_LEFT_VERTICAL.items() if k != "type"}
        geo = RigGeometry(cfg=cfg)
        self.assertEqual(geo.arrays["left"].array_type, "uma16")
        self.assertEqual(len(geo.arrays["left"].mic_positions), 16)

    def test_pair_counts(self):
        loc = CrossArrayLocator.from_config(self.geo, pairs="intra")
        n = {a: len(arr.mic_positions) for a, arr in self.geo.arrays.items()}
        self.assertEqual(loc.n_mics, sum(n.values()))
        self.assertEqual(loc.n_pairs, sum(k * (k - 1) // 2 for k in n.values()))  # 21 + 21
        full = CrossArrayLocator(self.geo, pairs="all", device_delays_s={"left": 0.0})
        self.assertEqual(full.n_pairs, loc.n_mics * (loc.n_mics - 1) // 2)

    def test_direction_limit_is_the_board_plane_aliasing(self):
        """A vertical board is searched over its own elevation: its limit is c / (2 x the closest mic
        spacing in its plane), much lower than the horizontal-projection limit."""
        loc = CrossArrayLocator.from_config(self.geo, pairs="intra")
        limits = []
        for a in self.geo.arrays:
            p = loc.positions3[loc.array_index[a]]
            gaps = np.linalg.norm(p[:, None] - p[None], axis=2)
            limits.append(self.geo.sound_speed / (2.0 * gaps[gaps > 1e-9].min()))
        self.assertAlmostEqual(loc.max_direction_freq_hz, min(limits), delta=1.0)
        self.assertLess(loc.max_harmonic_freq_hz, loc.max_direction_freq_hz)


class TwoUma8LocalisationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = RigGeometry()

    def test_source_and_its_mirrors_give_distinct_correct_bearings(self):
        """Each vertical board alone confuses a source with its mirror; the two boards do not."""
        mgr = simulator(self.geo, device_delay_s=400e-6)
        loc = CrossArrayLocator.from_config(self.geo, pairs="intra")
        for b in (25.0, 130.0, 250.0):
            for bearing in (b, self.geo.mirror_bearing("front", b), self.geo.mirror_bearing("left", b)):
                target = 10.0 * bearing_to_vector(bearing)
                res = locate(mgr, loc, target)
                self.assertTrue(res.success, bearing)
                self.assertLess(angle_error(res.bearing_measured_deg, vector_to_bearing(target)), 2.0, bearing)

    def test_frequency_above_the_limit_is_refused(self):
        mgr = simulator(self.geo, device_delay_s=400e-6)
        loc = CrossArrayLocator.from_config(self.geo, pairs="intra")
        target = np.array([3.0, 8.0])
        mgr.set_simulation_target(x=target[0], y=target[1], freq_hz=loc.max_direction_freq_hz * 1.1, snr_db=15.0)
        blocks, residual, _ = mgr.get_aligned_blocks()
        res = loc.estimate(blocks, loc.max_direction_freq_hz * 1.1, residual)
        self.assertFalse(res.success)
        self.assertEqual(res.error, "spatial_aliasing")

    def test_height_from_the_vertical_boards_with_known_distance(self):
        loc = CrossArrayLocator.from_config(self.geo, pairs="intra")
        base = float(np.mean([self.geo.mic_position_3d(a, ch)[2] for a, ch, _ in self.geo.all_mics()]))
        for target in ((-2.0, 2.0), (0.0, 3.0)):
            for z in (base - 0.3, base + 0.8):
                mgr = simulator(self.geo, device_delay_s=400e-6)
                mgr.sim_target_height_m = z
                loc.known_range_m = float(np.hypot(*target))
                res = locate(mgr, loc, target)
                self.assertTrue(res.success, (target, z))
                self.assertLess(abs(res.z_m - z), 0.1, (target, z, res.z_m))
                self.assertEqual(set(res.z_by_array), set(loc.height_arrays))  # a flat board has no elevation


def fake_devices(order):
    """Two identical UMA-8 devices (same name) on two USB ports, plus the laptop's own input."""
    devs = {"1-2": {"index": 7, "name": "miniDSP micArray RAW SPK: USB Audio (hw:2,0)", "channels": 8,
                    "samplerate": 44100.0, "usb_port": "1-2"},
            "1-3": {"index": 9, "name": "miniDSP micArray RAW SPK: USB Audio (hw:3,0)", "channels": 8,
                    "samplerate": 44100.0, "usb_port": "1-3"}}
    laptop = {"index": 4, "name": "HDA Intel PCH: ALC256 Analog (hw:1,0)", "channels": 2, "samplerate": 44100.0,
              "usb_port": None}
    return [laptop] + [devs[p] for p in order]


class IdenticalBoardBindingTests(unittest.TestCase):
    def geo_with(self, front=None, left=None):
        cfg = copy.deepcopy(RigGeometry().cfg)
        for arr_id, extra in (("front", front), ("left", left)):
            cfg["arrays"][arr_id].pop("device_index", None)
            cfg["arrays"][arr_id]["usb_port"] = None
            cfg["arrays"][arr_id].update(extra or {})
        return RigGeometry(cfg=cfg)

    def test_two_identical_boards_get_two_devices_and_a_swap_warning(self):
        bound, msgs = bind_devices(self.geo_with(), ["front", "left"], devices=fake_devices(["1-2", "1-3"]))
        self.assertEqual(sorted(bound.values()), [7, 9])
        self.assertTrue(any("may be swapped" in m for m in msgs), msgs)

    def test_usb_port_wins_over_device_order_and_stale_index(self):
        geo = self.geo_with(front={"usb_port": "1-3", "device_index": 7}, left={"usb_port": "1-2", "device_index": 9})
        for order in (["1-2", "1-3"], ["1-3", "1-2"]):
            bound, msgs = bind_devices(geo, ["front", "left"], devices=fake_devices(order))
            self.assertEqual(bound, {"front": 9, "left": 7}, order)
            self.assertFalse(any("swapped" in m for m in msgs), msgs)
        # an index typed in the GUI does not override the USB port either
        bound, _ = bind_devices(geo, ["front", "left"], {"front": "7", "left": "9"}, devices=fake_devices(["1-2", "1-3"]))
        self.assertEqual(bound, {"front": 9, "left": 7})

    def test_missing_usb_port_falls_back_with_a_warning(self):
        geo = self.geo_with(front={"usb_port": "1-5"}, left={"usb_port": "1-2"})
        bound, msgs = bind_devices(geo, ["front", "left"], devices=fake_devices(["1-2", "1-3"]))
        self.assertEqual(bound["left"], 7)
        self.assertEqual(bound["front"], 9)  # the only free UMA-8 left
        self.assertTrue(any("USB port 1-5" in m for m in msgs), msgs)
        self.assertTrue(any("may be swapped" in m for m in msgs), msgs)

    def test_laptop_input_is_never_bound(self):
        geo = self.geo_with()
        bound, msgs = bind_devices(geo, ["front", "left"], devices=fake_devices(["1-2"]))
        self.assertEqual(list(bound.values()), [7])
        self.assertTrue(any(m.startswith("[ERROR]") for m in msgs), msgs)

    def test_usb_port_read_from_sysfs(self):
        tmp = tempfile.mkdtemp()
        try:
            iface = os.path.join(tmp, "devices", "pci0000:00", "usb1", "1-2", "1-2.4", "1-2.4:1.0")
            os.makedirs(iface)
            os.makedirs(os.path.join(tmp, "class", "card3"))
            os.symlink(iface, os.path.join(tmp, "class", "card3", "device"))
            os.makedirs(os.path.join(tmp, "devices", "pci0000:00", "0000:00:1f.3"))
            os.makedirs(os.path.join(tmp, "class", "card1"))
            os.symlink(os.path.join(tmp, "devices", "pci0000:00", "0000:00:1f.3"), os.path.join(tmp, "class", "card1", "device"))
            sys_sound = os.path.join(tmp, "class")
            self.assertEqual(usb_port_of("miniDSP micArray RAW SPK: USB Audio (hw:3,0)", sys_sound), "1-2.4")
            self.assertIsNone(usb_port_of("HDA Intel PCH: ALC256 Analog (hw:1,0)", sys_sound))
            self.assertIsNone(usb_port_of("pulse", sys_sound))
        finally:
            shutil.rmtree(tmp)


class IdentifyTests(unittest.TestCase):
    def test_clear_winner_is_picked(self):
        self.assertEqual(pick_device({7: -70.0, 9: -71.0}, {7: -45.0, 9: -66.0}, 6.0), (7, ""))

    def test_weak_or_ambiguous_tapping_is_refused(self):
        best, why = pick_device({7: -70.0, 9: -71.0}, {7: -67.0, 9: -69.0}, 6.0)
        self.assertIsNone(best)
        self.assertIn("plus fort", why)
        best, why = pick_device({7: -70.0, 9: -70.0}, {7: -50.0, 9: -52.0}, 6.0)
        self.assertIsNone(best)
        self.assertIn("presque pareil", why)

    def test_assignment_is_saved_with_a_backup(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "rig_config.json")
            shutil.copy2(RigGeometry().config_path, path)
            devs = {d["usb_port"]: d for d in fake_devices(["1-2", "1-3"]) if d["usb_port"]}
            backup = save_assignment(path, {"front": devs["1-3"], "left": devs["1-2"]})
            self.assertTrue(os.path.exists(backup))
            with open(path) as f:
                cfg = json.load(f)
            self.assertEqual((cfg["arrays"]["front"]["usb_port"], cfg["arrays"]["front"]["device_index"]), ("1-3", 9))
            self.assertEqual((cfg["arrays"]["left"]["usb_port"], cfg["arrays"]["left"]["device_index"]), ("1-2", 7))
            geo = RigGeometry(config_path=path)
            bound, _ = bind_devices(geo, ["front", "left"], devices=fake_devices(["1-2", "1-3"]))
            self.assertEqual(bound, {"front": 9, "left": 7})
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
