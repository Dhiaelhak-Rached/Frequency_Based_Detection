"""Clap calibration with two identical boards: the claps tell which board is which.

The boards are fed to the calibration as the system opened them, in the right order or exchanged,
with start values as wrong as a rig set up by eye. Whatever the order, the claps must give it, and the
fit must find the true geometry.
"""
import copy
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from audio_manager import MultiDeviceAudioManager
from calibration_sim import SyntheticRig
from geometry import RigGeometry
from geometry_calibration import (
    BoardOrder, ClapDetector, MicLayout, fit_geometry, geometry_params, identical_pair, judge_event, locate_event,
    make_plan, measure_event, settings_from_config, swap_event, write_config,
)


def base_config():
    """Live rig, USB ports unknown (the case the claps must solve)."""
    cfg = copy.deepcopy(RigGeometry().cfg)
    for acfg in cfg["arrays"].values():
        acfg["usb_port"] = None
    return cfg


class BoardOrderTests(unittest.TestCase):
    def test_vote_rules(self):
        order = BoardOrder(("front", "left"), min_votes=6, min_share=0.9)
        order.vote({False: True, True: True})  # says nothing
        order.vote({False: False, True: False})
        self.assertFalse(order.decided)
        for _ in range(6):
            order.vote({False: False, True: True})
        self.assertTrue(order.decided and order.swapped)
        order.vote({False: True, True: False})  # 6 against 1: under 90 %
        self.assertFalse(order.decided)
        order.vote({False: True, True: False}, weight=-1)  # position redone: its claps are taken back
        self.assertTrue(order.decided and order.swapped)

    def test_only_boards_nothing_tells_apart_are_a_pair(self):
        cfg = base_config()
        self.assertEqual(identical_pair(RigGeometry(cfg=cfg)), ("front", "left"))
        cfg["arrays"]["front"]["usb_port"], cfg["arrays"]["left"]["usb_port"] = "1-2.4", "1-2.3"
        self.assertIsNone(identical_pair(RigGeometry(cfg=cfg)))

    def test_saved_with_the_geometry(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "rig_config.json")
            shutil.copy2(RigGeometry().config_path, path)
            cfg = base_config()
            specs = geometry_params(cfg, RigGeometry(cfg=cfg), "front", ["height"])
            boards = {"front": {"usb_port": "1-2.4", "device_index": 10}, "left": {"usb_port": "1-2.3", "device_index": 9}}
            backup = write_config(path, specs, [0.5], boards)
            self.assertTrue(os.path.exists(backup))
            with open(path) as f:
                arrays = json.load(f)["arrays"]
            self.assertEqual(arrays["left"]["height_m"], 0.5)
            self.assertEqual((arrays["front"]["usb_port"], arrays["left"]["usb_port"]), ("1-2.4", "1-2.3"))
        finally:
            shutil.rmtree(tmp)

    def session(self, exchanged, seed):
        cfg = base_config()
        true_cfg = copy.deepcopy(cfg)
        left = true_cfg["arrays"]["left"]
        left["center"] = [left["center"][0] - 0.06, left["center"][1]]
        left["height_m"] += 0.25
        left["orientation_deg"] += 10.0
        settings = settings_from_config(cfg, {"claps_per_step": 1})
        geo = RigGeometry(cfg=cfg)
        pair, ref = identical_pair(geo), next(iter(geo.arrays))
        mgr = MultiDeviceAudioManager(geo, block_duration=settings["block_s"])
        mgr.enabled_arrays = set(geo.arrays)
        feed_to, other = mgr._on_audio, {pair[0]: pair[1], pair[1]: pair[0]}
        if exchanged:
            mgr._on_audio = lambda a, *rest: feed_to(other[a], *rest)
        rig = SyntheticRig(true_cfg, mgr.blocksize, seed=seed)
        detector, layout = ClapDetector(mgr, geo, settings), MicLayout(geo)
        positions, rng = layout.positions(geo), np.random.default_rng(seed)
        order = BoardOrder(pair, settings["min_events"], settings["order_min_share"])
        kept = {False: [], True: []}
        t = 2.0
        rig.feed(mgr, t)
        detector.poll()
        for step in make_plan(geo, settings):
            t += 1.7
            rig.add_clap(t, step.position + np.r_[rng.normal(0, 0.15, 2), rng.normal(0, 0.05)])
            for now in np.arange(t - 0.9, t + 0.95, 0.1):
                rig.feed(mgr, now)
                for kind, ev in detector.poll():
                    if kind != "event":
                        continue
                    accepted = {}
                    for swapped in (False, True):
                        m = measure_event(swap_event(ev, pair, ref) if swapped else ev, layout, geo, settings)
                        m.position, m.rms_us = locate_event(m, layout, positions, geo, settings, step.position)
                        m.step, m.prompt = step.index, step.position
                        accepted[swapped] = judge_event(m, geo, settings, step.position)[0]
                        if accepted[swapped]:
                            kept[swapped].append(m)
                    order.vote(accepted)
        return cfg, settings, layout, order, kept[order.swapped], left

    def test_claps_give_the_order_and_the_geometry(self):
        for exchanged in (False, True):
            cfg, settings, layout, order, meas, left = self.session(exchanged, seed=4)
            self.assertTrue(order.decided, order.votes)
            self.assertEqual(order.swapped, exchanged, order.votes)
            self.assertGreaterEqual(len(meas), 13)
            res = fit_geometry(cfg, layout, meas, settings)
            found = {(p.group, p.index): v for p, v in zip(res.params, res.after)}
            self.assertLess(abs(found[("position", 0)] - left["center"][0]), 0.01)
            self.assertLess(abs(found[("position", 1)] - left["center"][1]), 0.01)
            self.assertLess(abs(found[("height", None)] - left["height_m"]), 0.02)
            self.assertLess(abs(found[("orientation", None)] - left["orientation_deg"]), 1.0)


if __name__ == "__main__":
    unittest.main()
