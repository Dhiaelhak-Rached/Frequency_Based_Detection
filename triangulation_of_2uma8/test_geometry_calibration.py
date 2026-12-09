"""Geometry calibration on a hardware-like simulation: the configured geometry plus a known error.

The whole chain runs as on the real rig: blocks with independent clocks and jittered timestamps go
through MultiDeviceAudioManager, claps are detected live, measured, accepted or refused, and the
geometry is fitted. The fit must find the simulated (true) geometry.
"""

import json
import os
import unittest

import numpy as np

from audio_manager import MultiDeviceAudioManager
from calibration_sim import SyntheticRig, perturbed_config
from geometry import RigGeometry
from geometry_calibration import (
    ClapDetector, MicLayout, fit_geometry, judge_event, locate_event, make_plan, measure_event,
    plan_directions, settings_from_config,
)

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig_config.json")
TOLERANCE = {"m": 0.002, "deg": 0.4}


def run_session(cfg, settings, true_cfg, seed=1, drop_at_step=None):
    """Clap once per planned position (with a placement error) and return the accepted measurements."""
    geo = RigGeometry(cfg=cfg)
    mgr = MultiDeviceAudioManager(geo, block_duration=settings["block_s"])
    mgr.enabled_arrays = set(geo.arrays)
    rig = SyntheticRig(true_cfg, mgr.blocksize, seed=seed)
    detector = ClapDetector(mgr, geo, settings)
    layout = MicLayout(geo)
    positions = layout.positions(geo)
    rng = np.random.default_rng(seed)
    t = 2.0
    rig.feed(mgr, t)
    detector.poll()
    accepted, refused = [], []
    for step in make_plan(geo, settings):
        t += 1.7
        rig.add_clap(t, step.position + np.r_[rng.normal(0, 0.15, 2), rng.normal(0, 0.05)])
        if step.index == drop_at_step:
            rig.next_block[list(geo.arrays)[1]] += 3  # that device loses three blocks
        for now in np.arange(t - 0.9, t + 0.95, 0.1):
            rig.feed(mgr, now)
            for kind, ev in detector.poll():
                if kind != "event":
                    refused.append(ev)
                    continue
                m = measure_event(ev, layout, geo, settings)
                m.position, m.rms_us = locate_event(m, layout, positions, geo, settings, step.position)
                m.step, m.prompt = step.index, step.position
                ok, msg = judge_event(m, geo, settings, step.position)
                (accepted if ok else refused).append(m if ok else msg)
    return layout, accepted, refused


class GeometryCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(CONFIG) as f:
            cls.cfg = json.load(f)
        cls.settings = settings_from_config(cls.cfg, {"claps_per_step": 1})

    def assert_recovered(self, result, truth):
        """Within the fixed tolerance, or 4x the uncertainty the fit reports (geometry dependent)."""
        for p, value, true, sigma in zip(result.params, result.after, truth, result.sigma):
            err = (value - true + 180.0) % 360.0 - 180.0 if p.unit == "deg" else value - true
            self.assertLess(abs(err), max(TOLERANCE[p.unit], 4.0 * sigma), f"{p.label}: {value} vs true {true} (±{sigma})")

    def test_plan_surrounds_every_array_face(self):
        geo = RigGeometry(cfg=self.cfg)
        bearings = [b for b, _ in plan_directions(geo, 45.0)]
        for arr in geo.arrays.values():
            self.assertTrue(any(abs((b - arr.orientation_deg + 180) % 360 - 180) < 1.0 for b in bearings), arr.name)
        steps = make_plan(geo, self.settings)
        self.assertEqual(len(steps), len(bearings) * len(self.settings["height_offsets_m"]))
        self.assertEqual(len({round(s.position[2], 3) for s in steps}), len(self.settings["height_offsets_m"]))

    def test_recovers_the_simulated_geometry(self):
        true_cfg, specs, truth = perturbed_config(self.cfg, seed=3)
        layout, accepted, refused = run_session(self.cfg, self.settings, true_cfg)
        self.assertGreaterEqual(len(accepted), 13, refused)
        result = fit_geometry(self.cfg, layout, accepted, self.settings)
        self.assert_recovered(result, truth)
        self.assertLess(result.rms_after_us["toutes"], 4.0)
        self.assertLess(result.rms_after_us["toutes"], result.rms_before_us["toutes"])

    def test_large_error_is_recovered_in_passes(self):
        error = {"position": (0.03, 0.05), "height": (0.05, 0.08), "orientation": (4.0, 6.0), "roll": (6.0, 9.0)}
        true_cfg, specs, truth = perturbed_config(self.cfg, seed=7, error_range=error)
        layout, accepted, _ = run_session(self.cfg, self.settings, true_cfg, seed=2)
        result = fit_geometry(self.cfg, layout, accepted, self.settings)
        self.assert_recovered(result, truth)

    def test_lost_samples_split_the_clock_model(self):
        true_cfg, specs, truth = perturbed_config(self.cfg, seed=3)
        layout, accepted, _ = run_session(self.cfg, self.settings, true_cfg, drop_at_step=8)
        result = fit_geometry(self.cfg, layout, accepted, self.settings)
        self.assertEqual(sum(result.clock_jumps.values()), 1)
        self.assert_recovered(result, truth)


if __name__ == "__main__":
    unittest.main()
