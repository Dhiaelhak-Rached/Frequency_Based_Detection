"""Bearing tracker for a moving source (drone): follows a turn without lag once predicted to the present,
ignores isolated outliers (mirror image of a board, echo), restarts on a jump that lasts."""

import copy
import unittest

import numpy as np

from cross_array import CrossArrayLocator
from geometry import RigGeometry
from tracking import BearingKalman, wrap180


def tracker():
    # 20 m/s, 8 m/s^2 at 5 m; 8 deg of noise per frame (values of the rig's config)
    return BearingKalman(accel_deg_s2=np.rad2deg(8.0 / 5.0), bearing_sigma_deg=8.0,
                         max_rate_deg_s=np.rad2deg(20.0 / 5.0), gate_sigmas=3.0, confirm_s=0.5)


class BearingTrackerTests(unittest.TestCase):
    def test_follows_a_turn_and_predicts_the_present(self):
        rng = np.random.default_rng(0)
        kf = tracker()
        rate, latency, errors, rates = 43.0, 0.4, [], []  # a drone at 15 m/s, 20 m away
        for k in range(80):
            t = 0.15 * k
            _, r, _ = kf.update(t, (100.0 + rate * t + rng.normal(0, 8.0)) % 360.0)
            if t > 3.0:
                errors.append(float(wrap180(kf.predict(t + latency) - (100.0 + rate * (t + latency)))))
                rates.append(r)
        self.assertLess(abs(np.mean(errors)), 2.0)  # no lag once predicted to the present
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 10.0)  # 0.4 s ahead, about one frame's noise
        self.assertAlmostEqual(np.mean(rates), rate, delta=5.0)

    def test_isolated_mirror_images_are_ignored(self):
        rng = np.random.default_rng(1)
        kf = tracker()
        shown = []
        for k in range(60):
            t = 0.15 * k
            z = 240.0 + rng.normal(0, 4.0)
            if k % 7 == 3:  # one frame on the mirror side of the UMA-16 (its plane runs along 2.2 deg)
                z = 4.4 - z
            b, _, _ = kf.update(t, z % 360.0)
            if k > 5:
                shown.append(float(wrap180(b - 240.0)))
        self.assertLess(np.max(np.abs(shown)), 10.0)

    def test_a_lasting_jump_restarts_the_track(self):
        kf = tracker()
        t = 0.0
        for _ in range(20):
            kf.update(t, 30.0)
            t += 0.15
        for _ in range(6):  # the source is now elsewhere (or the previous lock was a mirror)
            b, _, _ = kf.update(t, 250.0)
            t += 0.15
        self.assertLess(abs(wrap180(b - 250.0)), 1.0)


class KalmanSwitchTests(unittest.TestCase):
    """The GUI's KALMAN ON/OFF button: the locator's tracker is switched while running."""

    def locator(self, enabled):
        cfg = copy.deepcopy(RigGeometry().cfg)  # never the live file: its flag is the user's choice
        cfg["tracking"]["enabled"] = enabled
        return CrossArrayLocator.from_config(RigGeometry(cfg=cfg), pairs="intra")

    def test_switch_off_and_on(self):
        loc = self.locator(True)
        self.assertIsInstance(loc.tracker, BearingKalman)
        loc.history.append(np.array([0.0, 1.0]))
        self.assertFalse(loc.set_tracking(False))
        self.assertIsNone(loc.tracker)
        self.assertFalse(loc.geo.cfg["tracking"]["enabled"])  # saved with the config by the GUI
        self.assertEqual(len(loc.history), 0)  # the median track restarts too
        self.assertTrue(loc.set_tracking(True))
        self.assertIsInstance(loc.tracker, BearingKalman)
        self.assertIsNone(loc.tracker.x)  # a fresh filter, started by the next bearing
        self.assertTrue(loc.geo.cfg["tracking"]["enabled"])

    def test_off_in_the_config_can_be_switched_on(self):
        loc = self.locator(False)
        self.assertIsNone(loc.tracker)
        self.assertTrue(loc.set_tracking(True))

    def test_no_tracking_settings_stays_off(self):
        loc = self.locator(True)
        del loc.geo.cfg["tracking"]
        self.assertFalse(loc.set_tracking(True))
        self.assertIsNone(loc.tracker)


if __name__ == "__main__":
    unittest.main()
