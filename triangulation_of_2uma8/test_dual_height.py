"""Height z in the dual and single-array modes, on the 3D simulator.

Each vertical board measures its azimuth and its elevation (its mics sit at different heights);
the azimuths cross at a horizontal point, and z is where the elevations of the boards agree above
it. The azimuth is scanned under the measured elevation, so an elevated source does not pull the
bearings towards the face normal (which made the dual rays cross at the wrong place).
"""

import unittest

import numpy as np

from audio_manager import MultiDeviceAudioManager
from cross_array import CrossArrayLocator
from doa_engine import ArrayDOA
from geometry import RigGeometry, vector_to_bearing
from rig_fixtures import uma8_uma16_geometry  # two vertical boards: the rig these tests were written for
from triangulation import Triangulator

TONE_HZ = 1000.0
FRAMES = 8  # the bearing track needs a few frames before it is stable
BEARING_SIGMA_DEG = 0.1  # bearing noise of one board on this simulation (SNR 15 dB)


def angle_error(actual, expected):
    return abs((actual - expected + 180.0) % 360.0 - 180.0)


class DualHeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = uma8_uma16_geometry()
        cls.mgr = MultiDeviceAudioManager(cls.geo, simulate=True)
        cls.mgr.sim_speed_rad_per_s = 0.0
        cls.locator = CrossArrayLocator.from_config(cls.geo, pairs="intra")
        cls.base = float(np.mean([cls.geo.mic_position_3d(a, ch)[2] for a, ch, _ in cls.geo.all_mics()]))

    def _frames(self, target, z, engines, array_ids):
        self.mgr.set_simulation_target(x=target[0], y=target[1], z=z, freq_hz=TONE_HZ)
        for eng in engines.values():
            eng.reset()
        self.locator.reset()
        for _ in range(FRAMES):
            blocks = {a: b for a, b in self.mgr._generate_simulated_blocks().items() if a in array_ids}
            res = {a: engines[a].estimate(blocks[a], target_freq=TONE_HZ, band=(900.0, 1100.0)) for a in array_ids}
            yield blocks, res

    def _dual(self, target, z, correction=True):
        engines = {a: ArrayDOA.from_geometry(self.geo, a, elevation_correction=correction) for a in self.geo.arrays}
        tri = Triangulator(geometry=self.geo, min_prominence=1.4)
        out = None
        for blocks, res in self._frames(target, z, engines, list(self.geo.arrays)):
            fix = tri.triangulate({a: r.global_angle_deg for a, r in res.items()},
                                  {a: r.prominence for a, r in res.items()},
                                  stable={a: r.stable for a, r in res.items()})
            if fix.success:
                out = fix, self.locator.height_above(blocks, TONE_HZ, (fix.x, fix.y), average_frames=5), res
        return out

    def test_dual_height_from_both_elevations(self):
        """Elevations up to ~35 deg. Steeper, a board's horizontal aperture shrinks (cos elevation):
        the UMA-8's bearing contrast can fall below its acceptance threshold and Dual does not lock."""
        for target in ((-1.5, 2.0), (-2.0, 1.0), (-3.0, 3.0), (-0.5, 1.5)):
            for z in (self.base - 0.4, self.base, self.base + 1.2):
                out = self._dual(target, z)
                self.assertIsNotNone(out, (target, z))
                fix, h, res = out
                # Distance from two bearings: sigma_R = R^2 sigma_gamma / B (B the baseline); z
                # inherits that error times tan(elevation)
                rng = float(np.hypot(*target))
                baseline = float(np.linalg.norm(self.geo.arrays["left"].center - self.geo.arrays["front"].center))
                sigma_r = rng ** 2 * np.deg2rad(BEARING_SIGMA_DEG) * np.sqrt(2.0) / baseline
                xy_err = float(np.hypot(fix.x - target[0], fix.y - target[1]))
                self.assertLess(xy_err, 0.1 + 3.0 * sigma_r, (target, z, fix.x, fix.y))
                el_max = max(abs(np.arctan2(z - self.base, rng)), np.deg2rad(5.0))
                z_tol = 0.08 + xy_err * np.tan(el_max)
                self.assertLess(abs(h["z"] - z), z_tol, (target, z, h))
                for arr_id, z_arr in h["z_by_array"].items():  # each board on its own agrees
                    self.assertLess(abs(z_arr - z), z_tol + 0.04, (target, z, arr_id, z_arr))
                for arr_id, r in res.items():  # the elevation each board measures
                    centre = np.mean([self.geo.mic_position_3d(arr_id, ch) for ch in self.geo.arrays[arr_id].mic_positions], axis=0)
                    true_el = np.rad2deg(np.arctan2(z - centre[2], np.hypot(*(np.asarray(target) - centre[:2]))))
                    self.assertLess(abs(r.elevation_deg - true_el), 2.0, (target, z, arr_id, r.elevation_deg, true_el))

    def test_elevation_corrects_the_bearings(self):
        """A source 2 m above the boards: without the elevation the bearings are pulled towards
        the face normals and the rays cross far from the source."""
        target, z = (-1.0, 3.0), self.base + 2.0
        with_el = self._dual(target, z, correction=True)
        self.assertIsNotNone(with_el)
        for arr_id, r in with_el[2].items():
            true_b = vector_to_bearing(np.asarray(target) - self.geo.arrays[arr_id].center)
            self.assertLess(angle_error(r.global_angle_deg, true_b), 1.0, arr_id)
        without = self._dual(target, z, correction=False)
        if without is not None:
            fix = without[0]
            self.assertGreater(np.hypot(fix.x - target[0], fix.y - target[1]), 1.0)

    def test_single_array_height_at_known_distance(self):
        target, z = (-1.5, 2.0), self.base + 1.2
        for arr_id in self.geo.arrays:
            engines = {arr_id: ArrayDOA.from_geometry(self.geo, arr_id)}
            for blocks, res in self._frames(target, z, engines, [arr_id]):
                pass
            r = res[arr_id]
            centre = np.asarray(self.geo.arrays[arr_id].center)
            d = float(np.hypot(*(np.asarray(target) - centre)))
            b = np.deg2rad(r.global_angle_deg)
            h = self.locator.height_above(blocks, TONE_HZ, centre + d * np.array([np.sin(b), np.cos(b)]), average_frames=5)
            self.assertEqual(list(h["z_by_array"]), [arr_id])
            self.assertLess(abs(h["z"] - z), 0.08, (arr_id, h))

    def test_flat_crossing_is_not_replaced_by_a_mirror_ray(self):
        """A distant source: the true rays cross flatter than min_crossing_deg. The triangulator
        must report no position, not the steep crossing of a mirrored ray near the rig."""
        tri = Triangulator(geometry=self.geo)
        for target in ((-2.0, 5.0), (0.0, 30.0), (-20.0, 40.0)):
            bearings = {}
            for a, arr in self.geo.arrays.items():  # what a vertical board reports: its front half-plane
                b = vector_to_bearing(np.asarray(target) - arr.center)
                bearings[a] = b if angle_error(b, arr.orientation_deg) <= 90.0 else self.geo.mirror_bearing(a, b)
            res = tri.triangulate(bearings, {a: 2.0 for a in bearings})
            self.assertFalse(res.success, (target, res.x, res.y))
        for target in ((-1.5, 2.0), (2.0, -1.0), (-1.0, -2.0)):  # close, also behind a board
            bearings = {}
            for a, arr in self.geo.arrays.items():
                b = vector_to_bearing(np.asarray(target) - arr.center)
                bearings[a] = b if angle_error(b, arr.orientation_deg) <= 90.0 else self.geo.mirror_bearing(a, b)
            res = tri.triangulate(bearings, {a: 2.0 for a in bearings})
            self.assertTrue(res.success, target)
            self.assertLess(np.hypot(res.x - target[0], res.y - target[1]), 0.01, target)


if __name__ == "__main__":
    unittest.main()
