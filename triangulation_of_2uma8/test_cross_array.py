import unittest

import numpy as np

from audio_manager import MultiDeviceAudioManager
from cross_array import CrossArrayLocator, default_calibration_point
from geometry import RigGeometry, vector_to_bearing
from rig_fixtures import uma8_uma16_geometry  # the UMA-8 + UMA-16 rig these tests were written for

DEVICE_DELAY_S = 312e-6
TONE_HZ = 1000.0


def angle_error(actual, expected):
    return abs((actual - expected + 180.0) % 360.0 - 180.0)


def simulator(geo, device_delay_s=DEVICE_DELAY_S):
    mgr = MultiDeviceAudioManager(geo, simulate=True)
    mgr.sim_speed_rad_per_s = 0.0
    mgr.sim_device_delay_s = {"left": device_delay_s}
    mgr.start(array_ids=list(geo.arrays))
    return mgr


def locate(mgr, locator, target, snr_db=15.0, frames=5):
    mgr.set_simulation_target(x=target[0], y=target[1], freq_hz=TONE_HZ, snr_db=snr_db)
    locator.reset()
    res = None
    for _ in range(frames):
        blocks, residual, _ = mgr.get_aligned_blocks()
        res = locator.estimate(blocks, TONE_HZ, residual)
    return res


class CrossArrayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = uma8_uma16_geometry()

    def test_pair_counts(self):
        intra = CrossArrayLocator(self.geo, pairs="intra")
        full = CrossArrayLocator(self.geo, pairs="all", device_delays_s={"left": 0.0})
        self.assertEqual(intra.n_mics, 23)
        self.assertEqual(intra.n_pairs, 21 + 120)
        self.assertEqual(full.n_pairs, 23 * 22 // 2)

    def test_calibration_point_is_equidistant_from_both_arrays(self):
        point = default_calibration_point(self.geo)
        d_front = np.linalg.norm(point - self.geo.arrays["front"].center)
        d_left = np.linalg.norm(point - self.geo.arrays["left"].center)
        self.assertAlmostEqual(d_front, d_left, places=9)
        self.assertGreater(point[1], 0.0)

    def test_all_pairs_locate_targets_around_the_rig(self):
        mgr = simulator(self.geo)
        locator = CrossArrayLocator(self.geo, pairs="all", device_delays_s={"left": DEVICE_DELAY_S})
        for target in ((0.0, 2.0), (1.5, 3.0), (-3.0, 0.5), (-1.0, -2.0), (2.0, -4.0)):
            res = locate(mgr, locator, target)
            self.assertTrue(res.success, target)
            self.assertLess(angle_error(res.bearing_deg, vector_to_bearing(np.array(target))), 1.0, target)
            true_range = float(np.hypot(*target))
            self.assertLess(abs(res.range_m - true_range), 0.2 * true_range, target)
            self.assertLess(res.pair_phase_rms_deg["cross"], 5.0, target)

    def test_intra_pairs_do_not_need_synchronisation(self):
        mgr = simulator(self.geo, device_delay_s=400e-6)
        locator = CrossArrayLocator(self.geo, pairs="intra")
        # Far targets: the intra-pair direction model is far-field (see CrossArrayLocator)
        for target in ((4.0, 8.0), (-12.0, 2.0), (6.0, -12.0), (0.0, 20.0)):
            res = locate(mgr, locator, target)
            self.assertTrue(res.success, target)
            self.assertTrue(res.direction_only)
            self.assertLess(angle_error(res.bearing_deg, vector_to_bearing(np.array(target))), 1.0, target)

    def _height_fix(self, locator, target, z, known_range=None):
        mgr = simulator(self.geo, device_delay_s=400e-6)
        mgr.sim_target_height_m = z
        locator.known_range_m = known_range
        return locate(mgr, locator, target)

    def test_height_from_both_arrays_with_known_distance(self):
        """Intra pairs, horizontal distance given: z from where both arrays' elevations agree."""
        locator = CrossArrayLocator(self.geo, pairs="intra")
        base = float(np.mean([self.geo.mic_position_3d(a, ch)[2] for a, ch, _ in self.geo.all_mics()]))
        for target in ((-2.0, 2.0), (0.0, 3.0)):
            for z in (base - 0.4, base, base + 0.9):
                res = self._height_fix(locator, target, z, known_range=float(np.hypot(*target)))
                self.assertTrue(res.success, (target, z))
                self.assertEqual(res.z_source, "known range")
                self.assertLess(abs(res.z_m - z), 0.05, (target, z, res.z_m))
                for arr_id, z_arr in res.z_by_array.items():  # each board on its own agrees
                    self.assertLess(abs(z_arr - z), 0.08, (target, z, arr_id, z_arr))

    def test_height_from_both_arrays_with_triangulated_distance(self):
        """Intra pairs, no distance given: the arrays' azimuths fix it, then z (close, well-crossed rays)."""
        locator = CrossArrayLocator(self.geo, pairs="intra", intra_range_m=(0.5, 10.0))
        base = float(np.mean([self.geo.mic_position_3d(a, ch)[2] for a, ch, _ in self.geo.all_mics()]))
        target, z = (-2.0, 2.0), base + 0.5
        res = self._height_fix(locator, target, z)
        self.assertTrue(res.success)
        self.assertEqual(res.z_source, "triangulated")
        self.assertLess(abs(res.range_m - np.hypot(*target)), 0.5)  # weak parallax of the 36 cm baseline
        self.assertLess(abs(res.z_m - z), 0.15, res.z_m)

    def test_uncalibrated_cross_pairs_mislocate(self):
        mgr = simulator(self.geo, device_delay_s=400e-6)
        locator = CrossArrayLocator(self.geo, pairs="all", device_delays_s={"left": 0.0})
        target = np.array([1.5, 3.0])
        res = locate(mgr, locator, target)
        if res.success:
            self.assertGreater(np.linalg.norm(np.array([res.x, res.y]) - target), 0.5)

    def test_aligned_blocks_follow_clock_offset_and_drift(self):
        """Two devices with different start times, clocks 50 ppm apart and jittered timestamps."""
        geo = self.geo
        mgr = MultiDeviceAudioManager(geo, simulate=False)
        mgr.enabled_arrays = set(geo.arrays)
        rng = np.random.default_rng(0)
        fs = geo.sample_rate
        clocks = {"front": (0.0, fs), "left": (0.0371, fs * (1.0 + 50e-6))}  # (start time, true rate)
        channels = {"front": 8, "left": 16}
        n_block = mgr.blocksize
        events = []
        for arr_id, (t0, rate) in clocks.items():
            for k in range(int(10.0 * fs / n_block)):
                events.append((t0 + k * n_block / rate, arr_id, k))
        for t_first, arr_id, k in sorted(events):
            rate = clocks[arr_id][1]
            t = t_first + np.arange(n_block) / rate
            block = np.repeat(np.sin(2.0 * np.pi * TONE_HZ * t)[:, None], channels[arr_id], axis=1)
            adc = t_first + rng.normal(0.0, 20e-6)
            mgr._on_audio(arr_id, block.astype(np.float32), adc, t_first + n_block / rate + 0.003)

        blocks, residual, info = mgr.get_aligned_blocks()
        self.assertEqual(info["source"], "sample-clock")
        self.assertEqual(info["timestamp_source"], "adc")
        self.assertFalse(info["synced"])  # timestamps alone never claim cross-device sync
        freqs = np.fft.rfftfreq(n_block, 1.0 / fs)
        k = int(np.argmin(np.abs(freqs - TONE_HZ)))
        phases = {}
        for arr_id, block in blocks.items():
            X = np.fft.rfft(block[:, 0] * np.hanning(n_block))[k]
            phases[arr_id] = np.angle(X * np.exp(2j * np.pi * freqs[k] * residual[arr_id]))
        error_s = abs(np.angle(np.exp(1j * (phases["left"] - phases["front"])))) / (2.0 * np.pi * TONE_HZ)
        self.assertLess(error_s, 10e-6)  # coarse mapping from 20 us-jitter timestamps


if __name__ == "__main__":
    unittest.main()
