"""The Virginia Tech processing chain (vt_method.py): each step, then the chain on a flat UMA-16."""
import unittest

import numpy as np

from geometry import RigGeometry
from rig_fixtures import uma16_flat_alone_cfg
from vt_method import (VT_DEFAULTS, bandpass, bandstop, choose_peak, circular_stats, das_bearings,
                       find_target_peaks, highpass, own_noise_bands, vt_locate, welch_psd)

FS = 44100


def level_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-30)


def tone(f, seconds=1.0):
    t = np.arange(int(FS * seconds)) / FS
    return np.sin(2 * np.pi * f * t)[:, None]


class FilterTests(unittest.TestCase):
    def test_highpass_removes_wind_band_keeps_tones(self):
        order, cut = VT_DEFAULTS["filter_order"], VT_DEFAULTS["highpass_hz"]
        self.assertLess(level_db(highpass(tone(30.0), FS, cut, order)) - level_db(tone(30.0)), -30.0)
        self.assertGreater(level_db(highpass(tone(1000.0), FS, cut, order)) - level_db(tone(1000.0)), -0.5)

    def test_bands_of_our_motors(self):
        tracks = np.array([[180.0, 190.0], [240.0, 250.0]])
        self.assertEqual(own_noise_bands(tracks, 1, "range", 10.0), [(180.0, 250.0)])
        self.assertEqual(own_noise_bands(tracks, 2, "mean", 10.0), [(175.0, 195.0), (235.0, 255.0),
                                                                   (360.0, 380.0), (480.0, 500.0)])

    def test_bandstop_cuts_our_notes_only(self):
        order = VT_DEFAULTS["filter_order"]
        x = tone(200.0) + tone(350.0)
        y = bandstop(x, FS, [(190.0, 210.0)], order)
        f, p = welch_psd(y, FS, 5.0)
        f0, p0 = welch_psd(x, FS, 5.0)
        at = lambda fr, ps, hz: 10 * np.log10(ps[np.argmin(np.abs(fr - hz))])
        self.assertLess(at(f, p, 200.0) - at(f0, p0, 200.0), -20.0)
        self.assertGreater(at(f, p, 350.0) - at(f0, p0, 350.0), -1.0)

    def test_bandpass_keeps_two_hertz(self):
        y = bandpass(tone(500.0) + tone(520.0), FS, 500.0, VT_DEFAULTS["bandpass_width_hz"], VT_DEFAULTS["filter_order"])
        f, p = welch_psd(y, FS, 1.0)
        self.assertGreater(p[np.argmin(np.abs(f - 500.0))], 100 * p[np.argmin(np.abs(f - 520.0))])


class PeakTests(unittest.TestCase):
    def test_peaks_found_and_chosen(self):
        rng = np.random.default_rng(0)
        x = tone(500.0) + 0.5 * tone(1500.0) + 0.05 * rng.normal(size=(FS, 1))
        f, p = welch_psd(x, FS, VT_DEFAULTS["welch_resolution_hz"])
        peaks, _ = find_target_peaks(f, p, VT_DEFAULTS["search_band_hz"], VT_DEFAULTS["peak_prominence_sigmas"],
                                     VT_DEFAULTS["peak_min_spacing_hz"])
        self.assertTrue(any(abs(v - 500.0) <= 5.0 for v in peaks), peaks)
        self.assertTrue(any(abs(v - 1500.0) <= 5.0 for v in peaks), peaks)
        self.assertEqual(choose_peak(peaks, "lowest", 4000.0), min(peaks))
        self.assertIsNone(choose_peak([5000.0], "highest", 4000.0))

    def test_circular_stats_across_north(self):
        mean, spread = circular_stats(np.array([355.0, 5.0]))
        self.assertLess(abs((mean + 180.0) % 360.0 - 180.0), 1e-9)
        self.assertAlmostEqual(spread, 5.0, delta=0.1)


class ChainOnUma16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        geo = RigGeometry(cfg=uma16_flat_alone_cfg())
        cls.c = geo.sound_speed
        cls.xy = np.stack([geo.arrays["front"].mic_positions[ch] for ch in sorted(geo.arrays["front"].mic_positions)])

    def plane_wave(self, bearing, f, snr_db=20.0, seed=0):
        rng = np.random.default_rng(seed)
        u = np.array([np.sin(np.deg2rad(bearing)), np.cos(np.deg2rad(bearing))])
        t = np.arange(FS) / FS
        adv = self.xy @ u / self.c  # each mic hears the wave earlier by p.u / c
        x = np.stack([np.sin(2 * np.pi * f * (t + a)) for a in adv], axis=1)
        return x + rng.normal(0, 10 ** (-snr_db / 20) / np.sqrt(2), x.shape)

    def test_delay_and_sum_finds_the_bearing(self):
        """Whole-sample delays limit the precision: within a few degrees for a 1 kHz tone."""
        for bearing in (15.0, 100.0, 230.0, 330.0):
            bearings, beams = das_bearings(self.plane_wave(bearing, 1000.0), self.xy, FS, self.c, 1.0, 100)
            mean, spread = circular_stats(bearings)
            self.assertLess(abs((mean - bearing + 180) % 360 - 180), 6.0, (bearing, mean))
        self.assertLess(beams, 360)  # rounding merges neighbouring headings into one beam

    def test_whole_chain_on_a_tone(self):
        r = vt_locate(self.plane_wave(70.0, 1500.0), FS, self.xy, self.c, max_direction_hz=4083.0)
        self.assertTrue(r.detected)
        self.assertLess(abs(r.chosen_hz - 1500.0), 5.0)
        self.assertLess(abs((r.bearing_deg - 70.0 + 180) % 360 - 180), 6.0)

    def test_nothing_found_in_noise(self):
        rng = np.random.default_rng(3)
        r = vt_locate(rng.normal(size=(FS, len(self.xy))), FS, self.xy, self.c, max_direction_hz=4083.0,
                      settings={"peak_prominence_sigmas": 6.0})
        self.assertIsNone(r.bearing_deg)


if __name__ == "__main__":
    unittest.main()
