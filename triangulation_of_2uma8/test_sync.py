"""Software synchronisation on a hardware-like simulation.

The impairments copy what was measured on the real UMA-8 / UMA-16 pair: independent clocks
17.5 ppm apart, an unknown start offset, ADC timestamps with ~0.5 ms jitter plus a slow wander,
and 1024-sample callbacks. Claps are made near the marked point (the arrays' bisector), at
a position the software is not told exactly and has to locate.
"""

import unittest

import numpy as np

from audio_manager import MultiDeviceAudioManager
from cross_array import CrossArrayLocator, default_calibration_point
from geometry import RigGeometry, vector_to_bearing
from rig_fixtures import uma8_uma16_geometry  # the UMA-8 + UMA-16 rig these tests were written for
from sync_events import SyncEventDetector

FS = 44100
BLOCK = 1024


def clap(t):
    """Broadband pulse (two Gaussian-modulated carriers), zero away from t = 0."""
    out = np.zeros_like(t)
    near = np.abs(t) < 3e-3
    tt = t[near]
    env = np.exp(-0.5 * (tt / 0.15e-3) ** 2)
    out[near] = env * (np.cos(2 * np.pi * 1500 * tt) + np.cos(2 * np.pi * 4000 * tt))
    return out


class HardwareLikeCapture:
    def __init__(self, geo, duration, tone_xy, clap_xy, clap_times, seed=0,
                 rate_ppm=None, start_s=None, jitter_s=0.5e-3, wander_s=0.3e-3):
        rng = np.random.default_rng(seed)
        self.geo = geo
        self.rate = rate_ppm or {"front": +10.0, "left": -7.5}  # 17.5 ppm apart
        self.start = start_s or {"front": 0.0, "left": 0.0123}  # device start times (s)
        self.streams, self.stamps = {}, {}
        for arr_id, arr in geo.arrays.items():
            fs = FS * (1.0 + self.rate[arr_id] * 1e-6)
            n_total = int(duration * FS) // BLOCK * BLOCK
            t = self.start[arr_id] + np.arange(n_total) / fs
            n_ch = 8 if arr.array_type == "uma8" else 16
            x = np.zeros((n_total, n_ch), dtype=np.float32)
            for ch in arr.mic_positions:
                pos = geo.mic_position_3d(arr_id, ch)  # 3D: the boards are vertical
                d_tone = np.linalg.norm(np.array([*tone_xy, 0.0]) - pos) / geo.sound_speed
                d_clap = np.linalg.norm(np.array([*clap_xy, 0.0]) - pos) / geo.sound_speed
                sig = 0.05 * np.sin(2 * np.pi * 1000.0 * (t - d_tone))
                for tc in clap_times:
                    sig += 0.5 * clap(t - d_clap - tc)
                x[:, ch] = sig + rng.normal(0, 0.002, n_total)
            self.streams[arr_id] = x
            k = np.arange(n_total // BLOCK)
            t_first = self.start[arr_id] + k * BLOCK / fs
            wander = wander_s * np.sin(2 * np.pi * k / (len(k) / 3.0) + rng.uniform(0, 6))
            self.stamps[arr_id] = t_first + rng.normal(0, jitter_s, len(k)) + wander
        self.fs = {a: FS * (1.0 + self.rate[a] * 1e-6) for a in geo.arrays}

    def true_index(self, arr_id, n_ref, ref_id="front"):
        """Device sample index captured at the same instant as reference sample n_ref."""
        t = self.start[ref_id] + n_ref / self.fs[ref_id]
        return (t - self.start[arr_id]) * self.fs[arr_id]

    def feed(self, mgr, t_from, t_to):
        events = []
        for arr_id, stamps in self.stamps.items():
            for k, ts in enumerate(stamps):
                t_true = self.start[arr_id] + k * BLOCK / self.fs[arr_id]
                if t_from <= t_true < t_to:
                    events.append((t_true, arr_id, k, ts))
        for _, arr_id, k, ts in sorted(events):
            block = self.streams[arr_id][k * BLOCK:(k + 1) * BLOCK]
            mgr._on_audio(arr_id, block, ts, ts + BLOCK / FS)


def run(geo, cap, duration, step_s=0.2, n_window=None):
    mgr = MultiDeviceAudioManager(geo, block_duration=BLOCK / FS)
    mgr.enabled_arrays = set(geo.arrays)
    detector = SyncEventDetector.from_config(geo, mgr.clock_sync.reference_id)
    reports, frames = [], []
    t = 0.0
    while t < duration:
        cap.feed(mgr, t, t + step_s)
        t += step_s
        aligned = mgr.get_aligned_blocks(n_window or int(0.5 * FS))
        if aligned is None:
            continue
        blocks, residual, info = aligned
        rep = detector.process(blocks, residual, info, mgr.clock_sync)
        if rep is not None:
            reports.append((t, rep))
        n_ref = info["n_ref_center"]  # blocks are aligned at their centre
        mapped = info["dev_last_sample"]["left"] - (len(blocks["left"]) - 1) / 2.0 + residual["left"] * FS
        err = mapped - cap.true_index("left", n_ref)
        frames.append((t, err / FS, info["sync_sigma_s"]["left"], info["synced"], blocks, residual, info))
    return mgr, reports, frames


class SoftwareSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = uma8_uma16_geometry()
        cls.tone_xy = (1.5, 3.0)
        # 18 cm from the marked point: the software has to locate it
        cls.clap_xy = tuple(default_calibration_point(cls.geo) + np.array([0.15, -0.1]))
        cls.cap = HardwareLikeCapture(cls.geo, 30.0, cls.tone_xy, cls.clap_xy, clap_times=(4.0, 10.0, 15.0, 27.0))
        cls.mgr, cls.reports, cls.frames = run(cls.geo, cls.cap, 30.0)

    def test_timestamps_alone_are_not_enough(self):
        before = [f for f in self.frames if f[0] < 4.0]
        self.assertTrue(before)
        self.assertFalse(any(f[3] for f in before))  # never declared synced before a clap
        self.assertGreater(max(abs(f[1]) for f in before), 50e-6)

    def test_claps_are_located_and_accepted(self):
        accepted = [r for _, r in self.reports if r["accepted"]]
        self.assertEqual(len(accepted), 4)
        for r in accepted:
            self.assertLess(np.linalg.norm(r["source_xy"] - np.array(self.clap_xy)), 0.05)

    def test_claps_made_while_synced_match_the_prediction(self):
        late = [r for t, r in self.reports if t > 14.0]
        for r in late:
            self.assertLess(abs(r["devices"]["left"]["delay_s"]), 10e-6)

    def test_clap_far_from_the_marked_point_is_rejected(self):
        cap = HardwareLikeCapture(self.geo, 8.0, self.tone_xy, (-0.4, 1.3), clap_times=(4.0,), seed=2)
        mgr, reports, frames = run(self.geo, cap, 8.0)
        self.assertTrue(reports)
        self.assertFalse(any(r["accepted"] for _, r in reports))
        self.assertFalse(any(f[3] for f in frames))

    def test_alignment_is_exact_after_claps_and_follows_drift(self):
        after = [f for f in self.frames if f[0] > 11.0]
        errors = np.array([abs(f[1]) for f in after])
        sigmas = np.array([f[2] for f in after])
        limit = self.mgr.clock_sync.max_uncertainty_s
        synced = [f for f in after if f[3]]
        self.assertTrue(synced)  # synced right after each clap
        self.assertLess(max(abs(f[1]) for f in synced), 3.0 * limit)
        self.assertTrue(np.all(errors < 3.0 * sigmas + 2e-6))  # the reported uncertainty is honest
        drift = self.mgr.clock_sync.drift_ppm("left")
        self.assertAlmostEqual(drift, -17.5, delta=1.0)

    def test_all_pairs_locate_with_cross_pairs_once_synced(self):
        geo = self.geo
        locator = CrossArrayLocator(geo, pairs="all", cov_average_frames=5)
        cap = HardwareLikeCapture(geo, 20.0, self.tone_xy, self.clap_xy, clap_times=(3.0, 7.0, 12.0), seed=1)
        _, _, frames = run(geo, cap, 20.0, n_window=FS)
        synced_results = []
        for f in frames:
            if f[0] > 10.0:
                blocks, residual, info = f[4], f[5], f[6]
                res = locator.estimate(blocks, 1000.0, residual, cross_enabled=info["synced"],
                                       sync_epoch=info["sync_epoch"])
                if info["synced"]:
                    synced_results.append(res)
        self.assertTrue(synced_results)
        res = synced_results[-1]
        self.assertTrue(res.success)
        self.assertEqual(res.n_pairs, 253)
        self.assertLess(abs(((res.bearing_deg - vector_to_bearing(np.array(self.tone_xy))) + 180) % 360 - 180), 1.0)
        self.assertLess(res.pair_phase_rms_deg["cross"], 10.0)

    def test_unsynced_frames_fall_back_to_intra_pairs(self):
        locator = CrossArrayLocator(self.geo, pairs="all")
        early = next(f for f in self.frames if f[0] < 4.0)
        res = locator.estimate(early[4], 1000.0, early[5], cross_enabled=early[6]["synced"])
        self.assertEqual(res.n_pairs, 141)

    def test_clap_height_is_searched_when_unknown(self):
        """A clap at chest height while a fixed height of 0 m is assumed is rejected; with a height
        range the clap is located in 3D, accepted, and aligns the devices."""
        import copy
        from calibration_sim import SyntheticRig

        results = {}
        for label, sync_cfg in (("fixed", {"clap_height_m": 0.0}),
                                ("searched", {"clap_height_m": 0.0, "clap_height_range_m": [0.0, 2.2]})):
            cfg = copy.deepcopy(self.geo.cfg)
            cfg["cross_array"]["sync"].update(sync_cfg)
            if label == "fixed":
                cfg["cross_array"]["sync"].pop("clap_height_range_m", None)
            geo = RigGeometry(cfg=cfg)
            mgr = MultiDeviceAudioManager(geo, block_duration=0.2)
            mgr.enabled_arrays = set(geo.arrays)
            rig = SyntheticRig(cfg, mgr.blocksize, seed=3, rate_ppm={"front": 0.0, "left": -15.6},
                               start_s={"front": 0.0, "left": 0.002})
            for tc in (5.0, 9.0):  # after the start-up of the stream
                rig.add_clap(tc, np.r_[default_calibration_point(geo) + [0.04, -0.03], 1.2])
            det = SyncEventDetector.from_config(geo, mgr.clock_sync.reference_id)
            reports, errors = [], []
            t = 0.0
            while t < 12.0:
                t += 0.2
                rig.feed(mgr, t)
                aligned = mgr.get_aligned_blocks(FS)
                if aligned is None:
                    continue
                rep = det.process(*aligned, mgr.clock_sync)
                if rep is not None:
                    reports.append(rep)
                    aligned = mgr.get_aligned_blocks(FS)
                blocks, residual, info = aligned
                if info["synced"]:
                    mapped = info["dev_last_sample"]["left"] - (len(blocks["left"]) - 1) / 2.0 + residual["left"] * FS
                    true = (rig.start["front"] + info["n_ref_center"] / rig.fs["front"] - rig.start["left"]) * rig.fs["left"]
                    errors.append(abs(mapped - true) / FS)
            results[label] = (reports, errors)
        fixed, searched = results["fixed"], results["searched"]
        self.assertTrue(fixed[0])
        self.assertFalse(any(r["accepted"] for r in fixed[0]))
        accepted = [r for r in searched[0] if r["accepted"]]
        self.assertEqual(len(accepted), 2)
        for r in accepted:
            self.assertLess(abs(r["source_z"] - 1.2), 0.1)
        self.assertTrue(searched[1])
        self.assertLess(max(searched[1]), 10e-6)


if __name__ == "__main__":
    unittest.main()
