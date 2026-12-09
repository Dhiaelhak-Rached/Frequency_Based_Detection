#!/usr/bin/env python3
"""When does each array capture? Passive timing probe of the USB arrays.

Opens the arrays of rig_config.json exactly as the tracker does (same device selection, same
block size) and records, for every audio callback: the index of its first sample, the ADC time
PortAudio reports for it, and the host clock when the callback runs. No audio is kept. Prints:

  * per device: callback period and jitter, latency (callback time - capture time of the last
    sample), measured sample rate against the PC clock, timestamp jitter, lost samples;
  * between devices: which one started first and by how much, the clock drift (ppm) and how far
    their samples slide apart per minute, which is what the cross-pair synchronisation must undo.

    python3 timing_probe.py [--seconds 40] [--block-s 0.2]
"""

import argparse
import json
import time

import numpy as np

from audio_manager import MultiDeviceAudioManager
from geometry import RigGeometry


def fit_clock(n, t):
    """Least squares t = t0 + n / rate: (rate in Hz, t0, residuals in s)."""
    A = np.column_stack([np.ones_like(n), n])
    (t0, spp), *_ = np.linalg.lstsq(A, t, rcond=None)
    return 1.0 / spp, t0, t - (t0 + n * spp)


def analyse(log, fs_nominal, blocksize):
    out = {"devices": {}, "pairs": {}}
    fits = {}
    for arr_id in sorted({e[0] for e in log}):
        rows = np.array([e[1:] for e in log if e[0] == arr_id], dtype=float)  # n_first, frames, adc, host
        n, frames, adc, host = rows.T
        n_last = n + frames
        period = np.diff(host)
        rate_host, t0_host, res_host = fit_clock(n_last, host)
        dev = {
            "callbacks": int(len(n)),
            "frames_per_callback": sorted(set(int(f) for f in frames)),
            "period_ms": [float(np.mean(period) * 1e3), float(np.std(period) * 1e3),
                          float(np.min(period) * 1e3), float(np.max(period) * 1e3)],
            "rate_vs_pc_hz": float(rate_host),
            "rate_offset_ppm_vs_pc": float((rate_host / fs_nominal - 1.0) * 1e6),
            "host_jitter_ms": float(np.std(res_host) * 1e3),
            "host_jitter_max_ms": float(np.max(np.abs(res_host)) * 1e3),
            # callbacks delivered >= half a block late or early against the device's own pace
            # (the samples are not lost: see lost_samples_suspected)
            "late_deliveries": int(np.sum(np.abs(res_host) > 0.5 * blocksize / fs_nominal)),
        }
        valid = adc > 0
        if valid.sum() > 3:
            rate_adc, t0_adc, res_adc = fit_clock(n[valid], adc[valid])
            dev["adc_available"] = True
            dev["rate_vs_adc_clock_hz"] = float(rate_adc)
            dev["adc_jitter_ms"] = float(np.std(res_adc) * 1e3)
            # samples missing between two blocks show as a step of the ADC residual
            dev["lost_samples_suspected"] = int(np.sum(np.abs(np.diff(res_adc)) > 0.5 * blocksize / fs_nominal))
            # time between the capture of the block's last sample and the callback that delivers it
            lat = host[valid] - (adc[valid] + frames[valid] / fs_nominal)
            dev["latency_ms"] = [float(np.mean(lat) * 1e3), float(np.std(lat) * 1e3)]
            fits[arr_id] = ("adc", rate_adc, t0_adc)
        else:
            dev["adc_available"] = False
            fits[arr_id] = ("host", rate_host, t0_host - 0.0)
        dev["host_fit"] = (rate_host, t0_host)
        out["devices"][arr_id] = dev

    ids = list(out["devices"])
    if len(ids) >= 2:
        ref = ids[0]
        same_clock = all(out["devices"][a]["adc_available"] for a in ids)
        for a in ids[1:]:
            pair = {}
            for src in (["adc", "host"] if same_clock else ["host"]):
                if src == "adc":
                    r_ref, t_ref = fits[ref][1], fits[ref][2]
                    r_a, t_a = fits[a][1], fits[a][2]
                else:
                    r_ref, t_ref = out["devices"][ref]["host_fit"]
                    r_a, t_a = out["devices"][a]["host_fit"]
                drift = (r_a / r_ref - 1.0) * 1e6
                pair[src] = {"start_offset_ms": float((t_a - t_ref) * 1e3),  # > 0: device a started later
                             "drift_ppm": float(drift),
                             "slide_us_per_min": float(drift * 60.0)}
            out["pairs"][f"{a} vs {ref}"] = pair
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--block-s", type=float, default=None, help="callback block (s); default: the tracker's")
    ap.add_argument("--json", help="also write the result to this file")
    args = ap.parse_args()

    geo = RigGeometry()
    block_s = args.block_s or float(geo.cfg.get("default_detection", {}).get("block_duration", 0.2))
    mgr = MultiDeviceAudioManager(geo, sample_rate=geo.sample_rate, block_duration=block_s)
    log = []
    original = mgr._on_audio

    def logged(arr_id, indata, adc_time, host_time):
        # host_time: PC clock when the callback runs, i.e. once the whole block has been captured
        log.append((arr_id, mgr.ring_count.get(arr_id, 0), len(indata), adc_time, host_time))
        original(arr_id, indata, adc_time, host_time)

    mgr._on_audio = logged
    mgr.start()
    if not mgr.streams:
        print("No array could be opened (see the messages above).")
        return
    print(f"Recording callback times for {args.seconds:.0f} s (block {mgr.blocksize} samples = {block_s * 1e3:.0f} ms)...")
    names = {a: f"{geo.arrays[a].name} [{d[0]}] {d[1]}" for a, d in mgr.active_devices.items()}
    time.sleep(args.seconds)
    mgr.stop()
    result = analyse(log, mgr.sample_rate, mgr.blocksize)
    result["devices_used"] = names
    print(json.dumps(result, indent=1, default=float))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1, default=float)


if __name__ == "__main__":
    main()
