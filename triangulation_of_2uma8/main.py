#!/usr/bin/env python3
"""Unified entry point for Frequency-Locked Dual-Array Acoustic Triangulation.

Usage:
  # Launch 2D Tactical Radar GUI:
  python3 main.py gui
  python3 main.py gui --simulate

  # Run headless terminal tracking:
  python3 main.py cli --low 900 --high 1100 --threshold -65

  # Run automated mathematical verification:
  python3 main.py simulate
  python3 main.py test-geometry

  # Check connected USB audio hardware:
  python3 main.py list-devices

  # Two identical boards (e.g. two UMA-8): tell them apart once, by tapping each board
  python3 main.py identify-arrays

  # Cross-array mode (every microphone of both boards as one array):
  python3 main.py calibrate-sync                 # live check of the sync (claps at the marked point)
  python3 main.py cli --cross-array --pairs all  # every pair once synchronised by claps
  python3 main.py cli --cross-array --pairs intra  # pairs inside each board, no synchronisation needed
"""

import argparse
import sys
import time
import tkinter as tk

import numpy as np

from geometry import RigGeometry, vector_to_bearing, bearing_to_vector
from detector import FrequencyDetector
from doa_engine import ArrayDOA
from triangulation import Triangulator
from audio_manager import MultiDeviceAudioManager
from cross_array import CrossArrayLocator
from sync_events import SyncEventDetector, describe_event, describe_sync
from target_detector import TargetDetector


def parse_args():
    p = argparse.ArgumentParser(description="Frequency-Locked Dual-Array Acoustic Triangulation")
    sub = p.add_subparsers(dest="command", required=True)

    # 1. GUI
    pg = sub.add_parser("gui", help="launch 2D tactical radar GUI")
    pg.add_argument("--simulate", action="store_true", help="run in simulation mode with virtual moving source")
    pg.add_argument("--front-only", "--uma8-only", dest="front_only", action="store_true",
                    help="use only the front array and report direction without range")
    pg.add_argument("--left-only", "--uma16-only", dest="left_only", action="store_true",
                    help="use only the left array and report direction without range")
    pg.add_argument("--cross-array", action="store_true", help="use every microphone of both arrays as one array (joint SRP over mic pairs)")
    pg.add_argument("--pairs", choices=("intra", "all"), default=None,
                    help="cross-array pair set: intra = pairs inside each array, all = every pair, synchronised live by claps")
    pg.add_argument("--low", type=float, default=None, help="lower target band limit (Hz)")
    pg.add_argument("--high", type=float, default=None, help="upper target band limit (Hz)")
    pg.add_argument("--threshold", type=float, default=None, help="detection threshold in dBFS")
    pg.add_argument("--dev-front", default=None, help="device index or name for the front array")
    pg.add_argument("--dev-left", default=None, help="device index or name for the left array")
    pg.add_argument("--phone-port", type=int, default=8765, help="port of the phone page (next free one if taken)")
    pg.add_argument("--no-phone", action="store_true", help="do not serve the phone page")
    pg.add_argument("--omnisphere", action="store_true", help="open the 3D omnisphere view (source position and height z)")
    pg.add_argument("--frame-log", help="write one JSON line per cross-array frame to this file (live test analysis)")

    # 2. CLI
    pc = sub.add_parser("cli", help="run headless terminal tracking")
    pc.add_argument("--simulate", action="store_true", help="run with virtual acoustic source")
    pc.add_argument("--front-only", "--uma8-only", dest="front_only", action="store_true",
                    help="use only the front array and report direction without range")
    pc.add_argument("--left-only", "--uma16-only", dest="left_only", action="store_true",
                    help="use only the left array and report direction without range")
    pc.add_argument("--cross-array", action="store_true", help="use every microphone of both arrays as one array (joint SRP over mic pairs)")
    pc.add_argument("--pairs", choices=("intra", "all"), default=None,
                    help="cross-array pair set: intra = pairs inside each array, all = every pair, synchronised live by claps")
    pc.add_argument("--low", type=float, default=900.0, help="lower target band limit (Hz)")
    pc.add_argument("--high", type=float, default=1100.0, help="upper target band limit (Hz)")
    pc.add_argument("--threshold", type=float, default=-65.0, help="detection threshold (dBFS)")
    pc.add_argument("--average", type=int, default=4, help="number of averaged blocks")
    pc.add_argument("--dev-front", default=None, help="device index or name for the front array")
    pc.add_argument("--dev-left", default=None, help="device index or name for the left array")

    # 3. Simulate
    ps = sub.add_parser("simulate", help="run offline math verification benchmark")
    ps.add_argument("--target-x", type=float, default=1.5, help="simulated target X position (m)")
    ps.add_argument("--target-y", type=float, default=3.0, help="simulated target Y position (m)")
    ps.add_argument("--freq", type=float, default=1000.0, help="simulated tone frequency (Hz)")
    ps.add_argument("--snr", type=float, default=12.0, help="signal to noise ratio in dB")

    # 4. Test Geometry
    sub.add_parser("test-geometry", help="verify dual-array coordinates and the measured board-to-board distance")

    # 5. List Devices
    sub.add_parser("list-devices", help="list audio input devices (with their USB port)")

    # 5b. Tell identical boards apart (two UMA-8): tap each board, its USB port is saved
    pi = sub.add_parser("identify-arrays", help="guided window: tap each board to bind it to its USB port")
    pi.add_argument("--tap-s", type=float, default=None, help="duration of each tapping step (s)")
    pi.add_argument("--phone-port", type=int, default=8765, help="port of the phone page (next free one if taken)")
    pi.add_argument("--no-phone", action="store_true", help="do not serve the phone page")

    # 6. Software synchronisation calibration (cross-array mode with all pairs)
    pk = sub.add_parser("calibrate-sync", help="live check of the software synchronisation between the two arrays (claps)")
    pk.add_argument("--x", type=float, default=None, help="marked clap point X (m); default: cross_array.sync.search_center_xy_m or the arrays' bisector")
    pk.add_argument("--y", type=float, default=None, help="marked clap point Y (m)")
    pk.add_argument("--duration", type=float, default=60.0, help="check duration (s)")
    pk.add_argument("--simulate", action="store_true", help="run against the simulator")
    pk.add_argument("--dev-front", default=None, help="device index or name for the front array")
    pk.add_argument("--dev-left", default=None, help="device index or name for the left array")

    args = p.parse_args()
    exclusive = [flag for flag in ("front_only", "left_only", "cross_array") if getattr(args, flag, False)]
    if len(exclusive) > 1:
        p.error("--front-only, --left-only and --cross-array are mutually exclusive")
    return args


def device_map_from_args(args):
    dev_map = {}
    if args.dev_front is not None:
        dev_map["front"] = args.dev_front
    if args.dev_left is not None:
        dev_map["left"] = args.dev_left
    return dev_map or None


def cmd_gui(args):
    from tactical_gui import TacticalGUI
    geo = RigGeometry()
    root = tk.Tk()
    app = TacticalGUI(root, geometry=geo, simulate=args.simulate)
    # Without a mode flag the window opens in rig_config.json `gui.default_mode` ("front", "left",
    # "dual" or "cross"), so a plain `main.py gui` starts in the mode this rig is calibrated for
    if not (args.front_only or args.left_only or args.cross_array):
        mode = str(geo.cfg.get("gui", {}).get("default_mode", "dual")).lower()
        args.front_only, args.left_only, args.cross_array = mode == "front", mode == "left", mode == "cross"
    app.var_front_only.set(args.front_only)
    app.var_left_only.set(args.left_only)
    if args.pairs is not None:
        app.set_cross_pairs(args.pairs)
    app.var_cross.set(args.cross_array)
    if args.low is not None:
        app.var_low.set(str(args.low))
    if args.high is not None:
        app.var_high.set(str(args.high))
    if args.threshold is not None:
        app.var_thresh.set(str(args.threshold))
    if args.dev_front is not None:
        app.var_dev_front.set(str(args.dev_front))
    if args.dev_left is not None:
        app.var_dev_left.set(str(args.dev_left))
    if args.omnisphere:
        root.after(500, app.open_omnisphere)
    if args.frame_log:
        app.frame_log_path = args.frame_log
    if not args.no_phone:
        from pathlib import Path
        from tracker_phone import TrackerPhone
        try:
            # Same phone address code as the calibration (kept in calibration_sessions/)
            TrackerPhone(root, app, token_path=str(Path(__file__).parent / "calibration_sessions" / "phone_token.txt"),
                         port=args.phone_port)
        except OSError as exc:
            print(f"[PHONE] phone page unavailable: {exc}")
    root.mainloop()


def cmd_cli(args):
    geo = RigGeometry()
    detector = FrequencyDetector(
        sample_rate=geo.sample_rate,
        block_duration=0.2,
        average_blocks=args.average,
        threshold_dbfs=args.threshold,
    )
    if args.cross_array:
        cmd_cli_cross(args, geo, detector)
        return
    if args.front_only:
        selected_ids = ["front"]
    elif args.left_only:
        selected_ids = ["left"]
    else:
        selected_ids = list(geo.arrays)
    single_id = selected_ids[0] if len(selected_ids) == 1 else None
    doa_engines = {}
    for arr_id in selected_ids:
        arr = geo.arrays[arr_id]
        doa_engines[arr_id] = ArrayDOA(
            array_id=arr_id,
            mic_positions_local=arr.local_mics,
            orientation_deg=arr.orientation_deg,
            sample_rate=geo.sample_rate,
            mount=arr.mount,
        )
    triangulator = Triangulator(geometry=geo, min_prominence=1.8)
    audio_mgr = MultiDeviceAudioManager(
        geometry=geo,
        sample_rate=geo.sample_rate,
        block_duration=0.2,
        simulate=args.simulate,
    )

    print("===================================================================")
    print(f" {geo.arrays[single_id].name} Direction Tracker" if single_id else " Dual-Array Acoustic Triangulation Tracker")
    print(f" Target Band: {args.low:g} - {args.high:g} Hz | Threshold: {args.threshold:g} dBFS")
    print(f" Capture: {'SIMULATION' if args.simulate else 'HARDWARE'} | Arrays: {', '.join(selected_ids)}")
    print(" Press Ctrl+C to stop.")
    print("===================================================================\n")

    dev_map = {}
    if args.dev_front is not None:
        dev_map["front"] = args.dev_front
    if args.dev_left is not None:
        dev_map["left"] = args.dev_left

    audio_mgr.start(device_map=dev_map if dev_map else None, array_ids=selected_ids)
    try:
        while True:
            blocks = audio_mgr.get_latest_blocks()
            if not blocks:
                time.sleep(0.05)
                continue

            det_block = blocks.get("front", next(iter(blocks.values())))
            det_res = detector.process(det_block[:, 0], args.low, args.high)

            if det_res.detected:
                bearings = {}
                proms = {}
                results = {}
                for arr_id, doa in doa_engines.items():
                    if arr_id in blocks:
                        res = doa.estimate(blocks[arr_id], target_freq=det_res.peak_freq, band=(args.low, args.high))
                        results[arr_id] = res
                        bearings[arr_id] = res.global_angle_deg
                        proms[arr_id] = res.prominence

                if single_id:
                    single = results[single_id]
                    array_label = geo.arrays[single_id].name
                    if single.global_angle_deg is not None and (single.prominence >= 1.4 or single.stable):
                        print(
                            f"[{array_label} BEARING] {single.global_angle_deg:5.1f}° | "
                            f"Freq: {det_res.peak_freq:6.1f}Hz ({det_res.peak_db:5.1f} dBFS) | Direction only",
                            flush=True,
                        )
                    elif single.error == "spatial_aliasing":
                        print(
                            f"[DOA BLOCKED] {det_res.peak_freq:6.1f}Hz exceeds "
                            f"{doa_engines[single_id].max_direction_freq_hz:.0f}Hz safe direction limit",
                            flush=True,
                        )
                    else:
                        print(f"[FREQ DETECTED] {det_res.peak_freq:6.1f}Hz | Waiting reliable {array_label} bearing", flush=True)
                    time.sleep(0.1)
                    continue

                tri = triangulator.triangulate(
                    bearings,
                    proms,
                    stable={arr_id: res.stable for arr_id, res in results.items()},
                )
                if tri.success and tri.x is not None:
                    rays = " ".join(f"{k}:{v[1]:.0f}°" for k, v in tri.rays.items())
                    print(
                        f"[TARGET LOCKED] (X: {tri.x:+5.2f}m, Y: {tri.y:+5.2f}m) | "
                        f"Range: {tri.range_m:4.2f}m | Bearing: {tri.bearing_deg:5.1f}° | "
                        f"Freq: {det_res.peak_freq:6.1f}Hz ({det_res.peak_db:5.1f} dBFS) | "
                        f"Rays: [{rays}]",
                        flush=True,
                    )
                else:
                    b_str = " ".join(f"{k}:{v:.0f}°" for k, v in bearings.items() if v is not None)
                    print(
                        f"[FREQ DETECTED] {det_res.peak_freq:6.1f}Hz ({det_res.peak_db:5.1f} dBFS) | "
                        f"Bearings: [{b_str}] | Waiting line intersection",
                        flush=True,
                    )
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nStopping audio capture...")
    finally:
        audio_mgr.stop()


def cmd_cli_cross(args, geo, detector):
    """Terminal tracking with every microphone of the rig used as one array."""
    locator = CrossArrayLocator.from_config(geo, pairs=args.pairs)
    target_detector = TargetDetector.from_config(geo.cfg, geo.sample_rate)
    integration = int(float(geo.cfg.get("target_detection", {}).get("integration_s", 1.0)) * geo.sample_rate)
    audio_mgr = MultiDeviceAudioManager(
        geometry=geo,
        sample_rate=geo.sample_rate,
        block_duration=0.2,
        simulate=args.simulate,
    )
    sync_detector = SyncEventDetector.from_config(geo, audio_mgr.clock_sync.reference_id)

    print("===================================================================")
    print(f" Cross-Array Tracker: {locator.n_mics} microphones, {locator.n_pairs} pairs ({locator.pairs})")
    print(f" Target Band: {args.low:g} - {args.high:g} Hz | Detection: SNR >= {target_detector.snr_threshold_db:g} dB over the local noise")
    print(f" Capture: {'SIMULATION' if args.simulate else 'HARDWARE'} | Software-synchronised blocks of {integration / geo.sample_rate:g} s")
    if locator.pairs == "all":
        x, y = sync_detector.search_center
        print(f" Sync: clap twice, a few seconds apart, at X={x:+.2f} m Y={y:+.2f} m (arrays' height),")
        print(f"       then about every 15 s. Until then the {int(locator.intra_mask.sum() // 2)} intra pairs are used.")
    print(" Press Ctrl+C to stop.")
    print("===================================================================\n")

    audio_mgr.start(device_map=device_map_from_args(args), array_ids=locator.array_ids)
    try:
        while True:
            aligned = audio_mgr.get_aligned_blocks(integration)
            if aligned is None:
                time.sleep(0.05)
                continue
            blocks, residual, info = aligned
            if locator.pairs == "all":
                report = sync_detector.process(blocks, residual, info, audio_mgr.clock_sync)
                if report is not None:
                    print(f"[SYNC EVENT] {describe_event(report)}", flush=True)
                    aligned = audio_mgr.get_aligned_blocks(integration)
                    if aligned is None:
                        continue
                    blocks, residual, info = aligned
            det_res = target_detector.process(blocks, locator.channels, args.low, args.high)
            if det_res.detected:
                res = locator.estimate(blocks, det_res.peak_freq, residual,
                                       cross_enabled=info["synced"], sync_epoch=info.get("sync_epoch"))
                sync_txt = f" | {res.n_pairs} pairs | {describe_sync(info, audio_mgr.clock_sync, sync_detector)}" if locator.pairs == "all" else ""
                if res.success:
                    rms = " ".join(f"{k}:{v:.0f}°" for k, v in res.pair_phase_rms_deg.items())
                    if res.direction_only:
                        where = f"[DIRECTION] Bearing: {res.bearing_deg:5.1f}° | Elevation: {res.elevation_deg:+5.1f}°"
                        if res.z_m is not None:
                            per = " / ".join(f"{geo.arrays[a].name} {z:+.2f}" for a, z in (res.z_by_array or {}).items())
                            where += f" | Z: {res.z_m:+.2f}m ({res.z_source}, d={res.range_m:.1f}m; {per})"
                    else:
                        lo, hi = res.range_interval_m
                        where = (f"[TARGET LOCKED] (X: {res.x:+5.2f}m, Y: {res.y:+5.2f}m) | "
                                 f"Range: {res.range_m:4.2f}m [{lo:.1f}-{hi:.1f}] | Bearing: {res.bearing_deg:5.1f}° | "
                                 f"Elevation: {res.elevation_deg:+5.1f}°")
                    print(
                        f"{where} | Freq: {det_res.peak_freq:6.1f}Hz (SNR {det_res.snr_db:4.1f} dB) | "
                        f"Coherence: {res.coherence:.2f} | Phase RMS [{rms}]{sync_txt}",
                        flush=True,
                    )
                elif res.error == "spatial_aliasing":
                    print(
                        f"[DOA BLOCKED] {det_res.peak_freq:6.1f}Hz exceeds "
                        f"{locator.max_direction_freq_hz:.0f}Hz safe direction limit",
                        flush=True,
                    )
                else:
                    print(
                        f"[FREQ DETECTED] {det_res.peak_freq:6.1f}Hz ({det_res.peak_db:5.1f} dBFS) | "
                        f"Waiting coherent cross-array peak (coherence {res.coherence:.2f})",
                        flush=True,
                    )
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping audio capture...")
    finally:
        audio_mgr.stop()


def cmd_calibrate_sync(args):
    """Live check of the software synchronisation: claps are measured and the clock model shown.

    Nothing is saved: the alignment is specific to the running streams, so the tracker measures
    it again in every session. This command shows whether the measurements are consistent:
    once synced, each new clap's "clock error" is the error of the prediction and should stay
    within a few microseconds.
    """
    geo = RigGeometry()
    if (args.x is None) != (args.y is None):
        print("[ERROR] Give both --x and --y, or neither.")
        return
    if args.simulate:
        print("Simulated devices are ideal; run `python3 -m unittest test_sync` for the hardware-like simulation.")
        return
    audio_mgr = MultiDeviceAudioManager(geometry=geo, block_duration=0.2)
    detector = SyncEventDetector.from_config(geo, audio_mgr.clock_sync.reference_id)
    if args.x is not None:
        detector.search_center = np.array([args.x, args.y], dtype=float)
    window = int(1.0 * geo.sample_rate)
    x, y = detector.search_center

    print("===================================================================")
    print(f" Software Synchronisation Check ({' <-> '.join(a.name for a in geo.arrays.values())}, sample-clock model)")
    print(f" Clap at X = {x:+.2f} m, Y = {y:+.2f} m (within {detector.search_radius_m:.2f} m, arrays' height).")
    print(" Clap twice a few seconds apart to synchronise, then again every 5-15 s to check it.")
    print("===================================================================\n")
    audio_mgr.start(device_map=device_map_from_args(args), array_ids=list(geo.arrays))
    errors_when_synced = []
    t_stop = time.time() + args.duration
    last_status = 0.0
    try:
        while time.time() < t_stop:
            time.sleep(0.1)
            aligned = audio_mgr.get_aligned_blocks(window)
            if aligned is None:
                continue
            blocks, residual, info = aligned
            was_synced = info["synced"]
            report = detector.process(blocks, residual, info, audio_mgr.clock_sync)
            if report is not None:
                print(f"[SYNC EVENT] {describe_event(report)}", flush=True)
                if was_synced:
                    errors_when_synced += [d["delay_s"] for d in report.get("devices", {}).values()]
            if time.time() - last_status > 2.0:
                last_status = time.time()
                print(f"  {describe_sync(info, audio_mgr.clock_sync, detector)}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        audio_mgr.stop()

    if errors_when_synced:
        e = np.abs(errors_when_synced) * 1e6
        print(f"\nPrediction error of claps made while synced: median {np.median(e):.1f} us, max {np.max(e):.1f} us "
              f"over {len(e)} claps")
        print("[OK] synchronisation holds" if np.max(e) < detector.max_spread_s * 1e6 else
              "[WARNING] some claps disagree with the clock model")
    else:
        print("\nNo clap was made while synced: clap at least three times to verify the synchronisation.")


def cmd_simulate(args):
    geo = RigGeometry()
    print("===================================================================")
    print(" Running Offline Wavefield Simulation & Triangulation Benchmark")
    print(f" Virtual Target Position: X = {args.target_x:+.2f} m, Y = {args.target_y:+.2f} m")
    print(f" Target Frequency: {args.freq:.1f} Hz | SNR: {args.snr:.1f} dB")
    print("===================================================================\n")

    audio_mgr = MultiDeviceAudioManager(geometry=geo, simulate=True)
    audio_mgr.sim_speed_rad_per_s = 0.0  # static target
    audio_mgr.set_simulation_target(x=args.target_x, y=args.target_y, freq_hz=args.freq, snr_db=args.snr)

    detector = FrequencyDetector(sample_rate=geo.sample_rate, threshold_dbfs=-65.0)
    doa_engines = {
        arr_id: ArrayDOA(
            arr_id,
            arr.local_mics,
            arr.orientation_deg,
            geo.sample_rate,
            mount=arr.mount,
        )
        for arr_id, arr in geo.arrays.items()
    }
    triangulator = Triangulator(geo, min_prominence=1.5)

    errors = []
    bearings_log = {arr_id: [] for arr_id in geo.arrays}

    for step in range(15):
        blocks = audio_mgr.get_latest_blocks()
        det_res = detector.process(blocks["front"][:, 0], args.freq - 100, args.freq + 100)
        bearings = {}
        proms = {}
        stable = {}
        for arr_id, doa in doa_engines.items():
            res = doa.estimate(blocks[arr_id], target_freq=det_res.peak_freq, band=(args.freq - 100, args.freq + 100))
            bearings[arr_id] = res.global_angle_deg
            proms[arr_id] = res.prominence
            stable[arr_id] = res.stable
            if res.global_angle_deg is not None:
                bearings_log[arr_id].append(res.global_angle_deg)

        tri = triangulator.triangulate(bearings, proms, stable=stable)
        if tri.success and tri.x is not None:
            err_m = np.linalg.norm(np.array([tri.x, tri.y]) - np.array([args.target_x, args.target_y]))
            errors.append(err_m)

    true_range = np.linalg.norm([args.target_x, args.target_y])
    true_bearing = vector_to_bearing(np.array([args.target_x, args.target_y]))

    print(f"True Target:  X = {args.target_x:+5.2f} m, Y = {args.target_y:+5.2f} m | Range: {true_range:4.2f} m | Bearing: {true_bearing:5.1f}°")
    for arr_id in geo.arrays:
        if bearings_log[arr_id]:
            angles_rad = np.deg2rad(bearings_log[arr_id])
            mean_vector = np.mean(np.exp(1j * angles_rad))
            mean_bearing = float(np.rad2deg(np.angle(mean_vector)) % 360.0)
            print(f"  {geo.arrays[arr_id].name:<15}: Estimated Bearing = {mean_bearing:5.1f}°")

    if errors:
        med_err = np.median(errors)
        max_err = np.max(errors)
        print(f"\nTriangulation Accuracy:")
        print(f"  Median Position Error: {med_err*100:4.1f} cm")
        print(f"  Maximum Position Error: {max_err*100:4.1f} cm")
        if med_err < 0.25:
            print("\n[SUCCESS] Simulation test PASSED (accuracy within 25 cm).")
        else:
            print("\n[WARNING] Simulation error larger than expected.")
    else:
        print("\n[FAIL] Triangulation failed to achieve lock.")


def cmd_test_geometry(args):
    geo = RigGeometry()
    print("===================================================================")
    print(" Rig Geometry & Microphone Array Configuration")
    print(f" Sound Speed: {geo.sound_speed} m/s | Sample Rate: {geo.sample_rate} Hz")
    print("===================================================================\n")

    for arr_id, arr in geo.arrays.items():
        cfg = geo.cfg["arrays"][arr_id]
        print(f"Array: {arr.name} (Type: {arr.array_type})")
        print(f"  Acoustic Center: X = {arr.center[0]:+6.3f} m, Y = {arr.center[1]:+6.3f} m")
        if "xmos_center" in cfg:
            ref = cfg["xmos_center"]
            print(f"  XMOS Reference:  X = {ref[0]:+6.3f} m, Y = {ref[1]:+6.3f} m")
        print(f"  Orientation:     {arr.orientation_deg:+5.1f}° relative to forward (+Y)")
        print(f"  Active Mics:     {len(arr.mic_positions)} microphones {sorted(arr.mic_positions)}")
        xs = [pos[0] for pos in arr.mic_positions.values()]
        ys = [pos[1] for pos in arr.mic_positions.values()]
        print(f"  Aperture X:      [{min(xs):+6.3f} m, {max(xs):+6.3f} m]")
        print(f"  Aperture Y:      [{min(ys):+6.3f} m, {max(ys):+6.3f} m]\n")

    meas = geo.cfg.get("physical_measurements", {})
    refs = {
        arr_id: np.array(cfg["xmos_center"] if "xmos_center" in cfg else cfg["center"], dtype=float)
        for arr_id, cfg in geo.cfg["arrays"].items()
    }
    checks = (
        ("Apex to Left", "front", "left", "apex_to_left_m"),
    )
    print(f"Physical Rig Checks ({meas.get('reference', 'board to board')}):")
    for label, first, second, key in checks:
        actual = np.linalg.norm(refs[second] - refs[first])
        expected = float(meas[key])
        if not np.isclose(actual, expected, atol=1e-6):
            print(f"  {label}: MISMATCH, configured {actual*100:.1f} cm vs measured {expected*100:.1f} cm")
            return
        print(f"  {label}: {actual*100:.1f} cm")
    print(f"  Total Channels: {sum(len(a.mic_positions) for a in geo.arrays.values())} active microphones")
    print("\n[SUCCESS] Geometry model verified successfully.")


def cmd_list_devices(args):
    devices = MultiDeviceAudioManager.list_available_devices()
    print(f"Found {len(devices)} audio input device(s):\n")
    for d in devices:
        port = f" | USB port {d['usb_port']}" if d.get("usb_port") else ""
        print(f"  [{d['index']:2d}] {d['name']} ({d['channels']} in, {d['samplerate']:.0f} Hz){port}")
    geo = RigGeometry()
    print("\nArrays of rig_config.json:")
    for arr_id, arr in geo.arrays.items():
        port = geo.cfg["arrays"].get(arr_id, {}).get("usb_port")
        print(f"  {arr_id:6s} {arr.name} ({arr.array_type}): "
              + (f"USB port {port}" if port else "no USB port yet (two identical boards: the clap calibration, calibrate_geometry.py, finds it)"))


def cmd_identify_arrays(args):
    from identify_arrays import run_identification
    run_identification(RigGeometry(), args)


def main():
    args = parse_args()
    if args.command == "gui":
        cmd_gui(args)
    elif args.command == "cli":
        cmd_cli(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "test-geometry":
        cmd_test_geometry(args)
    elif args.command == "list-devices":
        cmd_list_devices(args)
    elif args.command == "identify-arrays":
        cmd_identify_arrays(args)
    elif args.command == "calibrate-sync":
        cmd_calibrate_sync(args)


if __name__ == "__main__":
    main()
