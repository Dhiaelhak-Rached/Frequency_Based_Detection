# Two UMA-8 boards, new positions (this folder): the second board is now on the RIGHT

Copy of `../Frequency_Based_Detection_two_uma8/` as it was on Friday 2026-12-04 (that folder is kept
unchanged), with the positions of the photo `../new_positions_uma8.png` (2026-12-08). The second UMA-8
moved from the left (west) side to the **right (east) side** of the front board, at the end of the blue
**36 cm** line of the box. Its config key stays `left` (used by the modes, the phone page and the
options `--left-only` / `--dev-left`); only its displayed name changed to **UMA-8 Right**.

## How it works

Step-by-step explanation of every block: [README_PROCESS.md](README_PROCESS.md).

```mermaid
flowchart TD
    SRC["Sound source<br/>(drone, phone tone)"] --> A["UMA-8 Apex (front)<br/>7 mics"]
    SRC --> B["UMA-8 Right<br/>7 mics"]
    CAL["Clap calibration<br/>calibrate_geometry.py"] -.->|"positions, orientations, roll"| GEO["rig_config.json"]
    A --> FFT["Blocks of 0.2 s, spectrum (FFT)"]
    B --> FFT
    FFT --> DET{"Detection (CFAR)<br/>SNR over snr_threshold_db?<br/>target_detector.py"}
    DET -->|no| NONE["No target"]
    DET -->|"yes: frequency f"| PHAT["Keep only the phase (PHAT)<br/>average over cov_average_s"]
    PHAT --> S1["SRP-PHAT map, front board<br/>21 pairs"]
    PHAT --> S2["SRP-PHAT map, right board<br/>21 pairs"]
    GEO -.-> S1
    GEO -.-> S2
    S1 --> MIX["Mean of the two maps<br/>(the mirrors cancel)<br/>cross_array.py"]
    S2 --> MIX
    MIX --> DIR["Direction: bearing + elevation"]
    DIR --> RAY["Rays crossing (triangulation.py)<br/>distance only below ray_bearing_below_m"]
    DIR --> KAL["Kalman tracker<br/>tracking.py"]
    RAY --> KAL
    KAL --> GUI["Radar GUI + phone page<br/>tactical_gui.py, tracker_phone.py"]
```

```
   W ←          → E        N ↑ (the front board faces north)

   [ UMA-8 Apex ]  standing, origin (0, 0), faces north
          \
           \  36 cm (blue line), direction 125°
            \
             [ UMA-8 Right ]  standing, faces east (90°)
               centre (+0.295, -0.206) m
```

**Start values (`rig_config.json`, before the clap calibration).** `arrays.left`: `center`
[0.294895, -0.206488] (36 cm on the blue line, direction 125° read on the photo rectified with the
printed rectangle and the old red 23 × 16 cm marks), `orientation_deg` 90 (component side toward the
box, so the side with the MIC labels faces east). `height_m` (0.608), both `roll_deg` and the USB ports
(front = 1-6, right/`left` = 1-7) are Friday's values, kept as start values. The clap calibration
(`calibrate_geometry.py`) measures the real position, height, orientation and roll; the clap positions
follow the new faces automatically (front 0°, right 90°). Friday's config: `rig_config.json.friday-20261204.bak`.
Claps at **0.5 m** from the rig centre (`"geometry_calibration": {"distance_m": 0.5}`; default 1.5 m, or
`--distance` on the command line). In simulation, 0.5 m converges even from start values 6 cm, 10° and 25 cm
off, where 1.5 m can fail (`test_board_order.py`); hands must be placed more precisely (a clap more than
25° off the asked direction is refused, i.e. about 20 cm at 0.5 m).
`orientation_deg` is where the side with the MIC labels faces; `roll_deg` is the perimeter angle of the
top microphone minus 90° (MIC1 190°, MIC2 250°, MIC3 310°, MIC4 10°, MIC5 70°, MIC6 130°).

**Clap calibration of 2026-12-08 (`calibration_sessions/geometry_20261208-103551.npz`, claps at 0.5 m,
outdoors).** 29 claps kept on 11 of the 15 positions, 27 used, residual 25.1 → 9.1 µs. The window wrote
nothing because the board-order vote was 21 against 6 (under its 90 % rule); refitting the session in both
orders settled it: as opened, 29/29 claps fit (9.1 µs); exchanged, 8/29 fit with an absurd geometry. The
result was then written with `write_config` (backup `rig_config.json.before-geometry-calibration-20261208-105158.bak`):
right board centre [0.3372, -0.2186] (40.2 cm, direction 123°; the tape gives 36 cm between the mounts on the
box edges, so `main.py test-geometry` reports the difference), height 0.605, orientation 101.7° ± 3.6°,
roll -8.7°; front roll 9.4°. USB ports: front = 1-6, right (`left`) = 1-7. Many claps were refused as
"pas assez net" outdoors (wind); the window now also writes its journal to `calibration_sessions/calibration_log_*.txt`
and, when closed before the computation, saves every clap heard in `geometry_*_incomplete.npz`.

**Friday's rig (for reference, in `../Frequency_Based_Detection_two_uma8/`).** Second board on the left,
23.8 cm west and 16 cm south of the front board; clap calibration of 2026-12-04: centre
[-0.2538, -0.1753], height 0.606, orientation 270.9, 29 / 29 claps, residual 6.8 µs.

**Weak point: the left board's height.** With both boards standing at about the same height, the
height is the least determined value. In simulation, from start values far off (several cm and
degrees), the fit can stop about 9 cm off in that height while reporting ±1.5 cm
(`test_geometry_calibration.py::test_large_error_is_recovered_in_passes` fails with this config).
Check it with a ruler: the clap result puts the left board's centre at 60.6 cm. In simulation,
start values within ±30° in roll and ±45° in orientation let the claps be accepted; beyond that, most
are refused.

**Mirrors and height.** Each standing board confuses a source with its mirror behind it; the two boards
face different directions, so together they do not (`test_two_uma8.py`). Both boards measure elevation,
so both give the height z (`CrossArrayLocator.height_arrays`).

**Two identical boards.** Both UMA-8 have the same device name and their indices change when USB
devices are re-plugged, so nothing tells front from left: swapped, they give directions that look
valid (same coherence) but are wrong by 29 to 175° in simulation. The clap calibration finds which is
which by itself, with nothing more to do:

    python3 calibrate_geometry.py

Every clap is made at a known place; it is located with the boards as the system opened them and with
the two exchanged, and only the true order points to that place (`BoardOrder`). With the geometry, the
**USB port** of each board (`usb_port`) is saved; it holds while each board stays in the same USB
socket. Nothing is saved when the claps do not agree (`order_min_share`). In simulation, with start
values wrong by 6 cm, 25 cm in height and 10°, every clap voted for the true order; good claps are
accepted up to about ±20° of error on the left board's orientation (flat board, 2026-11-24). `python3 main.py identify-arrays`
(tap each board) remains as another way, and `python3 main.py list-devices` shows the ports.

**Pairs.** 7 + 7 = 14 microphones: 42 intra pairs (21 + 21) without synchronisation, 91 pairs
with the cross pairs once synchronised by claps.

**Frequency limit.** Each standing board is searched over its own elevation too, so its grating lobes
come from the closest microphone spacing in the board plane: c / (2 × 4.275 cm) ≈ 4012 Hz, computed from the geometry (`cross_array.py`), instead of ≈ 10.8 kHz from
the horizontal projection alone. Harmonic lines stop one beamwidth below (≈ 2674 Hz). Above the limit
the frame is refused (`spatial_aliasing`, "DOA BLOCKED ABOVE … Hz").

Simulation of this rig (real locator, 36 bearings, source 2 m high at 10 m and 80 m, SNR +10 / −10 /
−16 dB per mic; and 8 m high at 10 m):

| tone (both boards standing, 2026-12-03) | wrong side (> 30°) | median / p90 error |
|---|---|---|
| 1000, 2000, 3500 Hz, 2 m high, 10 and 80 m | 0 / 36 in every case | 0.0 – 3.5° / 0.1 – 9.0° |
| 1000, 2899, 3900 Hz, 8 m high, 10 m | 0 / 36 | 0.6 – 4.8° / 3.2 – 12.6° |

The same run with the left board flat (2026-11-24 config) gives 0 / 36 everywhere too, with
0.0 – 3.3° / 0.1 – 11.7°: the two set-ups are equivalent in simulation.

With both UMA-8 standing (simulated before the photo), 5000 Hz gave up to 9 / 36 wrong sides and
7000 Hz 7 – 11 / 36: hence the limit. Same precision as the UMA-8 + UMA-16 rig within the statistical
spread.

**Tests.** `test_two_uma8.py` covers this rig (geometry for its mount, pairs, limit, mirrors, height
from the standing boards, binding of two identical devices, identification). The tests written for the
UMA-16 or for two standing boards use the UMA-8 + UMA-16 rig frozen in `rig_fixtures.py`.

---

# Frequency-Locked Dual-Array Acoustic Triangulation System

This package provides real-time acoustic frequency detection and 2D spatial triangulation using:
- **Apex / Front**: upright miniDSP UMA-8 circular array (7 active microphones), facing global forward (0°)
- **Left Flank**: full upright miniDSP UMA-16 v2 array (16 microphones on a 42 mm grid), facing global left (270°)
- **XMOS-board separation**: 36.5 cm between the UMA-8 and left UMA-16

```
                        [ UMA-8 Apex ]
                              /
                       36.5 cm /
                            /
             [ Left UMA-16 ]
               (Black USB)
```

The distance is measured between XMOS boards. The configurable
`mic_center_offset_local_m` value translates the UMA-16 XMOS reference point to
its acoustic array center; it currently defaults to zero until that offset is measured.

Both arrays use `"mount": "vertical"`. For a vertical array, `orientation_deg`
is the outward acoustic-face normal, local +90° is the viewer's right on that face,
and only horizontal microphone displacement contributes to azimuth steering. The
scan is restricted to ±90° around the normal because a vertical array has front-back
ambiguity. Weak UMA-16 microphones can be excluded with `active_channels`.

The round UMA-8 can be turned in its own plane, so its vertical mount also needs
`roll_deg`: the perimeter angle (same convention as the channel map) that lies along the
horizontal, on the array's right when looking out along the face normal. `0` means the
board's 0°/180° axis is horizontal; `90` means its 90°/270° axis is.

For a vertical UMA-16, `columns_reversed: true` states that microphone column 0 is on the
array's right (looking out along `orientation_deg`) instead of its left, i.e. the board is
seen from its other face. Without it, left and right are swapped for that array.

**Front/back ambiguity.** A vertical array cannot tell a source from its mirror image behind
the board. In dual-array mode the triangulator tries both candidates for every vertical array
and keeps the combination whose rays really cross, so a target behind one board's plane is
still located. The lock line and the map show the ray that was used. In single-array mode the
bearing is always reported in the front half-plane. A source lying almost in the plane of a
board (edge-on, local ±90°) is that array's weakest direction: a few degrees are not
resolvable there, so range is unreliable even when both bearings agree. Crossings
flatter than `min_crossing_deg`, or inside an array's own span, are rejected, and a bearing
whose harmonic votes do not form a weighted majority is withheld instead of being tracked.

**Reflections.** A steady tone near the floor or indoors is a standing-wave pattern, and the
phase of one frequency can point tens of degrees away from the source. When the detected tone
has harmonics above the noise and below the array's aliasing limit, each one is located
separately and the bearing is the weighted median of those votes. A pure tone with no
harmonics falls back to its fundamental alone.

High-prominence bearings use the existing acceptance cutoffs. Vertical arrays also
accept low-prominence bearings after at least three consistent samples in a five-sample
history with circular confidence of at least 0.85. Raw prominence is still reported
unchanged and used for triangulation weighting.

---

## Quick Start

### 1. Launch the 2D Tactical Radar GUI
```bash
# With physical hardware connected:
python3 main.py gui

# In simulation mode (no hardware required):
python3 main.py gui --simulate

# One array only (direction without range or coordinates):
python3 main.py gui --uma8-only
python3 main.py gui --uma16-only
```

The GUI provides mutually exclusive **UMA-8 Only**, **UMA-16 Only** and **Dual Array** checkboxes (Dual Array runs both arrays and triangulates).
Switching modes while listening restarts capture with only the selected arrays.

### 2. Headless Terminal Tracking (CLI)
```bash
# Monitor drone whine between 900 and 1100 Hz:
python3 main.py cli --low 900 --high 1100 --threshold -65

# One array only:
python3 main.py cli --uma8-only --low 900 --high 1100
python3 main.py cli --uma16-only --low 900 --high 1100
```

### 3. Verify Hardware & Calibration
```bash
# List all connected USB audio inputs:
python3 main.py list-devices

# Verify geometry coordinates & aperture checks:
python3 main.py test-geometry

# Run offline math benchmark:
python3 main.py simulate --target-x 0.6 --target-y 1.5
```

---

## Cross-Array Mode (23 microphones as one array)

`--cross-array` (CLI/GUI) or the **Cross Array** checkbox drops the per-array bearings and the ray
intersection. All 23 microphones feed one SRP-PHAT map over candidate positions (polar grid,
0.5-15 m, spherical wavefront). The map scores, for each point, how well the measured phase of every
microphone pair matches the TDOA predicted for that point:

| `--pairs` | Pairs | Needs synchronisation |
|---|---|---|
| `intra` | 141 (21 UMA-8 + 120 UMA-16) | no |
| `all` (default) | 253 (+112 UMA-8 <-> UMA-16) | yes, `calibrate-sync` |

The cross pairs are longer than a wavelength, so their narrowband TDOA is only known modulo one
period. Testing every point of the grid resolves those wraps, which per-pair TDOA estimation
cannot. Harmonics vote as in the per-array DOA.

**Software synchronisation.** The two USB devices have separate clocks.
`MultiDeviceAudioManager.get_aligned_blocks()` keeps 3 s of timestamped audio per device and
fits each device's sample index -> time model, whose slope follows clock drift. It cuts every array
at the same instant and returns the sub-sample residual, which is compensated as a phase shift. The
fixed latency between the devices (USB/driver pipeline) remains. Measure it once:

```bash
python3 main.py calibrate-sync            # prints each measurement and its stability
python3 main.py calibrate-sync --save     # stores cross_array.device_delays_s in rig_config.json
python3 main.py calibrate-sync --simulate # checks the procedure without hardware
```

Clap, or play white/pink noise, at the printed point, at the arrays' height. That point lies on the
perpendicular bisector of the two arrays, so its distance does not matter, but a lateral
offset of 1 cm biases the latency by about 10 us. A pure tone is rejected, because it only gives
the latency modulo one period. If the reported stability is worse than about 20 us, or the latency
changes after restarting capture, use `--pairs intra`.

**Timing and tuning.** `python3 timing_probe.py [--seconds 40]` opens the arrays as the tracker does and
reports, without keeping audio, each device's callback period, latency, timestamp jitter and lost samples,
and between devices the start offset and clock drift. Measured on this rig: the clocks drift 15-30 ppm
apart (1-2 ms per minute), start 0.6-2 ms apart, ADC timestamps jitter 0.5 ms, no samples are lost; with
0.2 s blocks the UMA-16 sometimes delivers two blocks together (up to 200 ms late, samples intact). There
is no link between the two capture callbacks: each writes its own ring buffer, and the alignment is done in
software afterwards. A residual sync error does not show in the coherence or the cross-pair phase: the
locator absorbs it by moving the source, about 1 deg of bearing per 20 us. `sync.clap_height_range_m`
makes the clap height searched (the vertical boards see elevation) instead of assumed: a clap 30 cm off
`clap_height_m` was rejected. In simulation with the measured drift, 4 claps 5 s apart and
`max_uncertainty_us` 10 keep the cross pairs for ~20 s after the last clap (5 us: ~5 s).

**Real-time tracking of a moving source (drone).** The delays are set in seconds, so they do not
depend on how fast the PC computes a frame: `cross_array.cov_average_s` (covariance time constant),
`track_window_s`, `jump_confirm_s`, `target_detection.integration_s` (audio window) and
`gui.update_interval_ms`. With a `tracking` section, the bearing goes through a constant-angular-rate
Kalman filter (`tracking.py`) set from the drone's physics (`max_speed_mps`, `max_accel_mps2`,
`near_range_m`, `bearing_sigma_deg`, `gate_sigmas`, `confirm_s`): it smooths without lagging a steady
turn and, with `predict_to_now`, shows the bearing at the present instant (latency compensated). An
innovation that is statistically or physically impossible (faster than the maximum angular rate) is not
used; a jump must last `confirm_s` to restart the track (a drone moves continuously, a mirror image
jumps). `array_weighting: "equal"` gives both boards the same say in the pair map, so the board that is
not ambiguous outvotes the other board's mirror image (simulated margin over the mirror 27-41% instead of
3-15%). A vertical board whose maximum lies on the edge of its scan gives no bearing. The GUI shows the
latency of every frame; `main.py gui --frame-log FILE` writes every frame (raw and tracked bearings,
rays, latency) for analysis.

The lock line reports a coherence of 1.0 when every pair agrees, the phase RMS of the intra and
cross pairs, and a range interval. The interval is only indicative: it lists the ranges along the
bearing that score almost as well as the peak, which shows how quickly range information
disappears with distance.

**Height z (intra pairs).** The arrays' azimuths cross at a horizontal point (the GUI's *Dist* field,
`known_range_m`, sets its distance instead), and the height where the elevations of all arrays agree
is scanned above it (`cross_array.z_scan_points`, within `elevation_range_deg`). Each array's own
height is reported too (`z_by_array`), as a consistency check. The distance from the 36.5 cm
baseline is weak beyond a few metres and limited by `intra_range_m`, and z is only as good as that
distance: enter *Dist* when it is known.

**Height z in the Dual and single-array modes.** With its mic heights (`ArrayDOA.from_geometry`), each
vertical board also measures the elevation: along its rows it sees sin(azimuth)·cos(elevation), between its
rows sin(elevation). The elevation is scanned first, then the azimuth again under that elevation, so an
elevated source no longer pulls the bearings towards the face normals (the dual rays then crossed at the
wrong place). The rays' crossing gives the horizontal point, and `CrossArrayLocator.height_above` finds the
height where both boards' elevations agree (intra pairs, no synchronisation). One array alone gives z only
with *Dist*, the distance from that array. The **HEIGHT Z** box shows z and each board's own value. Settings
(optional `doa` section of `rig_config.json`): `elevation_correction` (true), `elevation_step_deg` (1),
`elevation_range_deg` (default `cross_array.elevation_range_deg`), `height_average_frames` (5). Steeper than
~35°, a board's horizontal aperture shrinks with cos(elevation) and the UMA-8's bearing contrast can fall
below its acceptance threshold in some directions. Elevation is measured across the board plane, so an
elevation-aware board only uses the spectral lines below c / (2 x its closest in-plane mic spacing), one
beamwidth clear of the grating lobe (UMA-8 ~2.7 kHz, UMA-16 ~3.3 kHz); above that an elevated source's
vertical phase scrambles the bearing too. In Cross Array (intra pairs) without *Dist*, the distance for z
is also taken from the boards' own rays crossed in closed form (shown as *(rays)*), because the locator's
range grid starts at `intra_range_m[0]`; when the rays cross too flat its own estimate is kept.

**Distance from the rays.** d follows from the two bearings and the 36.5 cm baseline (law of sines); its
error grows as R² · σθ / (B · sin α), α the angle between the line of sight and the baseline (along the
UMA-16 → UMA-8 axis, 58°/238°, there is no parallax at all). Crossings flatter than
`triangulation.min_crossing_deg` (default 5°, i.e. ~4 m broadside) give no position. Such a flat but
genuine crossing is no longer replaced by a mirrored ray crossing steeply near the rig (a false position).

**Simulation.** The simulator is 3D: *Sim Z (m)* on the PC (or the phone's *Hauteur* buttons) sets the source
height, by default `simulation.target_height_m`, else the mean mic height. The tone is
`simulation.tone_hz`, else the centre of the detection band (and follows *Apply Band*); `simulation.harmonics`
adds harmonics of amplitude 1/h, like a drone's rotors (1 = pure tone).

**Phone view.** `python3 main.py gui` also serves a page for a phone on the same network (the PC on
the phone's hotspot works): status, map, spectrum, method buttons, start/stop. In simulation, touch
the map to move the virtual source, change its SNR, and read the error of the current method
against the true source. The address is printed in the terminal and shown in the window;
`--no-phone` disables it.

## Geometry Calibration (guided claps)

`calibrate_geometry.py` measures the relative pose of the arrays from hand claps instead of a tape
measure: position X/Y, height and yaw of every array relative to the first one in `rig_config.json`,
and the in-plane roll of a vertical UMA-8. The window shows, for each position, a top view (where
to stand) and a side view (how high to clap), and gives feedback on every clap.

```bash
python3 calibrate_geometry.py                  # live, both arrays connected
python3 calibrate_geometry.py --simulate       # demo without hardware (simulated rig, known error)
python3 calibrate_geometry.py --temperature 22 # sound speed from the air temperature
python3 calibrate_geometry.py --session calibration_sessions/geometry_<date>.npz [--save]  # offline re-fit
```

The clap positions do not need to be measured: they are fitted together with the geometry and
a clock model per device (offset + drift, a new offset after lost samples). Claps around the arrays
separate a clock offset (same in every direction) from a position error (direction dependent);
claps at several heights make the heights observable. Only the height of the first array's centre
is measured by hand (`height_m`). Each session is saved under `calibration_sessions/`; the result is
written to `rig_config.json` only on request, after a backup. Procedure settings (distance, heights,
claps per position, thresholds) can be set in an optional `geometry_calibration` section of
`rig_config.json` (see `DEFAULT_SETTINGS` in `geometry_calibration.py`) or on the command line.

## Comparison with the Virginia Tech method (simulation)

J. C. Keller, *An Exploration of the Acoustic Detection and Localization of Small Uncrewed Aerial
Systems*, MS thesis, Virginia Tech, 2022: a 4-mic ReSpeaker on a Holybro X500. Their sound chain
(chapters 3.2 and 4) is reproduced step by step in `vt_method.py` and run against ours on **exactly
the same simulated samples**, on a **flat UMA-16** (the board planned for the drone).

| Step | Virginia Tech (`vt_method.py`) | Ours (`target_detector.py` + `cross_array.py`) |
|---|---|---|
| Clean-up | Butterworth highpass 100 Hz; bandstops on OUR motors' blade-pass frequency (BPF) and 5 harmonics, from the motor speeds (±10 Hz around each mean, or the whole range) | none by default (the same bandstops are tried as an option) |
| Detection | Welch spectrum over 1 s; any peak with prominence ≥ 3σ, height ≥ mean, ≥ 60 Hz apart | CFAR: a 5 Hz bin 12 dB over the local median, in a band (980–4000 Hz now) |
| Direction | 2 Hz bandpass around one peak (lowest, or highest below aliasing), time-domain delay-and-sum with whole-sample delays, 100 segments, circular mean | narrowband SRP-PHAT on every intra-board pair at f0 ± 30 Hz and harmonics, then the bearing Kalman filter |
| Output | one bearing per second of sound | one bearing every 0.2 s |

```bash
python3 compare_vt.py --scenarios S0-noise S1-tone S1-drone S2 S3 --wander 2   # runs, writes docs/comparaison_vt.*
python3 compare_vt.py --report run1.json run2.json --out docs/comparaison_vt   # report from earlier runs
```

The simulated drone has 4 motors whose BPFs wander on their own inside the thesis hover range
(172–258 Hz), with harmonics of amplitude 1/h. `--wander` sets how far the speeds wander (Hz). Our own
drone is 4 rotors 25 cm around and 15 cm above the board, with known speeds as from ESC telemetry.
18 bearings per case. The run writes the full tables (in French) to `docs/comparaison_vt.md` and the
figure to `docs/comparaison_vt.png`.

Results **[simulation only]**:

| Scenario | Virginia Tech | Ours |
|---|---|---|
| S0: microphone noise only | **100 % false alarms**: their 3σ rule always finds a peak | 0 % false alarms |
| S1: 1000 Hz tone, −20 to +10 dB per mic | 100 % within 10°, median error 0.6–1.1° | 100 % within 10°, median error 1.2° → 0.0° |
| S1: drone alone, speeds ±2 Hz | 39–56 % at −20 dB, ≥ 89 % from −5 dB | band 980–4000: 0 % up to −5 dB, 67 % at +10 dB; band 100–4000: 100 % from −10 dB |
| S1: drone alone, speeds ±15 Hz | 39–44 % at −20 dB, ≥ 89 % from −5 dB | band 980–4000: 0 %; band 100–4000: ≤ 33 % |
| S2: our drone + a different target (BPF 350–400 Hz), 20/40 m | 0–11 % | 0–11 % |
| S3: our drone + a same-model target, 20/40 m | 0–11 % | 0–17 % |
| Compute per second of sound | 185–392 ms | 79–315 ms |

What to retain:

* **Detection.** Their chain has no false-alarm control: it always returns a bearing, even on pure
  noise. Their low-SNR successes on the drone come with that. Our CFAR says "nothing" on noise.
* **Precision.** On a clean tone, ours is more precise: their whole-sample delays give only 308
  distinct beams over 360 headings on the UMA-16 at 44.1 kHz.
* **Drone with wandering motor speeds.** This is their strong point and our weak one. Our current
  band (980–4000 Hz) only sees the weak upper harmonics of a 172–258 Hz drone. With 100–4000 Hz we
  are the best when the speeds are steady. When the line wanders by ±15 Hz, our narrow lock (5 Hz
  bins, ±10 Hz) loses it, while their 1 s spectrum still finds it. Possible change, not made: a
  lower band and tolerance to the line's width.
* **With our own drone's noise, everything fails**, with or without bandstops: 0–17 % is chance
  level (up to 3 hits out of 18 is what random bearings give). In this model our own rotors are
  about 35 dB louder at the board than a target at 20 m. This reproduces the thesis's 0/20 on a
  same-model target (S3). The thesis got 3/5 on its different target at 20 m (S2); our model is harsher
  there. Both point the same way: listen from the ground, or with the motors far from the
  microphones.

Fairness notes:

* Same samples and same bands for both methods.
* 44.1 kHz (our boards) instead of their 48 kHz.
* Their processing runs on our UMA-16, not on their 4-mic ReSpeaker.
* The simulation is free field with white microphone noise: no wind, no reflections, no real rotor
  recordings.

To check on hardware: a 10 s hover recording of our drone, a target drone at 20 and 40 m, and the
ESC RPM logs of both.

## File Architecture

* [`rig_config.json`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/rig_config.json): Physical rig geometry, mic coordinates, offsets, and rotation angles.
* [`geometry.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/geometry.py): Mathematical transformation between local array frames and the global forward (+Y) coordinate system.
* [`detector.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/detector.py): FFT analyzer with sub-bin parabolic peak interpolation and temporal noise floor depression.
* [`doa_engine.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/doa_engine.py): Frequency-gated narrowband SRP-PHAT direction finder with wrap-around safe circular tracking.
* [`triangulation.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/triangulation.py): Weighted least-squares ray intersection solver computing (X, Y) coordinates, range, bearing, and residual error.
* [`audio_manager.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/audio_manager.py): Multi-stream USB audio capture coordinator and synthetic wavefield simulator.
* [`tactical_gui.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/tactical_gui.py): 2D Tactical Map and real-time power spectrum interface.
* `cross_array.py`: Cross-array SRP-PHAT locator over every microphone pair and the device-latency calibration.
* `vt_method.py`: The Virginia Tech thesis sound chain (highpass, own-motor bandstops, Welch peaks, 2 Hz bandpass, time-domain delay-and-sum).
* `compare_vt.py`: Simulated benchmark of the Virginia Tech chain against ours on the same samples; writes `docs/comparaison_vt.md/.png`.
* [`main.py`](file:///home/dhia/Desktop/projects/freq_project/frequency_id/main.py): Unified CLI and launcher.
