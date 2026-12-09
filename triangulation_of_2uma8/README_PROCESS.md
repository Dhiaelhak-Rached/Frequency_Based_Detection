# How the two-UMA-8 rig finds a sound source

This page explains the processing of this folder step by step: from the sound reaching the two
microphone boards to the direction shown on the screen. All numbers in brackets are the current
values of `rig_config.json`; the code reads them from there, so changing the file changes the
behaviour.

**What the rig gives:** the **direction** of a tonal source (drone, phone tone): bearing and
elevation, plus its **height**. It gives a **distance** only when the source is very close (a few
metres), because the two boards are only about 40 cm apart.

---

## 1. The hardware

Two miniDSP **UMA-8** boards, **standing** (vertical), 7 active microphones each (a ring of 6 + 1
in the centre, radius 4.275 cm).

| Board | Config key | Faces | USB socket |
|---|---|---|---|
| UMA-8 Apex (front) | `arrays.front` | north (0°), origin of the coordinates | `usb_port` 1-6 |
| UMA-8 Right | `arrays.left` | east (~102°, measured by the claps) | `usb_port` 1-7 |

The second board kept the config key `left` from an older layout; only its displayed name says
*Right*.

**Coordinates.** x = east, y = north, z = up, in metres. A bearing is counted from north,
clockwise.

The exact position, height, orientation (`orientation_deg`) and in-plane rotation (`roll_deg`) of
each board are **measured by the clap calibration** (section 2) and stored in `rig_config.json`.

---

## 2. Setting up (once, or after moving a board)

```bash
python3 main.py list-devices      # both boards visible, with their USB port
python3 calibrate_geometry.py     # guided clap calibration (window)
python3 main.py test-geometry     # checks the coordinates and the board-to-board distance
```

**Clap calibration.**
- The window shows where to stand and how high to clap, around the rig, at
  `geometry_calibration.distance_m` [0.5 m] from its centre.
- From the arrival times of the claps on all 14 microphones, it fits each board's position,
  height, orientation and roll, plus a clock model per USB device.
- **It also finds which board is which.** The two boards have the same USB name, so the computer
  cannot tell them apart. Each clap is located with both possible orders; only the true order
  points to where the clap was made. The USB socket of each board is then saved (`usb_port`).
- The result is written to `rig_config.json` only on request, after a backup.

Keep each board in **the same USB socket** afterwards; if they are swapped, run the calibration
(or `python3 main.py identify-arrays`) again.

---

## 3. The processing chain

```mermaid
flowchart TD
    A["1. Capture<br/>2 boards x 7 mics, 44.1 kHz, blocks of 0.2 s"] --> B["2. Spectrum<br/>Hann window + FFT, every mic"]
    B --> C{"3. Detection (CFAR)<br/>tone above the local noise?"}
    C -->|no| X["nothing shown"]
    C -->|"yes: frequency f"| D["4. Frequency check<br/>f below the aliasing limit?"]
    D --> E["5. Phase only (PHAT)<br/>covariance per board, averaged in time"]
    E --> F1["6. SRP-PHAT map<br/>front board, 21 pairs"]
    E --> F2["6. SRP-PHAT map<br/>right board, 21 pairs"]
    F1 --> G["7. Mean of the two maps<br/>the mirror images cancel"]
    F2 --> G
    G --> H["8. Direction + elevation + height"]
    H --> R["9. Close source only:<br/>crossing of the two boards' rays"]
    H --> K["10. Kalman tracker"]
    R --> K
    K --> S["11. Radar window + phone page"]
```

Every 0.2 s (`target_detection.integration_s`), the program runs these steps.

### 1. Capture
- Each board is a separate USB sound card with **its own clock**, at 44 100 Hz (`sample_rate`).
- Only the 7 microphone channels are used (`active_channels`).
- Because the clocks are not shared, the program compares microphones **of the same board only**
  (`cross_array.pairs` = `"intra"`). It never needs to synchronise the two boards.

### 2. Spectrum
Each microphone's block is multiplied by a Hann window and transformed by an FFT. Resolution:
1 / 0.2 s = 5 Hz.

### 3. Detection: is there a tone above the noise? (`target_detector.py`)
- The power spectra of **all 14 microphones** are averaged, then averaged over the last frames
  (`target_detection.average_frames` [3]).
- For every frequency in the band (`default_detection.target_low_hz` – `target_high_hz`
  [900 – 3500 Hz]), the **local noise** is the median of the neighbouring frequencies (±60 Hz),
  leaving out ±4 Hz around the peak itself.
- **SNR = peak / local noise.** The tone is detected when SNR ≥ `target_detection.snr_threshold_db`
  [12 dB] for 2 frames in a row, and released after 5 frames below (no flickering).
- This is a **CFAR** detector (constant false-alarm rate): the threshold follows the ambient noise,
  so wind or traffic do not create false targets as easily.
- Once locked, only ±`track_hz` [10 Hz] around the tone is searched, so a drifting tone (Doppler)
  is followed and other tones are ignored.

### 4. Frequency check (spatial aliasing)
- Two microphones must be less than half a wavelength apart: **f ≤ c / (2d)**.
- With d = 4.275 cm (closest spacing on a board): **≈ 4 kHz**, computed from the geometry.
- Above that, two different directions give the same phases. The frame is refused
  (`spatial_aliasing`, "DOA BLOCKED ABOVE … Hz").

### 5. Phase only (PHAT) and covariance (`cross_array.py`)
- Around the detected frequency (±30 Hz) and its clear harmonics (up to 8, at least 15 dB above the
  noise, below ≈ 2.7 kHz), each microphone's spectrum X is reduced to its **phase**: A = X / |X|. Loudness
  (distance, microphone gain) disappears; only the phase, which carries the direction, remains.
- For every pair of microphones i, j on the same board: **C_ij = A_i · conj(A_j)**.
- C is averaged over time with a time constant `cross_array.cov_average_s` [1.0 s]. Noise changes
  phase randomly from frame to frame and averages out; the source's phase stays, and adds up.

### 6. SRP-PHAT map, one per board
For every candidate direction (bearing, elevation) and distance, the program computes the delay
τ_m that the sound would have at each microphone m, then checks whether all pairs agree:

**P = (1 / N_pairs) · Σ_{i<j} Re[ C_ij · exp(+j 2π f (τ_i − τ_j)) ]**, with N_pairs = 21 per board.

- In the true direction every term is ≈ 1, so P ≈ 1. Elsewhere the terms partly cancel.
- Bearings are searched every 2° (refined afterwards), elevations from −60° to 80°
  (`cross_array.elevation_range_deg`) every 5°.
- Each board keeps its best elevation for every bearing.
- Each harmonic has its own map; the maps are added, weighted by how clear each one is.

### 7. Combining the two boards
- A standing board cannot tell a source from its **mirror image** behind its own plane (same
  delays). Mirror bearing: θ' = 2·o + 180° − θ, where o is the board's orientation.
  - Front board (0°): 60° and 120° look the same.
  - Right board (~102°): 60° and ~323° look the same.
- The program takes the **mean of the two boards' maps** (`cross_array.array_weighting` =
  `"equal"`). The two mirrors fall in different places, so **only the true direction is strong on
  both boards**.

### 8. Direction, elevation and height
- The peak of the combined map is refined by three successive zooms → **bearing** and
  **elevation**, plus a **coherence** (1.0 = all pairs agree).
- **Height z:** the program searches the height at which the elevations seen by both boards agree.

### 9. Distance (close source only)
- Each board gives its own direction: a **ray**. The program takes the point where the two rays
  cross (`triangulation.py`).
- Distance error: **δd ≈ d² · δα / B**, with B ≈ 0.4 m between the boards and δα the angle error.
  With δα = 2°: about ±0.35 m at 2 m, but ±80 m at 30 m.
- Therefore the crossing is used only below `cross_array.ray_bearing_below_m` [3 m]. Farther away,
  the rig gives **direction only**.

### 10. Tracking (`tracking.py`)
- A **Kalman filter** with a constant angular rate follows the bearing (`tracking.enabled`
  [true]).
- It smooths the noise without lagging a moving drone, estimates the angular rate and predicts the
  bearing at the present instant (`predict_to_now`), which compensates the processing delay.
- A bearing that is statistically or physically impossible (beyond `gate_sigmas` [3] standard
  deviations) is not used. A jump must last `confirm_s` [0.5 s] to restart the track: a drone moves continuously, a
  mirror image jumps.
- Its settings come from the drone's physics: `max_speed_mps`, `max_accel_mps2`, `near_range_m`,
  `bearing_sigma_deg`.

### 11. Display
- `tactical_gui.py`: radar map, spectrum, lock line (frequency, SNR, bearing, coherence, height).
- `tracker_phone.py`: the same status on a phone on the same Wi-Fi. The address, with a private
  access code generated on the PC, is shown in the window. The code is never stored in the
  repository.

---

## 4. Why two boards, and what they do not change

| | One standing UMA-8 | Two standing UMA-8 |
|---|---|---|
| Microphone pairs | 21 | 42 (21 + 21) |
| Mirror image | cannot tell front from back | removed (boards face different directions) |
| Elevation, height | elevation only | elevation and height z |
| Distance | none | only below ~3 m |
| Detection range | — | **unchanged**: detection uses the averaged spectrum, so its threshold is the same |

The second board makes the **direction** reliable; it does not make the tone **audible** from
farther. For a longer range, the levers are a louder source, less noise, and a longer time average
(`cov_average_s`).

---

## 5. Running it

```bash
python3 main.py gui                    # live, both boards (default mode: Cross Array, intra pairs)
python3 main.py gui --simulate         # no hardware: a virtual source you can move
python3 main.py gui --frame-log FILE   # also writes every frame (raw and tracked bearings) to FILE
python3 main.py gui --no-phone         # without the phone page
python3 tone_remote.py                 # a phone plays the test tone, switched on/off from the PC
```

`tone_remote.py`: put the phone at the test position, open the address shown in the PC window,
tap once to allow sound. The PC then sets the tone's frequency and volume (default: centre of the
detection band), so nobody stands near the rig during a test.

---

## 6. Known limits

- **Frequency:** directions only below ≈ 4 kHz (step 4).
- **Distance:** only below ~3 m (step 9); farther, direction only.
- **Right board's height:** the least well determined value of the clap calibration. Check it with
  a ruler.
- **Swapped boards:** if the USB cables change sockets, the two identical boards can be swapped
  without any error message. Re-run the calibration or `identify-arrays`.
- **Outdoors:** wind makes many claps "not clean enough" during the calibration; choose a calm
  moment.

---

## 7. Where things are in the code

| File | Role |
|---|---|
| `rig_config.json` | geometry of the boards and all settings |
| `audio_manager.py` | capture from the two USB boards, board binding by USB port, simulator |
| `target_detector.py` | CFAR detection of the tone |
| `cross_array.py` | PHAT, covariances, SRP-PHAT maps, mirror removal, elevation and height |
| `triangulation.py` | crossing of the two boards' rays (close source) |
| `tracking.py` | Kalman bearing tracker |
| `geometry.py` | coordinates of every microphone, bearings, mirror bearing |
| `calibrate_geometry.py`, `geometry_calibration.py` | clap calibration (window and computation) |
| `tactical_gui.py`, `tracker_phone.py` | radar window and phone page |
| `tone_remote.py`, `phone_remote.py` | remote test tone played by a phone |
| `main.py` | command line: `gui`, `cli`, `list-devices`, `test-geometry`, `identify-arrays`, … |
