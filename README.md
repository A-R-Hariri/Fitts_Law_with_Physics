# Fitts' Law Target-Acquisition Environment for Myoelectric Control

A real-time 2D cursor task (Fitts' law test) for testing EMG-based cursor control with a Myo armband. Several models can be loaded at the same time, and you can switch between them during a session without restarting. Every rendered frame is saved as one row in a CSV log.

This repository is the **online** part of the work. It was used for the closed-loop study that compares calibration-free (cross-user) models with calibrated (within-user) models. The **offline** part, which trains these models, is in [EPN612_Cross_User](https://github.com/A-R-Hariri/EPN612_Cross_User).

There is also an optional physics layer (inertia, damping, acceleration limit) for studying how cursor dynamics change throughput and error rate. It is off by default, and it was off in the study. So the cursor follows the classifier output directly, with no added dynamics.

---

## Paper

This paper uses both repositories (paper 1): https://doi.org/10.48550/arXiv.2610.24802

- [EPN612_Cross_User](https://github.com/A-R-Hariri/EPN612_Cross_User): trains the calibration-free (cross-user) models and gives the offline results.
- This repository: runs the online study with those models and gives the online results.

---

## System overview

```
Myo armband (8 channels, 200 Hz, signed 8-bit)
  -> LibEMG streamer + OnlineDataHandler
  -> OnlineEMGClassifier x2 (cross-user port 12346, within-user port 12347)
       each one holds a MultiModelWrapper with several models
  -> UDP on 127.0.0.1 (class probabilities + velocity)
  -> input_thread: predicted class -> 2D velocity vector, scaled by EMG amplitude
  -> SharedContext (multiprocessing Manager namespace)
  -> FittsTest window (PySide6 QTimer at frame_rate Hz)
       -> optional physics
       -> cursor update, hit and timeout check
       -> one CSV row per frame
```

The classifier runs at the LibEMG window rate (SEQ 40, INC 5, so 40 Hz). The screen updates at 60 Hz, separately from the classifier. Each frame uses the latest velocity from the classifier and does not wait for a new prediction. So the velocity used is at most one classifier step old. No smoothing, majority vote, or rejection is used.

Only two classifier processes run, one for each input type. All raw-window models (all cross-user models and the fine-tuned within-user models) are in the first wrapper. The hand-crafted feature model is in the second wrapper. Switching models is only a dictionary lookup inside the wrapper, using `SharedContext.active_model_name`. So there is no loading time and no gap in the stream.

---

## Files

```
Fitts_Law_with_Physics/
  main.py                   Start point: loads models, sets up LibEMG, UDP sockets, opens the Dashboard
  fitts.py                  Dashboard (settings window) and FittsTest (task window, logging)
  collect.py                Screen-guided training data collection and within-user model training
  models.py                 Model architectures (same file as in EPN612_Cross_User)
  utils.py                  Participant ID, paths, task settings, feature settings, shared functions
  Replay.py                 Frame-by-frame replay and figure export from a saved session log
  fitts_analysis.py         Finds trials, computes metrics, statistics and plots for the whole study
  parse_within_results.py   Reads the within-user results that collect.py saves in results.txt
  paper1_online.py          Reproduces the online numbers of Paper 1
  mouse_cursor_control.py   Controls the system mouse with the same classifier setup
```

Logs, model weights, gesture images, and figures are not included in this repository.

The offline check of the cross-user models on the participants' calibration data (`eval_sgt_cross.py`) is in [EPN612_Cross_User](https://github.com/A-R-Hariri/EPN612_Cross_User).

---

## Requirements

```
torch
PySide6
libemg
numpy
pandas
scipy
scikit-learn
matplotlib
statsmodels
```

```bash
pip install torch PySide6 libemg numpy pandas scipy scikit-learn matplotlib statsmodels
```

LibEMG needs a working Myo streamer. The driver setup depends on your OS. See the [LibEMG documentation](https://libemg.github.io/libemg/).

A CUDA GPU is used by default (`DEVICE = 'cuda'` in `utils.py`). To run on CPU, change this value.

---

## Configuration

All participant and task settings are in `utils.py`.

`NAME` is the participant ID. It sets three folders, so you must change it before each new participant:

```
user_sgt/<NAME>/     calibration data and within-user weights
emg_logs/<NAME>/     raw 8-channel EMG stream
fitts_logs/<NAME>/   per-frame task logs
```

Cross-user weights and the population velocity thresholds are loaded from `checkpoints/`.

`PARAMS` has the default task settings. All of them, except `screen_size` and the radius lists, can also be changed live in the Dashboard.

| Parameter | Default | Meaning |
|---|---|---|
| `frame_rate` | 60 | Screen and control loop rate (Hz) |
| `mode` | `'B'` | Task mode (A, B, or C) |
| `hold_frames_required` | 45 | Frames the cursor must stay inside the target to count as a hit (0.75 s at 60 Hz) |
| `target_timeout_frames` | 480 | Frames before the trial is stopped (8 s at 60 Hz) |
| `max_targets` | 12 | Targets for each ring/radius pair |
| `ring_radius_list` | `[300, 375, 450]` | Mode B ring radii (px) |
| `target_radius_list` | `[30, 21, 12]` | Target radii (px), paired one by one with the ring radii |
| `target_distance_range` | `[200, 400]` | Mode A distance range (px) |
| `screen_size` | `(1690, 980)` | Task window size (px) |
| `physics.enabled` | `False` | Turn on inertia and damping |
| `physics.mass` | `5` | Higher mass gives a slower response |
| `physics.max_acceleration` | `0.08` | Maximum acceleration per frame |
| `physics.damping` | `1.0` | Part of the velocity kept each frame (1.0 means no damping) |
| `c_vel` | `1` | Target speed in Mode C |
| `snap_back` | `False` | Move the cursor onto the target after a timeout |

`VEL_CONSTANT` in `fitts.py` is the base gain: 20 px per frame at full EMG amplitude. The Dashboard speed multiplier scales it again, and it is set automatically when the model changes: 1.2 for cross-user models and 1.0 for within-user models. The 1.2 value was chosen in pilot tests so that cursor speed was similar for both model types. This way the comparison is not mainly about the speed mapping.

---

## Difficulty conditions

In Mode B, the ring radius list and the target radius list are used in pairs. With the defaults, this gives three conditions, run one after another, each with `max_targets` targets. Amplitude (A) is the ring diameter and width (W) is the target diameter. The Shannon index of difficulty is `ID = log2(A/W + 1)`:

| Condition | Ring radius (px) | A (px) | W (px) | ID (bits) |
|---|---|---|---|---|
| Easy | 300 | 600 | 60 | 3.46 |
| Medium | 375 | 750 | 42 | 4.24 |
| Hard | 450 | 900 | 24 | 5.27 |

Twelve targets are placed at equal angles on each ring. They are visited in the standard multidirectional order `[0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11, ...]`, so each next target is on the opposite side of the ring. With the defaults, one model gives 36 targets.

---

## Task modes

**Mode A, random.** Each new target appears at a random angle and a random distance from `target_distance_range`, with a radius from `target_radius_list`. The index of difficulty is not fixed, so this mode is for practice, not for measuring throughput.

**Mode B, ISO ring.** The multidirectional layout described above. All reported results use this mode.

**Mode C, moving target.** The target moves at `c_vel` and bounces off the window edges. The participant must reach it and keep the cursor inside it for the hold time. This mode is for pursuit tasks, not for Fitts' law measurement.

---

## Control mapping

The predicted class sets the direction, and the LibEMG velocity estimate sets the speed. Rest keeps the cursor still.

| Class | Cursor direction |
|---|---|
| NM (no motion) | no movement |
| HC (hand close) | down |
| HO (hand open) | up |
| FX (wrist flexion) | left, or right if `flip_lr` is set |
| EX (wrist extension) | right, or left if `flip_lr` is set |

`flip_lr` swaps left and right for participants who wear the band on the other arm.

The speed scaling is different for each model type:

- Within-user models call `add_velocity` on the participant's own calibration windows. This is the normal LibEMG method.
- Cross-user models load population thresholds from `checkpoints/th_max_dic.npy` and `checkpoints/th_min_dic.npy`. These are computed offline from the training users only. No participant data is used, so the cross-user path is fully calibration-free.

---

## Physics model

When physics is on, the classifier output is the desired velocity, and the cursor follows it like this:

```
acc = (desired_v - actual_v) / mass
acc = clip(acc, -max_acceleration, +max_acceleration)
actual_v = (actual_v + acc) * damping
pos += actual_v
```

When physics is off, `actual_v = desired_v` and the position is updated directly. In that case the `acc_x` and `acc_y` columns in the log are zero.

---

## Running a session

### 1. Collect calibration data (only if you need within-user models)

```bash
python collect.py
```

If `user_sgt/<NAME>/` is empty, this opens the LibEMG screen-guided training window. The participant does `TOTAL_REPS` repetitions of each of the five gestures, with 3 s of contraction and 3 s of rest in each repetition. Then it trains and saves the within-user models with the first 1 repetition and with the first 5 repetitions, so both calibration amounts are available online. The training results are saved in `user_sgt/<NAME>/results.txt`.

Skip this step for a calibration-free only session.

### 2. Start

```bash
python main.py
```

When it starts, `main.py`:

- loads every model in `model_names` (cross-user weights from `checkpoints/`, within-user weights from `user_sgt/<NAME>/`),
- shuffles this list, so the model order in the Dashboard is different for each participant,
- starts the two online classifiers and their UDP sockets,
- starts saving the raw EMG stream to `emg_logs/<NAME>/`,
- opens the Dashboard.

The model list shows one-letter codes from `MODEL_DICT`, not model names. Together with the shuffle, this hides which model is active and changes the model order across participants.

### 3. Run

In the Dashboard, pick the model code, set the mode and task settings, optionally type a label to add to the file name, and click **Launch / Update Test**.

Keep **Test Run** checked for practice blocks. It adds `Test_` to the start of the file name. `Replay.py` and `fitts_analysis.py` skip any file or subject folder with `test` in its name.

The task window closes by itself when every ring/radius pair has reached `max_targets`.

---

## Log format

One CSV per session:

```
fitts_logs/<NAME>/[Test_]Fitts_<YYYY-MM-DD_HH-MM-SS>_<model>[_<label>].csv
```

One row per rendered frame:

| Column | Content |
|---|---|
| `time` | Unix timestamp |
| `frame` | Frame number in the session |
| `mode` | Task mode |
| `model` | Active model name |
| `cursor_x`, `cursor_y` | Cursor position (px) |
| `target_x`, `target_y` | Target center (px) |
| `radius` | Target radius (px) |
| `X`, `Y` | Decoded input velocity, from -1 to 1 |
| `vx`, `vy` | Cursor velocity after physics |
| `acc_x`, `acc_y` | Acceleration, 0 when physics is off |
| `inside` | 1 when the cursor is inside the target |
| `hold_count` | Number of frames in a row inside the target |
| `velocity` | EMG amplitude estimate from LibEMG |
| `probs_0` to `probs_4` | Class probabilities, in the order NM, HC, FX, EX, HO |

The raw EMG log in `emg_logs/<NAME>/` has the full 8-channel stream. With it, you can classify any session again offline without the participant.

Trials are not saved directly. They are found from the log: a new trial starts when the target position or radius changes. Conditions are grouped by rounded target distance. A trial is a hit if it ended with a full hold, and a timeout if not.

---

## Replay

```bash
python Replay.py
```

Set `USER_ID`, `MODEL`, and `SESSION_INDEX` at the top of the file, or set `LOG_PATH` to a specific CSV. The window rebuilds the ring layout and the cursor movement from the logged positions only.

Keys: space pauses, arrows move one frame, `,` and `.` move one trial, `[` and `]` move one condition, `T` shows or hides the trace, `S` saves a frame.

The side panel has the trace options: range (session, condition, trial, or sliding window) and color (speed, gesture, elapsed time, or one color). Speed color sets its upper limit to the 98th percentile of the session. When you make figures to compare models, fix this limit with `SPEED_VMAX`.

`PAPER_MODE` gives a white background, and `SHOT_SCALE` sets the export resolution. **Save frame** saves the current frame, and **Save full path** saves the trace of the whole session. Both use the export resolution, not the screen resolution.

---

## Analysis

```bash
python fitts_analysis.py
```

Goes through all logs, skips anything marked as test, finds the trials, and writes these files to `fitts_results/`:

| File | Content |
|---|---|
| `manifest.csv` | One row per log file found |
| `trials_long.csv` | One row per trial |
| `per_subject_model.csv` | Metrics per subject and model |
| `per_subject_model_condition*.csv` | Same, split by difficulty condition |
| `fitts_regression.csv` | Slope, intercept, overall and per-subject R2 for MT against ID |
| `summary_by_model.csv` | Mean, SD, median, IQR, range, and rank by mean and by consistency |
| `contrasts_<metric>.csv` | Planned contrasts for each metric |
| `*.png` | Boxplots per metric with points colored by subject, a combined grid, plots by ID, and regression plots |

Metrics are computed per trial and then averaged per subject and model:

- completion rate
- movement time, without the hold time
- nominal, effective, and mean-of-means throughput, each also with a penalized version where failed trials count with their full timeout
- path efficiency
- direction-change ratio
- overshoots
- stopping distance
- reaction time
- a quality score: the four trajectory-quality measures are z-scored across all subject-model cells, signs are flipped so higher is better, and then they are averaged

Two planned contrast families. Both are paired within subject and Holm corrected inside the family. They are reported with Wilcoxon signed-rank statistics, matched-pairs rank-biserial correlation, and Cohen's dz:

- **Family A**: each single-change cross-user model against the cross-user baseline.
- **Family B**: all cross-user models together against all calibrated models together, one pair per subject.

Model order, display names, and colors are fixed at the top of the file, so figures look the same across runs. Logs from any version of the environment can be analyzed together in one run.

---

## Reproduce Paper 1 (online part)

1. Run `python fitts_analysis.py`. This writes the result tables to `fitts_results/`.
2. In [EPN612_Cross_User](https://github.com/A-R-Hariri/EPN612_Cross_User), run `paper1_offline.py`. Copy the file `paper1/per_subject_model_sgt.csv` that it writes into `fitts_results/` in this repository.
3. Run:
   ```bash
   python paper1_online.py
   ```

`paper1_online.py` also reads the within-user results from `user_sgt/<id>/results.txt` and the velocity thresholds from `checkpoints/`. It writes all online numbers of Paper 1 to `paper1/paper1_online_report.txt`: offline accuracy on the participants' data, online metrics and contrasts, RunningNorm results, offline and online comparison, and the speed mapping checks.

---

## Related repository

[EPN612_Cross_User](https://github.com/A-R-Hariri/EPN612_Cross_User) has the offline pipeline that makes the cross-user models: dataset preparation, architecture and feature comparisons, loss functions, and the within-user reference models. It also has `eval_sgt_cross.py`, which tests the cross-user models on the calibration data collected here with `collect.py`.

---

## License

MIT. See `LICENSE`.