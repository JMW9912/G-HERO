# Fig. 4 — solver time, resuming after input gaps, smoothness

Methods: `G-HERO`, `Pink`, `PyRoki_CPU` (online), `PyRoki_GPU` (batch). Robots: 10 main-text robots,
hardware joint limits on.

Panels A–C: all three methods track the same FK targets, the forward kinematics of G-HERO joint angles
computed with all joint limits relaxed to ±180° (an exact solution exists when joint limits are ignored).
G-HERO runs Step 2 only on these targets. Panel D: Pink and PyRoki track the scaled human keypoints.
Fig. S1 repeats A–C with FK targets from hardware-limited joint angles (`../figS1/`).

## A, B — solver time (Step 2 only)
Single CPU thread, 20 clips stratified by dataset (44,390 frames per robot after the rule below), each run
3 times. Frame time = median of the 3 repeats per frame, the first 10 frames of each clip dropped. Robot
value = total time / frames over the 20 clips.

| File | Content |
|---|---|
| `fig4A_online_clip_totals.csv` | Per robot × solver × clip: frames and summed frame time (ms) after the rule above. Also split by frames where PyRoki reached the target (error < 0.01 mm, `*_pyroki_matched`) and frames where it did not (`*_unmatched`). |
| `fig4A_online_frame_time_quantiles.csv` | Per robot × solver: 201 quantiles (0 to 1) of the per-frame time (the distributions drawn in panel A). |
| `fig4AB_clip_timing.csv` | Per robot × solver × mode × clip: ms per frame and frame-time coefficient of variation; modes `online`, `batch_cpu` (G-HERO), `batch_gpu` (PyRoki). |
| `fig4B_frame_time_trace_H1.csv` | Panel B trace: H1, clip `lafan/push1_subject2`, frames 2200–2499, per-frame time of each solver. |

Verification (recomputed from these files): online mean ± SD over robots G-HERO 0.245 ± 0.062 ms, Pink
0.643 ± 0.052 ms, PyRoki 9.302 ± 6.212 ms; PyRoki 4.227 ms on reached frames and 18.818 ms on others;
batch (frame-weighted) G-HERO CPU 0.0134 ± 0.0043 ms, PyRoki GPU 0.4504 ± 0.1764 ms; frame-time CV
0.031 / 0.180 / 0.802 — equal to the figure values and the paper.

## C — resuming after an input gap
60 clips (first 60 s), gaps of 0.1, 0.25, 0.5, 1 and 2 s at 8 positions per clip, no speed limits. During a
gap the last output is held; at the first frame after it each method resumes from its own state. Immediate
return = output stays within 5° and 5 mm of the same method's no-gap output for the 3 s after the gap; not
returned = still different at the end of those 3 s. On the robots with an offset elbow (Kuavo, iCub,
Poppy), G-HERO's Step 2 wrist input point is derived from the same target pose. (In A and B the Poppy
timing uses the FK wrist point directly; the per-frame cost of the two variants differs by < 2 %.)

| File | Content |
|---|---|
| `fig4C_gap_trials.csv.gz` | One row per trial (73,800 rows, including the gap-0 reference rows): method, robot, clip, gap length, `immediate_return`, `return_delay_ms`, `not_returned_within_3s`, joint with the largest difference after resuming, `worst_joint_group` (body group of that joint: wrist, elbow, shoulder, torso/head), `human_arm_straight_at_resume` (either human arm nearly straight at the resume frame: normalised bend < 0.12, the straight-arm subset of the text). |
| `fig4C_immediate_return_by_gap.csv` | Immediate-return rate by method and gap: mean and SD across robots (bars), pooled rate, count not returned. |
| `fig4C_immediate_return_by_robot.csv` | Immediate-return rate over all gaps per method × robot. |
| `fig4C_example_H1_left_shoulder_pitch.csv` | Example trace (left of panel C): H1, clip `lafan/dance1_subject3`, trial 37, 2 s gap, left shoulder pitch angle with and without the gap for each method. Selection rule: among H1 2-s trials where all three methods returned immediately, the largest change of G-HERO across the gap. |

Verification: 24,000 trials per method; immediate return over all gaps G-HERO 97.5 ± 4.8 %, Pink 90.1 ±
10.2 %, PyRoki 75.8 ± 22.8 %; after 2-s gaps 95.8 / 87.5 / 73.5 %; not returned 69 (Alex 55, iCub 14) /
285 / 1,680; G-HERO higher than Pink and PyRoki on 10 of 10 robots; G-HERO trials without an immediate
return 595 (iCub 298, Alex 254), 580 of them with the largest difference in the wrist group; trials resumed
with a straight human arm 650, immediate return 98.5 / 87.5 / 71.4 % — as in the paper.

## C (supplement S1.7) — wrist tracking after the gap
| File | Content |
|---|---|
| `fig4C_post_gap_wrist_trials.csv.gz` | One row per gap trial with gap > 0 (72,000 rows: 3 methods × 10 robots × 60 clips × 40 trials; same keys `method, robot, clip_id, trial` as `fig4C_gap_trials.csv.gz`): `gap_s`, `human_arm_straight_at_resume`, `wrist_error_rise_first_1s_mm`, `wrists_within_5mm_whole_3s`. |
| `fig4C_post_gap_wrist_summary.csv` | Pooled over trials, for all trials and the 650 straight-arm trials: mean `wrist_error_rise_first_1s_mm` and % of trials with `wrists_within_5mm_whole_3s`. |

Definitions. Wrist points: the two FK-target keypoints of the left and right wrist; the method's wrist is
the URDF forward kinematics of its commanded joint angles at the same link and offset, in the frame of the
FK targets. Frames k = 0, 1, ... are counted from the first frame after the gap (30 fps).
- `wrist_error_rise_first_1s_mm`: e(k) = larger of the two wrist distances |p_wrist(k) − target_wrist(k)|
  (mm); the value is the mean of e(k) over k = 0..29 (first second after the gap) in the trial with the gap,
  minus the same mean over the same frames in the same method's run without the gap.
- `wrists_within_5mm_whole_3s`: both wrists stay within 5 mm of the same method's run without the gap at
  every frame k = 0..89 (the 3-s window), wrist positions only (no joint condition).

Verification: the rise is 0.0 / 0.2 / 0.3 mm (G-HERO / Pink / PyRoki), 0.0 / 0.2 / 1.3 mm on the 650
straight-arm trials; both wrists within 5 mm for the whole 3 s in 99.0 / 95.6 / 88.2 % of trials and
99.5 / 96.0 / 88.5 % with a straight arm — as in section S1.7 (fig. S1 values in `../figS1/`).

## D — smoothness
| File | Content |
|---|---|
| `fig4D_values.csv` | Mean and SD across robots of mean joint speed and arm / wrist jumps > 90° (per 1000 transitions) for G-HERO, Pink and PyRoki on human keypoints, for all 10 robots, without Alex, and Alex alone. |

The clip values are in `../table2/clip_metrics_hw.csv.gz`; recomputing the robot means from there gives
the values in this file.
