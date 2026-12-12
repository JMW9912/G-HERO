# Fig. 4 — solver time, resuming after input gaps, smoothness

Methods: `G-HERO`, `Pink`, `PyRoki_CPU` (online), `PyRoki_GPU` (batch). Robots: 10 main-text robots.

## A, B — solver time (Step 2 only)
Single CPU thread, hardware limits on, 20 clips stratified by dataset (44,590 frames per robot), each run 3
times. Frame time = median of the 3 repeats per frame, the first 10 frames of each clip dropped. Robot
value = total time / frames over the 20 clips.

| File | Content |
|---|---|
| `fig4A_online_clip_totals.csv` | Per robot × solver × clip: frames and summed frame time (ms) after the rule above. For PyRoki also split by frames where PyRoki reached the target (error < 0.01 mm, `*_pyroki_matched`) and frames where it did not (`*_unmatched`). |
| `fig4A_online_frame_time_quantiles.csv` | Per robot × solver: 201 quantiles (0 to 1) of the per-frame time (the distributions drawn in panel A). |
| `fig4AB_clip_timing.csv` | Per robot × solver × mode × clip: ms per frame and frame-time coefficient of variation; modes `online`, `batch_cpu` (G-HERO), `batch_gpu` (PyRoki). |
| `fig4B_frame_time_trace_H1.csv` | Panel B trace: H1, clip `lafan/push1_subject2`, frames 2200–2499, per-frame time of each solver. |

Verification (recomputed from these files): online mean ± SD over robots G-HERO 0.245 ± 0.062 ms, Pink
0.643 ± 0.052 ms, PyRoki 9.302 ± 6.212 ms; PyRoki 4.227 ms on reached frames and 18.818 ms on others;
batch (frame-weighted) G-HERO CPU 0.0134 ± 0.0043 ms, PyRoki GPU 0.4504 ± 0.1764 ms — equal to the figure
values.

## C — resuming after an input gap
60 clips (≥ 12 s), gaps of 0.1, 0.25, 0.5, 1 and 2 s at 8 positions per clip, no speed limits. Immediate
return = output stays within 5° and 5 mm of the same method's no-gap output for the 3 s after the gap; not
returned = still different at the end of those 3 s.

| File | Content |
|---|---|
| `fig4C_gap_trials.csv.gz` | One row per trial (73,800 rows, including the gap-0 reference rows): method, robot, clip, gap length, `immediate_return`, `return_delay_ms`, `not_returned_within_3s`, joint with the largest difference after resuming. |
| `fig4C_immediate_return_by_gap.csv` | Immediate-return rate by method and gap: mean and SD across robots (bars), pooled rate, count not returned. |
| `fig4C_immediate_return_by_robot.csv` | Immediate-return rate over all gaps per method × robot. |
| `fig4C_example_H1_left_shoulder_yaw.csv` | Example trace: H1, clip `cmu/29_05`, trial 18, 2 s gap, left shoulder yaw angle with and without the gap for each method. |

Verification: 24,000 trials per method; immediate return over all gaps G-HERO 95.6 ± 4.8 %, PyRoki 75.8 ±
22.8 %; after 2-s gaps 92.7 / 87.5 / 73.5 %; not returned 60 / 285 / 1,680; G-HERO trials without an
immediate return 1,059; H1 2-s gap: G-HERO alone returned in 8 of 480, reverse 13 — as in the paper.
Pink over all gaps is 90.1 % here and in the text (one intermediate summary file showed 90.2 %).

## D — smoothness
| File | Content |
|---|---|
| `fig4D_values.csv` | Mean and SD across robots of mean joint speed and arm / wrist jumps > 90° (per 1000 transitions) for G-HERO, Pink and PyRoki on human keypoints, for all 10 robots, without Alex, and Alex alone. |

The clip values are in `../table2/clip_metrics_hw.csv.gz`; recomputing the robot means from there gives
the values in this file.
