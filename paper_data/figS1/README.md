# fig. S1 — Fig. 4A to C with FK targets from hardware-limited joint angles

Same experiments, files and column layout as `../fig4/` panels A–C (see that README for the definitions),
but the FK targets are the forward kinematics of G-HERO's joint angles computed with hardware joint limits
on, so an exact solution within the limits exists in every frame. G-HERO's Step 2, Pink and PyRoki track
the same targets. 10 main-text robots, hardware joint limits on.

| File | Panel | Content |
|---|---|---|
| `figS1A_online_clip_totals.csv` | A | Per robot × solver × clip: frames and summed online frame time (ms), with the PyRoki reached / not-reached split. |
| `figS1A_online_frame_time_quantiles.csv` | A | Per robot × solver: 201 quantiles of the per-frame online time. |
| `figS1AB_clip_timing.csv` | A, B | Per robot × solver × mode × clip: ms per frame and frame-time CV (`online`, `batch_cpu`, `batch_gpu`). |
| `figS1B_frame_time_trace_H1.csv` | B | H1, clip `lafan/push1_subject2`, frames 2560–2859, per-frame time of each solver. |
| `figS1C_gap_trials.csv.gz` | C | One row per gap trial (73,800 rows including the gap-0 reference rows), same columns as `../fig4/fig4C_gap_trials.csv.gz`. |
| `figS1C_immediate_return_by_gap.csv` | C | Immediate-return rate by method and gap (mean and SD across robots, pooled, not returned). |
| `figS1C_immediate_return_by_robot.csv` | C | Immediate-return rate over all gaps per method × robot. |
| `figS1C_example_H1_left_shoulder_pitch.csv` | C | Example trace: H1, clip `lafan/dance1_subject3`, trial 37, 2 s gap, left shoulder pitch (same trial as in Fig. 4C). |
| `figS1C_post_gap_wrist_trials.csv.gz` | C (S1.7) | Wrist tracking after each gap > 0 (72,000 rows), same columns and definitions as `../fig4/fig4C_post_gap_wrist_trials.csv.gz`. |
| `figS1C_post_gap_wrist_summary.csv` | C (S1.7) | Pooled summary, as `../fig4/fig4C_post_gap_wrist_summary.csv`. |

The PyRoki GPU batch rows are the same measurement as in `../fig4/` (the GPU batch time was measured once).

## Verification
Recomputed from these files: online G-HERO 0.242 ± 0.060 ms, Pink 0.654 ± 0.053 ms, PyRoki 6.059 ± 1.917 ms
(PyRoki 4.187 ms on reached frames, 18.222 ms on others); batch G-HERO CPU 0.0133 ± 0.0042 ms, PyRoki GPU
0.4504 ± 0.1764 ms; frame-time CV 0.033 / 0.160 / 0.937 — equal to the figure values. Gap trials:
immediate return over all gaps G-HERO 98.4 ± 3.1 %, Pink 93.7 ± 9.2 %, PyRoki 87.8 ± 16.3 %; after 2-s gaps
96.9 / 91.9 / 85.6 %; not returned 38 (Alex 30, iCub 8) / 249 / 1,454; G-HERO higher than Pink and PyRoki
on 9 of 10 robots, on iCub 92.1 % vs 98.4 % and 99.7 %; straight-arm resumes 650, immediate return 98.8 / 93.1 /
82.6 % — as in the paper.
Post-gap wrist tracking: both wrists within 5 mm of the gap-free run for the whole 3 s in 99.4 / 97.2 /
96.7 % of trials (G-HERO / Pink / PyRoki) — as in section S1.7.
