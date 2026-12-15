# Fig. 3 — waist compensation

Panels B–D compare two G-HERO variants: `with_waist_compensation` (G-HERO) and
`without_waist_compensation` (wrist targets follow the human wrists directly). Panel E gives Pink and
PyRoki three different inputs. Condition: hardware limits on, speed limits off, 4 Hz filter, 304 clips,
10 main-text robots. Robot points by forward kinematics of the commanded angles. Arm direction error =
angle between robot and human upper-arm (forearm) direction, each in its own chest frame; "mean" = average
of upper arm and forearm. Torso orientation error = angle between the robot and human chest frames.

| File | Panel | Content |
|---|---|---|
| `fig3B_H1_timeseries.csv` | B | H1, clip `amass/Transitions_mocap/mazen_c3d/devishdance_kick`, left arm, 248 frames: torso orientation error and upper-arm / forearm / mean arm direction error per frame for both variants. Frame 118 is the frame shown in panel A. |
| `fig3C_per_robot.csv` | C | Per robot × variant × segment (`upper`, `fore`, `mean`): `err_deg` = mean arm direction error over all arm-frames (the dashed lines use `mean`), `fail45_pct` = % arm-frames > 45°; `err_*`, `fail_*`, `share_*` = the same within torso-error bins < 10°, 10–45°, ≥ 45° (the bars; `share` = % of arm-frames in the bin). |
| `fig3C_clip_torso_bin_sums.csv.gz` | C | Per robot × clip × variant × torso-error bin (5 bins): number of arm-frames and sums / > 45° counts of the arm direction errors, from which `fig3C_per_robot.csv` is aggregated (sum of errors / arm-frames; the three plotted bins merge 10–20, 20–30, 30–45). `sum_arm_err_max_deg`/`n_arm_max_gt45` use the larger of the two segment errors (not plotted). |
| `fig3D_per_robot.csv` | D | Per robot with its waist DoFs: torso orientation RMSE (deg), mean wrist deviation from its own target without and with waist compensation (mm, robot scale; without = from the human-wrist target, with = from the Step 1 target). |
| `fig3D_per_clip.csv` | D | Per robot × clip: sum of squared torso error (deg²) and frame count (RMSE = sqrt(Σ/n) pooled over clips), and the clip mean wrist deviations. |
| `fig3E_ablation_per_clip.csv.gz` | E | Per method (Pink, PyRoki) × input condition × robot × clip: chest-frame hand-body error and inter-hand vector error (mm, robot scale; definitions as in `../table2/README.md`). Condition 1 = scaled human keypoints (the `*_human_kp` runs of Table 2), 2 = Step 1 keypoints without waist compensation, 3 = Step 1 keypoints with waist compensation. Both solvers with hardware joint limits on. |
| `fig3E_ablation_per_robot.csv` | E | Robot means over the 304 clips of the file above (the dots; the bars are the mean over robots, error bars the SD across robots). |

Not included: panel A (rendered robot images).

## Verification
Recomputed from the per-clip files:
- C: without 18.045 ± 5.033°, with 11.431 ± 3.751° (paper: 18.0 ± 5.0°, 11.4 ± 3.8°); mean error per bin
  without 11.83 / 20.26 / 44.26°, with 10.32 / 12.85 / 12.60°; ≥ 45° bin = 5.81 % of arm-frames (paper:
  44.3° vs 12.6°, 5.8 %).
- B: frame 118 torso error 62.41°, arm error 73.66° without and 7.55° with compensation (paper: 62.4°,
  73.7°, 7.6°).
- D: per-robot torso RMSE and wrist deviations agree with the figure values to < 5e-4 (figure file
  rounding); Kuavo 28.9°, Poppy 0.1°; waist compensation lowers the wrist deviation on 8 of 10 robots.
- E: per-robot means agree with the values the figure was drawn from to < 5e-4 mm (rounding). Means over
  robots, conditions 1 / 2 / 3: hand-body Pink 84.6 / 77.6 / 45.4, PyRoki 85.1 / 78.1 / 46.1 mm; inter-hand
  Pink 82.7 / 63.3 / 34.4, PyRoki 83.0 / 64.5 / 35.7 mm. Condition 3 lower than condition 1 on 10 / 10
  robots (hand-body) and 9 / 10 (inter-hand); share of the 1 → 3 reduction from waist compensation
  (m2 − m3) / (m1 − m3) = 0.82 / 0.82 (hand-body) and 0.60 / 0.61 (inter-hand) — as in the paper.
