# Table 2

Condition: hardware joint limits on, speed limits off, 4 Hz input rotation filter, 304 clips, 10 main-text
robots (GMR: 6 robots).

| File | Content |
|---|---|
| `clip_metrics_hw.csv.gz` | One row per method × robot × clip (13,984 rows). All measures of Table 2 and the upper block of Table S4, plus the other members of the 16-measure test family. |
| `robot_clip_means_hw.csv` | Per method × robot means over clips (the robot values the table averages). |
| `table2_rows.csv` | The table cells, recomputed: `ghero_mean` ± `ghero_sd_over_robots` (G-HERO column), `baseline_mean` (baseline column), `ghero_lower_n_robots`/`n_robots` (the [k/n]), `ghero_mean_same_robots` (G-HERO over the robots the baseline has; the GMR parenthetical value), clip-level `p_clip` and Holm-adjusted `p_clip_holm`; `ns_clip_holm` = the "ns" mark. `p_robot_holm` = robot-level Wilcoxon (not printed in the table). |
| `reproduce_tables.py` | Recomputes the table from `clip_metrics_*.csv.gz` (`python reproduce_tables.py hw`). Needs numpy, pandas, scipy. |

Columns of `clip_metrics_*` (Table 2 row in brackets):
- `wrist_pos_err_human_scale_mm` [Wrist position error] distance between the scaled human wrist and the robot wrist in the pelvis frame, divided by the scale s (human scale). `wrist_pos_err_robot_scale_mm` = same at robot scale (family member only).
- `pa_mpjpe_all_human_scale_mm` [PA-MPJPE] over the 11 upper-body points after similarity Procrustes alignment, human scale.
- `inter_hand_vec_err_chest_mm` [Inter-hand vector] / `_pelvis_mm` (Table S4): wrist-to-wrist vector in the chest (pelvis) frame, normalised by arm length, compared at robot scale.
- `inter_hand_dist_err_mm` [Inter-hand distance].
- `hand_body_err_chest_mm` [Hand-body] / `_pelvis_mm` (Table S4): shoulder-midpoint-to-wrist vectors.
- `rel_hand_ori_err_deg` [Relative hand orientation].
- `mean_joint_speed_deg_s` [Mean joint speed] over commanded arm and waist joints at 30 fps (head excluded). `p95_joint_speed_deg_s` is not used in the paper.
- `near_sing_arm_speed_mean_deg_s` (Table S4): mean arm joint speed in near-singularity frames (defined from the human input); `_p95` not used.
- `jumps_gt20_per_1000` (Table S4), `jumps_gt90_arm_per_1000` [Arm jumps > 90°], `jumps_gt90_wrist_per_1000` [Wrist jumps > 90°]: transitions whose largest joint step exceeds the threshold, per 1000 transitions. `jumps_gt90_all_per_1000` and `jumps_gt20_and_gt3x_human_per_1000` (step > 20° and > 3 × the largest human segment rotation in that transition) are family members only.
- NaN = measure not defined (e.g. wrist jumps on a robot without wrist joints).

## Verification
`reproduce_tables.py` was run on the staged file and compared with the paper's table and with the
original analysis output:
- Every mean, G-HERO SD, [k/n] and GMR parenthetical value agrees with the manuscript table to the printed
  precision (relative difference to the analysis output < 1e-15).
- Holm-adjusted clip-level P values: identical for every P > 1e-10; the "ns" marks (Pink/PyRoki on
  PA-MPJPE, Pink on wrist jumps, SEW-Mimic on mean joint speed) are reproduced. Extremely small P values
  (< 1e-10) differ in later digits because of summation order and tie handling; no decision changes.
