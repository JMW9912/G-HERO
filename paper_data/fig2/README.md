# Fig. 2 — hand pose versus posture

Condition: hardware limits on, speed limits off, 4 Hz input rotation filter, 304 clips, 10 main-text robots.

| File | Panel | Content |
|---|---|---|
| `fig2A_robot_elbow_wrist_trajectories.csv` | A | Robot elbow and wrist positions (m) for the example window: clip `lafan/fightAndSports1_subject1`, frames 495–554 (snapshot frame 524). H1: G-HERO, GMR, SEW-Mimic; Avatar: G-HERO. Pelvis-origin frame, y up (x, y, z as plotted). |
| `fig2B_pa_mpjpe_vs_hand_body_chest.csv` | B | Per method × robot: x = `pa_mpjpe_all_human_scale_mm`, y = `hand_body_err_chest_mm` (robot means over 304 clips); `mean_over_robots` rows = the large markers, with SD across robots. |
| `fig2C_inter_hand_vector_chest.csv` | C | Per method × robot: inter-hand vector error in the chest frame (mm, robot mean over clips) and SD over clips; `mean_over_robots` (10 robots) and `mean_over_GMR_robots_6` rows = the bars with SD across robots. |
| `fig2C_tests.csv` | C | G-HERO vs each baseline: robots where G-HERO is lower, Holm-adjusted clip-level and robot-level Wilcoxon P (same tests as Table 2). |

Not included: the human reference keypoints drawn in panel A (they are derived from LAFAN1 motion
capture, which is not redistributed here), and the rendered robot images.

## Verification
- B and C per-robot values were recomputed from `../table2/clip_metrics_hw.csv.gz`: max difference 5e-5 mm
  (the figure files are rounded to 4 decimals). Method means equal Table 2 (e.g. hand-body: G-HERO 41.64,
  Pink 84.61, PyRoki 85.14, GMR 117.57, SEW-Mimic 77.47 mm; inter-hand vector: G-HERO 20.43 ± 12.40 mm).
- A: values are the robot keypoints read by the plotting script for the panel.
