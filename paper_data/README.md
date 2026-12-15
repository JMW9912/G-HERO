# paper_data

Source data behind the figures and tables of the G-HERO paper. Each folder holds the values a figure
panel or table is drawn from (per clip or per robot), plus a README that maps each file to its panel or
column and records how the values were checked against the paper.

Common evaluation condition unless a README says otherwise: hardware joint limits on, joint speed limits
off, 4 Hz low-pass filter on the input rotations, 304 evaluation clips (`clips/evaluation_clips.csv`).
Robot names follow the paper (Tiangong = the TienKung URDF, TOCABI, OpenLoong, R1 Pro, ...).

| Folder | Paper item |
|---|---|
| `table1/` | Table 1 (full-pipeline time, 10 main-text robots) |
| `table2/` | Table 2 (retargeting quality and smoothness, 10 robots, five methods) |
| `tableS4/` | Table S4 (same measures with joint limits relaxed to ±180°) |
| `tableS5/` | Table S5 (pelvis-frame and extra smoothness measures, 95 % CIs of the differences) |
| `tableS6/` | Table S6 (full-pipeline time, 20 robots) |
| `fig2/` | Fig. 2 (hand pose vs posture) |
| `fig3/` | Fig. 3 (waist compensation, including the input ablation of panel E) |
| `fig4/` | Fig. 4 (solver time, resuming after input gaps, smoothness; post-gap wrist tracking of section S1.7) |
| `figS1/` | fig. S1 (Fig. 4A to C repeated with FK targets from G-HERO's hardware-limited joint angles) |
| `fig5/` | Fig. 5 (real-robot teleoperation, numeric logs only) |
| `S2_operation_counts/` | Section S2 (trigonometric and square-root calls per arm solve, G-HERO vs IK-Geo) |

Method names: `G-HERO` (ours), `Pink_human_kp` / `PyRoki_human_kp` (numerical IK on the scaled human
keypoints), `GMR`, `SEW-Mimic` (torso-cancelled input, evaluated against the original human input).
Main-text robots (10): H1, G1, Alex, GR3, iCub, Kuavo, Adam, Hi, Avatar, Poppy. GMR supports six of them
(H1, GR3, Kuavo, Adam, Hi, G1); GMR comparisons use only those six.

Not included: raw motion-capture data (CMU, AMASS, LAFAN1 are available from their own sources under
their own licences; `clips/evaluation_clips.csv` lists clip ids and durations only), per-frame joint-angle
exports, rendered images, photos and video. Table S7 (URDF sources) is the robot table in the repository
README.

Statistics used throughout: a clip value is averaged over frames (and over left/right where relevant); a
robot value is the mean over the 304 clips; a method value is the mean over robots (SD across robots,
ddof 1). Clip-level tests average each clip over the robots both methods have and use a two-sided Wilcoxon
signed-rank test (n = 304) with Holm correction over a family of 16 measures per baseline.
