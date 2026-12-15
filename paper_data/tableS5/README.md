# Table S5

Condition as Table 2 (hardware limits on). Clip data: `../table2/clip_metrics_hw.csv.gz`.

| File | Content |
|---|---|
| `tableS5_upper_rows.csv` | Upper block: inter-hand vector and hand-body errors in the pelvis frame, near-singularity arm speed, jumps > 20°. Same columns as `../table2/table2_rows.csv`. |
| `tableS5_differences_ci95.csv` | Lower block: for every measure of Table 2 and the upper block, `diff_baseline_minus_ghero` = baseline − G-HERO over the robots both methods have, with a 95 % percentile bootstrap CI (`ci95_lo`, `ci95_hi`). |

Bootstrap: B = 10,000 resamples of the 304 clips (multinomial weights over the clips sorted by id, the
same weights for all robots of a resample), random seed 20261210; the robot value in each resample is the
weighted clip mean, and the difference is the mean over robots.

## Verification
Upper block reproduced with `../table2/reproduce_tables.py` (same agreement as Table 2). The CI bounds
were recomputed from the staged clip data with the procedure above; maximum difference to the analysis
output 6e-14.
