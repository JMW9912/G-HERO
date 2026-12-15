# Table S4

Same as Table 2 but with all joint limits relaxed to ±180° (speed limits off, 4 Hz input rotation filter,
304 clips, 10 robots; GMR 6 robots).

| File | Content |
|---|---|
| `clip_metrics_free.csv.gz` | One row per method × robot × clip, same columns as `../table2/clip_metrics_hw.csv.gz` (see that README). |
| `robot_clip_means_free.csv` | Per method × robot means over clips. |
| `tableS4_rows.csv` | Table cells (same columns as `../table2/table2_rows.csv`). |
| `differences_ci95_free.csv` | Baseline − G-HERO differences with 95 % bootstrap CIs (not printed in Table S4; provided for completeness). |

Recompute with `python ../table2/reproduce_tables.py free clip_metrics_free.csv.gz`.

## Verification
All G-HERO mean ± SD, baseline values, [k/n] and "ns" marks (PyRoki on arm jumps, SEW-Mimic on mean
joint speed) reproduce the manuscript table. Holm-adjusted clip-level P values agree within 0.6 %
(relative) for P > 1e-10; no significance decision changes.
