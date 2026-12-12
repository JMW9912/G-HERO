# Table 1 (and Table S5)

Full-pipeline time (Step 1 + Step 2) of G-HERO, single CPU thread, hardware limits on, 304 clips
(302,285 frames per robot).

| File | Content |
|---|---|
| `table1_per_robot.csv` | Table 1 rows for the 10 main-text robots: `online_ms_per_frame` (Online column), `batch_ms_per_frame` (Batch column), `conversion_304_clips_s` (time to convert all 304 clips in batch mode), plus arm and waist DoFs as printed. |
| `full_pipeline_timing_per_clip.csv` | Per robot × clip (20 robots, 6,080 rows): `frames`, `step1_ms_sum` and `step2_ms_sum` (sum over frames of the online per-frame times), `batch_total_ms_per_frame` (batch run time divided by frames). `main_text` marks the 10 Table 1 robots. |

Definitions: online = (Σ step1_ms + Σ step2_ms) / Σ frames; batch = frame-weighted mean of
`batch_total_ms_per_frame`; conversion = batch × Σ frames / 1000 s. Means ± SD (ddof 1) across robots.

## Verification
Recomputed from the per-clip file: every robot value agrees with Table 1 / Table S5 at the printed
precision; 10 robots 0.441 ± 0.118 ms / 0.0238 ± 0.0143 ms / 7.2 ± 4.3 s; 20 robots 0.389 ± 0.141 ms /
0.0209 ± 0.0145 ms / 6.3 ± 4.4 s, total 126.4 s over 6,045,700 frames — all as in the paper.
