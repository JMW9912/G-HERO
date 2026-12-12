# Verification

This repository is a cleaned copy of the retargeting code in the authors' internal development repository.
It contains the retargeting core, the two command-line entry points and the configs of the 20 robots of the
paper, with comments and messages translated to English. One feature was added in this copy: the input
rotation filter (`ee_ori_filter_hz` in `config/human.yaml`, `--ee-ori-filter-hz`). For the paper it was
applied by a wrapper around the development code; here it is part of the input adapters. This file records
the check that the copy computes the same numbers as the source and as the paper's runs.

## Condition

- Input: the full example clip `examples/cmu_124_09.bvh` (CMU subject 124, trial 09; 2464 frames at 120 fps).
- Robots: all 20 configs in `config/robots/`.
- Modes: batch (`Retargeter.run_clip`, with input smoothing) and online (`Retargeter.step` frame by
  frame, without smoothing, as in `scripts/retarget_online.py`).
- Threads: `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to 1.
- Environment: Python 3.9.15, NumPy 1.22.3, SciPy 1.11.2, PyYAML 6.0.2, Linux x86-64.

Three comparisons were run, each source run against this copy:

| | Source | This copy |
|---|---|---|
| (a) paper main condition | hardware-limit control file with collar cap + rotation-filter wrapper at 4 Hz | defaults (`config/control.yaml`, filter 4 Hz) |
| (b) relaxed condition | ±180° control file + rotation-filter wrapper at 4 Hz | `--control config/control_free.yaml` (filter 4 Hz) |
| (c) filter off | hardware-limit control file with collar cap, no wrapper | defaults with `--ee-ori-filter-hz 0` |

## Method

Both trees were run in-process on the same input, through the same entry points the scripts use
(argument parsing, config loading, clip loading, `Retargeter`). For each robot and mode, the raw result
arrays were saved: joint angles before limits, after joint limits and final (`thetas_raw`,
`thetas_clamped`, `thetas`), Step 1 robot points, scaled human points, waist rotation, Step 2 input
points (offset-elbow robots only), clamp and velocity-limit masks, hand fingertip and palm vectors, and
the failure count. Each array of the copy was compared with the source's array using
`numpy.array_equal` (NaN treated as equal). The pass condition allowed at most 1e-9 deg for angles and
1e-12 for other arrays, but every array was in fact bit-identical.

## Result

(a), (b) and (c): 534 of 534 arrays bit-identical in each, in 40 files (20 robots × batch and online).
No files missing. The rotation filter changes the batch results of all 20 robots and none of the online
results, as intended. Per-file result of (a):

| file | bit-identical | max abs diff |
|---|---|---|
| Adam_1006_batch.npz | yes | 0 |
| Adam_1006_online.npz | yes | 0 |
| Agibot_1006_batch.npz | yes | 0 |
| Agibot_1006_online.npz | yes | 0 |
| Alex_1006_batch.npz | yes | 0 |
| Alex_1006_online.npz | yes | 0 |
| Avatar_cover_1006_batch.npz | yes | 0 |
| Avatar_cover_1006_online.npz | yes | 0 |
| Berkeley_1006_batch.npz | yes | 0 |
| Berkeley_1006_online.npz | yes | 0 |
| G1_1112_batch.npz | yes | 0 |
| G1_1112_online.npz | yes | 0 |
| Gr3_1006_batch.npz | yes | 0 |
| Gr3_1006_online.npz | yes | 0 |
| H1_1006_batch.npz | yes | 0 |
| H1_1006_online.npz | yes | 0 |
| Hi_1006_batch.npz | yes | 0 |
| Hi_1006_online.npz | yes | 0 |
| K1_1006_batch.npz | yes | 0 |
| K1_1006_online.npz | yes | 0 |
| Kuavo_1006_batch.npz | yes | 0 |
| Kuavo_1006_online.npz | yes | 0 |
| Openloong_1006_batch.npz | yes | 0 |
| Openloong_1006_online.npz | yes | 0 |
| R1_1006_batch.npz | yes | 0 |
| R1_1006_online.npz | yes | 0 |
| R1_pro_1006_batch.npz | yes | 0 |
| R1_pro_1006_online.npz | yes | 0 |
| R2_1006_batch.npz | yes | 0 |
| R2_1006_online.npz | yes | 0 |
| T1_1006_batch.npz | yes | 0 |
| T1_1006_online.npz | yes | 0 |
| Tienkung_1006_batch.npz | yes | 0 |
| Tienkung_1006_online.npz | yes | 0 |
| Tocabi_1006_batch.npz | yes | 0 |
| Tocabi_1006_online.npz | yes | 0 |
| iCub_1006_batch.npz | yes | 0 |
| iCub_1006_online.npz | yes | 0 |
| poppy_1006_batch.npz | yes | 0 |
| poppy_1006_online.npz | yes | 0 |

In addition, one clip of the evaluation set (CMU 02_05, H1, batch, default condition, every 4th frame of
the 120 fps clip) was compared with the paper's stored result for that clip: joint angles before limits,
after limits and final, Step 1 robot points and the scale factor were bit-identical over all 464 frames.

## Reference test

`tests/reference/cmu_124_09_first300.npz` holds the first 300 frames of `thetas` and `thetas_raw` from the
batch run of (a), for all 20 robots. `tests/test_reference.py` recomputes them and requires agreement
within 1e-6 deg; in the environment above, `pytest tests` gives 21 passed (20 robots and a check that all
20 configs are covered). The fresh-environment check was done for an
earlier release of this code (`pip install -e ".[test]"`, NumPy 2.0.2, SciPy 1.13.1): results were not
bit-identical but differed by at most 5.4e-10 deg in joint angles, far below the test tolerance; differences of this size come from
floating-point rounding in different NumPy/BLAS builds.
