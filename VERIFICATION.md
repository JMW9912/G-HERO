# Verification

This repository is a cleaned copy of the retargeting code in the authors' internal development repository
at revision `cbada80`. The copy contains the retargeting core, the two command-line entry points and the
configs of the 20 robots of the paper, with comments and messages translated to English. This file records the check that the copy
computes the same numbers as the source.

## Condition

- Control: the free condition (velocity limits off, every joint limited to ±180°), which is
  `config/control.yaml` here and the equivalent free control file in the source.
- Input: the full example clip `examples/cmu_124_09.bvh` (CMU subject 124, trial 09; 2464 frames at 120 fps).
- Robots: all 20 configs in `config/robots/`.
- Modes: batch (`Retargeter.run_clip`, with input smoothing) and online (`Retargeter.step` frame by
  frame, without smoothing, as in `scripts/retarget_online.py`).
- Threads: `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to 1.
- Environment: Python 3.9.15, NumPy 1.22.3, SciPy 1.11.2, PyYAML 6.0.2, Linux x86-64.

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

534 of 534 arrays bit-identical, in 40 files (20 robots × batch and online). No files missing.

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
| Gr3_1006_batch.npz | yes | 0 |
| Gr3_1006_online.npz | yes | 0 |
| H1_1006_batch.npz | yes | 0 |
| H1_1006_online.npz | yes | 0 |
| H2_1006_batch.npz | yes | 0 |
| H2_1006_online.npz | yes | 0 |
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

## Reference test

`tests/reference/cmu_124_09_first300.npz` holds the first 300 frames of `thetas` and `thetas_raw` from the
batch run above, for all 20 robots. `tests/test_reference.py` recomputes them and requires agreement
within 1e-6 deg. A deliberately perturbed reference (one angle changed by 1e-3 deg) makes the test fail.

| Environment | `pytest tests` | Agreement with the reference |
|---|---|---|
| Python 3.9.15, NumPy 1.22.3, SciPy 1.11.2 (the environment above) | 20 passed | bit-identical (40 of 40 arrays; the full-clip batch arrays also bit-identical) |
| Fresh environment from `pip install -e ".[test]"`: Python 3.9.23, NumPy 2.0.2, SciPy 1.13.1, PyYAML 6.0.3 | 20 passed | not bit-identical; largest difference 5.4e-10 deg in joint angles and 7e-13 m in points over the full clip |

Differences of this size come from floating-point rounding in different NumPy/BLAS builds. They are far
below the test tolerance and have no visible effect on the motion.
