# G-HERO

G-HERO retargets human motion to humanoid robots with closed-form geometry. It needs no iterative
optimization and no per-robot training. Retargeting runs in two steps. **Step 1** turns the human
keypoints into target points at robot scale: the human skeleton is scaled to the robot, the waist is
corrected, and the elbow and wrist targets are anchored so the robot can reach them. **Step 2** solves the
joint angles from those points in closed form: waist, neck, shoulder and elbow by geometric inverse
kinematics, and the wrist by a closed-form orientation solver with joint-limit handling and branch
continuity. A robot is described by one YAML config file, so the same code serves all 20 robots below.

Paper: manuscript under review.

## Robots

| Robot | Config (`--config`) |
|---|---|
| Adam | `Adam_1006` |
| Agibot | `Agibot_1006` |
| Alex | `Alex_1006` |
| Avatar | `Avatar_cover_1006` |
| Berkeley | `Berkeley_1006` |
| G1 | `G1_1112` |
| GR3 | `Gr3_1006` |
| H1 | `H1_1006` |
| Hi | `Hi_1006` |
| iCub | `iCub_1006` |
| K1 | `K1_1006` |
| Kuavo | `Kuavo_1006` |
| OpenLoong | `Openloong_1006` |
| Poppy | `poppy_1006` |
| R1 | `R1_1006` |
| R1 Pro | `R1_pro_1006` |
| R2 | `R2_1006` |
| T1 | `T1_1006` |
| Tiangong | `Tienkung_1006` |
| TOCABI | `Tocabi_1006` |

The configs are in `config/robots/`. `--config` accepts the name, the file name, or a path.

## Install

```bash
conda create -n ghero python=3.9 && conda activate ghero && pip install -e .
```

For SMPL/WHAM input, install the optional dependencies as well:

```bash
pip install -e ".[smpl]"
```

## Quick start

Batch retargeting of the bundled CMU example clip to Poppy:

```bash
python scripts/retarget_clip.py --config poppy_1006 --source bvh --input examples/cmu_124_09.bvh --out out/
```

All 20 robots:

```bash
for r in Adam_1006 Agibot_1006 Alex_1006 Avatar_cover_1006 Berkeley_1006 G1_1112 Gr3_1006 H1_1006 Hi_1006 \
         iCub_1006 K1_1006 Kuavo_1006 Openloong_1006 poppy_1006 R1_1006 R1_pro_1006 R2_1006 T1_1006 \
         Tienkung_1006 Tocabi_1006; do
  python scripts/retarget_clip.py --config $r --source bvh --input examples/cmu_124_09.bvh --out out/
done
```

Online mode feeds the clip one frame at a time, as a live stream would, and reports per-frame latency
(`--realtime` paces playback at the clip frame rate; `--one-euro` adds a causal input filter):

```bash
python scripts/retarget_online.py --config poppy_1006 --source bvh --input examples/cmu_124_09.bvh --out out/ [--realtime]
```

The batch path smooths the input with a zero-phase Butterworth filter (turn it off with `--no-smooth`):
4 Hz on the keypoints and, by default, 4 Hz on the input rotations (hands, forearms, head, spine; each
filtered rotation matrix is re-orthonormalized). The rotation filter is set by `ee_ori_filter_hz` in
`config/human.yaml` (default `4.0`, as in the paper) or `--ee-ori-filter-hz HZ` (`0` turns it off).
The online path never applies these filters.

## Conditions

- Default, `config/control.yaml`: the main condition of the paper. Joint limits come from the robot config
  (taken from the URDF); velocity limits are off, except a 120°/s cap on the clavicle joint in Step 1, which
  only robots with a clavicle joint (Avatar, TOCABI) use.
- `--control config/control_free.yaml`: the relaxed condition of the paper's supplementary table S4. Every
  joint is limited to ±180°, all velocity limits are off, and a forward-direction gate on the Step 1
  clavicle correction is on (see the comments in the file).

`--limits hw|pm180` overrides only the joint-limit mode of the chosen control file.

## Inputs

| `--source` | Input |
|---|---|
| `bvh` | CMU-style BVH (the MotionBuilder-friendly CMU conversion; see `examples/`) |
| `lafan` | LAFAN1 BVH |
| `smpl_wham` | WHAM output `wham_output.pkl` (needs the SMPL model and `pip install -e ".[smpl]"`) |

Give the file with `--input FILE`. Without `--input`, the file is found from `--title` under a data root:

| Variable (or flag) | Used for | Path looked up |
|---|---|---|
| `G_HERO_DATA_ROOT` (`--data-root`) | `bvh`, `smpl_wham` | `{root}/MoCap/{title}.bvh`, `{root}/output/demo/{title}/wham_output.pkl` |
| `G_HERO_LAFAN_ROOT` (`--lafan-root`) | `lafan` | `{root}/{title}.bvh` |
| `G_HERO_SMPL_MODEL` (`--smpl-model`) | `smpl_wham` | SMPL model file; default `data/body_models/smpl/SMPL_NEUTRAL.pkl` |

## Outputs

Each output file is named

```
<MMDD_HHMM>_<config stem>_<title>_<subtitle>_<source>_<scale>_<kind>.<ext>
```

- `MMDD_HHMM` is the time of the run.
- `config stem` is the config file name without `.yaml` (for example `poppy_1006`).
- `title` is `--title`; if it is not given and `--input` is, the input file name without its extension
  (`cmu_124_09` for the example clip). For a WHAM file named `wham_output.pkl`, its folder name is used instead.
- `subtitle` is `--subtitle`, default `G_HERO`.
- `source` is `bvh`, `lafan` or `smpl_wham`; the online script appends `_online`.
- `scale` is `--scale`, default `Arm` (scale = robot arm length / human arm length; `Collar` also counts shoulder width).

The example run above writes, for instance, `…_poppy_1006_cmu_124_09_G_HERO_bvh_Arm_motor_degree.csv`.

`retarget_clip.py` writes these files by default (`--save` selects a subset):

| `<kind>` | Content |
|---|---|
| `Human_point.csv` | Human keypoints after Step 1 waist correction, scaled to the robot (m). Columns `joint{j}_X/Y/Z`. |
| `Robot_point.csv` | Step 1 robot target points (m). Columns `joint{j}_X/Y/Z`. |
| `motor_degree_raw.csv` | Step 2 joint angles before joint limits (deg). |
| `motor_degree_clamped.csv` | Joint angles after joint limits (deg). |
| `motor_degree.csv` | Final commanded joint angles, after joint and velocity limits (deg). |
| `time.csv` | Per-frame computation time of Step 1 and Step 2 (ms). |
| `failure.csv` | Frames where a solver reported a failure (`frame,side,kind,message`). |
| `ee_ori.csv` | Hand fingertip and palm direction vectors from forward kinematics of the final angles (right, then left hand). |
| `Human_point_raw.csv` | Scaled human keypoints before Step 1 waist correction, pelvis at the origin (m). |
| `Human_unit.csv` | Human keypoints as loaded by the input adapter, before scaling. Units: BVH file units for `bvh`; metres for `lafan` (converted from cm) and `smpl_wham`. |
| `meta.json` | Run metadata: robot, control file, joint-limit mode, scale factor, fps, frame count, source, title, end-effector definition. |
| `ee_target.npz` | Human hand orientation targets per frame (`(F,3,3)` arrays) and the robot end-effector rest directions. |

One more kind is written only when asked for (`--save …,robot_s2`):

| `<kind>` | Content |
|---|---|
| `Robot_point_s2.csv` | Step 2 input points (m), same columns as `Robot_point.csv`. They differ from `Robot_point.csv` only for robots with an offset elbow, where Step 2 uses a virtual wrist point; for other robots the file is skipped with a warning. |

`--save` rejects unknown kinds and lists the valid ones.

The joint-angle files have the columns `theta1 … thetaN, frame`; `thetaK` is the joint the config maps to
`thetaK` in its `theta_assignment`. The online script writes the first eight files of this table only.

## External downloads

- **SMPL** (only for `smpl_wham` input): register at https://smpl.is.tue.mpg.de and place the neutral model at
  `data/body_models/smpl/SMPL_NEUTRAL.pkl`, or point `G_HERO_SMPL_MODEL` to it.
- **URDFs** are not needed to run retargeting: the configs carry the kinematics. You need them only to
  visualize the robots. The `urdf_path` key in each config records where the config was generated from
  (`${G_HERO_URDF_ROOT}` stands for a local folder of URDFs); the code does not read it.

| Robot | Maker / institution | URDF source used |
|---|---|---|
| Adam | PNDbotics | official: https://github.com/pndbotics/pnd_models (`adam_lite/adam_lite.urdf`); copy used: GMR https://github.com/YanjieZe/GMR (`assets/pnd_adam_lite/`) |
| Agibot | AgiBot | GMR https://github.com/YanjieZe/GMR (`assets/agibot_a2/urdf/model_with_finger.urdf`); a file of the same name is in https://github.com/Link-U-OS/rl_deploy (`deploy/robot_descriptions_public/urdf/`). In the copy used, the three wrist joints of each arm (joint5–7) are fixed, so each arm has 4 DoF. |
| Alex | Boardwalk Robotics (co-developed with IHMC) | copy used: Gepetto example-robot-data https://github.com/Gepetto/example-robot-data (`robots/alex_description/urdf/alex_nub_hands.urdf`); original named in its README: https://github.com/boardwalkrobotics/alex-robot-models (not publicly reachable at the time of writing) |
| Avatar | Authors' laboratory | Authors' laboratory robot; URDF not public (config included) |
| Berkeley | UC Berkeley Hybrid Robotics | official: https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Assets ; copy used: GMR https://github.com/YanjieZe/GMR (`assets/berkeley_humanoid_lite/`) |
| G1 | Unitree Robotics | https://github.com/unitreerobotics/unitree_ros (`robots/g1_description/g1_29dof_rev_1_0.urdf`) |
| GR3 | Fourier | https://github.com/FFTAI/Wiki-GRx-Models (`GRX/GR3/gr3v2_1_1/basic_urdf/gr3v2_1_1_dummy_hand.urdf`) |
| H1 | Unitree Robotics | https://github.com/unitreerobotics/unitree_ros (`robots/h1_2_description/h1_2.urdf`, revision `18f4921`) |
| Hi | HighTorque Robotics | official: https://github.com/HighTorque-Robotics/HT_Robot_URDF (`hi_25dof/urdf/`); copy used: GMR https://github.com/YanjieZe/GMR (`assets/hightorque_hi/hi_25dof.urdf`) |
| iCub | Istituto Italiano di Tecnologia (IIT), robotology | https://github.com/robotology/icub-models (`iCub/robots/iCubDarmstadt01/model.urdf`, revision `5fe7e0e`) |
| K1 | Booster Robotics | official (similar model): https://github.com/BoosterRobotics/booster_assets (`robots/K1/K1_22dof.urdf`); copy used: GMR https://github.com/YanjieZe/GMR (`assets/booster_k1/K1_serial.urdf`) |
| Kuavo | Leju Robotics | official: https://gitee.com/leju-robot/kuavo-ros-opensource (`src/kuavo_assets/models/biped_s45/`); copy used: GMR https://github.com/YanjieZe/GMR (`assets/kuavo_s45/`) |
| OpenLoong | National and Local Co-built Humanoid Robotics Innovation Center (OpenLoong) | official: https://github.com/loongOpen/OpenLoong-Dyn-Control (`models/AzureLoong.urdf`); copy used: GMR https://github.com/YanjieZe/GMR (`assets/openloong/`) |
| Poppy | Poppy Project (Inria Flowers) | https://github.com/poppy-project/poppy-humanoid (`hardware/URDF/robots/Poppy_Humanoid.URDF`, revision `762e5a4`) |
| R1 | Unitree Robotics | https://github.com/unitreerobotics/unitree_ros (`robots/r1_description/R1.urdf`, revision `bbd833d`) |
| R1 Pro | Galaxea | official: https://github.com/OpenGalaxea/GalaxeaManipSim (`galaxea_sim/assets/r1_pro/meshes/r1_pro_with_gripper.urdf`); copy used: GMR https://github.com/YanjieZe/GMR (`assets/galaxea_r1pro/`) |
| R2 | NASA Johnson Space Center | copy used: https://github.com/gkjohnson/nasa-urdf-robots (`r2_description/robots/r2b.urdf`, URDF generated from xacro, revision `ecd0d24`); original: gitlab.com/nasa-jsc-robotics/r2_description (not publicly reachable at the time of writing) |
| T1 | Booster Robotics | https://github.com/BoosterRobotics/booster_gym (`resources/T1/T1_serial.urdf`) |
| Tiangong | Beijing Humanoid Robot Innovation Center (X-Humanoid) | https://github.com/Open-X-Humanoid/TienKung-Lab (`legged_lab/assets/tienkung2_lite/urdf/tienkung2_lite.urdf`) |
| TOCABI | Seoul National University DYROS Lab | https://github.com/saga0619/dyros_tocabi_v2 (`tocabi_description/robots/dyros_tocabi_0714.urdf`, revision `e48493b`); the same file is also in https://github.com/Hokyun-Lee/tocabi_description ; the config was built from a derived copy whose root link was moved 0.11 m forward to the waist/hip position; joints, axes and link lengths are unchanged. |

GMR = General Motion Retargeting (https://github.com/YanjieZe/GMR), which collects robot models from many
makers.

## Datasets

- **CMU** Graphics Lab Motion Capture Database: http://mocap.cs.cmu.edu. One clip is bundled in `examples/`
  (see `examples/NOTICE_CMU.md`).
- **LAFAN1**: https://github.com/ubisoft/ubisoft-laforge-animation-dataset (CC BY-NC-ND 4.0). Not bundled.
- **AMASS**: https://amass.is.tue.mpg.de. Its license does not allow redistribution; not bundled.

## Evaluation clips

`clips/evaluation_clips.csv` lists the 304 clips used for the quantitative results in the paper
(CMU 94, LAFAN1 20, AMASS 190; 2.8 h in total). Columns:

| Column | Meaning |
|---|---|
| `clip_id` | `<dataset>/<name>` identifier used in the paper's data |
| `dataset` | `cmu`, `lafan` or `amass` |
| `rel_path` | Path inside the original dataset: CMU BVH (cgspeed conversion) `<subject>/<subject>_<trial>.bvh`, LAFAN1 `<name>.bvh`, AMASS `<subset>/<subject>/<name>_poses.npz` |
| `duration_s` | Clip length in seconds |
| `src_fps` | Frame rate of the original file |

The clip files themselves are not distributed; obtain them from the dataset sites above. For the paper, every clip
was retargeted at 30 fps under the default condition (`config/control.yaml`, input rotation filter on). CMU and LAFAN1 BVH files were read directly with
`--source bvh` / `--source lafan`, keeping every k-th frame (k = `src_fps` / 30). AMASS clips were first converted
to the SMPL pose input read by `--source smpl_wham` (body joints only, hand joints set to zero, translation and
shape discarded, resampled to 30 fps by per-joint spherical interpolation); that converter is not part of this
repository.

## Paper data

`paper_data/` holds the data behind the paper's figures and tables (Fig. 2–5, Table 1, Table 2,
supplementary fig. S1 and supplementary tables S4–S6), one folder per item, at the per-clip or per-robot
level each figure or table is computed from. Each folder's README maps the files to panels or columns and
records how the values were checked against the paper. `paper_data/table2/reproduce_tables.py` recomputes
Table 2, table S4 and the upper block of table S5 from the clip-level metrics (needs pandas in addition to
the base dependencies).
Raw motion data, per-frame joint-angle exports, images and video are not included.

## Reproducibility

```bash
pip install -e ".[test]"
pytest tests
```

`tests/test_reference.py` retargets the example clip for all 20 robots in batch mode and compares the
first 300 frames of the joint angles with the stored reference `tests/reference/cmu_124_09_first300.npz`
(tolerance 1e-6 deg). The results are bit-identical in the authors' environment; the test allows 1e-6 deg
because the last bits can change with the BLAS and NumPy versions. See `VERIFICATION.md` for how this code was checked against the authors'
development code.

## Citation

```bibtex
@misc{jo2026ghero,
  title={G-HERO: Closed-form geometric retargeting of human motion to diverse humanoids},
  author={Jo, Minwoong and Bae, Joonbum},
  note={under review},
  year={2026}
}
```

## License

The code is released under the PolyForm Noncommercial License 1.0.0 (see `LICENSE`). It permits
noncommercial use only; for commercial use, contact the authors.

The example clip `examples/cmu_124_09.bvh` is not covered by this license. It comes from the CMU Graphics
Lab Motion Capture Database: "The data used in this project was obtained from mocap.cs.cmu.edu. The
database was created with funding from NSF EIA-0196217."
