"""YAML config loader. Three files: config/robots/<robot>.yaml (robot-specific) + config/control.yaml (shared tuning) + config/human.yaml (shared human mapping).
control.retarget and human.hand_axes are merged into robot_c so attribute access such as `getattr(robot_c, 'elbow_bend_min')` keeps working."""
from __future__ import annotations

import math
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
ROBOTS_DIR = CONFIG_DIR / "robots"
DEFAULT_CONTROL = CONFIG_DIR / "control.yaml"
DEFAULT_HUMAN = CONFIG_DIR / "human.yaml"

REQUIRED_ROBOT_KEYS = ("joint_index", "robot_points", "joint_type", "DoF",
                       "robot_waist_type", "theta_assignment", "joint_info", "arm_chain_config")
PER_ROBOT_TUNE_KEYS = ('wrist', 'waist_branch', 'arm_branch', 'arm_pole')   # retarget keys meant for per-robot tuning: merged per dict item, no warning
LIMIT_MODES = ("hw", "pm180")   # retarget.joint_limit_mode: hw = config limits, pm180 = ±180 on every joint (the "free" condition)
PER_ROBOT_SCALAR_KEYS = ('wrist_anchor_weight',)   # retarget scalar keys meant for per-robot tuning: robot value wins, no warning

# ── theta bookkeeping from the robot config ──────────────────────────────
def _build_thetas_info(robot_cfg: dict) -> dict:
    """
    Build thetas_info from theta_assignment + joint_info.

    If the config already has thetas_info (older format), return it as is.
    Otherwise join theta_assignment's {joint_name: 'theta1'} with
            joint_info's {joint_name: {dir, limit}}.
    """
    if 'thetas_info' in robot_cfg:
        return robot_cfg['thetas_info']

    assignment = robot_cfg.get('theta_assignment', {})
    joint_info = robot_cfg.get('joint_info', {})

    thetas_info = {}
    for group_joints in assignment.values():
        if not isinstance(group_joints, dict):
            continue
        for j_name, theta_key in group_joints.items():
            if not (isinstance(theta_key, str) and re.match(r'^theta\d+$', theta_key)):
                continue                          # skip joints without a theta number
            info = joint_info.get(j_name, {})
            thetas_info[f"{theta_key}_dir"]   = info.get('dir',   'p')
            thetas_info[f"{theta_key}_limit"] = info.get('limit', None)
            thetas_info[f"{theta_key}_offset"] = float(info.get('rest_offset', 0.0) or 0.0)
    return thetas_info


def _build_theta_groups(robot_cfg: dict) -> dict:
    """
    Build theta_groups from theta_assignment.

    If the config already has theta_groups (older format), return it as is.
    Otherwise collect, in order, only the joints that have a theta number in theta_assignment.
    """
    if 'theta_groups' in robot_cfg:
        return robot_cfg['theta_groups']

    assignment = robot_cfg.get('theta_assignment', {})
    theta_groups = {}
    for group_name, group_joints in assignment.items():
        if not isinstance(group_joints, dict):
            continue
        names, unfilled = [], []
        for j_name, v in group_joints.items():
            if isinstance(v, str) and re.match(r'^theta\d+$', v):
                names.append(v)
            else:
                unfilled.append(f"{j_name}: {v!r}")
        if unfilled:
            raise ValueError(
                f"[config theta_assignment] '{group_name}' group has joints without a theta number:"
                f"\n  " + "\n  ".join(unfilled) +
                f"\n→ in theta_assignment.{group_name} of the config file, fill these in "
                f"as 'theta1','theta2',....")
        if names:
            theta_groups[group_name] = names

    return theta_groups
# ────────────────────────────────────────────────────────────────────────


def resolve_robot_path(name_or_path, robots_dir: Path = ROBOTS_DIR) -> Path:
    """Resolve `--config`: path | file name | name (no extension) under config/robots/. None: only if there is exactly one yaml."""
    robots_dir = Path(robots_dir)
    if name_or_path is None:
        ymls = sorted(robots_dir.glob("*.yaml")) + sorted(robots_dir.glob("*.yml"))
        if len(ymls) == 1:
            return ymls[0]
        raise ValueError(f"{robots_dir}  contains {len(ymls)} robot yaml files; specify one with --config: "
                         + ", ".join(p.stem for p in ymls))
    p = Path(name_or_path)
    if p.is_file():
        return p
    for cand in (robots_dir / p.name, robots_dir / f"{p.name}.yaml"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"robot config not found: {name_or_path} (searched {robots_dir})")


def _load_yaml(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _name_list(v, key: str) -> list:
    """yaml name list: None -> [], a single string -> [string] (avoids list() splitting it into characters), list/tuple -> list, otherwise ValueError."""
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return list(v)
    raise ValueError(f"human.yaml {key}: must be a list of names, got {type(v).__name__}")


def _filter_hz(v, key: str):
    """Filter cutoff in Hz: None or 0 -> None (off), a positive number -> float, otherwise ValueError."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f"human.yaml {key}: must be a number ≥ 0 (0 or null = off), got {v!r}")
    return float(v) if v > 0 else None


def _human_namespace(h: dict) -> SimpleNamespace:
    smpl, bvh, lafan = (h.get("smpl") or {}), (h.get("bvh") or {}), (h.get("lafan") or {})
    return SimpleNamespace(
        smpl_joint_index=smpl.get("joint_index"), smpl_kinematic_chain=smpl.get("kinematic_chain"),
        bvh_joint_index=bvh.get("joint_index"), bvh_kinematic_chain=bvh.get("kinematic_chain"),
        lafan_joint_names=lafan.get("joint_names"), lafan_rest_axes=lafan.get("rest_axes"),
        human_hand_axes=h.get("hand_axes"),
        bvh_drop_first_frame=bool(h.get("bvh_drop_first_frame", False)),
        # pelvis-frame normalization (zero root rotation), list of joints whose rotation is zeroed (default empty), EE rotation joint table (h2r.human.bvh.prepare_frames, load_clip)
        bvh_root_rot_zero=bool(h.get("bvh_root_rot_zero", False)),
        bvh_zero_rot_joints=_name_list(h.get("bvh_zero_rot_joints"), "bvh_zero_rot_joints"),
        bvh_ee_joint=(dict(bvh["ee_joint"]) if bvh.get("ee_joint") else None),
        ee_ori_filter_hz=_filter_hz(h.get("ee_ori_filter_hz"), "ee_ori_filter_hz"))


def load_config(robot, control=None, human=None, *, limit_mode: str | None = None
                ) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    """return (main_c, human_c, robot_c). robot: name / file name / path (config/robots/). control/human: None -> default file.
    limit_mode: None -> control retarget.joint_limit_mode (default "hw"); "pm180" sets every joint limit to [-180, 180]."""
    robot_path = resolve_robot_path(robot)
    robot_raw = _load_yaml(robot_path)
    if "main" in robot_raw or "robot_config" in robot_raw or "human_config" in robot_raw:
        raise ValueError(f"{robot_path} is an old single-file config, which this release does not support. "
                         f"Pass a split robot config from config/robots/ with --config.")
    missing = [k for k in REQUIRED_ROBOT_KEYS if k not in robot_raw]
    if missing:
        raise ValueError(f"{robot_path}: robot config missing keys: {missing}")
    if "joint_limit_mode" in robot_raw:
        raise ValueError(f"{robot_path}: joint_limit_mode is a global control.yaml key (no per-robot override).")
    ctrl = _load_yaml(control or DEFAULT_CONTROL)
    hum = _load_yaml(human or DEFAULT_HUMAN)

    retarget = dict(ctrl.get("retarget") or {})
    merged = dict(retarget)
    for k, v in robot_raw.items():
        if k in PER_ROBOT_TUNE_KEYS and isinstance(v, dict) and isinstance(retarget.get(k), dict):
            merged[k] = {**retarget[k], **v}
            continue
        if k in retarget and retarget[k] != v and k not in PER_ROBOT_SCALAR_KEYS:
            warnings.warn(f"[config] '{k}' is in both control.yaml and {robot_path.name}; using the robot value.")
        merged[k] = v
    if "wrist_anchor_weight" in merged:                    # Step1 wrist anchor weight w ∈ [0, 1] (1 = absolute human wrist, 0 = shoulder-relative)
        w = merged["wrist_anchor_weight"]
        if w is None or not 0.0 <= float(w) <= 1.0:
            raise ValueError(f"{robot_path}: wrist_anchor_weight = {w!r} — must satisfy 0 ≤ w ≤ 1 (1 = absolute human wrist, 0 = shoulder-relative).")
        merged["wrist_anchor_weight"] = float(w)
    if "waist_pivot" in merged:                            # waist rotation center = intersection of waist joint axes (code frame relative to Pelvis, [m])
        if merged.get("robot_waist_type") == "0DoF":
            merged.pop("waist_pivot")                      # 0DoF has no waist rotation; ignore any value silently
        else:
            wp = merged["waist_pivot"]
            ok = (isinstance(wp, (list, tuple)) and len(wp) == 3
                  and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in wp))
            if not ok:
                raise ValueError(f"{robot_path}: waist_pivot = {wp!r} — must be a list of 3 floats [x, y, z]"
                                 f" (waist rotation center, code frame relative to Pelvis, [m]).")
            merged["waist_pivot"] = [float(v) for v in wp]
    if "waist_pivot_3d" in merged:                         # rotation center of the 5DoF 3D waist block (rest, code frame relative to Pelvis, [m])
        if merged.get("robot_waist_type") != "5DoF":
            merged.pop("waist_pivot_3d")                   # non-5DoF types have no separate 3D block; ignore any value silently (as waist_pivot does for 0DoF)
        else:
            wp3 = merged["waist_pivot_3d"]
            ok = (isinstance(wp3, (list, tuple)) and len(wp3) == 3
                  and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in wp3))
            if not ok:
                raise ValueError(f"{robot_path}: waist_pivot_3d = {wp3!r} — must be a list of 3 floats [x, y, z]"
                                 f" (5DoF 3D waist rotation center, code frame relative to Pelvis, [m]).")
            if "waist_pivot" not in merged:
                raise ValueError(f"{robot_path}: waist_pivot_3d requires waist_pivot (2D tilt rotation center)"
                                 f"; the 3D center rotates with the tilt about waist_pivot.")
            merged["waist_pivot_3d"] = [float(v) for v in wp3]
    _TORSO = ("Spine", "Neck", "Head")
    if "torso_points_source" in merged:                    # source of torso points; not read by Step1/Step2
        tps = merged["torso_points_source"]
        if not (isinstance(tps, dict) and all(k in _TORSO and v in ("urdf", "manual", "rule") for k, v in tps.items())):
            raise ValueError(f"{robot_path}: torso_points_source = {tps!r} — {{Spine|Neck|Head: urdf|manual|rule}} expected.")
    if "eval_exclude_points" in merged:                    # torso points excluded from evaluation
        ep = merged["eval_exclude_points"]
        if not (isinstance(ep, list) and all(x in _TORSO for x in ep)):
            raise ValueError(f"{robot_path}: eval_exclude_points = {ep!r} — items must come from {list(_TORSO)}.")
    if "eval_exclude_robot" in merged and not isinstance(merged["eval_exclude_robot"], bool):
        raise ValueError(f"{robot_path}: eval_exclude_robot = {merged['eval_exclude_robot']!r} — must be true/false.")
    if "pelvis_link" in merged:                            # pelvis link for reversed-waist URDFs (re-rooting reference)
        pl = merged["pelvis_link"]
        if not (isinstance(pl, str) and pl):
            raise ValueError(f"{robot_path}: pelvis_link = {pl!r} — must be a non-empty URDF link name.")
    if "arm_tilt" in merged:                               # rotation of the arm chain start frame (rotvec in degrees, code frame)
        at = merged["arm_tilt"]
        ok = isinstance(at, dict) and all(
            s in ("R_arm", "L_arm") and isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) for s, v in at.items())
        if not ok:
            raise ValueError(f"{robot_path}: arm_tilt = {at!r} — {{R_arm|L_arm: [rx, ry, rz] (°, rotvec)}} expected.")
        merged["arm_tilt"] = {s: [float(x) for x in v] for s, v in at.items()}
    if "forearm_rest_frame" in merged:                     # forearm rest frame B = URDF q=0 (2-axis pair rest child = parent)
        frf = merged["forearm_rest_frame"]
        if not (isinstance(frf, dict) and all(s in ("R_arm", "L_arm") and v == "q0" for s, v in frf.items())):
            raise ValueError(f"{robot_path}: forearm_rest_frame = {frf!r} — {{R_arm|L_arm: q0}} expected.")
    if "elbow_offset" in merged:                           # elbow dog-leg offset; read by Step1 only
        eo = merged["elbow_offset"]
        _num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)          # noqa: E731
        ok = isinstance(eo, dict) and bool(eo) and all(
            s in ("R", "L") and isinstance(v, dict) and set(v) == {"d", "m"} and _num(v["d"]) and abs(float(v["d"])) >= 1e-4
            and isinstance(v["m"], (list, tuple)) and len(v["m"]) == 3 and all(_num(x) for x in v["m"])
            and abs(math.sqrt(sum(float(x) * float(x) for x in v["m"])) - 1.0) <= 1e-3 for s, v in eo.items())
        if not ok:
            raise ValueError(f"{robot_path}: elbow_offset = {eo!r} — {{R|L: {{d: float (|d| ≥ 1e-4 m, 0 not allowed; remove the key to disable), "
                             f"m: [x, y, z] (unit vector, |‖m‖−1| ≤ 1e-3)}}}} expected.")
        merged["elbow_offset"] = {s: {"d": float(v["d"]), "m": [float(x) for x in v["m"]]} for s, v in eo.items()}
    mode = limit_mode if limit_mode is not None else merged.get("joint_limit_mode", "hw")
    if mode not in LIMIT_MODES:
        raise ValueError(f"joint_limit_mode = {mode!r} — must be one of {LIMIT_MODES}.")
    merged["joint_limit_mode"] = mode
    if mode == "pm180":                                    # before _build_thetas_info, so thetaN_limit also becomes ±180 (including null/continuous)
        ji = {j: dict(info or {}) for j, info in (merged.get("joint_info") or {}).items()}   # shallow copy; the source yaml dict is unchanged
        for info in ji.values():
            info["limit"] = [-180.0, 180.0]
        merged["joint_info"] = ji
    if hum.get("hand_axes") is not None and "human_hand_axes" not in merged:
        merged["human_hand_axes"] = hum["hand_axes"]
    merged["thetas_info"] = _build_thetas_info(merged)
    if mode == "pm180":                                    # also ±180 for configs with a precomputed thetas_info and joints missing from joint_info
        # ±180 applies to motor coordinates (command angles, after rest_offset). If rest_offset ≠ 0, the range in URDF joint angles is ±180 shifted by the offset.
        merged["thetas_info"] = {k: ([-180.0, 180.0] if k.endswith("_limit") else v)
                                 for k, v in merged["thetas_info"].items()}
        nz = sorted(k for k, v in merged["thetas_info"].items()
                    if k.endswith("_offset") and v is not None and float(v) != 0.0)
        if nz:                                             # warn once per call
            warnings.warn(f"[config] {robot_path.name}: joint_limit_mode=pm180: the ±180 limits are in motor coordinates, but these joints have rest_offset ≠ 0: {nz}")
    merged["theta_groups"] = _build_theta_groups(merged)

    rd = ctrl.get("run_defaults") or {}
    main_c = SimpleNamespace(title_default=rd.get("title", "example"),
                             sub_title=rd.get("subtitle", "G_HERO"),
                             scale_default=rd.get("scale", "Arm"))
    return main_c, _human_namespace(hum), SimpleNamespace(**merged)
