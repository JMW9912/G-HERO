"""Shared entry-point helpers — arguments, config, input path resolution, clip loading."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from h2r.config import load_config, resolve_robot_path        # noqa: E402
from h2r.paths import smpl_pkl_path, bvh_path, lafan_bvh_path        # noqa: E402

SOURCES = ("smpl_wham", "bvh", "lafan")


def add_common_args(p):
    p.add_argument("--config", default=None,
                   help="robot config: name (poppy_1006) | file name | path. Searched under config/robots/. "
                        "If the path is an existing file (relative to cwd), it is used directly")
    p.add_argument("--control", default=None, help="control yaml path (default config/control.yaml = paper main condition: joint limits from the robot config, no velocity limits except the collar cap; config/control_free.yaml = free condition: no velocity limits, all joints limited to ±180°)")
    p.add_argument("--human", default=None, help="human.yaml path (default config/human.yaml)")
    p.add_argument("--limits", default=None, choices=("hw", "pm180"),
                   help="joint limit mode override (default: joint_limit_mode in the control file)")
    p.add_argument("--input", default=None, help="input file. If omitted, inferred from --title")
    p.add_argument("--source", choices=SOURCES, required=True)
    p.add_argument("--title", default=None); p.add_argument("--subtitle", default=None)
    p.add_argument("--scale", default=None, choices=("Arm", "Collar"))
    p.add_argument("--out", default=".", help="output folder")
    p.add_argument("--no-smooth", action="store_true", help="disable the batch Butterworth smoothing (retarget_clip only; the online path never smooths)")
    p.add_argument("--data-root", default=None,
                   help="input data root (default: env var G_HERO_DATA_ROOT; otherwise --input is required). "
                        "smpl: {root}/output/demo/{title}/wham_output.pkl, bvh: {root}/MoCap/{title}.bvh")
    p.add_argument("--lafan-root", default=None,
                   help="Lafan1 root (default: env var G_HERO_LAFAN_ROOT; otherwise --input is required). "
                        "lafan: {root}/{title}.bvh")
    p.add_argument("--smpl-model", default=None, help="SMPL_NEUTRAL.pkl path (default: data/body_models/smpl/SMPL_NEUTRAL.pkl or $G_HERO_SMPL_MODEL)")
    p.add_argument("--bvh-keep-first", action="store_true",
                   help="keep BVH file frame 0 as motion (ignore human.yaml bvh_drop_first_frame)")
    p.add_argument("--ee-ori-filter-hz", type=float, default=None,
                   help="cutoff (Hz) of the input-rotation filter on the EE rotations, batch path only "
                        "(default: human.yaml ee_ori_filter_hz = 4.0; 0 = off)")
    return p


def parse_save_kinds(parser, value, valid) -> list:
    """--save value → list of kinds. Unknown kinds are an argparse error that lists the valid kinds."""
    kinds = [k.strip() for k in value.split(",") if k.strip()]
    bad = [k for k in kinds if k not in valid]
    if bad:
        parser.error(f"--save: unknown kind(s) {', '.join(bad)}; valid kinds: {', '.join(valid)}")
    return kinds


def robot_name_from_config(path) -> str:
    return re.sub(r'^config_|_test|\.yaml$', '', Path(path).name)


def setup(args):
    """Load config and fill defaults. return (cfg_path, main_c, human_c, robot_c)"""
    cfg_path = resolve_robot_path(args.config)
    main_c, human_c, robot_c = load_config(cfg_path, control=getattr(args, "control", None), human=getattr(args, "human", None),
                                           limit_mode=getattr(args, "limits", None))
    hz = getattr(args, "ee_ori_filter_hz", None)
    if hz is not None:                              # CLI override of human.yaml ee_ori_filter_hz (0 = off)
        if hz < 0:
            raise ValueError(f"--ee-ori-filter-hz must be ≥ 0 (0 = off), got {hz}")
        human_c.ee_ori_filter_hz = float(hz) if hz > 0 else None
    if not args.title and getattr(args, "input", None):
        inp = Path(args.input)                      # no --title but --input given: use input file name (without extension)
        args.title = inp.parent.name if (inp.stem == "wham_output" and inp.parent.name) else inp.stem   # WHAM: clip folder name
    args.title = args.title or main_c.title_default
    args.subtitle = args.subtitle or main_c.sub_title
    args.scale = args.scale or main_c.scale_default
    return cfg_path, main_c, human_c, robot_c


DEFAULT_CONTROL = "config/control.yaml"


def _rel(path) -> str:
    """Path relative to REPO if under REPO, otherwise the absolute path string."""
    p = Path(path)
    try:
        return str((p if p.is_absolute() else (Path.cwd() / p)).resolve().relative_to(REPO))
    except ValueError:
        return str(p.resolve())


def _safety_label(robot_c) -> str:
    """Merged robot_c values → "free" (speed limit OFF + pm180) | "off" (speed limit OFF) | "on". The control file name is not used
    (config/control_free.yaml + `--limits hw` gives "off")."""
    speed_off = float(getattr(robot_c, "motor_speed", 0.0)) >= 1e8
    if speed_off and getattr(robot_c, "joint_limit_mode", "hw") == "pm180":
        return "free"
    return "off" if speed_off else "on"


def _git_rev():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True)
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except Exception:
        return None


def _last_arm_joint(group) -> str | None:
    """Last theta joint name in a theta_assignment arm group ({joint name: "thetaN"}); non-theta values are skipped."""
    last = None
    for k, v in (group or {}).items():
        if isinstance(v, str) and v.startswith("theta"):
            last = k
    return last


def build_export_meta(cfg_path, args, robot_c, clip, scale_factor) -> dict:
    """Export metadata for save_result(meta=...). The config has no URDF link names, so the EE is defined by the last arm-chain joint name + ee_rest dir/palm."""
    control = getattr(args, "control", None)
    ta = getattr(robot_c, "theta_assignment", {}) or {}
    ee_rest = getattr(robot_c, "ee_rest", {}) or {}
    ee_def = {}
    for s, grp in (("R", "r_arm"), ("L", "l_arm")):
        er = ee_rest.get(s, {}) or {}
        ee_def[s] = {"last_arm_joint": _last_arm_joint(ta.get(grp)),
                     "dir": [float(x) for x in er["dir"]] if er.get("dir") is not None else None,
                     "palm": [float(x) for x in er["palm"]] if er.get("palm") is not None else None}
    w = getattr(robot_c, "wrist_anchor_weight", None)
    eo = getattr(robot_c, "elbow_offset", None)            # offset-elbow key — only per-side d
    return {
        "robot": robot_name_from_config(cfg_path),
        "config_path": _rel(cfg_path),
        "control_path": _rel(control) if control else DEFAULT_CONTROL,
        "joint_limit_mode": getattr(robot_c, "joint_limit_mode", None),
        "safety": _safety_label(robot_c),
        "scale_type": getattr(args, "scale", None),
        "scale_factor": float(scale_factor),
        "fps": float(clip.fps),
        "frames": int(len(clip)),
        "source": getattr(clip, "source", None) or getattr(args, "source", None),
        "title": getattr(args, "title", None),
        "git_rev": _git_rev(),
        "wrist_anchor_weight": None if w is None else float(w),
        "ee_definition": ee_def,
        "elbow_offset": ({s: float(v["d"]) for s, v in eo.items()} if eo else None),
        "input": "raw",
        "human_raw_frame": "clip pelvis-relative, scaled, pre-Step1 (Pelvis at origin; Human_point Pelvis moves after Step1 waist correction)",
    }


def resolve_input(args) -> Path:
    if args.input:
        return Path(args.input)
    if args.source == "lafan":
        return lafan_bvh_path(args.title, getattr(args, "lafan_root", None))
    root = getattr(args, "data_root", None)
    if args.source == "smpl_wham":
        return smpl_pkl_path(args.title, root)
    return bvh_path(args.title, root)


def load_clip_from_args(args, human_c):
    path = resolve_input(args)
    if not path.exists():
        raise FileNotFoundError(f"input not found: {path}")
    if args.source == "smpl_wham":
        from h2r.human.smpl_wham import load_clip
        kw = {"smpl_model_path": args.smpl_model} if getattr(args, "smpl_model", None) else {}
        clip = load_clip(path, human_c, smooth=not args.no_smooth, **kw)
    elif args.source == "lafan":
        from h2r.human.lafan import load_clip
        clip = load_clip(path, human_c, smooth=not args.no_smooth)
    else:
        from h2r.human.bvh import load_clip
        kw = {"drop_first_frame": False if getattr(args, "bvh_keep_first", False) else None}
        clip = load_clip(path, human_c, smooth=not args.no_smooth, **kw)
    return clip
