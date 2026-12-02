"""Result saving — RetargetResult → CSV, HumanClip → CSV/npz/json."""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Iterable, List

import numpy as np

SAVE_KINDS = ('human', 'robot', 'degree', 'time', 'failure', 'ee_ori', 'human_raw', 'human_unit', 'meta', 'ee_target')
OPT_KINDS = ('robot_s2',)  # opt-in (not in default SAVE_KINDS) — offset-elbow Step2 input points


def _save_csv_fast(path, arr2d, cols, fmt="%.12g"):
    """Faster than pandas.to_csv (np.savetxt). Same values, shorter number formatting."""
    a = np.asarray(arr2d, float)
    with open(path, "w", newline="") as f:
        f.write(",".join(cols) + "\n")
        np.savetxt(f, a, delimiter=",", fmt=fmt)


def make_stem(robot_name, title, subtitle, source, scale_type, now=None) -> str:
    now = now or datetime.now()
    return f"{now.strftime('%m%d_%H%M')}_{robot_name}_{title}_{subtitle}_{source}_{scale_type}"


def _xyz_cols(prefix_fn, n):
    return [f"{prefix_fn(j)}_{ax}" for j in range(n) for ax in ("X", "Y", "Z")]


def save_result(result, out_dir, stem, which: Iterable[str] = SAVE_KINDS, *, clip=None, meta=None) -> List[Path]:
    """RetargetResult -> 8 CSV files + 4 extended export kinds (selected by `which`). ee_ori is the FK of the final commanded angles (h2r/retarget/ee_fk.py hand_dirs_fk) — for a robot without wrist DoF the hand is fixed to the forearm.

    Extended kinds: human_raw = Human_point_raw.csv (scaled only, before waist correction = result.human_points_raw; warn and skip if absent),
    human_unit = Human_unit.csv (clip.points as is), ee_target = ee_target.npz (clip.ee_ori keys (F,3,3) + ee_definition
    dir/palm from meta), meta = meta.json (meta dict + scale_factor, fps, frames defaults). If clip is None, human_unit and ee_target warn and skip.
    opt-in (OPT_KINDS): robot_s2 = Robot_point_s2.csv (result.step2_points = offset-elbow Step2 input points, same columns as Robot_point; warn and skip if None)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    which = set(which); paths = []
    F = result.thetas.shape[0]; D = result.thetas.shape[1]
    frame_col = np.arange(F, dtype=float)[:, None]

    def put(suffix, arr, cols):
        p = out_dir / f"{stem}_{suffix}.csv"; _save_csv_fast(p, arr, cols); paths.append(p)

    if 'human' in which:
        put("Human_point", result.human_points.reshape(F, -1), _xyz_cols(lambda j: f"joint{j}", result.human_points.shape[1]))
    if 'robot' in which:
        put("Robot_point", result.robot_points.reshape(F, -1), _xyz_cols(lambda j: f"joint{j}", result.robot_points.shape[1]))
    if 'robot_s2' in which:
        s2 = getattr(result, 'step2_points', None)
        if s2 is None:
            warnings.warn("save_result: robot_s2 requires result.step2_points (offset-elbow config) — skipped", UserWarning, stacklevel=2)
        else:
            put("Robot_point_s2", np.asarray(s2, float).reshape(F, -1), _xyz_cols(lambda j: f"joint{j}", s2.shape[1]))
    if 'degree' in which:
        cols = [f"theta{i}" for i in range(1, D + 1)] + ["frame"]
        for suffix, arr in (("motor_degree_raw", result.thetas_raw),
                            ("motor_degree_clamped", result.thetas_clamped), ("motor_degree", result.thetas)):
            put(suffix, np.hstack([arr, frame_col]), cols)
    if 'time' in which:
        put("time", np.column_stack([frame_col[:, 0], result.step1_ms, result.step2_ms]), ["frame", "step1_ms", "step2_ms"])
    if 'failure' in which:
        p = out_dir / f"{stem}_failure.csv"
        with open(p, "w", newline="") as f:
            f.write("frame,side,kind,message\n")
            for r in result.failures:
                msg = str(r.get("message", "")).replace(",", ";").replace("\n", " ")
                f.write(f"{r['frame']},{r.get('side') or ''},{r['kind']},{msg}\n")
        paths.append(p)
    if 'ee_ori' in which:
        cols = [f"{s}_{part}_{ax}" for s in ("R", "L") for part in ("fingertip", "palm") for ax in ("X", "Y", "Z")]
        arr = np.hstack([result.ee_ori[s][part] for s in ("R", "L") for part in ("fingertip", "palm")])
        put("ee_ori", arr, cols)
    if 'human_raw' in which:
        raw = getattr(result, "human_points_raw", None)
        if raw is None:
            warnings.warn("save_result: human_raw requires result.human_points_raw (run_clip result) — skipped", UserWarning, stacklevel=2)
        else:
            raw = np.asarray(raw, float)
            put("Human_point_raw", raw.reshape(F, -1), _xyz_cols(lambda j: f"joint{j}", raw.shape[1]))
    if 'human_unit' in which:
        if clip is None:
            warnings.warn("save_result: human_unit requires clip — skipped", UserWarning, stacklevel=2)
        else:
            pts = np.asarray(clip.points, float)
            put("Human_unit", pts.reshape(F, -1), _xyz_cols(lambda j: f"joint{j}", pts.shape[1]))
    if 'ee_target' in which:
        if clip is None:
            warnings.warn("save_result: ee_target requires clip — skipped", UserWarning, stacklevel=2)
        else:
            p = out_dir / f"{stem}_ee_target.npz"
            arrs = {k: np.asarray(v, float) for k, v in clip.ee_ori.items()}
            if meta and "ee_definition" in meta:
                for s in ("R", "L"):
                    arrs[f"ee_rest_{s}_dir"] = np.asarray(meta["ee_definition"][s]["dir"], float)
                    arrs[f"ee_rest_{s}_palm"] = np.asarray(meta["ee_definition"][s]["palm"], float)
            np.savez(p, **arrs); paths.append(p)
    if 'meta' in which:
        p = out_dir / f"{stem}_meta.json"
        m = dict(meta or {})
        m.setdefault("scale_factor", float(result.scale_factor)); m.setdefault("fps", float(result.fps)); m.setdefault("frames", int(F))
        p.write_text(json.dumps(m, indent=1, ensure_ascii=False)); paths.append(p)
    return paths
