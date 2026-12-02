"""Batch entry point: adapter → HumanClip → Retargeter.run_clip → CSV."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import (add_common_args, setup, load_clip_from_args, robot_name_from_config,   # noqa: E402
                             build_export_meta, parse_save_kinds)
from h2r.retarget.retargeter import Retargeter                                                    # noqa: E402
from h2r.io.recorder import save_result, make_stem, SAVE_KINDS, OPT_KINDS                                    # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--save", default=",".join(SAVE_KINDS), help="comma-separated save kinds: " + ",".join(SAVE_KINDS + OPT_KINDS))
    args = p.parse_args()
    save_kinds = parse_save_kinds(p, args.save, SAVE_KINDS + OPT_KINDS)
    cfg_path, main_c, human_c, robot_c = setup(args)
    clip = load_clip_from_args(args, human_c)
    rt = Retargeter(robot_c, clip.rest_points, clip.joint_index, scale_type=args.scale, fps=clip.fps)
    print(f"[retarget_clip] source={clip.source} frames={len(clip)} fps={clip.fps} scale_factor={rt.scale_factor:.6f}")
    res = rt.run_clip(clip)
    stem = make_stem(robot_name_from_config(cfg_path), args.title, args.subtitle, clip.source, args.scale)
    meta = build_export_meta(cfg_path, args, robot_c, clip, res.scale_factor)
    paths = save_result(res, args.out, stem, which=save_kinds, clip=clip, meta=meta)
    print(f"[retarget_clip] step1 {res.step1_ms.mean():.3f} ms, step2(batch) {res.step2_ms.mean():.3f} ms/frame, "
          f"failures={len(res.failures)}, saved {len(paths)} files → {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
