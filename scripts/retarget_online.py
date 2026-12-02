"""On-line entry point (simulator): feeds a HumanClip frame by frame into Retargeter.step.
--one-euro adds a causal input filter; --realtime plays back at 1/fps intervals and reports latency statistics."""
import argparse, time
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import add_common_args, setup, load_clip_from_args, robot_name_from_config, parse_save_kinds   # noqa: E402
from h2r.retarget.retargeter import Retargeter, RetargetResult                                    # noqa: E402
from h2r.human.smoothing import OneEuroFilter                                                     # noqa: E402
from h2r.io.recorder import save_result, make_stem, SAVE_KINDS, OPT_KINDS                          # noqa: E402


def stack_frames(frames, rt, fps):
    st = lambda n: np.stack([getattr(f, n) for f in frames])
    return RetargetResult(
        robot_points=st('robot_points'), human_points=st('human_points'),
        thetas_raw=st('thetas_raw'), thetas_clamped=st('thetas_clamped'), thetas=st('thetas'),
        clamped_mask=st('clamped_mask'), slewed_mask=st('slewed_mask'), spine_rot=st('spine_rot'),
        ee_ori={s: {'fingertip': np.stack([f.ee_ori[s]['fingertip'] for f in frames]),
                    'palm': np.stack([f.ee_ori[s]['palm'] for f in frames])} for s in ('R', 'L')},
        failures=list(rt.failures), step1_ms=np.array([f.step1_ms for f in frames]),
        step2_ms=np.array([f.step2_ms for f in frames]), scale_factor=rt.scale_factor, fps=fps,
        step2_points=(np.stack([f.step2_points for f in frames]) if frames and frames[0].step2_points is not None else None))


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--one-euro", action="store_true", help="apply a causal One-Euro filter to the input points")
    p.add_argument("--cut", type=float, default=1.0, help="One-Euro filter minimum cutoff frequency (Hz)")
    p.add_argument("--beta", type=float, default=1.0, help="One-Euro filter speed coefficient")
    p.add_argument("--realtime", action="store_true", help="sleep at 1/fps intervals")
    p.add_argument("--frames", type=int, default=None, help="first N frames only")
    # default = the 6 per-frame kinds of SAVE_KINDS (human, robot, degree, time, failure, ee_ori). The 4 extended kinds (human_raw, human_unit, meta, ee_target) need the run_clip result, clip and meta, so they are batch-only (retarget_clip)
    p.add_argument("--save", default=",".join(k for k in SAVE_KINDS if k not in ("human_raw", "human_unit", "meta", "ee_target")),
                   help="comma-separated save kinds: " + ",".join(SAVE_KINDS + OPT_KINDS))
    args = p.parse_args()
    save_kinds = parse_save_kinds(p, args.save, SAVE_KINDS + OPT_KINDS)
    cfg_path, main_c, human_c, robot_c = setup(args)
    # The on-line path never applies the batch Butterworth smoothing, so --no-smooth has no effect here
    args.no_smooth = True
    clip = load_clip_from_args(args, human_c)
    rt = Retargeter(robot_c, clip.rest_points, clip.joint_index, scale_type=args.scale, fps=clip.fps)
    # OneEuroFilter runs on unit-scale (unscaled) points — --cut/--beta tuned for realtime are not on robot-scale points
    filt = OneEuroFilter(min_cutoff=args.cut, beta=args.beta) if args.one_euro else None
    N = min(len(clip), args.frames) if args.frames else len(clip)
    period = 1.0 / clip.fps
    frames, lat = [], []
    t_start = time.perf_counter()
    for i in range(N):
        f = clip.frame(i)
        t_in = time.perf_counter()
        if filt is not None:
            f.points = filt.filter(f.points, t=i * period)
        out = rt.step(f)
        lat.append((time.perf_counter() - t_in) * 1000.0)
        frames.append(out)
        if args.realtime:
            target = t_start + (i + 1) * period
            time.sleep(max(0.0, target - time.perf_counter()))
    lat = np.asarray(lat)
    print(f"[retarget_online] frames={N} fps={clip.fps} one_euro={args.one_euro} scale_factor={rt.scale_factor:.6f}")
    print(f"[retarget_online] latency mean={lat.mean():.3f} p99={np.percentile(lat, 99):.3f} max={lat.max():.3f} ms "
          f"(budget {period*1000:.1f} ms → {lat.mean()/(period*1000)*100:.1f}%), failures={len(rt.failures)}")
    res = stack_frames(frames, rt, clip.fps)
    stem = make_stem(robot_name_from_config(cfg_path), args.title, args.subtitle, clip.source + "_online", args.scale)
    save_result(res, args.out, stem, which=save_kinds)


if __name__ == "__main__":
    main()
