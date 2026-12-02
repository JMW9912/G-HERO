"""Retargeter: HumanFrame -> RetargetFrame. Owns the scale factor and the robot config.
Batch mode (run_clip) runs the Step1 batch kernel (frame loop for unsupported configs or failing frames) followed by a single Step2 batch kernel call."""
from __future__ import annotations

import copy
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from h2r.human.frame import HumanFrame, HumanClip
from h2r.retarget.human2point import build_step1_ctx, new_step1_state, step1_frame
from h2r.retarget.point2robot import build_step2_ctx, new_step2_state, step2_frame, ee_ori_vectors
from h2r.retarget.ee_fk import hand_dirs_fk, motor_to_ik
from h2r.retarget.step2_batch import step2_batch, supports_batch, BatchUnsupported, _hand_dirs_fk_b
from h2r.retarget.step1_batch import step1_batch, supports_step1_batch

STEP1_EE_KEYS = ('spine', 'head', 'l_hand', 'r_hand')


# ── Scale strategies: (rest_points_unit, joint_index, robot_c) -> float ─────────
def _arm_lengths(rest, ji_h, robot_c):
    rp = np.asarray(robot_c.robot_points, float); ji_r = robot_c.joint_index
    h_upper = np.linalg.norm(rest[ji_h['LeftShoulder']] - rest[ji_h['LeftElbow']])
    h_fore = np.linalg.norm(rest[ji_h['LeftElbow']] - rest[ji_h['LeftWrist']])
    r_upper = np.linalg.norm(rp[ji_r['RightShoulder']] - rp[ji_r['RightElbow']])
    r_fore = np.linalg.norm(rp[ji_r['RightElbow']] - rp[ji_r['RightWrist']])
    return h_upper, h_fore, r_upper, r_fore


def scale_arm(rest, ji_h, robot_c) -> float:
    """(robot upper arm + forearm) / (human upper arm + forearm). Strategy 'Arm'."""
    hu, hf, ru, rf = _arm_lengths(rest, ji_h, robot_c)
    return float((ru + rf) / (hu + hf))


def scale_collar(rest, ji_h, robot_c) -> float:
    """Includes shoulder width. h_shoulder = |x(Spine3) - x(LeftShoulder)|. Strategy 'Collar'."""
    hu, hf, ru, rf = _arm_lengths(rest, ji_h, robot_c)
    rp = np.asarray(robot_c.robot_points, float); ji_r = robot_c.joint_index
    h_sh = abs(rest[ji_h['Spine3']][0] - rest[ji_h['LeftShoulder']][0])
    r_sh = abs(rp[ji_r['Spine3']][0] - rp[ji_r['RightShoulder']][0])
    return float((ru + rf + r_sh * 2) / (hu + hf + h_sh * 2))


SCALE_STRATEGIES: Dict[str, Callable] = {'Arm': scale_arm, 'Collar': scale_collar}


@dataclass
class RetargetFrame:
    robot_points: np.ndarray
    human_points: np.ndarray
    thetas_raw: np.ndarray
    thetas_clamped: np.ndarray
    thetas: np.ndarray
    clamped_mask: np.ndarray
    slewed_mask: np.ndarray
    spine_rot: np.ndarray
    elbow_failed: dict
    frame_no: int
    step1_ms: float
    step2_ms: float
    # ee_ori = fingertip/palm world vectors from FK of the final commanded angles, computed and cached on **first access**. step2_ms of step()
    # does not include the FK. ee_ori_fn is a closure over thetas and the FK plan (deepcopy copies the function by reference, the cache by value).
    ee_ori_fn: Optional[Callable[[], dict]] = field(default=None, repr=False, compare=False)
    _ee_ori: Optional[dict] = field(default=None, repr=False, compare=False)
    step2_points: Optional[np.ndarray] = None   # Step2 input (offset-side Wrist row = W_v); offset-elbow configs only, otherwise None

    @property
    def ee_ori(self) -> dict:
        """{side: {'fingertip','palm'}}. {} if ee_ori_fn is missing (temporary _last_out in run_clip)."""
        if self._ee_ori is None:
            self._ee_ori = self.ee_ori_fn() if self.ee_ori_fn is not None else {}
        return self._ee_ori


@dataclass
class RetargetResult:
    robot_points: np.ndarray
    human_points: np.ndarray
    thetas_raw: np.ndarray
    thetas_clamped: np.ndarray
    thetas: np.ndarray
    clamped_mask: np.ndarray
    slewed_mask: np.ndarray
    spine_rot: np.ndarray
    ee_ori: dict                  # {side: {'fingertip','palm'}}: fingertip/palm world vectors from FK of the final commanded angles
    failures: List[dict]
    step1_ms: np.ndarray
    step2_ms: np.ndarray
    scale_factor: float
    fps: float
    step2_batch_total_ms: float = 0.0        # Step2 time in run_clip (one batch call or the whole fallback loop)
    step1_batch_total_ms: Optional[float] = None   # Step1 batch kernel time in run_clip (None for the fallback frame loop)
    human_points_raw: Optional[np.ndarray] = None  # (F,J,3) human points scaled only, before waist compensation = Step1 input (filled by run_clip only)
    step2_points: Optional[np.ndarray] = None      # (F,N,3) Step2 input (offset-side Wrist row = W_v); offset-elbow configs only; None if no key or step1_override


class Retargeter:
    def __init__(self, robot_c, rest_points_unit, joint_index, *, scale_type='Arm', fps=30.0):
        self.robot_c = copy.deepcopy(robot_c)             # copy, since sampling_period is modified
        self.joint_index = dict(joint_index)
        self.scale_type = scale_type
        self._scale_fn = SCALE_STRATEGIES[scale_type]     # unknown name -> KeyError
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self._rest_unit = np.asarray(rest_points_unit, float).copy()
        self.failures: List[dict] = []
        self._build()

    # ── Initialization / state ──────────────────────────────────────
    def _build(self):
        self.scale_factor = self._scale_fn(self._rest_unit, self.joint_index, self.robot_c)
        self.robot_c.sampling_period = self.dt * 1000.0
        rest_scaled = self._rest_unit * self.scale_factor
        self._n_joints_h = rest_scaled.shape[0]
        self._ctx1 = build_step1_ctx(rest_scaled, self.joint_index, self.robot_c)
        self._ctx2 = build_step2_ctx(self.robot_c)
        self._st1 = new_step1_state()
        self._st2 = new_step2_state(self.robot_c.DoF)
        self._last_out: Optional[RetargetFrame] = None
        self._frame_no = 0

    def reset(self, rest_points_unit=None):
        if rest_points_unit is not None:
            self._rest_unit = np.asarray(rest_points_unit, float).copy()
        self.failures = []
        self._build()

    def set_dt(self, dt_sec: float):
        """Update dt-dependent cap constants (state st is kept). Same list as the real-time tool _apply_dt."""
        dt = float(dt_sec)
        if abs(dt - self.dt) < 1e-12:
            return
        self.dt = dt; self.fps = 1.0 / dt
        rc = self.robot_c
        rc.sampling_period = dt * 1000.0
        self._ctx1.elbow_cap_ang = np.radians(getattr(rc, 'elbow_cap_max_dps', 360.0)) * dt
        self._ctx1.ref_index["waist_cap_max_ang"] = np.radians(getattr(rc, 'waist_cap_max_dps', 180.0)) * dt
        for side in self._ctx1.collar_cfg:
            self._ctx1.collar_cfg[side]['dt'] = dt
            self._ctx1.collar_ns[side].dt = dt
        ms = rc.motor_speed
        self._ctx2.per_motor_max_step = [rc.thetas_info.get(f"theta{n}_max_speed", ms) * 360.0 / 60.0 * dt
                                         for n in range(1, rc.DoF + 1)]

    # ── Single frame ────────────────────────────────────────────────
    def _step1(self, frame: HumanFrame, i: int, s2_out=None):
        """Step1 for one frame. Success: (hp, rp, chest, ee1 (4 keys), step1_ms). Failure (no elbow solution): record in failures and return None.
        s2_out: if a dict, step1_frame stores the offset-elbow Step2 input points in s2_out['rp_s2'] (unchanged for configs without the key; the returned 5-tuple is unchanged).
        _st1 advances even on failure (possibly partially); _st2 is not touched by the caller. This is the step() contract:
        prev_thetas must match the re-emitted command (copy of the previous frame) for the slew to stay consistent."""
        frame.validate(self._n_joints_h)
        if frame.dt is not None:
            self.set_dt(frame.dt)
        pts = np.asarray(frame.points, float) * self.scale_factor       # new array (also a defensive copy)
        ee1 = {k: np.array(frame.ee_ori[k], dtype=float, copy=True) for k in STEP1_EE_KEYS}
        t0 = time.perf_counter()
        try:
            hp, rp, chest, ee1 = step1_frame(self._ctx1, self._st1, pts, ee1, frame_no=i, s2_out=s2_out)
        except ValueError as e:
            if self._last_out is None:
                raise
            self.failures.append({"frame": i, "side": None, "kind": "elbow_no_solution", "message": str(e)})
            return None
        step1_ms = (time.perf_counter() - t0) * 1000.0
        return hp, rp, chest, ee1, step1_ms

    def step(self, frame: HumanFrame) -> RetargetFrame:
        i = self._frame_no
        t0 = time.perf_counter()
        s2o = {}
        r = self._step1(frame, i, s2_out=s2o)
        if r is None:                                     # failed frame: re-emit previous output (step2_points carried over too)
            out = copy.deepcopy(self._last_out)
            out.frame_no = i; out.elbow_failed = {'L': True, 'R': True}
            out.step1_ms = (time.perf_counter() - t0) * 1000.0; out.step2_ms = 0.0
            self._last_out = out; self._frame_no += 1
            return out
        hp, rp, chest, ee1, step1_ms = r
        rp_s2 = s2o.get('rp_s2')                          # offset elbow: Step2 input containing W_v (otherwise the true points)

        t0 = time.perf_counter()
        th, th_raw, th_cl, _spine_local = step2_frame(
            self._ctx2, self._st2, rp if rp_s2 is None else rp_s2, ee1, spine_rot_i=chest, frame_no=i)   # no ee_ori_sink -> FK is deferred
        step2_ms = (time.perf_counter() - t0) * 1000.0

        ctx = self._ctx2; th_list = list(th)  # snapshot captured by the closure (_ee_ori_fn); th is not reused below, the copy is only for safety

        def _ee_ori_fn():
            return ee_ori_vectors(ctx, hand_dirs_fk(ctx.fk_plan, motor_to_ik(th_list, ctx.theta_arr)))

        th = np.asarray(th, float); th_raw = np.asarray(th_raw, float)
        th_cl = np.asarray(th_cl, float)
        out = RetargetFrame(
            robot_points=np.asarray(rp, float), human_points=np.asarray(hp, float),
            thetas_raw=th_raw, thetas_clamped=th_cl, thetas=th,
            clamped_mask=(th_cl != th_raw), slewed_mask=(th != th_cl),
            spine_rot=np.asarray(chest, float),
            elbow_failed={'L': False, 'R': False}, frame_no=i, step1_ms=step1_ms, step2_ms=step2_ms,
            ee_ori_fn=_ee_ori_fn, step2_points=(None if rp_s2 is None else np.asarray(rp_s2, float)))
        self._last_out = out; self._frame_no += 1
        return out

    # ── Batch ───────────────────────────────────────────────────────
    def run_clip(self, clip: HumanClip, *,
                 step1_override: Optional[Callable[[dict], np.ndarray]] = None,
                 step2_hook: Optional[Callable[[dict], Optional[dict]]] = None) -> RetargetResult:
        """Batch API: Step1 batch kernel -> one Step2 batch kernel call. Results are numerically equal to the step() loop.
        Step1: if supports_step1_batch is False or step1_batch returns None for a failure mask (elbow without intersection, collar exception frames; st1 unchanged),
        warn once and fall back to the step1_frame frame loop (same failed-frame re-emit contract).
        Step2: configs without batch support (supports_batch False) warn and fall back to the step2_frame frame loop.
        step1_override (replaces the Step 1 output with externally supplied target points): called once after Step1 as
        fn({'hp','rp','chest','ee','valid'} arrays over all frames) -> replacement rp (F, N_robot, 3), used as Step2 input and as result robot_points.
        fn must not modify its input arrays. None (default) leaves the path unchanged (bit-identical).
        step2_hook (lets an external method post-process the Step 2 output): called once after Step2, before the ee_ori FK, as
        fn({'th','th_raw','th_cl' (F,D), 'spine_local' (F,3,3) = spine_local returned by Step2 (equal to the arm parent frame S_c except for 5DoF;
        for 5DoF it is the unclamped chest, so the caller builds S_c from FK of the clamped waist commands), 'rp','ee','chest','valid'}) -> None (unchanged) or
        {'th','th_raw','th_cl'[, 'rp']} as replacement. ee_ori is built from the replaced th. None (default) leaves the path unchanged (bit-identical).
        Offset elbow (config elbow_offset): Step2 input = rp_s2 containing W_v (result step2_points); robot_points are the
        true points. step1_override also replaces rp_s2 (step2_points None). The 'rp' passed to step2_hook is the true points, and step2_points is decided before the hook."""
        clip.validate()               # clip-level version of HumanFrame.validate per-frame checks (joint count, 4 EE keys of (3,3)); after reset, _n_joints_h == rest joint count
        self.reset(clip.rest_points)  # reset() recomputes scale_factor from this clip's rest pose
        self.set_dt(1.0 / float(clip.fps))
        F = len(clip)
        if F == 0:
            raise ValueError("run_clip: empty clip (F=0)")
        ok1, why1 = supports_step1_batch(self._ctx1)
        res1 = None
        if ok1:
            P = np.asarray(clip.points, float) * self.scale_factor                  # same elementwise product as pts in _step1 -> bit-identical
            EE = {k: np.asarray(clip.ee_ori[k], float) for k in STEP1_EE_KEYS}
            res1 = step1_batch(self._ctx1, self._st1, P, EE)                        # None on failure mask (st1 unchanged)
            if res1 is None:
                why1 = "Step1 failing frame detected -> scalar loop"
        if res1 is not None:
            hp_a, rp_a, chest_a, ee_a = res1.human_points, res1.robot_points, res1.chest, res1.ee
            has_s2 = res1.step2_points is not None                                  # no array truth value
            rp_s2_a = res1.step2_points if has_s2 else rp_a
            valid = np.ones(F, bool); step1_ms = np.full(F, res1.total_ms / F); t1_batch = res1.total_ms
            self._frame_no += F
            self._last_out = RetargetFrame(robot_points=rp_a[-1], human_points=hp_a[-1], thetas_raw=np.zeros(0), thetas_clamped=np.zeros(0),
                                           thetas=np.zeros(0), clamped_mask=np.zeros(0, bool), slewed_mask=np.zeros(0, bool), spine_rot=chest_a[-1],
                                           elbow_failed={'L': False, 'R': False}, frame_no=F - 1, step1_ms=step1_ms[-1], step2_ms=0.0)
        else:
            warnings.warn(f"run_clip: Step1 batch not used -> frame loop ({why1})", RuntimeWarning, stacklevel=2)   # why1 is set on both branches
            hp_l, rp_l, chest_l, ee_l, s1_l = [], [], [], [], []
            s2l = []; has_s2 = self._ctx1.elbow_off is not None                    # offset-elbow Step2 input (failed frames repeat the previous row, like rp_l)
            valid = np.ones(F, bool)
            P = np.empty((F,) + np.shape(clip.points)[1:], float)
            for i in range(F):
                t0 = time.perf_counter()
                frame = clip.frame(i)
                s2o = {}
                r = self._step1(frame, i, s2_out=s2o)
                P[i] = np.asarray(frame.points, float) * self.scale_factor   # same expression as pts in _step1 (set_dt does not change scale_factor) -> bit-identical
                self._frame_no += 1
                if r is None:
                    valid[i] = False
                    hp_l.append(hp_l[-1]); rp_l.append(rp_l[-1]); chest_l.append(chest_l[-1]); ee_l.append(ee_l[-1])
                    s2l.append(s2l[-1])
                    s1_l.append((time.perf_counter() - t0) * 1000.0)   # same as step(): failed frames also get step1 time > 0
                    continue
                hp, rp, chest, ee1, ms = r
                hp_l.append(np.asarray(hp, float)); rp_l.append(np.asarray(rp, float))
                s2l.append(np.asarray(s2o.get('rp_s2', rp), float))
                chest_l.append(np.asarray(chest, float)); ee_l.append(ee1); s1_l.append(ms)
                # A failure on the first frame must still raise, so keep at least a minimal _last_out after each successful frame
                # (thetas are empty; calling step() after run_clip is not supported).
                self._last_out = RetargetFrame(
                    robot_points=rp_l[-1], human_points=hp_l[-1], thetas_raw=np.zeros(0),
                    thetas_clamped=np.zeros(0), thetas=np.zeros(0), clamped_mask=np.zeros(0, bool),
                    slewed_mask=np.zeros(0, bool), spine_rot=chest_l[-1],
                    elbow_failed={'L': False, 'R': False}, frame_no=i, step1_ms=ms, step2_ms=0.0)
            rp_a = np.stack(rp_l); hp_a = np.stack(hp_l); chest_a = np.stack(chest_l)
            rp_s2_a = np.stack(s2l) if has_s2 else rp_a
            ee_a = {k: np.stack([e[k] for e in ee_l]) for k in STEP1_EE_KEYS}
            step1_ms = np.array(s1_l)
            t1_batch = None

        if step1_override is not None:
            rp_new = np.asarray(step1_override({'hp': hp_a, 'rp': rp_a, 'chest': chest_a, 'ee': ee_a, 'valid': valid}), float)
            if rp_new.shape != rp_a.shape:
                raise ValueError(f"run_clip: step1_override returned shape {rp_new.shape} != Step1 rp {rp_a.shape}")
            rp_a = rp_new; rp_s2_a = rp_new; has_s2 = False                         # override also replaces the Step2 input

        ok, why = supports_batch(self._ctx2)
        t0 = time.perf_counter()
        if ok:
            try:
                th, th_raw, th_cl, _spine_local = step2_batch(
                    self._ctx2, rp_s2_a, ee_a, chest_a, valid=valid,
                    per_motor_max_step=self._ctx2.per_motor_max_step)
            except BatchUnsupported as e:
                ok, why = False, str(e)
        if not ok:
            warnings.warn(f"run_clip: batch kernel unsupported -> frame-loop fallback ({why})", RuntimeWarning, stacklevel=2)
            th, th_raw, th_cl, _spine_local = self._step2_loop(rp_s2_a, ee_a, chest_a, valid)
        t_batch = (time.perf_counter() - t0) * 1000.0

        th = np.asarray(th, float); th_raw = np.asarray(th_raw, float); th_cl = np.asarray(th_cl, float)
        if step2_hook is not None:
            rep = step2_hook({'th': th, 'th_raw': th_raw, 'th_cl': th_cl, 'spine_local': np.asarray(_spine_local, float),
                              'rp': rp_a, 'ee': ee_a, 'chest': chest_a, 'valid': valid})
            if rep is not None:
                th2, raw2, cl2 = (np.asarray(rep[k], float) for k in ('th', 'th_raw', 'th_cl'))
                if th2.shape != th.shape or raw2.shape != th.shape or cl2.shape != th.shape:
                    raise ValueError(f"run_clip: step2_hook returned shape {th2.shape}/{raw2.shape}/{cl2.shape} != Step2 thetas {th.shape}")
                th, th_raw, th_cl = th2, raw2, cl2
                if rep.get('rp') is not None:
                    rp2 = np.asarray(rep['rp'], float)
                    if rp2.shape != rp_a.shape:
                        raise ValueError(f"run_clip: step2_hook returned rp shape {rp2.shape} != {rp_a.shape}")
                    rp_a = rp2
        # ee_ori = FK of the final commanded angles (failed frames copy the previous command, so EE also repeats the previous row).
        # Computed once outside the kernel so the batch and fallback paths share one definition.
        arr = self._ctx2.theta_arr; D = th.shape[1]
        sink = _hand_dirs_fk_b(self._ctx2.fk_plan, (th + arr.offset[None, :D]) * arr.sign[None, :D])
        ee_ori = {s: {k: (np.asarray(sink[s][k], float) if s in sink else np.zeros((F, 3)))
                      for k in ('fingertip', 'palm')} for s in ('R', 'L')}
        return RetargetResult(
            robot_points=rp_a, human_points=hp_a, thetas_raw=th_raw, thetas_clamped=th_cl, thetas=th,
            clamped_mask=(th_cl != th_raw), slewed_mask=(th != th_cl), spine_rot=chest_a, ee_ori=ee_ori,
            failures=list(self.failures), step1_ms=step1_ms, step2_ms=np.full(F, t_batch / F),
            scale_factor=self.scale_factor, fps=self.fps, step2_batch_total_ms=t_batch, step1_batch_total_ms=t1_batch,
            human_points_raw=P, step2_points=(rp_s2_a if has_s2 else None))   # decided before the hook (key / override); independent of rp replacement by the hook

    def _step2_loop(self, rp_a, ee_a, chest_a, valid):
        """Fallback: step2_frame frame loop (failed frames copy the previous row, state does not advance).
        Returns (th, raw, cl, spine_local(F,3,3)). The caller builds the EE orientation from FK of the final commanded angles."""
        F = rp_a.shape[0]
        th = []; raw = []; cl = []; sl = []
        for i in range(F):
            if not valid[i]:
                th.append(th[-1]); raw.append(raw[-1]); cl.append(cl[-1]); sl.append(sl[-1])
                continue
            t, r, c, s_loc = step2_frame(self._ctx2, self._st2, rp_a[i], {k: ee_a[k][i] for k in STEP1_EE_KEYS},
                                         spine_rot_i=chest_a[i], frame_no=i)
            th.append(np.asarray(t, float)); raw.append(np.asarray(r, float)); cl.append(np.asarray(c, float))
            sl.append(np.asarray(s_loc, float))
        return np.stack(th), np.stack(raw), np.stack(cl), np.stack(sl)
