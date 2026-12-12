"""Step2 Point2Robot — one frame of robot points → one frame of motor angles."""
from __future__ import annotations

import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation as _Rot

from h2r.retarget.joint_ik import (estimate_joint_motor_degree, compute_arm_head_thetas,
                                   compute_spine_thetas, _HUMAN_HAND_AXES_DEFAULT, _group_side,
                                   _parse_signed_order, build_chain_plan, _AXIS_IDX, build_pole_cfg)
from h2r.retarget.ik.sp2 import c_axis
from h2r.retarget.wrist_ik import make_wrist_spec, hysteresis_tau
from h2r.retarget.ik.geometric_ik import generate_ik_entry, _parse_joint_type
from h2r.retarget.ee_fk import build_fk_plan, hand_dirs_fk, waist_frame, clamp_ik, motor_to_ik
from h2r.retarget.safety import (
    apply_slew_rate_limit,
    apply_theta_arrays, theta_arrays_from_config,
)

STEP2_EE_KEYS = ('spine', 'head', 'l_hand', 'r_hand')    # human EE keys read by Step2 (subset of the 6 EE_KEYS in the adapter contract)

global_axis=np.array([[1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1]])


_C2_GATE_DEG = 1.0      # rest-pair SP2 gate threshold: ∠(rest link, C axis)


def arm_tilt_matrix(robot_c, side):
    """arm_tilt → rotation M (3,3) right-multiplied onto the arm-chain start frame, or None.
    side ∈ {'R','L'}; robot_c.arm_tilt['R_arm'|'L_arm'] = rotvec (deg, code frame). Returns None if the key (or that arm) is
    missing; callers then skip the product (not even an identity multiply, so results stay bit-identical). Meaning: for a robot
    whose whole arm (axes and rest links) is tilted by M, set the start frame loc0 → loc0 @ M and solve with the untilted joint_type."""
    at = getattr(robot_c, 'arm_tilt', None)
    if not at or side not in ('R', 'L'):
        return None
    v = at.get(f"{side}_arm")
    if v is None:
        return None
    return _Rot.from_rotvec(np.radians(np.asarray(v, float))).as_matrix()


def arm_tilt_mats(robot_c):
    """{side: M} — only arms whose arm_tilt_matrix is not None (empty dict = key absent)."""
    out = {}
    for side in ('R', 'L'):
        M = arm_tilt_matrix(robot_c, side)
        if M is not None:
            out[side] = M
    return out


def fixed_theta_names(robot_c):
    """Names in theta_assignment.fixed (theta_groups['fixed']) — columns that Step2 does not solve and always outputs as motor value 0."""
    return list((getattr(robot_c, 'theta_groups', None) or {}).get('fixed', []) or [])


def _arm_rest_chain(robot_c):
    """Propagate the rest pose along the chain once → (rest_pair, B).
    rest_pair[jt_key] = (i1, s1, i2, s2, r) — r = unit direction of the rest link in the parent rest frame (before tilt).
        Gate (per group): if any 2-axis pair of an arm group has ∠(r, C axis) > _C2_GATE_DEG, the rest-pair SP2 rule is applied to every 2-axis
        pair of that group (so that the rest-angle-0 frame propagation does not depend on the rest readout of an upper pair;
        e.g. a shoulder θ1 that is undefined at rest would otherwise be read as −90° by the default formula).
        All other groups get None = default formula and default propagation (bit-identical).
    B[side] = rest frame of the hand's parent (forearm). In a rest-pair SP2 group the rest child frame of a 2-axis pair is the
        parent frame itself = URDF q=0 frame (lower-pair principal axes and the hand frame B refer to q=0; a tilted pair with
        rest output 0 also gives a tilted-axis child equal to the parent). 1-DoF joints use estimate_joint_motor_degree. A pair whose
        "closest to the default-formula solution" choice picks the flipped solution at rest has a nonzero runtime rest output
        (the joint does not read 0 at the rest pose).
        Group with a wrist: frame just before the wrist link (= R_parent of the Step2 wrist decomposition).
        Group without a wrist: frame propagated to the last chain link (hand fixed to the forearm → rigid-hand EE orientation).
        Groups without an R_/L_-prefixed jt_key (head, etc.) are skipped.
    forearm_rest_frame[{R_arm|L_arm}] == 'q0' (opt-in): even in groups where the gate does not fire, the rest child of a 2-axis
        pair in the B propagation equals the parent (URDF q=0 frame; 1-DoF uses the default estimate). rest_pair does not depend
        on this key. Removes the arm-axis twist of singular rest poses (pair axis ∥ link)."""
    ji = robot_c.joint_index; jt = robot_c.joint_type
    ikf = getattr(robot_c, 'ik_formula', {}) or {}
    tilt = getattr(robot_c, 'joint_tilt', {}) or {}
    acc = getattr(robot_c, 'arm_chain_config', {}) or {}
    rpts = np.asarray(robot_c.robot_points, float)[None]                 # rest T-pose, 1 frame
    _, spine0 = compute_spine_thetas(robot_c.robot_waist_type, jt,
                    rpts[0, ji['Pelvis'], :], rpts[0, ji['Spine3'], :],
                    np.eye(3), global_axis, spine_rot_i=np.eye(3),
                    waist_rest_link=rpts[0, ji['Spine3'], :] - rpts[0, ji['Pelvis'], :])
    frf = getattr(robot_c, 'forearm_rest_frame', None) or {}
    rest_pair = {}; B = {}
    for g, cc in acc.items():
        side = _group_side(cc["chain"])
        if side is None:
            continue                                    # not an arm group (head, etc.)
        q0 = frf.get(f"{side}_arm") == "q0"
        loc0 = spine0 if cc.get("initial_axis", "spine") == "spine" else np.eye(3)
        _M = arm_tilt_matrix(robot_c, side)
        if _M is not None:                                              # arm_tilt: right-multiply onto the start frame
            loc0 = loc0 @ _M
        links = []
        for ld in cc["chain"]:
            jk = ld["jt_key"]; js = jt.get(jk)
            fi = ji.get(ld["from"]); ti = ji.get(ld["to"])
            if js is None or fi is None or ti is None:
                continue
            if jk in ('R_wrist', 'L_wrist'):                            # frame just before the wrist = forearm frame
                break
            links.append((jk, js, rpts[0, ti, :] - rpts[0, fi, :]))
        cand = {}; hit = False; loc = loc0                              # rest-pair SP2 propagation: rest child of a 2-axis pair = parent (URDF q=0 frame)
        for jk, js, link in links:
            if _parse_joint_type(js)[0] == '2dof':
                axes, signs = _parse_signed_order(js.split('_', 1)[0])
                u = loc.T @ link; u = u / np.linalg.norm(u)
                ang = np.degrees(np.arccos(np.clip(float(u @ np.asarray(c_axis(js))), -1.0, 1.0)))
                hit = hit or ang > _C2_GATE_DEG
                cand[jk] = (_AXIS_IDX[axes[0]], float(signs[0]), _AXIS_IDX[axes[1]], float(signs[1]),
                            (float(u[0]), float(u[1]), float(u[2])))
            else:
                _, _, loc, _ = estimate_joint_motor_degree(link, loc, js, ik_entry=ikf.get(jk), tilt=tilt.get(jk))
        if hit:
            for jk, _, _ in links:
                rest_pair[jk] = cand.get(jk)
            B[side] = loc
        else:                                                           # default propagation (bit-identical)
            loc = loc0
            for jk, js, link in links:
                rest_pair[jk] = None
                if q0 and _parse_joint_type(js)[0] == '2dof':           # forearm_rest_frame q0: rest child of a 2-axis pair = parent
                    continue
                _, _, loc, _ = estimate_joint_motor_degree(link, loc, js, ik_entry=ikf.get(jk), tilt=tilt.get(jk))
            B[side] = loc
    return rest_pair, B


def _forearm_rest_frames(robot_c):
    """Compute B[side], the hand's parent (forearm) frame, by chain propagation at the robot rest pose (once, before the frame loop) — the B of _arm_rest_chain."""
    return _arm_rest_chain(robot_c)[1]


def _ee_correction(robot_c):
    """Retargeting calibration (once, before the frame loop).
        C[side] = wrist space transform (human space → robot space, R_target = C @ R_human), d[side] = EE point direction.
        A = human rest (SMPL = I), B = robot forearm rest (chain propagation) → C = B · A⁻¹."""
    hrest = getattr(robot_c, 'human_ee_rest', {}) or {}
    huh   = getattr(robot_c, 'human_hand_axes', None) or _HUMAN_HAND_AXES_DEFAULT
    B = _forearm_rest_frames(robot_c)
    C, d = {}, {}
    for side, hk in (('R', 'r_hand'), ('L', 'l_hand')):
        A = np.asarray(hrest[hk], float) if hk in hrest else np.eye(3)   # human rest
        if side in B:
            C[side] = np.asarray(B[side], float) @ A.T                   # space transform C = B·A⁻¹
        if side in huh:
            d[side] = A.T @ np.asarray(huh[side]['fingertip'], float)
        # v = eer.get(side)
        # if v:
        #     d[side] = A.T @ np.asarray(v['dir'], float)                  # EE point direction
    return C, d

def build_step2_ctx(robot_c):
    """Static Step2 context (once, before the frame loop)."""
    ji = SimpleNamespace(**robot_c.joint_index)
    ms = robot_c.motor_speed
    sp = robot_c.sampling_period
    theta_groups_cfg = robot_c.theta_groups
    _rp = np.asarray(robot_c.robot_points, float)
    _waist_rest = _rp[ji.Spine3, :] - _rp[ji.Pelvis, :]
    _wp = getattr(robot_c, 'waist_pivot', None)                        # waist pivot: restore the Step2 position target with the Step1 R
    _waist_pivot = None if (_wp is None or robot_c.robot_waist_type == '0DoF') else np.asarray(_wp, float).reshape(3)
    _ti_w = getattr(robot_c, 'thetas_info', {}) or {}
    waist_limits = [(_ti_w.get(f"{t}_limit", [-180, 180])[0],
                     _ti_w.get(f"{t}_limit", [-180, 180])[1],
                     _ti_w.get(f"{t}_dir", 'p')) for t in (theta_groups_cfg or {}).get("spine", [])]

    rest_pair, _B_rest = _arm_rest_chain(robot_c)                         # rest chain once (rest-pair SP2 pairs + forearm rest frame)
    arm_cfg = SimpleNamespace(
        ik_formula       = getattr(robot_c, 'ik_formula', {}) or {},
        arm_chain_config = getattr(robot_c, 'arm_chain_config', {}) or {},
        joint_tilt       = getattr(robot_c, 'joint_tilt', {}) or {},
        joint_index      = robot_c.joint_index,
        joint_type       = robot_c.joint_type,
        ee_rest          = getattr(robot_c, 'ee_rest', {}) or {},
        hand_parent_rest = _B_rest,
        arm_rest_pair    = rest_pair,
        human_hand_axes  = getattr(robot_c, 'human_hand_axes', None) or _HUMAN_HAND_AXES_DEFAULT,
        boundary_proj_enable = bool((getattr(robot_c, 'boundary_projection', None) or {}).get('enable', True)),
        arm_tilt_M       = arm_tilt_mats(robot_c),                        # {side: M} — empty dict = key absent (no product)
    )                                                                     # margin_deg is ignored — the limit (c, h, w) is computed by build_chain_plan

    per_motor_max_step = []
    for n in range(1, robot_c.DoF + 1):
        motor_rpm = robot_c.thetas_info.get(f"theta{n}_max_speed", ms)
        step = motor_rpm * 360.0 / 60.0 * sp / 1000.0  # deg/frame
        per_motor_max_step.append(step)

    B = arm_cfg.hand_parent_rest
    fk_plan = build_fk_plan(robot_c, B)
    theta_arr = theta_arrays_from_config(robot_c.thetas_info, robot_c.DoF)
    wrist_specs = {}; joint_ops = {}
    for gname, g in fk_plan.groups.items():
        for j in g.joints:
            if j.kind == 'pos':
                joint_ops[j.jt_key] = j.ops
            elif j.kind == 'wrist':
                side = g.side
                if side not in fk_plan.hands:
                    raise ValueError(f"[{gname}] {j.jt_key}: ee_rest[{side}] (dir·palm) or the rest forearm frame is missing, wrist IK impossible (config defect)")
                if side not in (arm_cfg.human_hand_axes or {}):
                    raise ValueError(f"[{gname}] {j.jt_key}: human_hand_axes[{side}] missing (human.yaml hand_axes)")
                h = fk_plan.hands[side]
                letters, signs = _parse_signed_order(j.jt.split('_')[0])
                cols = h.wrist_cols
                lo = []; hi = []
                for c in cols:                                 # motor limits → IK space (inverse sign/offset, sorted)
                    a = theta_arr.sign[c] * (theta_arr.lo[c] + theta_arr.offset[c])
                    b = theta_arr.sign[c] * (theta_arr.hi[c] + theta_arr.offset[c])
                    lo.append(min(a, b)); hi.append(max(a, b))
                wrist_specs[side] = make_wrist_spec(letters, signs, h.g_f, h.g_p, lo, hi, cols,
                                                    two_axis=str(((getattr(robot_c, 'wrist', None) or {}).get('two_axis', 'seq1'))))   # default seq1; clamp and grid_newton selectable for comparison
    wc = getattr(robot_c, 'wrist', None) or {}
    arm_cfg.wrist_specs = wrist_specs
    arm_cfg.joint_ops = joint_ops
    arm_cfg.theta_arr = theta_arr
    arm_cfg.wrist_w = (float(wc.get('w_fingertip', 1.0)), float(wc.get('w_palm', 0.5)))
    arm_cfg.wrist_hyst_deg = float(wc.get('hysteresis_deg', 5.0))
    arm_cfg.wrist_cont_deg = float(wc.get('continuity_deg', 45.0))          # continuity/jump threshold
    arm_cfg.wrist_tau = hysteresis_tau(arm_cfg.wrist_w[0], arm_cfg.wrist_w[1], arm_cfg.wrist_hyst_deg)   # computed once here instead of per frame
    arm_cfg.wrist_jump_deg = float(wc.get('jump_hysteresis_deg', 2.5))     # near-tie window for the jump branch
    arm_cfg.wrist_tau_jump = hysteresis_tau(arm_cfg.wrist_w[0], arm_cfg.wrist_w[1], arm_cfg.wrist_jump_deg)
    _hu = wc.get('unreachable_hysteresis_deg')                             # selection window for unreachable wrist frames (see wrist_ik._REACH_TOL)
    arm_cfg.wrist_unreach_hyst_deg = None if _hu is None else float(_hu)   # key absent/null -> None = bit-identical to the previous behavior
    arm_cfg.wrist_tau_unreach = (None if _hu is None else
                                 hysteresis_tau(arm_cfg.wrist_w[0], arm_cfg.wrist_w[1], arm_cfg.wrist_unreach_hyst_deg))
    ab = getattr(robot_c, 'arm_branch', None) or {}                        # clamp-angle propagation — default off (bit-identical)
    if ab.get('enable', False):
        raise ValueError("retarget.arm_branch.enable: arm branch switching is no longer supported"
                         " — remove the enable key or set it to false")
    arm_cfg.arm_clamp_propagate = bool(ab.get('clamp_propagate', False))   # hysteresis_deg is ignored (unused key)
    arm_cfg.arm_pole = build_pole_cfg(robot_c)                              # shoulder pole continuity — None means off (bit-identical)
    arm_cfg.chain_plan = build_chain_plan(arm_cfg)                          # after wrist_specs and joint_ops are fixed
    _fixed = fixed_theta_names(robot_c)
    _arm_names = {n for g, ns in (theta_groups_cfg or {}).items() if g != 'fixed' for n in ns}
    if set(_fixed) & _arm_names:
        raise ValueError(f"theta_groups['fixed'] {_fixed} overlaps other groups: {sorted(set(_fixed) & _arm_names)}")
    _ti = robot_c.thetas_info or {}                                          # fixed columns output motor 0, so with rest_offset ≠ 0
    _fixed_off = {n: _ti.get(f"{n}_offset") for n in _fixed                  # output (0) and FK angle (−offset) would disagree → reject
                  if _ti.get(f"{n}_offset") not in (None, 0, 0.0)}
    if _fixed_off:
        raise ValueError(f"rest_offset ≠ 0 is not allowed on theta_assignment.fixed joints (motor output 0 would disagree with the FK angle): {_fixed_off}")
    waist_ik_entry = None                                                    # 2DoF/5DoF waist: avoid calling generate_ik_entry every frame
    if robot_c.robot_waist_type in ('2DoF', '2DoF_Ori_Adj', '5DoF'):
        _jt2 = robot_c.joint_type['2D_waist']
        if _parse_joint_type(_jt2)[0] == '2dof':
            waist_ik_entry = generate_ik_entry(_jt2.rsplit('_', 1)[0])

    return SimpleNamespace(
        ji=ji, R_waist_type=robot_c.robot_waist_type, joint_type=robot_c.joint_type,
        theta_groups_cfg=theta_groups_cfg, waist_rest=_waist_rest, waist_pivot=_waist_pivot, waist_limits=waist_limits,
        arm_cfg=arm_cfg, thetas_info=robot_c.thetas_info,
        per_motor_max_step=per_motor_max_step,
        num_joints=robot_c.DoF, fk_plan=fk_plan, theta_names=fk_plan.theta_names,
        theta_arr=theta_arr, waist_ik_entry=waist_ik_entry,
        fixed_names=_fixed, fixed_cols=[fk_plan.col[n] for n in _fixed])

def new_step2_state(num_joints):
    """Step2 state carried between frames (previous slew value + previous bproj output θ + previous wrist hysteresis solution
    + θ1 singularity state + shoulder pole continuity state pole_state({jt_key: {'cur','prev_form','prev_out'}})).
    num_joints is kept for compatibility (unused). The caller does not call step2_frame on invalid frames
    (retargeter.step/_step2_loop), so neither bproj_store nor prev_wrist is updated for them."""
    return SimpleNamespace(prev_thetas=None, sorted_keys=None, bproj_store={}, prev_wrist={}, ik_state={}, pole_state={})

def step2_frame(ctx, st, robot_points, ee_frame, spine_rot_i=None, frame_no=0, ee_ori_sink=None):
    """One frame of robot points → one frame of motor angles (Step 2: Robot Point to Motor Degree).
        robot_points : (N_robot, 3) single frame, or (F, N_robot, 3) full clip + frame_no
        ee_frame     : {key: 3x3} for the former, {key: (F,3,3)} for the latter — all 4 `STEP2_EE_KEYS`
                        ('spine','head','l_hand','r_hand') are required (other keys are ignored)
        return       : (motor_thetas, thetas_raw, thetas_clamped, spine_local)
                        thetas_raw = before the limit clamp (dir only), thetas_clamped = after clamp, before slew"""
    ji = ctx.ji
    _rp = np.asarray(robot_points)
    for k in STEP2_EE_KEYS:
        if k not in ee_frame:
            raise ValueError(f"ee_frame missing key '{k}' (required: {STEP2_EE_KEYS})")
    if _rp.ndim == 2:                                  # real-time: single frame → add a batch axis
        _rp = _rp[None]
        _ee = {k: np.asarray(ee_frame[k])[None] for k in STEP2_EE_KEYS}
        _i  = 0
    else:                                              # offline: full array + frame_no indexing
        _ee = {k: ee_frame[k] for k in STEP2_EE_KEYS}
        _i  = frame_no

    pelvis = global_axis

    ### Pelvis-Spine — pivot robots use the position target d = R_step1 · waist_rest (the Spine3 point is not used as a lever)
    if getattr(ctx, 'waist_pivot', None) is not None and spine_rot_i is None:
        # the fallback (Spine3 − Pelvis = c + R·lever) is the wrong target and step2_batch cannot reproduce it — do not pass silently
        raise ValueError("waist_pivot robots require spine_rot_i (Step1 spine_rot); with None the waist position target "
                         "d = spine_rot_i·waist_rest cannot be built")
    _d = ((np.asarray(spine_rot_i, float) @ ctx.waist_rest)
          if getattr(ctx, 'waist_pivot', None) is not None else None)
    spine_thetas, spine_local = compute_spine_thetas(
        ctx.R_waist_type, ctx.joint_type, _rp[_i, ji.Pelvis, :], _rp[_i, ji.Spine3, :],
        _ee['spine'][_i], pelvis, spine_rot_i=spine_rot_i,
        waist_rest_link=ctx.waist_rest, waist_limits=ctx.waist_limits,
        waist_ik_entry=getattr(ctx, 'waist_ik_entry', None), target_vec=_d)

    S_c = spine_local
    # Only for 5DoF does compute_spine_thetas return the unclamped chest (H) → build S_c by FK of the clamped command angles.
    # The arm/neck IK parent frame is also S_c (with limits active, the actual chest is S_c). For other types S_c = spine_local.
    if ctx.R_waist_type == '5DoF' and ctx.fk_plan.spine_ops:
        q_sp = [0.0] * len(ctx.theta_names)
        for name, val in zip(ctx.theta_groups_cfg['spine'], spine_thetas):
            c = ctx.fk_plan.col[name]; q_sp[c] = clamp_ik(float(val), c, ctx.theta_arr)
        S_c = waist_frame(ctx.fk_plan.spine_ops, q_sp)
    arm_head_groups = compute_arm_head_thetas(_i, _rp, ctx.arm_cfg, S_c, _ee,
                                              bproj_store=st.bproj_store, prev_wrist=st.prev_wrist,
                                              spine_clamped=S_c, ik_state=st.ik_state, pole_state=st.pole_state)
    computed_groups = {"spine": spine_thetas, **arm_head_groups}

    theta_dict = {}
    for group_name, computed_vals in computed_groups.items():
        if group_name not in ctx.theta_groups_cfg:
            if not computed_vals:            # empty group (e.g. 0DoF waist → spine=[]) → skip
                continue
            raise ValueError(
                f"config theta_groups has no '{group_name}' group.")
        config_names = ctx.theta_groups_cfg[group_name]
        if len(computed_vals) != len(config_names):
            raise ValueError(
                f"[Frame {frame_no}][{group_name}] "
                f"computed theta count ({len(computed_vals)}) != "
                f"config-defined count ({len(config_names)})\n"
                f"  config:   {config_names}\n"
                f"  computed: {computed_vals}")
        for name, val in zip(config_names, computed_vals):
            theta_dict[name] = val
    for name in ctx.fixed_names:                                       # fixed group: not solved — IK angle 0
        theta_dict[name] = 0.0

    if st.sorted_keys is None:
        st.sorted_keys = sorted(theta_dict.keys(), key=lambda k: int(k.replace("theta", "")))
        if st.sorted_keys != ctx.theta_names:
            raise ValueError(f"theta name mismatch: computed {st.sorted_keys} vs config {ctx.theta_names}")
    current_thetas = [theta_dict[k] for k in st.sorted_keys]

    ### Safety Filter (dir/offset → limit clamp → slew-rate)
    thetas_raw    = apply_theta_arrays(current_thetas, ctx.theta_arr, clamping=False)
    thetas_config = apply_theta_arrays(current_thetas, ctx.theta_arr)
    for c in ctx.fixed_cols:                                           # fixed columns: ignore dir/offset/limit clamp, motor value always 0
        thetas_raw[c] = 0.0; thetas_config[c] = 0.0
    motor_thetas  = apply_slew_rate_limit(thetas_config, st.prev_thetas, ctx.per_motor_max_step)
    st.prev_thetas = list(motor_thetas)

    if ee_ori_sink is not None:                                       # ee_ori = FK of the final command angles
        ee_ori_sink.update(hand_dirs_fk(ctx.fk_plan, motor_to_ik(motor_thetas, ctx.theta_arr)))

    return motor_thetas, thetas_raw, thetas_config, spine_local


def ee_ori_vectors(ctx, ee_ori_sink):
    """Return step2_frame's ee_ori_sink ({side: {'fingertip','palm'}} world vectors, magnitude |ee_rest.dir|) as is; zeros if absent."""
    out = {}
    for s in ('R', 'L'):
        v = (ee_ori_sink or {}).get(s)
        out[s] = {'fingertip': np.asarray(v['fingertip'], float) if v else np.zeros(3),
                  'palm': np.asarray(v['palm'], float) if v else np.zeros(3)}
    return out
