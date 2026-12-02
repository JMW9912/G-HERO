"""Step1 Human2Point: one human frame -> one frame of robot points."""
from __future__ import annotations

import math as _mh
import numpy as np
from types import SimpleNamespace

from h2r.retarget.point_estimation import (estimate_waist_point, estimate_head_point_from_gaze,
                                           estimate_shoulder_point, estimate_elbow_point,
                                           estimate_wrist_point, estimate_ee_point,
                                           offset_elbow_consts, offset_elbow_phi_rB, virtual_wrist)
from h2r.retarget.point2robot import _ee_correction


def _nrm(v):
    return _mh.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])


def _anchor_weight(robot_c):
    """robot_c.wrist_anchor_weight (default 1.0) -> float. None or out of range (not 0 <= w <= 1) raises ValueError, same rule as load_config (guards the setattr path)."""
    w = getattr(robot_c, 'wrist_anchor_weight', 1.0)
    if w is None or not 0.0 <= float(w) <= 1.0:
        raise ValueError(f"wrist_anchor_weight = {w!r}: must satisfy 0 <= w <= 1 (1 = absolute human wrist, 0 = shoulder-relative).")
    return float(w)


def build_step1_ctx(rest_human_points, joint_index, robot_c):
    """Static Step1 context (built once before the frame loop).
        rest_human_points : human zero pose (N_human, 3), after robot scaling
        joint_index       : semantic name -> human array index (per-format table from human_config)"""
    human_index = dict(joint_index)

    ## Joint Indexing
    hi = SimpleNamespace(**human_index)
    ji = SimpleNamespace(**robot_c.joint_index)
    robot_upper_index = [ji.Neck, ji.Head,
                         ji.LeftShoulderBase, ji.LeftCollar, ji.LeftShoulder, ji.LeftElbow, ji.LeftWrist, ji.LeftHand,
                         ji.RightShoulderBase, ji.RightCollar, ji.RightShoulder, ji.RightElbow, ji.RightWrist, ji.RightHand]
    robot_whole_index = [ji.Pelvis, ji.Spine1, ji.Spine2, ji.Spine3,
                         ji.Neck, ji.Head,
                         ji.LeftShoulderBase, ji.LeftCollar, ji.LeftShoulder, ji.LeftElbow, ji.LeftWrist, ji.LeftHand,
                         ji.RightShoulderBase, ji.RightCollar, ji.RightShoulder, ji.RightElbow, ji.RightWrist, ji.RightHand]
    filtered_indices = [i for i in robot_upper_index if i is not None]
    robot_upper_index = np.unique(filtered_indices)
    filtered_indices_2 = [i for i in robot_whole_index if i is not None]
    robot_whole_index = np.unique(filtered_indices_2)

    R_waist_type = robot_c.robot_waist_type

    # Build coordinates in robot space
    initial_human_points = rest_human_points
    initial_robot_points = np.array(robot_c.robot_points)

    ## Compensate collar height difference
    if ji.LeftCollar is not None and hi.LeftCollar is not None:
        collar_diff = initial_robot_points[ji.LeftCollar, 1] - initial_human_points[hi.LeftCollar, 1]
        collar_len = _nrm(initial_robot_points[ji.RightShoulder, :] - initial_robot_points[ji.RightCollar, :] ) # robot collar length
    else:
        collar_diff = initial_robot_points[ji.LeftShoulder, 1] - initial_human_points[hi.LeftShoulder, 1]
        collar_len = None
    initial_robot_points[:,1] -= collar_diff

    waist_len = _nrm(initial_robot_points[ji.Spine3, :] - initial_robot_points[ji.Pelvis, :])
    head_len = _nrm(initial_robot_points[ji.Head, :] - initial_robot_points[ji.Neck, :])
    _nh = initial_robot_points[ji.Head, :] - initial_robot_points[ji.Neck, :]
    head_link_axis_local = _nh / (_nrm(_nh) + 1e-12)   # rest neck->head unit vector (~ +y)
    _nw = initial_robot_points[ji.Spine3, :] - initial_robot_points[ji.Pelvis, :]
    waist_link_axis_local = _nw / (_nrm(_nw) + 1e-12)   # rest pelvis->chest unit vector (~ +y)

    chest_offset_rest = initial_human_points[hi.Spine3] - initial_robot_points[ji.Pelvis] # rest offset of the virtual point, stored once (pelvis -> human chest, after collar compensation)

    upperarm_len = _nrm(initial_robot_points[ji.RightElbow, :] - initial_robot_points[ji.RightShoulder, :] )
    forearm_len = _nrm(initial_robot_points[ji.RightWrist, :] - initial_robot_points[ji.RightElbow, :] )
    hand_len = _nrm(initial_robot_points[ji.RightHand, :] - initial_robot_points[ji.RightWrist, :])
    if hand_len < 1e-4:                                    # no EE info (URDF has no hand link)
        hand_len = forearm_len * getattr(robot_c, 'ee_len_ratio', 0.4)   # fall back to a ratio of forearm length

    arm_len = upperarm_len + forearm_len
    _AXV = {'x':[1,0,0],'mx':[-1,0,0],'y':[0,1,0],'my':[0,-1,0],'z':[0,0,1],'mz':[0,0,-1]}
    _collar = ji.LeftCollar is not None
    _cs = getattr(robot_c, 'collar_step1', {}) or {}
    _dg = _cs.get('reach_dir_gate') or {}   # forward-direction gate for collar engagement; missing key / enable false = gate off
    _eeC, _eeD = _ee_correction(robot_c)
    collar_cfg = {}

    _elbow_bend_min = getattr(robot_c, 'elbow_bend_min', 0.12)   # below this the arm is treated as straight
    _elbow_cap_ang  = np.radians(getattr(robot_c, 'elbow_cap_max_dps', 360.0)) * (robot_c.sampling_period/1000.0)

    if _collar:
        for side, _hs, _js in [('L',hi.LeftShoulder,ji.LeftShoulder), ('R',hi.RightShoulder,ji.RightShoulder)]:
            tok = (robot_c.joint_type.get(f"{side}_collar","") or "z").split('_')[0]
            _ta   = getattr(robot_c, 'theta_assignment', {}) or {}
            _grp  = _ta.get('r_arm' if side == 'R' else 'l_arm', {})
            _tk   = next(iter(_grp.values()), None)        # first theta of the chain = collar
            _ti   = getattr(robot_c, 'thetas_info', {}) or {}
            _alim = _ti.get(f"{_tk}_limit") if _tk else None

            collar_cfg[side] = dict(
                side=side, h_S_rest=initial_human_points[_hs],
                h_chest_rest=initial_human_points[hi.Spine3], arm_len=arm_len,
                collar_axis_local=np.array(_AXV.get(tok,[0,0,1]),float),
                reach_margin=_cs.get('reach_margin',0.97), max_speed_dps=_cs.get('max_speed_dps',180.0), # per frame at 30 fps: 90 -> 3 deg, 180 -> 6 deg, 360 -> 12 deg
                ramp_lo=_cs.get('follow_ramp_lo', 0.85), ramp_hi=_cs.get('follow_ramp_hi', 1.0),
                dir_gate=bool(_dg.get('enable', False)), dir_gate_lo=float(_dg.get('lo', 0.5)), dir_gate_hi=float(_dg.get('hi', 0.87)),
                angle_limit=(tuple(_alim) if _alim else None),   # collar limit [min,max]
                theta_dir=_ti.get(f"{_tk}_dir", 'p'),            # sign convention
                dt=robot_c.sampling_period/1000.0, dof=1)
            collar_cfg[side].update(upperarm_len=upperarm_len, forearm_len=forearm_len)     # explicit keys that estimate_shoulder_point would otherwise read with getattr default 0.0
    collar_ns = {s: SimpleNamespace(**cfg) for s, cfg in collar_cfg.items()}   # build SimpleNamespace once instead of per call

    _waist_cap_dps = getattr(robot_c, 'waist_cap_max_dps', 180.0)
    waist_cap_max_ang = np.radians(_waist_cap_dps) * (robot_c.sampling_period / 1000.0)
    waist_joint_type = robot_c.joint_type.get("waist") or robot_c.joint_type.get("2D_waist")
    _waist_rest_link = (np.asarray(robot_c.robot_points, float)[ji.Spine3]
                        - np.asarray(robot_c.robot_points, float)[ji.Pelvis])
    # Waist rotation center: c = config waist_pivot (code frame, relative to Pelvis). Missing or 0DoF -> None (no pivot).
    # Scalar and batch paths use the same precomputed arrays (bit-identical). waist_rest_link is a config rest difference, so it is unaffected by the collar_diff shift.
    _wp = getattr(robot_c, 'waist_pivot', None)
    if _wp is not None and R_waist_type != '0DoF':
        waist_pivot = np.asarray(_wp, float).reshape(3)
        waist_rest_lever = _waist_rest_link - waist_pivot              # rest Spine3 - pivot
        chest_offset_pivot = chest_offset_rest - waist_pivot           # human chest rest - pivot
    else:
        waist_pivot = waist_rest_lever = chest_offset_pivot = None
    # 5DoF 3D waist block rotation center: rest center c3 = config waist_pivot_3d. With the lever c3 - c (relative to the 2D pivot)
    # precomputed, the per-frame 3D center = piv + tilt·(c3 - c) (the 2D tilt carries the 3D center around piv, as in the URDF chain).
    # Missing -> None (3D residual rotates about the Spine3 point).
    _wp3 = getattr(robot_c, 'waist_pivot_3d', None)
    if _wp3 is not None and R_waist_type == '5DoF' and waist_pivot is not None:
        waist_3d_lever = np.asarray(_wp3, float).reshape(3) - waist_pivot
    else:
        waist_3d_lever = None
    _spine_grp = (getattr(robot_c, 'theta_groups', {}) or {}).get("spine", [])
    _ti_w = getattr(robot_c, 'thetas_info', {}) or {}
    waist_limits = [(_ti_w.get(f"{t}_limit", [-180, 180])[0],
                    _ti_w.get(f"{t}_limit", [-180, 180])[1],
                    _ti_w.get(f"{t}_dir", 'p')) for t in _spine_grp]
    waist_3d_limits = waist_limits[2:] if R_waist_type == '5DoF' else []

    ref_index = {"robot_upper": robot_upper_index, "robot_whole": robot_whole_index, "robot_pelvis": ji.Pelvis, "robot_chest": ji.Spine3, "robot_waist_len": waist_len,
                 "human_chest": hi.Spine3, "waist_link_axis_local": waist_link_axis_local, "waist_cap_max_ang":waist_cap_max_ang, "waist_joint_type": waist_joint_type,
                 "waist_3d_limits": waist_3d_limits, "waist_limits": waist_limits, "joint_type": robot_c.joint_type, "waist_rest_link": _waist_rest_link, "chest_offset_rest": chest_offset_rest,
                 "waist_pivot": waist_pivot, "waist_rest_lever": waist_rest_lever, "chest_offset_pivot": chest_offset_pivot,
                 "waist_3d_lever": waist_3d_lever,
                 "waist_branch_hyst_deg": float((getattr(robot_c, 'waist_branch', None) or {}).get('hysteresis_deg', 10.0))}   # hysteresis for the two-branch (F1/F2) waist

    # Offset elbow: missing key -> None (no offset).
    # Per-side constants computed once from the config rows before the collar_diff shift (the shift is a constant y offset so difference vectors are equal, but this avoids ulp drift); the batch path reads the same values.
    _eo = getattr(robot_c, 'elbow_offset', None)
    if _eo:
        _rp0 = np.asarray(robot_c.robot_points, float)
        elbow_off = {}
        for _s, _js, _je, _jw in (('L', ji.LeftShoulder, ji.LeftElbow, ji.LeftWrist), ('R', ji.RightShoulder, ji.RightElbow, ji.RightWrist)):
            _v = _eo.get(_s)
            elbow_off[_s] = None if _v is None else offset_elbow_consts(_rp0[_js], _rp0[_je], _rp0[_jw], _v['d'], _v['m'])
    else:
        elbow_off = None

    return SimpleNamespace(
        hi=hi, ji=ji, human_index=human_index, R_waist_type=R_waist_type,
        initial_robot_points=initial_robot_points, initial_human_points=initial_human_points,
        collar_diff=collar_diff, collar_len=collar_len,
        waist_len=waist_len, head_len=head_len, head_link_axis_local=head_link_axis_local,
        waist_link_axis_local=waist_link_axis_local, chest_offset_rest=chest_offset_rest,
        upperarm_len=upperarm_len, forearm_len=forearm_len, hand_len=hand_len, arm_len=arm_len,
        has_collar=_collar, collar_cfg=collar_cfg, collar_ns=collar_ns, ee_corr=_eeC, ee_dir=_eeD,
        elbow_bend_min=_elbow_bend_min, elbow_cap_ang=_elbow_cap_ang,
        wrist_anchor_weight=_anchor_weight(robot_c),   # wrist anchor weight w (1 = absolute human wrist, 0 = shoulder-relative)
        neck_joint_type=robot_c.joint_type.get('neck'), ref_index=ref_index,
        num_robot_points=initial_robot_points.shape[0],
        elbow_off=elbow_off)   # per-side offset-elbow constants (missing key -> None)

def new_step1_state():
    """Step1 state carried between frames."""
    return SimpleNamespace(prev_chest_ori=None,
                           prev_collar_theta={'L': None, 'R': None},
                           prev_elbow_vec={'L': None, 'R': None},
                           waist_branch={'prev': None})   # two-branch (F1/F2) waist carry-over (updated in place by decompose_waist)

def step1_frame(ctx, st, human_points, ee_frame, robot_points=None, frame_no=0, s2_out=None):
    """One human frame -> one frame of robot points (Step 1: SMPL to robot points).
        human_points : (N_human, 3)  <- modified in place by waist compensation
        ee_frame     : {'spine','head','l_hand','r_hand'}, each 3x3 <- head/l_hand/r_hand modified in place
        robot_points : (N_robot, 3); None starts from a copy of ctx.initial_robot_points
        s2_out       : if a dict and an offset-elbow side exists (ctx.elbow_off), s2_out['rp_s2'] = Step2 input points is set at the end
                       (copy of robot_points with only the offset side's Wrist row replaced by the virtual wrist W_v). Unchanged if no key.
        return       : (human_points, robot_points, chest_ori, ee_frame)"""
    hi, ji = ctx.hi, ctx.ji
    if robot_points is None:
        robot_points = ctx.initial_robot_points.copy()

    """
    input:  R_waist_type, human_points, robot_points, ee_frame['spine'], waist_len (internal) ref_index
    output: human_points, robot_points, chest_ori (robot waist orientation)
    """
    _up = {}
    human_points, robot_points, chest_ori, ee_frame = estimate_waist_point(
        ctx.R_waist_type, human_points, ee_frame, robot_points, ctx.ref_index,
        prev_chest_ori=st.prev_chest_ori, branch_state=st.waist_branch, upper_out=_up)
    st.prev_chest_ori = chest_ori

    ### Neck: neck parent = upper-body orientation (5DoF: clamped chest tilt·X_c = Step2 S_c; otherwise chest_ori)
    robot_points[ji.Head, :] = estimate_head_point_from_gaze(
        ee_frame['head'], robot_points[ji.Neck, :], _up['upper_ori'], ctx.head_len,
        ctx.neck_joint_type, ctx.head_link_axis_local)

    ### Shoulder & Wrist: wrist target W(w) = (1-w)·(S_r + v_h) + w·W_h = S_r + v_h + w·(S_h - S_r)
    ###   (w = wrist_anchor_weight: 0 = shoulder-relative anchoring, 1 = absolute human wrist) -> arm-length and inner clamps
    _inner = abs(ctx.upperarm_len - ctx.forearm_len)   # inner dead zone = |upper arm - forearm| (with or without collar)
    _w = ctx.wrist_anchor_weight
    _eo = ctx.elbow_off                                # offset-elbow side: inner clamp = max(dead zone, D_fold), the fold clamp phi <= pi - eps
    _fold = {s: (_eo[s].D_fold if (_eo is not None and _eo[s] is not None) else 0.0) for s in ('L', 'R')}
    if ji.LeftCollar is not None:
        for side, hi_c, hi_s, hi_w, ji_c, ji_s, ji_w, ji_h, hk in [
            ('L', hi.LeftCollar,  hi.LeftShoulder,  hi.LeftWrist,  ji.LeftCollar,  ji.LeftShoulder,  ji.LeftWrist,  ji.LeftHand,  'l_hand'),
            ('R', hi.RightCollar, hi.RightShoulder, hi.RightWrist, ji.RightCollar, ji.RightShoulder, ji.RightWrist, ji.RightHand, 'r_hand')]:

            _arm_chest_ori = chest_ori if ctx.R_waist_type in ('2DoF_Ori_Adj', '2DoF_Ori', 'Pos_2DoF', 'Pos_3DoF') else ee_frame['spine']
            v_h = human_points[hi_w, :] - human_points[hi_s, :]          # human arm vector (shoulder -> wrist)
            S_rest = robot_points[ji_s, :].copy()
            frame = SimpleNamespace(h_S=human_points[hi_s, :], h_W=human_points[hi_w, :], h_arm_vec=v_h,
                         h_W_target=S_rest + v_h + _w * (human_points[hi_s, :] - S_rest),     # only the intersection target uses W(w) (S_r = S_rest); selection and arm ratio use v_h
                         h_collar=human_points[(hi_c if hi_c is not None else hi.Spine3), :],
                         h_chest=human_points[hi.Spine3, :],
                         h_chest_ori=_arm_chest_ori, r_collar=robot_points[ji_c, :],
                         r_chest_ori=chest_ori, r_S_rest=S_rest)
            robot_points[ji_s, :], _, st.prev_collar_theta[side] = estimate_shoulder_point(
                frame, ctx.collar_ns[side], theta_prev=st.prev_collar_theta[side])
            # One-pass correction: re-clamp target W(w) about the new shoulder point S_new (S_r = S_new). The wrist returned by the function is discarded: it is relative to W1 = the rest shoulder point after this frame's waist compensation (`r_S_rest`).
            S_new = robot_points[ji_s, :]
            robot_points[ji_w, :] = estimate_wrist_point(
                S_new, S_new + v_h + _w * (human_points[hi_s, :] - S_new), ctx.arm_len,
                margin=ctx.collar_cfg[side]['reach_margin'], inner_len=_inner, fold_len=_fold[side])

            robot_points[ji_h, :], _ = estimate_ee_point(robot_points[ji_w, :], human_points[hi_w, :],
                                  ee_frame[hk], ctx.hand_len, ctx.ee_dir[side])
    else:
        for side, hi_s, hi_w, ji_s, ji_w in [('L', hi.LeftShoulder,  hi.LeftWrist,  ji.LeftShoulder,  ji.LeftWrist),
                                             ('R', hi.RightShoulder, hi.RightWrist, ji.RightShoulder, ji.RightWrist)]:
            v_h = human_points[hi_w, :] - human_points[hi_s, :]
            S_r = robot_points[ji_s, :]
            robot_points[ji_w, :] = estimate_wrist_point(S_r, S_r + v_h + _w * (human_points[hi_s, :] - S_r),
                                                         ctx.arm_len, margin=0.97, inner_len=_inner, fold_len=_fold[side])

        ### EE Point estimation
        for side, ji_w, ji_h, hi_w, hk in [
            ('L', ji.LeftWrist,  ji.LeftHand,  hi.LeftWrist,  'l_hand'),
            ('R', ji.RightWrist, ji.RightHand, hi.RightWrist, 'r_hand')]:

            robot_points[ji_h, :], _ = estimate_ee_point(robot_points[ji_w, :], human_points[hi_w, :],
                                ee_frame[hk], ctx.hand_len, ctx.ee_dir[side])

    ### Elbow Position (keep L -> R order); offset side (ctx.elbow_off[side]) uses r_B and W_v
    ###   Batch twin: elbow loop in step1_batch.step1_batch (_offset_phi_rB_b, _virtual_wrist_b). Change both together.
    _wv = {}
    for side, hi_s, hi_e, hi_w, ji_s, ji_w, ji_e in [
        ('L', hi.LeftShoulder,  hi.LeftElbow,  hi.LeftWrist,  ji.LeftShoulder,  ji.LeftWrist,  ji.LeftElbow),
        ('R', hi.RightShoulder, hi.RightElbow, hi.RightWrist, ji.RightShoulder, ji.RightWrist, ji.RightElbow)]:
        _raw, _bend = human_elbow_uni_vec(human_points[hi_s, :], human_points[hi_e, :], human_points[hi_w, :])
        _vec = stabilize_elbow_vec(_raw, _bend, st.prev_elbow_vec[side], ctx.elbow_bend_min, ctx.elbow_cap_ang)
        st.prev_elbow_vec[side] = _vec
        _ns = _eo[side] if _eo is not None else None
        if _ns is None:
            robot_points[ji_e, :] = estimate_elbow_point(frame_no, robot_points[ji_s, :], robot_points[ji_w, :],
                                                         ctx.upperarm_len, ctx.forearm_len, _vec)
        else:
            _S = robot_points[ji_s, :]; _W = robot_points[ji_w, :]
            _Sl = _S.tolist(); _Wl = _W.tolist()                              # Python-float component form (same values and op order -> bit-identical)
            _d0 = _Wl[0] - _Sl[0]; _d1 = _Wl[1] - _Sl[1]; _d2 = _Wl[2] - _Sl[2]
            _phi, _s, _c, _rB = offset_elbow_phi_rB(_d0*_d0 + _d1*_d1 + _d2*_d2, _ns)
            _E = estimate_elbow_point(frame_no, _S, _W, _ns.a, _rB, _vec)   # new array; _S and _W views stay unchanged after assignment
            robot_points[ji_e, :] = _E
            _wv[ji_w] = virtual_wrist(_Sl, _E, _Wl, _s, _c, _ns)
    if _wv and isinstance(s2_out, dict):                               # filled only at the end: frames where the elbow raises ValueError leave s2_out unchanged
        _rp2 = robot_points.copy()
        for _j, _v in _wv.items():
            _rp2[_j, :] = _v
        s2_out['rp_s2'] = _rp2

    return human_points, robot_points, chest_ori, ee_frame


def human_elbow_uni_vec(shoulder, elbow, wrist):
    # Arm line vector (shoulder -> wrist)
    d = wrist - shoulder
    d_vector_unit = d / (_nrm(d) + 1e-12)  # normalized direction

    # Projection of the elbow onto the arm line
    elbow_to_shoulder = elbow - shoulder
    proj_length = np.dot(elbow_to_shoulder, d_vector_unit)
    projection_point = shoulder + proj_length * d_vector_unit

    # Direction from the arm line perpendicular to the elbow
    normal_vector = elbow - projection_point
    normal_vector_perp = _nrm(normal_vector)
    normal_vector_bend = normal_vector_perp / (_nrm(elbow_to_shoulder) + 1e-12)
    if normal_vector_perp < 1e-9:
        return None, 0.0
    return normal_vector / normal_vector_perp , normal_vector_bend

def _cap_unit_vec(u_target, u_prev, max_ang):
    """Limit the per-frame angular change of the l_vec direction to max_ang (rad)."""
    up = np.asarray(u_prev, float); ut = np.asarray(u_target, float)
    n0 = _nrm(up); n1 = _nrm(ut)
    if n0 < 1e-9 or n1 < 1e-9: return ut
    up /= n0; ut /= n1
    ang = np.arccos(min(max(float(np.dot(up, ut)), -1.0), 1.0))  # bit-identical to np.clip for finite values; NaN also gives nan like np.clip. Keep np.arccos (math.acos differs by 1 ulp)
    if ang <= max_ang or ang < 1e-9: return ut
    t = max_ang / ang; s = np.sin(ang)
    u = (np.sin((1-t)*ang)/s)*up + (np.sin(t*ang)/s)*ut
    return u / _nrm(u)

def stabilize_elbow_vec(v_raw, bend, v_prev, bend_min, cap_ang):
    # (1) nearly straight (bend<bend_min) or undefined direction -> keep previous value
    if v_raw is None or bend < bend_min:
        if v_prev is not None: return v_prev
        return v_raw if v_raw is not None else np.array([0.0, 0.0, 1.0])  # first-frame fallback
    if v_prev is None: return v_raw                  # first valid frame
    return _cap_unit_vec(v_raw, v_prev, cap_ang)     # (2) cap sudden changes
