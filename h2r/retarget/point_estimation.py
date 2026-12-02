"""Step1 geometry helpers: waist, head, shoulder (collar), wrist, elbow and EE point estimation."""
from __future__ import annotations

import math as _mh
import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation as R

from h2r.retarget.joint_ik import (estimate_joint_motor_degree,
                                   decompose_waist, _parse_signed_order, decompose_serial,
                                   _clamp_angles)

_EYE_ROWS = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))  # row constants of np.eye(3)[k] (same values)

pelvis_axis=np.array([[1, 0, 0],
                          [0, 1, 0],
                          [0, 0, 1]])

# ==================================================[Waist]===================================================
def estimate_waist_point(R_waist_type, joints_3d, human_ee_frame, robot_points, ref_index, prev_chest_ori=None, branch_state=None,
                         upper_out=None):
    """upper_out: if a dict, 'upper_ori' is set to the upper-body (neck parent) orientation: for 5DoF the clamped chest tilt·X_c,
    for other types the same object as the returned robot_chest_ori. The returned 4-tuple is unchanged."""
    idx_robot_upper = ref_index["robot_upper"]
    idx_robot_whole = ref_index["robot_whole"]
    idx_robot_pelvis = ref_index["robot_pelvis"]
    idx_robot_chest = ref_index["robot_chest"]
    idx_human_chest = ref_index["human_chest"]
    len_robot_waist = ref_index["robot_waist_len"]

    human_chest_ori = human_ee_frame['spine']
    # Waist rotation center: piv = Pelvis + c. Without the key (.get -> None) every block below uses the no-pivot formula.
    c_piv = ref_index.get("waist_pivot")
    piv = None if c_piv is None else robot_points[idx_robot_pelvis, :] + c_piv

    if R_waist_type == '0DoF':
        robot_chest_ori = pelvis_axis                  # fixed waist (no rotation)
    elif not ref_index["waist_joint_type"]:
        raise ValueError("1DoF waist but joint_type.waist is empty.")

    if R_waist_type in ('1DoF', 'Pos_1DoF'):
        wjt   = ref_index["waist_joint_type"]
        axes, signs = _parse_signed_order(wjt.split('_', 1)[0])
        link_base   = wjt.split('_')[2].replace('m', '')
        u_waist = np.asarray(ref_index["waist_link_axis_local"], float)

        if axes[0] == link_base:          # axis parallel to link -> twist (follow orientation)
            _, R_partial = decompose_serial(human_chest_ori, wjt, R_parent=pelvis_axis)
            robot_chest_ori = pelvis_axis @ R_partial
        else:                             # axis perpendicular to link -> position (project target onto the plane normal to the rotation axis)
            a = np.zeros(3); a['xyz'.index(axes[0])] = signs[0]
            dir_spine3, _ = vector_dir_dis(robot_points[idx_robot_pelvis, :], joints_3d[idx_human_chest, :])
            pu = u_waist    - np.dot(u_waist, a) * a
            pt = dir_spine3 - np.dot(dir_spine3, a) * a
            ang = float(np.arctan2(np.dot(_cross(pu, pt), a), np.dot(pu, pt)))
            _lim = ref_index.get("waist_limits") or []
            if _lim and _lim[0]:                                   # apply limits, same rule as Step2 decompose_waist
                ang = np.radians(_clamp_angles([float(np.degrees(ang))], [_lim[0]])[0])
            robot_chest_ori = R.from_rotvec(a * ang).as_matrix()

        if prev_chest_ori is not None:
            robot_chest_ori = _so3_cap(robot_chest_ori, prev_chest_ori, ref_index["waist_cap_max_ang"])

        if piv is None:
            robot_points[idx_robot_chest, :] = (robot_points[idx_robot_pelvis, :]
                                                + (robot_chest_ori @ u_waist) * len_robot_waist)
            robot_points[idx_robot_upper, :] = apply_rigid_rotation(
                robot_points[idx_robot_upper, :], robot_chest_ori, robot_points[idx_robot_pelvis, :])
        else:                                                          # pivot rotation: chest = piv + R·lever, upper body rotates about piv
            robot_points[idx_robot_chest, :] = piv + robot_chest_ori @ ref_index["waist_rest_lever"]
            robot_points[idx_robot_upper, :] = apply_rigid_rotation(robot_points[idx_robot_upper, :], robot_chest_ori, piv)
        

    if R_waist_type in ('Pos_2DoF', 'Pos_3DoF'):
        dir_spine3, _ = vector_dir_dis(robot_points[idx_robot_pelvis, :], joints_3d[idx_human_chest, :])
        u = ref_index["waist_link_axis_local"]
        _, robot_chest_ori = decompose_waist(
            ref_index["joint_type"], dir_spine3 * len_robot_waist,
            human_chest_ori, pelvis_axis, waist_rest_link=ref_index.get("waist_rest_link"), limits=ref_index.get("waist_limits"),
            branch_state=branch_state, hysteresis_deg=ref_index.get("waist_branch_hyst_deg", 0.0))   # two-branch (F1/F2) waist carry-over

        # _e = R.from_matrix(robot_chest_ori).as_euler('xyz', degrees=True)
        # print(f"[DIAG chest_ori] {R_waist_type} euler(xyz)deg={np.round(_e,1)}  dir={np.round(dir_spine3,2)}")
        # ── cap abrupt per-frame chest orientation change (SO3 geodesic safety net); suppresses residual jumps near singularities ──
        if prev_chest_ori is not None:
            robot_chest_ori = _so3_cap(robot_chest_ori, prev_chest_ori, ref_index["waist_cap_max_ang"])
        
        if piv is None:
            robot_points[idx_robot_chest, :] = robot_points[idx_robot_pelvis, :] + (robot_chest_ori @ u) * len_robot_waist
            robot_points[idx_robot_upper, :] = apply_rigid_rotation(robot_points[idx_robot_upper, :], robot_chest_ori, robot_points[idx_robot_pelvis, :])
        else:                                                          # pivot rotation
            robot_points[idx_robot_chest, :] = piv + robot_chest_ori @ ref_index["waist_rest_lever"]
            robot_points[idx_robot_upper, :] = apply_rigid_rotation(robot_points[idx_robot_upper, :], robot_chest_ori, piv)

    if R_waist_type in ('2DoF', '2DoF_Ori_Adj', '5DoF'):
        dir_spine3, _ = vector_dir_dis(robot_points[idx_robot_pelvis, :], joints_3d[idx_human_chest, :])
        robot_points[idx_robot_chest, :] = robot_points[idx_robot_pelvis, :] + (dir_spine3) * len_robot_waist
        _ , _, robot_chest_ori, _=estimate_joint_motor_degree(robot_points[idx_robot_chest, :] - robot_points[idx_robot_pelvis, :], pelvis_axis, ref_index["waist_joint_type"])
        if R_waist_type == '2DoF_Ori_Adj' and prev_chest_ori is not None:
            robot_chest_ori = _so3_cap(robot_chest_ori, prev_chest_ori, ref_index["waist_cap_max_ang"])
            if piv is None:
                robot_points[idx_robot_chest, :] = robot_points[idx_robot_pelvis, :] + (robot_chest_ori @ ref_index["waist_link_axis_local"]) * len_robot_waist

        if piv is None:
            robot_points[idx_robot_upper, :] = apply_rigid_rotation(robot_points[idx_robot_upper, :], robot_chest_ori, robot_points[idx_robot_pelvis, :])
        else:                                                          # pivot rotation: re-place the chest point from R (with or without cap), upper body about piv
            robot_points[idx_robot_chest, :] = piv + robot_chest_ori @ ref_index["waist_rest_lever"]
            robot_points[idx_robot_upper, :] = apply_rigid_rotation(robot_points[idx_robot_upper, :], robot_chest_ori, piv)
    
   
    ### Spine 5 DoF: 3 DOF Orientation in 2nd waist
    if R_waist_type == '5DoF':
        # URDF chain: chest = tilt · X (3D block after the 2D block) -> clamp the local residual X and map back to a world rotation
        X = robot_chest_ori.T @ human_chest_ori
        X_c = _clamp_serial_ori(X,  ref_index["joint_type"].get("3D_waist"),
                                np.eye(3), ref_index["waist_3d_limits"])   # clamp the upper 3D waist
        upper_ori = robot_chest_ori @ X_c                                     # clamped chest (= Step2 S_c)
        apply_rot = upper_ori @ robot_chest_ori.T                            # applied to upper-body points (already rotated by tilt) about the 3D center
        lever3 = ref_index.get("waist_3d_lever")                             # 3D block rotation center
        if lever3 is None:                                                   # none -> about the chest point (Spine3)
            ctr3 = robot_points[idx_robot_chest, :]
        else:                                                                # rest 3D center carried around piv by tilt
            ctr3 = piv + robot_chest_ori @ lever3
        robot_points[idx_robot_upper, :] = apply_rigid_rotation(robot_points[idx_robot_upper, :], apply_rot, ctr3)
        
    ### Spine 3 DOF Orientation
    if R_waist_type in ('3DoF', '3DoF_Pos_Adj'):
        robot_points[idx_robot_whole, :] = apply_rigid_rotation(robot_points[idx_robot_whole, :], human_chest_ori, robot_points[idx_robot_pelvis, :])
        robot_chest_ori = human_chest_ori


    ### Spine 3 DOF Human point adjustment
    if R_waist_type in ('0DoF','1DoF', 'Pos_1DoF', '3DoF_Pos_Adj', 'Pos_2DoF', 'Pos_3DoF'):
        if piv is None:
            virtual_chest = robot_points[idx_robot_pelvis, :] + robot_chest_ori @ ref_index["chest_offset_rest"]
        else:
            virtual_chest = piv + robot_chest_ori @ ref_index["chest_offset_pivot"]
        adj_point = joints_3d[idx_human_chest, :] - virtual_chest
        joints_3d[:, :] = joints_3d[:, :] - adj_point
    ### Spine 2 DOF Human orientation adjustment
    if R_waist_type in ('0DoF','1DoF', 'Pos_1DoF', '2DoF_Ori_Adj', '2DoF_Ori', 'Pos_2DoF', 'Pos_3DoF'):
        apply_rot_human = robot_chest_ori @ human_chest_ori.T
        joints_3d[:, :] = apply_rigid_rotation(joints_3d[:, :] , apply_rot_human, joints_3d[idx_human_chest, :])
        for key in ('head', 'l_hand', 'r_hand'):    # correct EE target orientations with the same rotation (left multiply); 'spine' excluded
              human_ee_frame[key] = apply_rot_human @ human_ee_frame[key]

    if upper_out is not None:
        upper_out['upper_ori'] = upper_ori if R_waist_type == '5DoF' else robot_chest_ori
    return joints_3d, robot_points, robot_chest_ori, human_ee_frame


# ── 3) Main: collar shoulder point estimation ─────────────────────────────────
def estimate_elbow_point(i, A, B, r_A, r_B, direction_vector):
    """Point on the intersection circle of spheres (A,r_A) and (B,r_B) farthest along direction_vector (the elbow).
    The directional projection on the circle is a·cosθ+b·sinθ -> closed-form maximum at θ*=atan2(b,a) (no sampling)."""
    eps = 1e-6
    A = np.asarray(A, float); B = np.asarray(B, float)
    d = _nrm(A - B)
    if d > r_A + r_B + eps:
        raise ValueError(f"No contact, d is {d}, R is {r_A},{r_B} and plus {r_A + r_B}")
    elif abs((r_A + r_B) - d) <= eps:
        d_AB = (B - A) / d
        return A + r_A * d_AB

    # Intersection circle center C, radius r_circle
    C = A + ((r_A**2 - r_B**2 + d**2) / (2 * d)) * (B - A) / d
    val = r_A**2 - float(np.dot(C - A, C - A))
    r_circle = np.sqrt(max(val, 0.0))

    # Orthonormal basis of the circle plane (tangent1/2 chosen by a fixed rule so results are reproducible)
    normal_vec = (B - A) / d
    min_idx = int(np.argmin(np.abs(normal_vec)))
    reference_vec = _EYE_ROWS[min_idx]
    tangent1 = _cross(normal_vec, reference_vec); tangent1 /= _nrm(tangent1)
    tangent2 = _cross(normal_vec, tangent1);      tangent2 /= _nrm(tangent2)

    # max_θ  direction·(C + r cosθ t1 + r sinθ t2) = (dir·C) + a cosθ + b sinθ
    a = r_circle * float(np.dot(direction_vector, tangent1))
    b = r_circle * float(np.dot(direction_vector, tangent2))
    R = _mh.hypot(a, b)
    if R < 1e-12:                                    # direction orthogonal to the circle plane -> any point on the circle
        return C + r_circle * tangent1
    cos_t, sin_t = a / R, b / R                      # θ*=atan2(b,a)
    return C + r_circle * (cos_t * tangent1 + sin_t * tangent2)


# Fold-angle margin ε (deg) for the offset elbow: Step1 stops folding at φ ≤ π − ε.
#   At φ = π, for robots with a straight rest arm, W_v lies on the upper-arm line and Step2 cannot observe upper-arm roll (held by joint_ik _SING_EPS). ε is small enough not to change the pose and large enough to keep W_v off the upper-arm line.
OFFSET_FOLD_MARGIN_DEG = 0.25

# Offset-elbow m·u0 guard: if |m·u0| exceeds this, raise ValueError (below it, m is projected and used).
#   A shoulder point off the upper-arm roll axis gives |m·u0| > 0.
OFFSET_M_DOT_MAX = 0.2

# ── Offset elbow (dog-leg). Batch twins: step1_batch._offset_phi_rB_b, _virtual_wrist_b (bit-identical) ──
#   Dot products and norms use component form summed left to right ((p0+p1)+p2), transcendental functions use math.*, clip uses min(max(·)). Change the batch twin together with any formula or parenthesization.

def offset_elbow_consts(S0, E0, W0, d, m, margin_deg=None):
    """rest points S0, E0 (= F_r), W0 + keys d (signed) and m (rest code frame) -> per-side constants (computed once at load). All returned values are Python floats.
    margin_deg = fold-angle margin ε (deg; None -> module constant OFFSET_FOLD_MARGIN_DEG, read at call time)."""
    S0 = np.asarray(S0, float); E0 = np.asarray(E0, float); W0 = np.asarray(W0, float); m = np.asarray(m, float)
    d = float(d)
    ue = E0 - S0; a = _nrm(ue); u0 = ue / a
    mu = m[0]*u0[0] + m[1]*u0[1] + m[2]*u0[2]
    # m is projected onto the upper arm S->E0 (m0 = m − (m·u0)u0). On robots whose shoulder point S lies off the roll axis, S->E0 is tilted
    # relative to the roll axis, so the key m (perpendicular to the roll axis) is not orthogonal to u0.
    # When |m·u0| is tiny the projection changes nothing. The guard rejects only implausible configs (m within 60° of the upper arm).
    if abs(mu) > OFFSET_M_DOT_MAX:
        raise ValueError(f"elbow_offset m is too parallel to the upper arm (|m·u0| = {abs(mu):.4f} > {OFFSET_M_DOT_MAX}): inconsistent config")
    m0 = m - mu * u0; m0 = m0 / _nrm(m0)
    n0 = _cross(u0, m0)
    pv = W0 - E0
    p_u = float(pv[0]*u0[0] + pv[1]*u0[1] + pv[2]*u0[2])
    p_m = float(pv[0]*m0[0] + pv[1]*m0[1] + pv[2]*m0[2])
    p_n = float(pv[0]*n0[0] + pv[1]*n0[1] + pv[2]*n0[2])
    q_u, q_m, q_n = p_u, p_m - d, p_n
    A = a * q_u + d * q_m; B = d * q_u - a * q_m
    rho = _mh.hypot(A, B)
    if rho < 1e-12:
        raise ValueError("elbow_offset: ρ = 0 (degenerate rest)")
    qq = q_u * q_u + q_m * q_m + q_n * q_n
    base = _mh.atan2(B, A); K = a * a + d * d + qq
    # Fold distance D_fold with angle margin ε: φ(D) = base + acos((D² − K)/(2ρ)), φ ∈ [base, base + π], decreasing in D.
    # φ = π − ε ⇔ D² = K + 2ρ·cos(π − ε − base) = K − 2ρ·cos(base + ε) (computed in the latter form; ε = 0 gives the unmargined formula bit for bit).
    # The Step1 inner wrist clamp (estimate_wrist_point fold_len) enforces |W − S| ≥ D_fold, hence φ ≤ π − ε (plus the phi_max rounding guard below).
    # A clamp exists ⇔ base + π > π − ε ⇔ base > −ε (otherwise φ ≤ base + π ≤ π − ε -> 0). If base + ε ≥ π (minimum φ = base already ≥ π − ε,
    # does not occur for real arms), cap the cos argument at π so D_fold² = K + 2ρ = max D (φ = base; the guard cuts at π − ε).
    eps = _mh.radians(OFFSET_FOLD_MARGIN_DEG if margin_deg is None else float(margin_deg))
    if base > -eps:
        _t = base + eps
        _t = _mh.pi if _t > _mh.pi else _t
        _f2 = K - 2.0 * rho * _mh.cos(_t)
        D_fold = _mh.sqrt(_f2 if _f2 > 0.0 else 0.0)
    else:
        D_fold = 0.0
    return SimpleNamespace(a=float(a), d=d, p_u=p_u, p_m=p_m, p_n=p_n, q_u=q_u, q_m=q_m, q_n=q_n, A=A, B=B,
                           rho=rho, base=base, K=K, r0=d * d + qq, D_fold=float(D_fold), phi_max=_mh.pi - eps)


def offset_elbow_phi_rB(D2, ns):
    """D² = |W−S|² (component sum) -> (φ, sin φ, cos φ, r_B = |W−E|). φ = base + acos(clip((D² − K)/(2ρ)))."""
    x = (D2 - ns.K) / (2.0 * ns.rho)
    x_c = min(max(x, -1.0), 1.0)
    phi = ns.base + _mh.acos(x_c)
    phi = ns.phi_max if phi > ns.phi_max else phi    # φ ≤ π − ε guard: maps ulp overshoot at D = D_fold and x < −1 clipping to π − ε (NaN passes through)
    s = _mh.sin(phi); c = _mh.cos(phi)
    rB2 = ns.r0 + 2.0 * ns.d * (ns.q_u * s + ns.q_m * c)
    return phi, s, c, _mh.sqrt(rB2 if rB2 > 0.0 else 0.0)


def _f3(v):
    """3-vector -> three Python floats (ndarray via tolist: exact values, no conversion rounding)."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if type(v) is list and type(v[0]) is float and type(v[1]) is float and type(v[2]) is float:
        return v                                       # Python float list passed by the caller (step1_frame) via tolist
    return [float(v[0]), float(v[1]), float(v[2])]


def virtual_wrist(S, E, W, s, c, ns):
    """Virtual wrist used only as Step2 input: W_v = E + R_roll·R_n(φ)·(W0−E0). Returns a copy of W if |w⊥|² < 1e-18 (wrist on the roll line).
    Written in Python-float component form for speed. Per-component operations and association order match the numpy form, so results are bit-identical
    (elementwise IEEE arithmetic = Python float arithmetic; norm uses the same (p0+p1)+p2 + math.sqrt as _nrm; cross product uses the _cross component form);
    also bit-identical to the batch twin step1_batch._virtual_wrist_b."""
    S0, S1, S2 = _f3(S); E0, E1, E2 = _f3(E); W0, W1, W2 = _f3(W)
    u0 = E0 - S0; u1 = E1 - S1; u2 = E2 - S2
    nu = _mh.sqrt(u0*u0 + u1*u1 + u2*u2)
    u0 = u0 / nu; u1 = u1 / nu; u2 = u2 / nu
    w0 = W0 - E0; w1 = W1 - E1; w2 = W2 - E2
    wu = w0*u0 + w1*u1 + w2*u2
    p0 = w0 - wu * u0; p1 = w1 - wu * u1; p2 = w2 - wu * u2
    n2 = p0*p0 + p1*p1 + p2*p2
    if n2 < 1e-18:
        return np.array(W, dtype=float, copy=True)
    cm = ns.d + ns.q_u * s + ns.q_m * c
    qn = ns.q_n
    x0 = u1*p2 - u2*p1; x1 = u2*p0 - u0*p2; x2 = u0*p1 - u1*p0          # _cross(u, wp)
    m0 = (cm * p0 - qn * x0) / n2; m1 = (cm * p1 - qn * x1) / n2; m2 = (cm * p2 - qn * x2) / n2
    n0 = u1*m2 - u2*m1; n1 = u2*m0 - u0*m2; n2_ = u0*m1 - u1*m0          # _cross(u, m)
    ku = ns.p_u * c - ns.p_m * s; km = ns.p_u * s + ns.p_m * c; kn = ns.p_n
    return np.array([E0 + ku * u0 + km * m0 + kn * n0,
                     E1 + ku * u1 + km * m1 + kn * n1,
                     E2 + ku * u2 + km * m2 + kn * n2_])

def estimate_wrist_point(shoulder, target_wrist, arm_len, margin=0.95, inner_len=0.0, inner_margin=1.05, fold_len=0.0):
    """Wrist placement: keep the shoulder-to-target direction but clamp |wrist - shoulder| into the robot reach annulus.
       outer = arm_len·margin           (avoids the fully-extended-arm singularity)
       inner = max(inner_len·inner_margin, fold_len)   (=|upper arm - forearm|, avoids the dead zone where the two spheres do not intersect; fold_len = offset-elbow
              D_fold, the fold clamp φ ≤ π − ε. Default 0.0 -> max(x, 0.0) = x for x ≥ 0, i.e. no effect)
       inner_len=0 -> no inner clamp. Batch twin: step1_batch._wrist_b (same Python-float lo expression)."""
    S = np.asarray(shoulder, float)
    W = np.asarray(target_wrist, float)
    d = W - S; dlen = _nrm(d)
    if dlen < 1e-9:
        return W.copy()
    hi = arm_len * margin
    lo = min(max(inner_len * inner_margin, fold_len), hi)   # larger of dead zone and fold distance, but not above hi
    dlen_c = min(max(dlen, lo), hi)                 # clamp to [lo, hi]
    wrist_point = S + d * (dlen_c / dlen)
    return wrist_point

def estimate_ee_point(robot_wrist, human_wrist, human_ee_ori, hand_len, ee_rest_dir, tol=1e-6):
    """
    EE (hand) point + orientation: hand_len from the wrist along the link axis of the EE orientation.
    Case 1: reached (robot_wrist ≈ human_wrist): EE orientation = human EE orientation; EE point along the link direction.
    Case 2: not reached (wrist clamped): align the link axis with (robot_wrist -> human_wrist), extending slightly,
        and return that corrected orientation, which Step2 then follows instead of the human wrist orientation.
    """

    rw = np.asarray(robot_wrist, float)
    R  = np.asarray(human_ee_ori, float)
    u  = np.asarray(ee_rest_dir, float)
    ax = R @ u
    n  = _nrm(ax)
    link_dir = ax / n if n > 1e-12 else u / (_nrm(u) + 1e-12)
    return rw + link_dir * hand_len, R


def estimate_head_point_from_gaze(human_head_ori, robot_neck, R_parent, head_len, neck_jt_str, link_axis_local):
    _, R_partial = decompose_serial(human_head_ori, neck_jt_str, R_parent=R_parent)
    Rp = np.asarray(R_parent, float)
    head_dir = Rp @ R_partial @ np.asarray(link_axis_local, float)
    nrm = _nrm(head_dir)
    head_dir = head_dir / nrm if nrm > 1e-9 else np.asarray(link_axis_local, float)
    return np.asarray(robot_neck, float) + head_dir * head_len



def vector_dir_dis(point1, point2):
    # direction vector point1 -> point2
    direction_vector = point2 - point1
    direction_vector /= _nrm(direction_vector)  # normalize

    # distance between point1 and point2
    distance = _nrm(point2 - point1)

    return direction_vector, distance

def apply_rigid_rotation(upper_body_joints, R_spine, p_spine):
    """
    Rotate the upper-body joints rigidly by the rotation matrix about the pivot point (e.g. Spine3).
    """
    # move pivot to the origin
    relative_points = upper_body_joints - p_spine
    rotated_relative_points = relative_points @ R_spine.T
    # move back
    final_rotated_joints = rotated_relative_points + p_spine
    # final_rotated_joints = rotated_relative_points
    return final_rotated_joints


# ==================================================[Collar]===================================================
def _smoothstep(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)          # zero slope at both ends -> C1 at the boundaries

# ==================================================[Waist]===================================================
def _so3_cap(R_target, R_prev, max_ang):
    """Limit the chest orientation change from the previous frame to max_ang (rad) (SO(3) geodesic cap)."""
    Rt = np.asarray(R_target, float); Rp = np.asarray(R_prev, float)
    rotvec = R.from_matrix(Rp.T @ Rt).as_rotvec()      # relative rotation = axis × angle
    angle  = _nrm(rotvec)
    if angle > max_ang and angle > 1e-12:
        return Rp @ R.from_rotvec(rotvec * (max_ang / angle)).as_matrix()   # keep the axis, shrink the angle
    return Rt

def _clamp_serial_ori(R_target, joint_type_str, R_parent, limits):
    """Clamp a serial-axis orientation to the joint limits -> reachable orientation."""
    R_mat = np.asarray(R_target, float)
    if R_parent is not None:
        R_mat = np.asarray(R_parent, float).T @ R_mat
    order = (joint_type_str or "").split('#')[0].strip().split('_', 1)[0]
    axes, signs = _parse_signed_order(order); k = len(axes)
    if k == 0: return np.asarray(R_target, float) 
    fill = [a for a in 'xyz' if a not in axes]
    seq  = ''.join((list(axes) + fill)[:3]).upper()
    ang  = R.from_matrix(R_mat).as_euler(seq, degrees=False)
    ang_kept = np.zeros(3); ang_kept[:k] = ang[:k]
    for i in range(min(k, len(limits or []))):
        lim = limits[i]
        if lim is None: continue
        low, high, d = lim
        s = np.degrees(ang[i]) * signs[i]
        m = -s if d == 'm' else s; m = min(max(m, low), high)
        ang_kept[i] = np.radians((-m if d == 'm' else m) / signs[i])
    Rp = R.from_euler(seq, ang_kept).as_matrix()
    return Rp if R_parent is None else np.asarray(R_parent, float) @ Rp

# ==================================================[EE]===================================================

def _cross(a, b):
    return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
def _nrm(v):
    return _mh.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])

def _slerp_on_sphere(S_from, S_to, t, C, radius):
    """Slerp on the sphere centered at C from S_from to S_to by ratio t (0..1), keeping the radius."""
    v0 = np.asarray(S_from, float) - C; v1 = np.asarray(S_to, float) - C
    n0 = _nrm(v0); n1 = _nrm(v1)
    if n0 < 1e-9 or n1 < 1e-9:
        return np.asarray(S_to, float)
    u0 = v0 / n0; u1 = v1 / n1
    ang = _mh.acos(min(max(float(np.dot(u0, u1)), -1.0), 1.0))  # bit-identical to np.clip for finite values; NaN also gives nan like np.clip
    if ang < 1e-9:
        return C + u1 * radius
    s = _mh.sin(ang)
    u = (_mh.sin((1 - t) * ang) / s) * u0 + (_mh.sin(t * ang) / s) * u1
    return C + u / _nrm(u) * radius

def _cap_on_sphere(S_target, prev_S, C, radius, max_ang):
    """Limit the angular motion on the sphere relative to the previous shoulder to max_ang."""
    if prev_S is None:
        return S_target
    v0 = np.asarray(prev_S, float) - C; v1 = np.asarray(S_target, float) - C
    n0 = _nrm(v0); n1 = _nrm(v1)
    if n0 < 1e-9 or n1 < 1e-9:
        return S_target
    ang = _mh.acos(min(max(float(np.dot(v0/n0, v1/n1)), -1.0), 1.0))  # bit-identical to np.clip for finite values; NaN also gives nan like np.clip
    if ang <= max_ang or ang < 1e-9:
        return S_target
    return _slerp_on_sphere(prev_S, S_target, max_ang / ang, C, radius)

def collar_angle_deg(S, S_rest, C, a):
    """Collar joint angle [deg] of shoulder point S on the 1-DoF constraint circle.
        Measured as a signed angle about the collar axis a, with the rest pose (S_rest) at 0°."""
    u0 = S_rest - C; u0 = u0 - np.dot(u0, a) * a          # rest direction (projected onto the plane ⊥a)
    u1 = S - C; u1 = u1 - np.dot(u1, a) * a          # current direction
    u0 /= _nrm(u0) + 1e-12
    u1 /= _nrm(u1) + 1e-12
    collar_degree = np.degrees(np.arctan2(np.dot(_cross(u0, u1), a), np.dot(u0, u1)))
    return collar_degree  # signed angle about a

def clamp_collar_point(S, S_rest, C, a, radius, limit, dir_sign=1.0):
    """If the collar angle of shoulder point S is outside limit [deg], move it back to the limit angle.
        limit=[min,max] is in motor convention (sign applied). Inside the range, S passes unchanged."""
    if limit is None:
        return S
    motor    = dir_sign * collar_angle_deg(S, S_rest, C, a)    # geometric angle -> motor angle
    motor_cl = min(max(motor, limit[0]), limit[1])             # clamp to limits
    if abs(motor_cl - motor) < 1e-9:
        return S                                               # within range -> unchanged
    theta = np.radians(dir_sign * motor_cl)                    # motor angle -> geometric angle (rad)
    S_cl  = C + R.from_rotvec(a * theta).as_matrix() @ (S_rest - C)   # rotate rest about a
    v = S_cl - C; v = v - np.dot(v, a) * a                     # ensure the point lies on the constraint circle
    return C + v / (_nrm(v) + 1e-12) * radius

def circle_points_and_Plane_dyn(i, cross_circle_points, circle_info, n, failure_logs=None):
    # cross_circle_points and func_states (always True) are legacy/no-op, kept for caller compatibility
    """Intersect the two-sphere intersection circle with the plane of normal n through collar C -> 2 candidate points."""
    func_states = True
    n = np.asarray(n, float); n = n / (_nrm(n) + 1e-12)
    cc = circle_info['cross_circle']; cB = circle_info['sphere_B']
    t1, t2, ctr, rad = cc['tangent1'], cc['tangent2'], cc['center'], cc['radius']
    value_A = float(np.dot(t1, n))                              # ← t1[axis1]
    value_B = float(np.dot(t2, n))                              # ← t2[axis1]
    value_C = float(np.dot(cB['center'] - ctr, n)) / rad       # ← (C−ctr)[axis1]/rad
    R_amp = np.hypot(value_A, value_B)
    phi = np.arctan2(value_B, value_A)
    if abs(value_C) > R_amp:                                    # plane misses the circle -> closest point (closed form)
        sp = closest_circle_point_to_plane(cc, n, cB['center'], rad, value_A, value_B, value_C, phi)
        return np.tile(sp, (2, 1)), 0, 0, func_states
    th1 = np.arccos(value_C / R_amp) + phi
    th2 = -np.arccos(value_C / R_amp) + phi
    cands = np.array([ctr + rad*np.cos(t)*t1 + rad*np.sin(t)*t2 for t in (th1, th2)])
    return cands, th1, th2, func_states

def realign_select_vec_dyn(arm_dir, a, side):
    """Project the arm onto the plane ⊥a to build the selection vector (-Z). side sets the left/right sign."""
    a = np.asarray(a, float); a = a / (_nrm(a) + 1e-12)
    v = np.asarray(arm_dir, float) - np.dot(arm_dir, a) * a     # project onto the plane ⊥a
    if _nrm(v) < 1e-9:
        return None
    X_new = v / _nrm(v)
    if side == 'R':
        X_new = -X_new                                         # mirror for the right side
    Z_new = _cross(X_new, a)                                  # ← Y_new=base_Y → a
    return -Z_new / (_nrm(Z_new) + 1e-12)            # shoudler_vec = -Z

def estimate_shoulder_point(frame, cfg, theta_prev=None, return_viz=False):
    f  = SimpleNamespace(**frame) if isinstance(frame, dict) else frame
    cf = SimpleNamespace(**cfg)   if isinstance(cfg, dict)   else cfg
    side   = getattr(cf, 'side', 'R')
    margin = getattr(cf, 'reach_margin', 0.97)
    max_speed_dps = getattr(cf, 'max_speed_dps', 90.0)
    dt      = getattr(cf, 'dt', 1.0/30.0)
    ramp_lo = getattr(cf, 'ramp_lo', 0.85)
    ramp_hi = getattr(cf, 'ramp_hi', 1.0)
    Rco    = np.asarray(getattr(f, 'collar_ori', f.r_chest_ori), float)
    a      = Rco @ np.asarray(cf.collar_axis_local, float)
    a      = a / (_nrm(a) + 1e-12)
    C      = np.asarray(f.r_collar, float)
    W      = np.asarray(f.h_W, float); H_S = np.asarray(f.h_S, float)
    S_rest = np.asarray(f.r_S_rest, float)
    C      = C + np.dot(S_rest - C, a) * a               # circle center = C moved along collar axis a to the rest shoulder height (no assumption that the plane ⊥a passes through C)
    # The human arm vector h_arm_vec (= v_h) is used only for candidate selection (realign_select_vec_dyn) and the arm ratio r; the wrist target W of the two-sphere
    # intersection is h_W_target (wrist anchor weight w: S_rest + v_h + w·(S_h − S_rest); w=1 is the absolute human wrist). Without the key:
    # S_rest + h_arm_vec (shoulder-relative; S_rest = rest shoulder point after this frame's waist compensation, `r_S_rest`).
    v_arm  = getattr(f, 'h_arm_vec', None)
    if v_arm is not None:
        v_arm = np.asarray(v_arm, float)
        _Wt = getattr(f, 'h_W_target', None)
        W = np.asarray(_Wt, float) if _Wt is not None else S_rest + v_arm
    else:
        v_arm = W - H_S                                   # no key -> absolute human wrist
    l_RCS  = float(_nrm(S_rest - C))
    arm    = cf.arm_len
    # [CAP localization] State (theta_prev) is stored as the chest-local shoulder direction -> restore global prev_S.
    prev_S = (C + Rco @ np.asarray(theta_prev, float)) if theta_prev is not None else None

    # 0) H_reach: human collar->shoulder (chest frame) projected onto the robot constraint circle = shoulder that follows the human
    Rh       = np.asarray(getattr(f, 'h_chest_ori'), float)
    h_collar = np.asarray(getattr(f, 'h_collar', f.h_chest), float)
    u_local  = Rh.T @ (H_S - h_collar)
    dir_r    = Rco @ u_local 
    dir_r    = dir_r - np.dot(dir_r, a) * a              # project onto the constraint plane (⊥a)
    nrm      = _nrm(dir_r)
    H_reach  = (C + dir_r / nrm * l_RCS) if nrm > 1e-9 else S_rest.copy()

    # 1) S_reach: two-sphere intersection ∩ collar plane -> -Z selection (stable, independent of H_reach)
    _cand_star = None
    cross_pts, ok, whole = compute_circle_of_intersection(W, arm*margin, C, l_RCS)
    if whole is not None:
        sel = realign_select_vec_dyn(v_arm, a, side)
        cands, _, _, ok = circle_points_and_Plane_dyn(0, cross_pts, whole, a)
        S_reach, _ = point_select(cands, whole['cross_circle']['center'], sel, prev_S)
        if return_viz and np.allclose(cands[0], cands[1]):  # (B) fallback (viz only): the two candidates collapse = circles do not intersect
            _cand_star = cands[0].copy()   # P* = closed-form closest point actually used (the collapsed candidates are that point)
    else:
        # Two-sphere non-intersection fallback: outside (wrist sphere far away) -> point on the collar circle closest to the wrist; inside (wrist sphere contains the collar circle,
        # |C − W| < |rA − l_RCS|) -> farthest point, because the closest point is antipodal and flips ~180° from frame to frame. The test uses the same quantities as
        # compute_circle_of_intersection; the sign multiplies as in step1_batch._collar_target_b (sgn·d), bit-identical to the batch path.
        # Inside/outside = d < max(rA, l_RCS): true non-intersection (d < |rA − l| or d > rA + l) matches the test d < |rA − l|;
        # in the tangent band (val < 0) external tangency (d ≈ rA + l) -> outside closest point, internal tangency (d ≈ |rA − l|) -> inside farthest point.
        _sgn = -1.0 if _nrm(C - W) < max(arm*margin, l_RCS) else 1.0
        d = W - C; d = d - np.dot(d, a) * a; d /= (_nrm(d) + 1e-12)
        S_reach = C + (_sgn * d) * l_RCS
        cands = np.tile(S_reach, (2, 1)); sel = np.zeros(3)

    # Ensure S_reach lies on the constraint circle (C, l_RCS, ⊥a) (guards against off-plane closed-form fallbacks)
    _vr = S_reach - C; _vr = _vr - np.dot(_vr, a) * a; _nr = _nrm(_vr)
    if _nr > 1e-9:
        S_reach = C + _vr / _nr * l_RCS

    # 2) arm ratio r -> S_reach weight w_S (0->1 only within ramp_lo..ramp_hi) -> slerp on the circle
    r   = float(_nrm(v_arm)) / (arm + 1e-9)
    w_S = _smoothstep((r - ramp_lo) / max(ramp_hi - ramp_lo, 1e-9))
    # 2b) forward-direction gate (collar_step1.reach_dir_gate): multiply w_S by smoothstep(lo->hi) of the forward arm component f = v_arm·(chest +z)/|v_arm|.
    #     Prevents S_reach from jumping by tens of degrees on a few-mm reach deficit when the arm hangs down (vertical-axis 1DoF collar). When off, this block is skipped.
    #     The dot product uses the same association order as step1_batch._dot3f_b ((x+z)+y), bit-identical to the batch path.
    if getattr(cf, 'dir_gate', False):
        fw = Rco[:, 2]
        f_fwd = ((v_arm[0] * fw[0] + v_arm[2] * fw[2]) + v_arm[1] * fw[1]) / (_nrm(v_arm) + 1e-12)
        w_S = w_S * _smoothstep((f_fwd - cf.dir_gate_lo) / max(cf.dir_gate_hi - cf.dir_gate_lo, 1e-9))
    S_target = _slerp_on_sphere(H_reach, S_reach, w_S, C, l_RCS)

    # 3) cap (safety net)
    S_new = _cap_on_sphere(S_target, prev_S, C, l_RCS, _mh.radians(max_speed_dps) * dt)
    # clamp to the collar joint limits, so reaching forward stays within range
    S_new = clamp_collar_point(S_new, S_rest, C, a, l_RCS,
                                getattr(cf, 'angle_limit', None),
                                -1.0 if getattr(cf, 'theta_dir', 'p') == 'm' else 1.0)
    # [CAP localization] next-frame state = chest-local direction of the final shoulder point (waist rotation removed)
    _S_prev_local = Rco.T @ (S_new - C)

    if not return_viz:                                   # W_wrist is for viz only; the caller (human2point) discards it
        return S_new, None, _S_prev_local

    # 4) wrist clamp
    W_wrist = estimate_wrist_point(S_new, W, arm, margin,
                                   inner_len=abs(getattr(cf, 'upperarm_len', 0.0) - getattr(cf, 'forearm_len', 0.0)))
    
    # local frame (visualization): X = arm projection (⊥a), Y = a, Z = cross(X,a); selection vector = -Z
    _ad = v_arm
    _xx = _ad - np.dot(_ad, a) * a; _nx = _nrm(_xx)
    if _nx > 1e-9:
        _xx = _xx / _nx
        if side == 'R':
            _xx = -_xx
        _zz = _cross(_xx, a); _zz = _zz / (_nrm(_zz) + 1e-12)
    else:
        _xx = np.zeros(3); _zz = np.zeros(3)

    # constraint circle (great circle centered at C, normal a)
    _t1 = _cross(a, np.array([1.0, 0.0, 0.0]))
    if _nrm(_t1) < 1e-6:
        _t1 = _cross(a, np.array([0.0, 0.0, 1.0]))
    _t1 /= (_nrm(_t1) + 1e-12)
    _t2 = _cross(a, _t1); _t2 /= (_nrm(_t2) + 1e-12)
    viz = {'shoulder': S_new, 'wrist': W_wrist, 'reach': S_reach, 'rest': S_rest,
            'H_reach': H_reach, 'target': S_target,
            'capped': bool(_nrm(S_new - S_target) > 1e-4),
            'collar_sphere': {'center': C, 'radius': l_RCS},
            'cand_star': _cand_star,
            'wrist_sphere':  {'center': W, 'radius': float(arm * margin)},
            'cross_circle':  (whole['cross_circle'] if whole is not None else None),
            'constraint_circle': {'center': C, 'radius': l_RCS, 'tangent1': _t1, 'tangent2': _t2},
            'local_frame': {'x': _xx, 'y': a, 'z': _zz},
            'cands': cands, 'sel_vec': sel, 'r': r, 'w': w_S}
    return S_new, W_wrist, _S_prev_local, viz 

def compute_circle_of_intersection(A, r_A, B, r_B): # human wrist, human shoulder-wrist length, robot collar, robot collar length; returns None, func_states, whole_circle_info (no circle points are generated: closed form)
    func_states = True
    # circle where the spheres (center A, radius r_A) and (center B, radius r_B) intersect
    eps=1e-6
    d = _nrm(B - A)
    if d > r_A + r_B + eps or d < abs(r_A - r_B):
        # print(f"No intersection circle, {d} > {r_A + r_B} or {d} < {abs(r_A - r_B)}, r_A: {r_A}, r_B: {r_B}")
        # return similar_circle_points, C, 0, 0, func_states, whole_circle_points  # no solution -> plane does not meet the circle
        return None, func_states, None  # no intersection

    # intersection circle center
    C = A + ((r_A**2 - r_B**2 + d**2) / (2 * d)) * (B - A) / d
    # print(f"{C} is C")
    val=r_A**2 - _nrm(C - A)**2
    if val < 0.0:                                    # tangent band (external d ∈ (r_A+r_B, r_A+r_B+eps], internal by rounding) -> treat as non-intersecting (avoid NaN / zero-radius collapse)
        return None, func_states, None
    r_circle = np.sqrt(val)

    # plane containing the intersection circle
    normal_vec = (B - A) / d
    min_idx = np.argmin(np.abs(normal_vec))
    reference_vec = _EYE_ROWS[min_idx]
    tangent1 = _cross(normal_vec, reference_vec)
    tangent1 /= _nrm(tangent1)
    tangent2 = _cross(normal_vec, tangent1)
    tangent2 /= _nrm(tangent2)

    whole_circle_info = {
        'cross_circle': {
            'center': C,
            'radius': r_circle,
            'tangent1': tangent1,
            'tangent2': tangent2},
        'sphere_A': {
            'center': A,
            'radius': r_A},
        'sphere_B': {
            'center': B,
            'radius': r_B
        }
    }

    return None, func_states, whole_circle_info

def point_select(circle_points, center, shoudler_vec, prev_C=None):
    """Candidate best aligned with shoudler_vec. prev_C does not affect the result; the argument is kept for compatibility."""
    if len(circle_points) == 0:
        raise ValueError("No candidate points.")
    vectors = circle_points - center
    vectors_norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_unit = vectors / vectors_norm
    dot_products = vectors_unit @ shoudler_vec
    dir_idx = np.argmax(dot_products)
    return circle_points[dir_idx], ("Prev" if prev_C is not None else "Z")

def closest_circle_theta(value_C, phi):
    """Closest angle on the circle to a plane that misses it (|value_C| > R_amp): θ* = φ (value_C > 0) or φ + π."""
    return phi + (0.0 if value_C > 0 else np.pi)


def closest_circle_point_to_plane(cc, n, plane_point, rad, value_A, value_B, value_C, phi):
    """Closed-form fallback when the plane misses the circle (|value_C| > R_amp).
    The plane distance of circle point θ is rad·|value_A·cosθ + value_B·sinθ − value_C| = rad·|R_amp·cos(θ−φ) − value_C|, so
    the minimum is at θ* = φ (value_C > 0) or φ + π. Project p* onto the plane, then rescale to radius rad about plane_point.
    If p* − plane_point ∥ n the projection is zero -> ValueError."""
    th = closest_circle_theta(value_C, phi)
    p = cc['center'] + rad*np.cos(th)*cc['tangent1'] + rad*np.sin(th)*cc['tangent2']
    plane_normal = n / _nrm(n)
    plane_v = p - plane_point
    v_proj = plane_v - np.dot(plane_v, plane_normal) * plane_normal
    if _nrm(v_proj) < 1e-8:
        raise ValueError("Projected vector is near zero — point is almost orthogonal to the plane normal.")
    v_proj = v_proj / _nrm(v_proj)
    return plane_point + rad * v_proj
