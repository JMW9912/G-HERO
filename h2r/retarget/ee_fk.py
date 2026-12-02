"""EE orientation FK — represents the waist and arm chains as lists of (axis, sign, theta_col) ops and applies only
principal-axis rotations to vectors (no 3×3 composition, no scipy). Plan shared by the online (point2robot) and batch (step2_batch) paths.

Circular import note: joint_ik.py imports clamp_ik from this module. This module therefore does not import
joint_ik at module top level — _parse_signed_order/_group_side are imported lazily inside the functions that need them
(they are called rarely, so the cost is negligible)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from h2r.retarget.ik.geometric_ik import _parse_joint_type
from h2r.retarget.wrist_ik import AXIS_IDX, rotate_axis, rotate_any

_WRIST_KEYS = ('R_wrist', 'L_wrist')


def _order_letters(order_str):
    return (order_str or "").split('#')[0].strip().split('_')[0]


def order_ops(order_str, cols):
    """joint_type A field ('myzmx…' or full 'myzmx_s_my_M') → [(ax, sg, col)…]. Number of axes == len(cols)."""
    from h2r.retarget.joint_ik import _parse_signed_order
    axes, signs = _parse_signed_order(_order_letters(order_str))
    if len(axes) != len(cols):
        raise ValueError(f"order '{order_str}': {len(axes)} axes vs {len(cols)} thetas")
    return [(AXIS_IDX[a], float(s), int(c)) for a, s, c in zip(axes, signs, cols)]


def euler_ops(seq, cols):
    """scipy from_euler convention: uppercase = intrinsic (as is), lowercase = extrinsic (reversed product)."""
    if len(seq) != len(cols):
        raise ValueError(f"euler seq '{seq}' vs {len(cols)} thetas")
    ops = [(AXIS_IDX[c.lower()], 1.0, int(col)) for c, col in zip(seq, cols)]
    return ops if seq.isupper() else list(reversed(ops))


def waist_ops(waist_type, jt_cfg, spine_cols):
    cols = list(spine_cols)
    if waist_type == '0DoF' or not cols:
        return []
    if waist_type in ('Pos_1DoF', 'Pos_2DoF', 'Pos_3DoF', '1DoF'):
        return order_ops(jt_cfg.get("waist") or jt_cfg.get("2D_waist"), cols)
    if waist_type in ('2DoF', '2DoF_Ori', '2DoF_Ori_Adj'):
        return order_ops(jt_cfg["2D_waist"], cols[:2])
    if waist_type in ('3DoF', '3DoF_Pos_Adj'):
        return euler_ops(jt_cfg["3D_waist"], cols[:3])
    if waist_type == '5DoF':
        # URDF chain pelvis → 2D block → 3D block → chest: R = R_2D · R_3D (ops[0] is leftmost)
        return order_ops(jt_cfg["2D_waist"], cols[:2]) + euler_ops(jt_cfg["3D_waist"], cols[2:5])
    raise ValueError(f"unsupported robot_waist_type: {waist_type}")


def apply_ops(ops, q, v):
    """v ← R(ops) v  (ops are in matrix-product order → applied starting from the last op)."""
    for idx in range(len(ops) - 1, -1, -1):
        ax, sg, col = ops[idx]
        v = rotate_any(ax, sg * math.radians(q[col]), v)
    return v


def apply_ops_inv(ops, q, v):
    """v ← R(ops)ᵀ v."""
    for ax, sg, col in ops:
        v = rotate_any(ax, -sg * math.radians(q[col]), v)
    return v


def waist_frame(ops, q):
    """R(ops) as a (3,3) matrix (for tests and the 5DoF S_c). Columns = images of the basis vectors."""
    c0 = apply_ops(ops, q, (1.0, 0.0, 0.0)); c1 = apply_ops(ops, q, (0.0, 1.0, 0.0)); c2 = apply_ops(ops, q, (0.0, 0.0, 1.0))
    return np.array([[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]])


def clamp_ik(q, col, arr):
    """Clamp with the same rule as safety.apply_theta_arrays and map the result back to IK space (no wrap)."""
    m = -q if arr.sign[col] < 0 else q
    m = m - arr.offset[col]
    if m < arr.lo[col]:
        m = arr.lo[col]
    elif m > arr.hi[col]:
        m = arr.hi[col]
    m = m + arr.offset[col]
    return -m if arr.sign[col] < 0 else m


def motor_to_ik(motor, arr):
    """Motor value → IK angle: sign·(m + offset), positional index."""
    out = []
    for i in range(len(motor)):
        m = motor[i] + arr.offset[i]
        out.append(-m if arr.sign[i] < 0 else m)
    return out


def _joint_ops_and_count(jt_key, jt, cols_iter, tilt=None):
    """(kind, ops) for one joint. Consumes as many theta columns from cols_iter as needed.
    tilt (joint_tilt[jt_key]): if theta_idx is 2, the first op's axis is a tilted unit 3-tuple (child-frame tilt)."""
    from h2r.retarget.joint_ik import _parse_signed_order
    kind_raw, value = _parse_joint_type(jt) if jt_key not in ('neck',) + _WRIST_KEYS else (None, None)
    if jt_key == 'neck' or jt_key in _WRIST_KEYS:
        letters = _order_letters(jt)
        k = len(_parse_signed_order(letters)[0])
        cols = [next(cols_iter) for _ in range(k)]
        return ('wrist' if jt_key in _WRIST_KEYS else 'neck'), order_ops(letters, cols)
    if kind_raw == "1dof":
        axis_tok, _ = value
        return 'pos', order_ops(axis_tok, [next(cols_iter)])
    order = jt.split('_', 1)[0]
    ops = order_ops(order, [next(cols_iter), next(cols_iter)])
    if tilt is not None and int(tilt['theta_idx']) == 2:     # child-frame tilt: L·R(e2,t)·R(e1,θ1)·R(e2,θ2−t) = L·R(a1′,θ1)·R(e2,θ2), a1′ = R(e2,s2·t)·e1
        (ax1, sg1, c1), (ax2, sg2, c2) = ops
        e1 = [0.0, 0.0, 0.0]; e1[ax1] = 1.0
        a1p = rotate_axis(ax2, sg2 * math.radians(float(tilt['deg'])), (e1[0], e1[1], e1[2]))
        ops = [(a1p, sg1, c1), (ax2, sg2, c2)]
    return 'pos', ops


def build_fk_plan(robot_c, B):
    """robot_c (load_config) + B (_forearm_rest_frames) → FK plan. An arm group with a wrist but no ee_rest/B is left out of hands
    (WristSpec validation is done by build_step2_ctx)."""
    from h2r.retarget.joint_ik import _group_side
    from h2r.retarget.point2robot import arm_tilt_matrix
    tg = robot_c.theta_groups or {}
    theta_names = sorted({n for names in tg.values() for n in names}, key=lambda n: int(n[5:]))
    col = {n: i for i, n in enumerate(theta_names)}
    spine_cols = [col[n] for n in tg.get('spine', [])]
    spine_ops = waist_ops(robot_c.robot_waist_type, robot_c.joint_type, spine_cols)
    ji = robot_c.joint_index; jt_all = robot_c.joint_type
    eer = getattr(robot_c, 'ee_rest', {}) or {}
    groups = {}; hands = {}
    for gname, cc in (getattr(robot_c, 'arm_chain_config', {}) or {}).items():   # 'fixed' theta groups have no chain and never reach here (columns only, in theta_names)
        names = tg.get(gname, [])
        cols_iter = iter(col[n] for n in names)
        joints = []
        for ld in cc["chain"]:
            jk = ld["jt_key"]; jt = jt_all.get(jk)
            if jt is None or ji.get(ld["from"]) is None or ji.get(ld["to"]) is None:
                continue
            try:
                kind, ops = _joint_ops_and_count(jk, jt, cols_iter,
                                                 tilt=(getattr(robot_c, 'joint_tilt', {}) or {}).get(jk))
            except StopIteration:
                raise ValueError(f"[{gname}] theta_groups has fewer names ({len(names)}) than the chain has joint angles") from None
            joints.append(SimpleNamespace(jt_key=jk, kind=kind, jt=jt, ops=ops))
        if next(cols_iter, None) is not None and joints:
            raise ValueError(f"[{gname}] theta_groups has more names ({len(names)}) than the chain has joint angles")
        side = _group_side(cc["chain"])
        initial_spine = cc.get("initial_axis", "spine") == "spine"
        groups[gname] = SimpleNamespace(side=side, initial_spine=initial_spine, joints=joints)
        v = eer.get(side) if side else None
        if side and v and 'dir' in v and 'palm' in v and side in B:
            Bt = np.asarray(B[side], float).T
            gf = Bt @ np.asarray(v['dir'], float); gp = Bt @ np.asarray(v['palm'], float)
            wr = [j for j in joints if j.kind == 'wrist']
            wrist_ops = wr[0].ops if wr else []
            hands[side] = SimpleNamespace(
                initial_spine=initial_spine,
                tilt=arm_tilt_matrix(robot_c, side),           # arm_tilt start-frame rotation M, or None (no product)
                ops=[op for j in joints if j.kind != 'neck' for op in j.ops],
                wrist_ops=wrist_ops, wrist_cols=[c for _, _, c in wrist_ops],
                g_f=(float(gf[0]), float(gf[1]), float(gf[2])), g_p=(float(gp[0]), float(gp[1]), float(gp[2])))
    return SimpleNamespace(theta_names=theta_names, col=col, spine_cols=spine_cols, spine_ops=spine_ops,
                           groups=groups, hands=hands)


def hand_dirs_fk(plan, q):
    """Final command angles (IK space, positional index) → {side: {'fingertip', 'palm'}} world vectors (magnitude |ee_rest.dir| kept)."""
    out = {}
    for side, h in plan.hands.items():
        ft = apply_ops(h.ops, q, h.g_f); pl = apply_ops(h.ops, q, h.g_p)
        M = getattr(h, 'tilt', None)
        if M is not None:                                   # start frame = (waist)·M — after arm FK, apply M first
            ft = tuple(float(x) for x in M @ np.asarray(ft, float)); pl = tuple(float(x) for x in M @ np.asarray(pl, float))
        if h.initial_spine and plan.spine_ops:
            ft = apply_ops(plan.spine_ops, q, ft); pl = apply_ops(plan.spine_ops, q, pl)
        out[side] = {'fingertip': np.array(ft), 'palm': np.array(pl)}
    return out
