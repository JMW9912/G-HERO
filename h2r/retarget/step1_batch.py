"""Step1 batch kernel. **Bit-identical** to the scalar human2point.step1_frame.
Primitives here are Step1-only; the _dot/_rotmat_b of step2_batch differ in bits and are not used.
For the choice of np.dot 3-vector twins (alignment rule: 16 B / 8 B address alignment of y) see the comment above _dot_b."""
import itertools as _it
import math as _mh
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from h2r.retarget.joint_ik import (_parse_signed_order, _AXIS_IDX, _parse_jt, _jt_axes_and_link, _axis_vec,
                                   _WAIST_POLE_LO, _WAIST_POLE_HI)
from h2r.retarget.ik.geometric_ik import generate_ik_entry
from h2r.retarget import point_estimation as _pe
from h2r.retarget.human2point import stabilize_elbow_vec as _stabilize_elbow_vec

# Call math.* elementwise as is (np.arccos etc. can differ by 1 ulp). Results are object -> .astype(float)
_ACOS = np.frompyfunc(_mh.acos, 1, 1); _SIN = np.frompyfunc(_mh.sin, 1, 1); _COS = np.frompyfunc(_mh.cos, 1, 1)
_HYPOT = np.frompyfunc(_mh.hypot, 2, 1); _ATAN2 = np.frompyfunc(_mh.atan2, 2, 1)
# Python-float x ** 2 calls libm pow and differs from x*x by 1 ulp in some cases. Array `**2` is np.square (= x*x), so
# places where the scalar code uses Python-float `**` go through _POW.
_POW = np.frompyfunc(_mh.pow, 2, 1)


def _atan2_f(y, x):
    """math.atan2 elementwise -> float array."""
    return np.asarray(_ATAN2(y, x), dtype=object).astype(float)


# Twin of np.dot(a, b) (BLAS ddot): (F,1,3)@(F,3,1). (a*b).sum(-1) differs in bits (do not use).
# Alignment rule: with MKL, ddot (3-vector) summation order depends **only on the address alignment of the second argument y** (not the first):
# y 16 B aligned -> (p0+p2)+p1, y 8 B aligned -> (p0+p1)+p2. A freshly allocated (3,) float64 is 16 B aligned, and row views of a C-contiguous (N,3) float64 array
# alternate between 16 B (even rows) and 8 B (odd rows) -> np.dot(x, row view) changes order with row parity.
# The batched matmul _dot_b follows the address alignment of each row of b, so it is bit-identical only when given an array with the same row-parity
# alignment pattern as the scalar y. It is used only where y is a principal axis (two components zero) or a stride-0 broadcast (order irrelevant).
# Editing guide: if the scalar y is a fresh array use _dot3f_b; if y is a principal axis / stride-0 use _dot_b; otherwise (row views etc.) call the scalar per frame.
def _dot_b(a, b):            # (F,3),(F,3) → (F,)
    return (a[:, None, :] @ b[:, :, None])[:, 0, 0]


# Twin of point_estimation._nrm: math.sqrt(x*x+y*y+z*z), first 3 components only.
def _nrm_b(v):               # (F,≥3) → (F,)
    return np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2])


# Twin of point_estimation._cross (component form).
def _cross_b(a, b):
    return np.stack([a[:, 1]*b[:, 2]-a[:, 2]*b[:, 1], a[:, 2]*b[:, 0]-a[:, 0]*b[:, 2], a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]], axis=1)


# Twin of M[i] @ v[i].
def _mv_b(M, v):             # (F,3,3)@(F,3) → (F,3)
    return (M @ v[:, :, None])[:, :, 0]


# Twin of joint_ik._rotmat: keeps the 0.0 multiply/add terms and association order verbatim (do not simplify).
def _rotmat_s1b(axis, th):   # (F,3),(F,) → (F,3,3)
    x = axis[:, 0]; y = axis[:, 1]; z = axis[:, 2]
    c = np.cos(th); s = np.sin(th); t = 1 - c
    mx = -x; my = -y; mz = -z
    k00 = (0.0*0.0 + mz*z) + y*my
    k01 = (0.0*mz + mz*0.0) + y*x
    k02 = (0.0*y + mz*mx) + y*0.0
    k10 = (z*0.0 + 0.0*z) + mx*my
    k11 = (z*mz + 0.0*0.0) + mx*x
    k12 = (z*y + 0.0*mx) + mx*0.0
    k20 = (my*0.0 + x*z) + 0.0*my
    k21 = (my*mz + x*0.0) + 0.0*x
    k22 = (my*y + x*mx) + 0.0*0.0
    out = np.empty((len(th), 3, 3))
    out[:, 0, 0] = (1.0 + s*0.0) + t*k00; out[:, 0, 1] = (0.0 + s*mz) + t*k01; out[:, 0, 2] = (0.0 + s*y) + t*k02
    out[:, 1, 0] = (0.0 + s*z) + t*k10;   out[:, 1, 1] = (1.0 + s*0.0) + t*k11; out[:, 1, 2] = (0.0 + s*mx) + t*k12
    out[:, 2, 0] = (0.0 + s*my) + t*k20;  out[:, 2, 1] = (0.0 + s*x) + t*k21;   out[:, 2, 2] = (1.0 + s*0.0) + t*k22
    return out


# Twin of joint_ik.apply_local_euler_rotation. R0 (F,3,3) or (3,3), thetas list[(F,)]. Same return shape.
def _euler_s1b(R0, thetas, order):
    axes, signs = _parse_signed_order(order)
    if len(thetas) != len(axes):
        raise ValueError(f"Number of angles ({len(thetas)}) does not match number of rotation axes ({len(axes)}).")
    th0 = np.asarray(thetas[0], float)
    F = th0.shape[0]
    cur = np.asarray(R0, float)
    if cur.ndim == 2:
        cur = np.broadcast_to(cur, (F, 3, 3))
    matrices = []; ths = []
    for i in range(len(axes)):
        theta = np.asarray(thetas[i], float) * signs[i]
        ths.append(theta)
        cur = _rotmat_s1b(cur[:, :, _AXIS_IDX[axes[i]]], theta) @ cur
        matrices.append(cur)
    if len(axes) == 1:
        return matrices[0], ths[0]
    elif len(axes) == 2:
        return matrices[0], matrices[1], ths[0], ths[1]
    return matrices[0], matrices[1], matrices[2], ths[0], ths[1], ths[2]


# Twin of joint_ik._twist_angle: the normalizing norm uses the first 3 components of the 4-vector (as _nrm does) and divides all 4 components. n<1e-9 -> 0.0.
def _twist_angle_b(Rm, axis):        # (F,3,3),(3,) → (F,)
    axis = np.asarray(axis, float)
    q = R.from_matrix(Rm).as_quat()
    pa = q[:, 0]*axis[0] + q[:, 1]*axis[1] + q[:, 2]*axis[2]
    p = pa[:, None] * axis[None, :]
    tq = np.concatenate([p, q[:, 3:]], axis=1)
    n = np.sqrt(tq[:, 0] * tq[:, 0] + tq[:, 1] * tq[:, 1] + tq[:, 2] * tq[:, 2])
    ok = ~(n < 1e-9)
    tq = tq / np.where(ok, n, 1.0)[:, None]
    ang = 2.0 * _atan2_f(tq[:, 0]*axis[0] + tq[:, 1]*axis[1] + tq[:, 2]*axis[2], tq[:, 3])
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    return np.where(ok, ang, 0.0)


# Twin of joint_ik._pw_twist_deg, with the same 3-component norm quirk. This function does not modify the input axis; it uses a normalized copy.
# Note: the scalar version normalizes the caller's array in place (`axis /= (_nrm(axis)+1e-12)`). Even for a unit axis the result is axis/(1+1e-12) != axis.
# Hence, in joint_ik.decompose_waist, after _pw_twist_deg(..., _asg) the later call `_twist_angle(R_F1.T @ H_loc, _asg)`
# receives the **modified** _asg/(nrm+1e-12) -> in the batch path pass _twist_angle_b an axis normalized as axis/(nrm+1e-12)
# (as step2_batch does). The return value of this function itself is bit-identical to the scalar.
def _pw_twist_deg_b(Rm, axis):
    axis = np.asarray(axis, float)
    axis = axis / (_mh.sqrt(axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]) + 1e-12)
    q = R.from_matrix(Rm).as_quat()
    qa = q[:, 0]*axis[0] + q[:, 1]*axis[1] + q[:, 2]*axis[2]
    proj = qa[:, None] * axis[None, :]
    tw = np.concatenate([proj, q[:, 3:]], axis=1)
    n = np.sqrt(tw[:, 0] * tw[:, 0] + tw[:, 1] * tw[:, 1] + tw[:, 2] * tw[:, 2])
    ok = ~(n < 1e-9)
    tw = tw / np.where(ok, n, 1.0)[:, None]
    twa = tw[:, 0]*axis[0] + tw[:, 1]*axis[1] + tw[:, 2]*axis[2]
    return np.where(ok, np.degrees(2.0 * _atan2_f(twa, tw[:, 3])), 0.0)


# Twin of joint_ik._plane_project_angle. p_t/p_r each (F,3) or (3,), axis (3,) or (F,3) -> (F,).
def _plane_project_angle_b(p_t, p_r, axis):
    a = np.asarray(axis, float); p_t = np.asarray(p_t, float); p_r = np.asarray(p_r, float)
    F = max(x.shape[0] if x.ndim == 2 else 1 for x in (a, p_t, p_r))
    a = np.broadcast_to(a, (F, 3)); u0 = np.broadcast_to(p_r, (F, 3)); v0 = np.broadcast_to(p_t, (F, 3))
    a = a / _nrm_b(a)[:, None]
    u = u0 - (u0[:, 0]*a[:, 0] + u0[:, 1]*a[:, 1] + u0[:, 2]*a[:, 2])[:, None] * a
    v = v0 - (v0[:, 0]*a[:, 0] + v0[:, 1]*a[:, 1] + v0[:, 2]*a[:, 2])[:, None] * a
    ok = ~((_nrm_b(u) < 1e-9) | (_nrm_b(v) < 1e-9))
    cuv = _cross_b(u, v)
    ang = _atan2_f(a[:, 0]*cuv[:, 0] + a[:, 1]*cuv[:, 1] + a[:, 2]*cuv[:, 2],
                   u[:, 0]*v[:, 0] + u[:, 1]*v[:, 1] + u[:, 2]*v[:, 2])
    return np.where(ok, ang, 0.0)


# Twin of joint_ik._align_vec_to_vec: branches (zero vector -> I, parallel -> I, antiparallel -> 180° about a perpendicular axis, general -> Rodrigues) as masks.
def _align_vec_to_vec_b(v_from, v_to):
    a = np.asarray(v_from, float); b = np.asarray(v_to, float)
    F = a.shape[0]
    na = _nrm_b(a); nb = _nrm_b(b)
    out = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
    live = ~((na < 1e-9) | (nb < 1e-9))
    if not live.any():
        return out
    idx = np.nonzero(live)[0]
    a = a[idx] / na[idx, None]; b = b[idx] / nb[idx, None]
    v = _cross_b(a, b); c = a[:, 0]*b[:, 0] + a[:, 1]*b[:, 1] + a[:, 2]*b[:, 2]
    s = _nrm_b(v)
    par = s < 1e-9
    gen = ~par
    if gen.any():
        vg = v[gen]; cg = c[gen]; sg = s[gen]
        K = np.zeros((vg.shape[0], 3, 3))
        K[:, 0, 1] = -vg[:, 2]; K[:, 0, 2] = vg[:, 1]
        K[:, 1, 0] = vg[:, 2];  K[:, 1, 2] = -vg[:, 0]
        K[:, 2, 0] = -vg[:, 1]; K[:, 2, 1] = vg[:, 0]
        coef = (1 - cg) / np.asarray(_POW(sg, 2.0), dtype=object).astype(float)   # scalar: s ** 2 (Python float pow)
        out[idx[gen]] = (np.eye(3) + K) + (K @ K) * coef[:, None, None]
    anti = par & ~(c > 0)
    if anti.any():
        aa = a[anti]
        perp = np.where((np.abs(aa[:, 0]) < 0.9)[:, None], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        ax = _cross_b(aa, perp); ax = ax / _nrm_b(ax)[:, None]
        out[idx[anti]] = R.from_rotvec(np.pi * ax).as_matrix()
    return out


# Angle |rotvec(Rprevᵀ Rt)| of point_estimation._so3_cap (batched scipy). Used only to pre-screen chest cap frames; bit identity not required.
def _so3_relangle_b(Rprev, Rt):
    rv = R.from_matrix(np.swapaxes(Rprev, 1, 2) @ Rt).as_rotvec()
    return _nrm_b(rv)


# Twin of point_estimation.apply_rigid_rotation: ((P - piv) @ Rᵀ) + piv.
def _rigid_rot_b(P, Rm, piv):        # (F,N,3),(F,3,3),(F,3)
    return ((P - piv[:, None, :]) @ np.swapaxes(Rm, 1, 2)) + piv[:, None, :]


# ═══════════════════════════ Waist raw kernel ═══════════════════════════
_PEL = np.eye(3)     # float version of point_estimation.pelvis_axis (int identity); decompose_waist converts with np.asarray(..., float)
_WAIST_BATCH_TYPES = ('0DoF', 'Pos_1DoF', 'Pos_2DoF', 'Pos_3DoF', '5DoF')


def _order_axis_count(jt):
    """Number of axes in the axis-order part of joint_type (ignoring the m prefix). 0 if empty. (Counted directly because _parse_signed_order raises for 4+ axes.)"""
    order = (jt or "").split('#')[0].strip().split('_', 1)[0]
    return sum(1 for ch in order.lower() if ch in 'xyz')


def _waist_jmd_jt(ctx1):
    """joint_type that _waist_raw_b passes to _jmd_b (None if none); same rule as _decompose_waist_raw_b and the 5DoF branch selection."""
    t = ctx1.R_waist_type; ri = ctx1.ref_index
    if t == '5DoF':
        return ri["waist_joint_type"]
    if t not in ('Pos_2DoF', 'Pos_3DoF'):
        return None
    jt_cfg = ri["joint_type"]
    _wjt = jt_cfg.get("waist") or jt_cfg.get("2D_waist")
    axes, _, link_base = _jt_axes_and_link(_wjt)
    k = len(axes)
    if k >= 3 and axes[-1] == link_base and jt_cfg.get("2D_waist"):
        return jt_cfg["2D_waist"]
    if k == 2 and axes[-1] != link_base:
        return jt_cfg.get("2D_waist") or _wjt
    return None


def supports_step1_batch(ctx1):
    """Whether the step1 batch kernel can process this config bit-identically to the scalar path -> (ok, reason)."""
    t = ctx1.R_waist_type; ri = ctx1.ref_index
    if t not in _WAIST_BATCH_TYPES:
        return False, f"waist type {t} not supported"
    if t != '0DoF' and not ri["waist_joint_type"]:
        return False, f"waist type {t} but joint_type.waist is empty (scalar raises ValueError)"
    if t == 'Pos_1DoF':
        wjt = ri["waist_joint_type"]
        axes, _ = _parse_signed_order(wjt.split('_', 1)[0])
        if len(axes) != 1:      # scalar decompose_serial uses the 2-axis _project_serial branch for k=2; batch supports only 1-axis twist
            return False, f"waist type Pos_1DoF with {len(axes)} axes (k!=1) not supported"
        if axes[0] != wjt.split('_')[2].replace('m', ''):
            return False, "waist type Pos_1DoF (axis perpendicular to link) not supported"
    if t == '5DoF' and not ri["joint_type"].get("3D_waist"):
        return False, "5DoF but joint_type.3D_waist is missing"
    jt2 = _waist_jmd_jt(ctx1)                                 # 2D joint_type passed to _jmd_b; _jmd_b raises for 1dof
    if jt2 is not None:
        try:
            kind = _parse_jt(jt2)[3]
        except Exception as e:                                # the scalar fails on the same parse; not a batch-path case
            return False, f"waist 2D joint_type {jt2!r} parse failed ({e})"
        if kind == "1dof":
            return False, f"waist 2D joint_type {jt2!r} is 1dof; _jmd_b does not support it"
    kn = _order_axis_count(ctx1.neck_joint_type)
    if kn not in (0, 1, 2, 3):
        return False, f"neck joint_type with {kn} axes not supported (head-point kernel handles 0-3)"
    return True, ""


# Direction twin of point_estimation.vector_dir_dis: d = p2 - p1; d /= _nrm(d).
def _vector_dir_b(p1, P2):           # (3,),(F,3) → (F,3)
    v = P2 - p1
    return v / _nrm_b(v)[:, None]


# Twin of joint_ik._clamp_angles. angles (F,k). numpy array % == Python float % for finite values (same fmod + sign fix).
def _clamp_angles_b(angles, limits):
    out = np.array(angles, dtype=float, copy=True)
    if not limits:
        return out
    for i in range(out.shape[1]):
        lim = limits[i] if i < len(limits) else None
        if not lim:
            continue
        low, high, dr = lim
        m = -out[:, i] if dr == 'm' else out[:, i]
        m = ((m + 180.0) % 360.0) - 180.0
        m = np.minimum(np.maximum(m, low), high)
        out[:, i] = -m if dr == 'm' else m
    return out


# Twin of geometric_ik.solve_geometric_IK. Table-driven formula (generate_ik_entry), so the operations are the same regardless of case:
# r = math.hypot -> _HYPOT, θ = math.atan2 -> _ATAN2; sign (int)·P products and branches (+π, π−θ) are elementwise float ops as in the scalar.
def _solve_geometric_IK_b(case_name, Px, Py, Pz, branch_main=True):
    entry = generate_ik_entry(case_name)
    P = {"x": Px, "y": Py, "z": Pz}
    r = np.asarray(_HYPOT(P[entry["r"][0]], P[entry["r"][1]]), dtype=object).astype(float)

    def _ev(axis, sign):
        return sign * (r if axis == "r" else P[axis])

    t1 = entry["theta1"]; t2 = entry["theta2"]
    theta1 = _atan2_f(_ev(t1[0], t1[1]), _ev(t1[2], t1[3]))
    theta2 = _atan2_f(_ev(t2[0], t2[1]), _ev(t2[2], t2[3]))
    if not branch_main:
        if entry["branch"] == "pi_m":
            theta2 = -theta2
            theta1 = theta1 + _mh.pi
        else:
            theta2 = _mh.pi - theta2
            theta1 = theta1 + _mh.pi
    return theta1, theta2


# Twin of safety.wrap_to_pi (same formula, arrays).
def _wrap_to_pi_b(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# Twin of joint_ik.estimate_joint_motor_degree: only the 2DoF path without ik_entry/tilt/limits/bproj/sing_state (as called by the Step1 waist).
# Returns (deg(wrap θ1), deg(wrap θ2), child_second_local_axis, child_first_local_axis), same order as the scalar.
def _jmd_b(link, local_axis, joint_type_axis, ik_entry=None, tilt=None, limits=None, bproj=None, sing_state=None):
    if ik_entry is not None or tilt is not None or limits is not None or bproj is not None or sing_state is not None:
        raise NotImplementedError("_jmd_b: ik_entry/tilt/limits/bproj/sing_state path not supported")
    joint_type, order_type, branch_main, kind, _ = _parse_jt(joint_type_axis)
    if kind == "1dof":
        raise NotImplementedError("_jmd_b: 1dof joint_type not supported")
    la = np.asarray(local_axis, float)
    link = np.asarray(link, float)
    F = link.shape[0]
    link_local = _mv_b(np.broadcast_to(la.T, (F, 3, 3)), link)        # solve_axis.T @ link
    link_local = link_local / _nrm_b(link_local)[:, None]
    th1, th2 = _solve_geometric_IK_b(joint_type, link_local[:, 0], link_local[:, 1], link_local[:, 2], branch_main)
    c_first, c_second, _, _ = _euler_s1b(la, [th1, th2], order_type)
    return np.degrees(_wrap_to_pi_b(th1)), np.degrees(_wrap_to_pi_b(th2)), c_second, c_first


def _swap(M):
    return np.swapaxes(M, 1, 2)


# Twin of joint_ik._pw_smoothstep (min/max -> np.minimum/maximum, same association order of t*t*(3-2t)).
def _pw_smoothstep_b(t):
    t = np.minimum(1.0, np.maximum(0.0, t))
    return t * t * (3.0 - 2.0 * t)


# Chest-orientation part of the joint_ik.decompose_waist twin (Step1 discards the angles). branch_state is not used:
# for the two-branch (F1/F2) waist (2-axis waist with a twist axis about the link, last axis != link axis; the solution has two
# branches F1/F2 chosen with carry-over, see joint_ik.decompose_waist) the pre-branch values are returned as a dict and the branch decision (carry-over scan) is left to the caller.
# Returns (raw | None, w3 | None).
def _decompose_waist_raw_b(jt_cfg, d, H, pel, waist_rest_link, limits):
    _wjt = jt_cfg.get("waist") or jt_cfg.get("2D_waist")
    axes, signs, link_base = _jt_axes_and_link(_wjt)
    k = len(axes)
    F = d.shape[0]

    if k >= 3 and axes[-1] == link_base and jt_cfg.get("2D_waist"):                   # decompose_waist 2D_waist branch
        _tj = jt_cfg["2D_waist"]
        th1, th2, tilt_ori, _ = _jmd_b(d, pel, _tj)
        _iw = axes.index(link_base)
        _ti = [i for i in range(k) if i != _iw]
        a_tw = _axis_vec(link_base, signs[_iw])
        tw = _twist_angle_b(_swap(tilt_ori) @ H, a_tw)
        angles = np.zeros((F, 3))
        angles[:, _ti[0]] = th1; angles[:, _ti[1]] = th2
        angles[:, _iw] = np.degrees(tw)
        angles = _clamp_angles_b(angles, limits)
        tilt_ori = _euler_s1b(pel, [np.radians(angles[:, _ti[0]]), np.radians(angles[:, _ti[1]])], _tj.split('_')[0])[1]
        tw_c = np.radians(angles[:, _iw])
        return tilt_ori @ R.from_rotvec(a_tw[None, :] * tw_c[:, None]).as_matrix(), None

    def _rest():
        if waist_rest_link is not None:
            return np.broadcast_to(np.asarray(waist_rest_link, float), (F, 3))
        z = np.zeros(F)
        return np.stack([z, _nrm_b(d), z], axis=1)

    if k >= 3:                                                                         # R_align branch
        R_align = _align_vec_to_vec_b(_mv_b(H, _rest()), d)
        R_tgt = pel.T @ (R_align @ H)
        # decompose_serial(R_tgt, _wjt) k=3: R_parent=None, so R_mat = R_tgt
        seq = ''.join(axes[:3]).upper()
        ang = R.from_matrix(R_tgt).as_euler(seq, degrees=False)
        sg = np.array(signs[:3], float)
        angles = np.degrees(ang) * sg
        angles = _clamp_angles_b(angles, limits)
        R_partial = R.from_euler(seq, np.radians(angles) * sg).as_matrix()
        return pel @ R_partial, None

    if k == 2 and axes[-1] != link_base:
        _jt = jt_cfg["2D_waist"] or _wjt
        th1, th2, _, _ = _jmd_b(d, pel, _jt)
        _order = _jt.split('_')[0]
        _tw = next((i for i, a in enumerate(axes) if a == link_base), None)
        if _tw is None:                                                               # pure 2DoF tilt
            thc = _clamp_angles_b(np.stack([th1, th2], axis=1), limits)
            return _euler_s1b(pel, [np.radians(thc[:, 0]), np.radians(thc[:, 1])], _order)[1], None
        _tilt = 1 - _tw
        _asg = _axis_vec(link_base, signs[_tw])
        H_loc = pel.T @ H
        _twist = _pw_twist_deg_b(H_loc, _asg)
        # The scalar _pw_twist_deg normalizes _asg in place (`/= (_nrm+1e-12)`) -> the later _twist_angle and _pa use the modified axis.
        asg_m = _asg / (_mh.sqrt(_asg[0]*_asg[0] + _asg[1]*_asg[1] + _asg[2]*_asg[2]) + 1e-12)
        F1 = np.stack([th1, th2], axis=1)
        F2 = np.empty((F, 2))
        F2[:, _tw] = ((F1[:, _tw] + 360.0) % 360.0) - 180.0
        F2[:, _tilt] = -F1[:, _tilt]
        R_F1 = pel.T @ _euler_s1b(pel, [np.radians(th1), np.radians(th2)], _order)[1]
        phi = np.degrees(_twist_angle_b(_swap(R_F1) @ H_loc, asg_m))
        _dn = d / (_nrm_b(d) + 1e-12)[:, None]
        _pa = pel @ asg_m
        _dd = _dn[:, 0]*_pa[0] + _dn[:, 1]*_pa[1] + _dn[:, 2]*_pa[2]
        _dd = np.where(_dd < -1.0, -1.0, np.where(_dd > 1.0, 1.0, _dd))
        _s = np.sqrt(np.maximum(0.0, 1.0 - _dd * _dd))
        _w = _pw_smoothstep_b((_s - _WAIST_POLE_LO) / (_WAIST_POLE_HI - _WAIST_POLE_LO))
        return None, dict(phi=phi, F1=F1, F2=F2, twist=_twist, w=_w, order=_order, tw=_tw, tilt=_tilt, limits=limits)

    # sequential axis decomposition (other 2-DoF waists / k=1)
    H_loc = pel.T @ H
    d_loc = _mv_b(np.broadcast_to(pel.T, (F, 3, 3)), d)                               # pel.T @ d
    _rl = _rest()
    Rp = np.broadcast_to(np.eye(3), (F, 3, 3))
    for i, (ax, sg) in enumerate(zip(axes, signs)):
        a = _axis_vec(ax, sg)
        if ax == link_base:
            t = _twist_angle_b(_swap(Rp) @ H_loc, a)
        else:
            t = _plane_project_angle_b(_mv_b(_swap(Rp), d_loc), _rl, a)
        lim_i = [limits[i]] if (limits and i < len(limits) and limits[i]) else None
        deg = _clamp_angles_b(np.degrees(t)[:, None], lim_i)[:, 0]
        Rp = Rp @ R.from_rotvec(a[None, :] * np.radians(deg)[:, None]).as_matrix()
    return pel @ Rp, None


def _waist_raw_b(ctx1, P, EE_spine):
    """robot_chest_ori of estimate_waist_point before the cap (batched). P (F,J,3) human points (scaled, uncompensated), EE_spine (F,3,3).
    Returns dict(raw, w3, needs_cap); for the two-branch waist raw=None and it is built with _w3_apply_b(ctx1, w3, use_f2)."""
    t = ctx1.R_waist_type; ri = ctx1.ref_index
    P = np.asarray(P, float); H = np.asarray(EE_spine, float)
    F = P.shape[0]
    pel = _PEL
    if t == '0DoF':
        return dict(raw=np.broadcast_to(pel, (F, 3, 3)).copy(), w3=None, needs_cap=False)
    p_pel = ctx1.initial_robot_points[ri["robot_pelvis"]]
    dir_spine3 = _vector_dir_b(p_pel, P[:, ri["human_chest"]])
    len_w = ri["robot_waist_len"]
    wjt = ri["waist_joint_type"]
    if t == 'Pos_1DoF':                                    # axis parallel to link (guaranteed by supports): decompose_serial k=1 -> _project_serial
        axes, signs = _parse_signed_order(wjt.split('_', 1)[0])
        if axes[0] != wjt.split('_')[2].replace('m', ''):
            raise NotImplementedError("Pos_1DoF with axis perpendicular to link not supported")
        order = (wjt or "").split('#')[0].strip().split('_', 1)[0]
        ax_s, sg_s = _parse_signed_order(order)
        A0 = _axis_vec(ax_s[0], sg_s[0])
        R_mat = pel.T @ H
        t1 = _twist_angle_b(R_mat, A0)
        R_partial = R.from_rotvec(A0[None, :] * t1[:, None]).as_matrix()
        return dict(raw=pel @ R_partial, w3=None, needs_cap=True)
    if t in ('Pos_2DoF', 'Pos_3DoF'):
        raw, w3 = _decompose_waist_raw_b(ri["joint_type"], dir_spine3 * len_w, H, pel,
                                         ri.get("waist_rest_link"), ri.get("waist_limits"))
        return dict(raw=raw, w3=w3, needs_cap=True)
    if t == '5DoF':                                        # ('2DoF','2DoF_Ori_Adj','5DoF') block: chest = pelvis + dir·len -> (chest − pelvis)
        chest = p_pel[None, :] + dir_spine3 * len_w
        _, _, raw, _ = _jmd_b(chest - p_pel[None, :], pel, wjt)
        return dict(raw=raw, w3=None, needs_cap=False)
    raise NotImplementedError(f"waist type {t} not supported")


def _w3_apply_b(ctx1, w3, use_f2):
    """Apply the two-branch waist branch choice (use_f2 (F,) bool) -> blend (_pw_blend_deg) -> clamp -> apply_local_euler_rotation(pel, ...)[1]."""
    use = np.asarray(use_f2, bool)
    tw, tilt = w3['tw'], w3['tilt']
    _th = np.where(use[:, None], w3['F2'], w3['F1'])
    low = w3['twist']; high = _th[:, tw]
    diff = ((high - low + 180.0) % 360.0) - 180.0          # joint_ik._pw_blend_deg
    _yaw = low + w3['w'] * diff
    angles = np.zeros((use.shape[0], 2))
    angles[:, tw] = _yaw; angles[:, tilt] = _th[:, tilt]
    thc = _clamp_angles_b(angles, w3['limits'])
    return _euler_s1b(_PEL, [np.radians(thc[:, 0]), np.radians(thc[:, 1])], w3['order'])[1]


# ═══════════════════ Scans: two-branch waist · chest cap · upper body/human points/EE correction/head point ═══════════════════
_CAP_TYPES = ('Pos_1DoF', 'Pos_2DoF', 'Pos_3DoF')                     # types for which estimate_waist_point calls _so3_cap
_HUMAN_ADJ_TYPES = ('0DoF', 'Pos_1DoF', 'Pos_2DoF', 'Pos_3DoF')       # human point and rotation adjustment blocks; 5DoF has neither


def _w3_scan(phi, hyst, prev0):
    """Two-branch (F1/F2) waist carry-over of joint_ik.decompose_waist, verbatim. phi goes through .tolist() to get the same Python floats as the scalar.
    Returns (use_f2 (F,) bool, prev_last)."""
    out = []; prev = prev0
    for p in np.asarray(phi, float).tolist():
        use = abs(p) > 90.0
        if prev is not None and abs(abs(p) - 90.0) < hyst:
            use = bool(prev)
        prev = int(use)
        out.append(use)
    return np.array(out, dtype=bool), prev


def _chest_cap_scan(raw, cap, prev0):
    """Carry-over of _so3_cap(raw_i, chest_{i-1}, cap) in estimate_waist_point.
    Active candidate frames call **the scalar _so3_cap itself**, so bit identity holds by construction. The pre-screen only selects frames that can be skipped:
    if chest_{i-1} equals raw_{i-1} (capped[i-1] False), the scalar angle equals _so3_relangle_b(raw_{i-1}, raw_i)
    (batched scipy == per frame, checked with array_equal on 20k pairs). Frames near the boundary (within relative 1e-9 of the cap) still call the scalar.
    capped[i] = (_so3_cap did not return the input row object) = scalar `angle > max_ang and angle > 1e-12`."""
    raw = np.asarray(raw, float)
    F = raw.shape[0]
    chest = raw.copy()
    capped = np.zeros(F, dtype=bool)
    if F == 0:
        return chest, capped
    if prev0 is not None:
        row = chest[0]
        ret = _pe._so3_cap(row, prev0, cap)
        if ret is not row:
            chest[0] = ret; capped[0] = True
    if F == 1:
        return chest, capped
    alpha = _so3_relangle_b(raw[:-1], raw[1:])
    thr = cap * (1.0 - 1e-9)
    safe = (~(alpha > thr)) | ~(alpha > 1e-12)            # conservative negation of the scalar cap condition (NaN -> scalar call)
    safe &= ~np.isnan(alpha)
    for i in range(1, F):
        if not capped[i - 1] and safe[i - 1]:
            continue                                      # chest_i = raw_i (the scalar also returns Rt)
        row = chest[i]
        ret = _pe._so3_cap(row, chest[i - 1], cap)
        if ret is not row:
            chest[i] = ret; capped[i] = True
    return chest, capped


# Twin of point_estimation._clamp_serial_ori (form with R_parent given). R_target (F,3,3).
def _clamp_serial_ori_b(R_target, joint_type_str, R_parent, limits):
    R_mat = np.asarray(R_target, float)
    if R_parent is not None:
        R_mat = np.asarray(R_parent, float).T @ R_mat
    order = (joint_type_str or "").split('#')[0].strip().split('_', 1)[0]
    axes, signs = _parse_signed_order(order); k = len(axes)
    if k == 0:
        return np.asarray(R_target, float)
    fill = [a for a in 'xyz' if a not in axes]
    seq = ''.join((list(axes) + fill)[:3]).upper()
    ang = R.from_matrix(R_mat).as_euler(seq, degrees=False)
    ang_kept = np.zeros_like(ang); ang_kept[:, :k] = ang[:, :k]
    for i in range(min(k, len(limits or []))):
        lim = limits[i]
        if lim is None:
            continue
        low, high, d = lim
        s_ = np.degrees(ang[:, i]) * signs[i]
        m = -s_ if d == 'm' else s_
        m = np.minimum(np.maximum(m, low), high)
        ang_kept[:, i] = np.radians((-m if d == 'm' else m) / signs[i])
    Rp = R.from_euler(seq, ang_kept).as_matrix()
    return Rp if R_parent is None else np.asarray(R_parent, float) @ Rp


# R_partial of joint_ik.decompose_serial (batched). R_target (F,3,3), R_parent (F,3,3) or None.
def _decompose_serial_partial_b(R_target, joint_type_str, R_parent=None):
    R_mat = np.asarray(R_target, float)
    F = R_mat.shape[0]
    if R_parent is not None:
        R_mat = _swap(np.asarray(R_parent, float)) @ R_mat
    order = (joint_type_str or "").split('#')[0].strip().split('_', 1)[0]
    if not order:
        return np.broadcast_to(np.eye(3), (F, 3, 3))
    axes, signs = _parse_signed_order(order)
    k = len(axes)
    if k >= 3:
        seq = ''.join(axes[:3]).upper()
        ang = R.from_matrix(R_mat).as_euler(seq, degrees=False)
        return R.from_euler(seq, ang).as_matrix()
    # joint_ik._project_serial
    A = [_axis_vec(a, s) for a, s in zip(axes, signs)]
    if k == 1:
        t1 = _twist_angle_b(R_mat, A[0])
        return R.from_rotvec(A[0][None, :] * t1[:, None]).as_matrix()
    a1, a2 = A[0], A[1]
    t = _mv_b(R_mat, np.broadcast_to(a2, (F, 3)))
    # e1/e2 are principal axes (two components zero) and stride-0 broadcasts, so summation order does not matter; only then is _dot_b used (never for a general y).
    e1 = a2; e2 = _pe._cross(a1, a2)
    t1 = np.arctan2(_dot_b(t, np.broadcast_to(e2, (F, 3))), _dot_b(t, np.broadcast_to(e1, (F, 3))))
    R1 = R.from_rotvec(a1[None, :] * t1[:, None]).as_matrix()
    t2 = _twist_angle_b(_swap(R1) @ R_mat, a2)
    return R1 @ R.from_rotvec(a2[None, :] * t2[:, None]).as_matrix()


def _waist_head_b(ctx1, st1_view, P, EE):
    """Batch version of estimate_waist_point (with state carry-over) + estimate_head_point_from_gaze (the waist/head part of human2point.step1_frame).
    st1_view is read only (prev_chest_ori, waist_branch['prev']); state is written by the caller (end of step1_batch).
    Returns dict(chest, rp, hp, ee (4 keys), chest_last, w3_prev_last)."""
    t = ctx1.R_waist_type; ri = ctx1.ref_index; ji = ctx1.ji
    P = np.asarray(P, float); F = P.shape[0]
    H = np.asarray(EE['spine'], float)
    ee = {k: np.array(EE[k], dtype=float, copy=True) for k in EE}

    # raw -> two-branch waist scan -> apply branch -> chest cap scan
    r = _waist_raw_b(ctx1, P, H)
    bs = st1_view.waist_branch                    # None -> scalar has branch_state=None -> no hysteresis or carry-over (|φ|>90 only)
    prev_b = None if bs is None else bs.get('prev')
    w3_prev_last = prev_b                         # for other waist types the scalar does not touch branch_state (carry-over unchanged)
    if r['w3'] is not None:
        if bs is None:
            use = np.abs(r['w3']['phi']) > 90.0   # stateless rule (as in joint_ik.decompose_waist); w3_prev_last is None (no state to use)
        else:
            use, w3_prev_last = _w3_scan(r['w3']['phi'], ri.get("waist_branch_hyst_deg", 0.0), prev_b)
        raw = _w3_apply_b(ctx1, r['w3'], use)
    else:
        raw = r['raw']
    if t in _CAP_TYPES:
        chest, _ = _chest_cap_scan(raw, ri["waist_cap_max_ang"], st1_view.prev_chest_ori)
    else:
        chest = np.asarray(raw, float)

    # Upper body; waist rotation center: no c_piv -> no-pivot formula (bit-identical), otherwise piv = irp[pel] + c.
    i_pel = ri["robot_pelvis"]; i_ch = ri["robot_chest"]; up = ri["robot_upper"]; hc = ri["human_chest"]
    L = ri["robot_waist_len"]
    irp = np.asarray(ctx1.initial_robot_points, float)
    rp = np.broadcast_to(irp, (F,) + irp.shape).copy()
    c_piv = ri.get("waist_pivot")
    if c_piv is not None:
        piv = irp[i_pel] + np.asarray(c_piv, float)                    # same operands as the scalar `robot_points[pelvis] + c` (copy of initial points)
        pivb = np.broadcast_to(piv, (F, 3))
        leverb = np.broadcast_to(np.asarray(ri["waist_rest_lever"], float), (F, 3))
    if t in _CAP_TYPES:
        if c_piv is None:
            u = np.asarray(ri["waist_link_axis_local"], float)
            rp[:, i_ch] = rp[:, i_pel] + _mv_b(chest, np.broadcast_to(u, (F, 3))) * L
            rp[:, up] = _rigid_rot_b(rp[:, up], chest, rp[:, i_pel])
        else:
            rp[:, i_ch] = piv + _mv_b(chest, leverb)
            rp[:, up] = _rigid_rot_b(rp[:, up], chest, pivb)
    elif t == '5DoF':
        d3 = _vector_dir_b(irp[i_pel], P[:, hc])
        rp[:, i_ch] = rp[:, i_pel] + d3 * L
        if c_piv is None:
            rp[:, up] = _rigid_rot_b(rp[:, up], chest, rp[:, i_pel])
        else:                                                          # same order as the scalar: re-place the chest point from R, upper body about piv
            rp[:, i_ch] = piv + _mv_b(chest, leverb)
            rp[:, up] = _rigid_rot_b(rp[:, up], chest, pivb)
        X = _swap(chest) @ H                                   # local residual (same as the point_estimation 5DoF block)
        X_c = _clamp_serial_ori_b(X, ri["joint_type"].get("3D_waist"), np.eye(3), ri["waist_3d_limits"])
        upper = chest @ X_c                                    # clamped chest (neck parent, scalar upper_out['upper_ori'])
        apply_rot = upper @ _swap(chest)
        lever3 = ri.get("waist_3d_lever")                      # 3D block rotation center; same formula as the scalar
        ctr3 = rp[:, i_ch] if lever3 is None else piv + _mv_b(chest, np.broadcast_to(np.asarray(lever3, float), (F, 3)))
        rp[:, up] = _rigid_rot_b(rp[:, up], apply_rot, ctr3)

    # human point adjustment + human rotation adjustment (EE head/l_hand/r_hand)
    if t in _HUMAN_ADJ_TYPES:
        if c_piv is None:
            off = np.asarray(ri["chest_offset_rest"], float)
            vc = rp[:, i_pel] + _mv_b(chest, np.broadcast_to(off, (F, 3)))
        else:
            vc = piv + _mv_b(chest, np.broadcast_to(np.asarray(ri["chest_offset_pivot"], float), (F, 3)))
        adj = P[:, hc] - vc
        hp = P - adj[:, None, :]
        arh = chest @ _swap(H)
        hp = _rigid_rot_b(hp, arh, hp[:, hc])
        for k in ('head', 'l_hand', 'r_hand'):
            ee[k] = arh @ ee[k]
    else:
        hp = P.copy()

    # head point: neck parent = upper-body orientation (5DoF: tilt·X_c, otherwise chest; same as scalar human2point)
    upper = upper if t == '5DoF' else chest
    v = np.asarray(ctx1.head_link_axis_local, float)
    R_partial = _decompose_serial_partial_b(ee['head'], ctx1.neck_joint_type, R_parent=upper)
    head_dir = _mv_b(upper @ R_partial, np.broadcast_to(v, (F, 3)))
    nrm = _nrm_b(head_dir)
    ok = nrm > 1e-9
    head_dir = np.where(ok[:, None], head_dir / np.where(ok, nrm, 1.0)[:, None], v[None, :])
    rp[:, ji.Head] = rp[:, ji.Neck] + head_dir * ctx1.head_len

    return dict(chest=chest, rp=rp, hp=hp, ee=ee, chest_last=chest[-1].copy() if F else st1_view.prev_chest_ori,   # copy so the state is not a view into the result array
                w3_prev_last=w3_prev_last)


# ═══════════════════ Non-collar arm (wrist · EE · elbow scan) + step1_batch assembly ═══════════════════
_EYE3 = np.eye(3)


# Twin of np.dot(a, b) when **y (second argument) is a freshly allocated (16-byte aligned) 3-vector**. With MKL, ddot
# changes summation order with the address alignment of y (not of the first argument): y 16 B aligned -> (p0+p2)+p1 (2-lane SIMD + tail), y 8 B aligned -> (p0+p1)+p2.
# Row views of a C-contiguous (N,3) array are 16 B on even rows and 8 B on odd rows (_dot_b alternates the same way). np.dot(view, fresh)
# follows the fresh rule. Classify the y operand of each scalar np.dot: fresh array -> _dot3f_b, principal axis/stride-0 -> _dot_b, otherwise -> scalar call.
def _dot3f_b(a, b):          # (F,3),(F,3) → (F,)
    p = a * b
    return (p[:, 0] + p[:, 2]) + p[:, 1]


# Left-to-right component-form twin of the scalar x[0]*y[0] + x[1]*y[1] + x[2]*y[2] (Python left associativity = (p0+p1)+p2). Used only by the offset-elbow code (no np.dot).
def _dot3s_b(a, b):          # (F,3),(F,3) → (F,)
    p = a * b
    return (p[:, 0] + p[:, 1]) + p[:, 2]


def _map_f(fn, x, n):
    """Apply math function fn elementwise to an (n,) float array (Python float inputs) -> float array. Bit-identical to frompyfunc(fn)(x).astype(float) (same calls), faster."""
    return np.fromiter(map(fn, x.tolist()), float, n)


def _offset_phi_rB_b(D2, ns):
    """Batch version of point_estimation.offset_elbow_phi_rB (bit-identical): acos/sin/cos = math.* called elementwise (map, _map_f), clip = minimum(maximum)."""
    D2 = np.asarray(D2, float)
    x = (D2 - ns.K) / (2.0 * ns.rho)
    x_c = np.minimum(np.maximum(x, -1.0), 1.0)
    n = x_c.shape[0]
    phi = ns.base + _map_f(_mh.acos, x_c, n)                  # map(math.*): same function and inputs -> bit-identical
    phi = np.where(phi > ns.phi_max, ns.phi_max, phi)         # φ ≤ π − ε guard; same bits as the scalar `phi_max if phi > phi_max else phi` (NaN kept)
    phl = phi.tolist()
    s = np.fromiter(map(_mh.sin, phl), float, n); c = np.fromiter(map(_mh.cos, phl), float, n)
    rB2 = ns.r0 + 2.0 * ns.d * (ns.q_u * s + ns.q_m * c)
    return phi, s, c, np.sqrt(np.where(rB2 > 0.0, rB2, 0.0))


def _virtual_wrist_b(S, E, W, s, c, ns):
    """Batch version of point_estimation.virtual_wrist (bit-identical). Guard |w⊥|² < 1e-18 -> W."""
    S = np.asarray(S, float); E = np.asarray(E, float); W = np.asarray(W, float)
    u = E - S; u = u / _nrm_b(u)[:, None]
    w = W - E
    wu = _dot3s_b(w, u)
    wp = w - wu[:, None] * u
    n2 = _dot3s_b(wp, wp)
    small = n2 < 1e-18
    cm = ns.d + ns.q_u * s + ns.q_m * c
    with np.errstate(divide='ignore', invalid='ignore'):
        m = (cm[:, None] * wp - ns.q_n * _cross_b(u, wp)) / np.where(small, 1.0, n2)[:, None]
    n = _cross_b(u, m)
    Wv = E + (ns.p_u * c - ns.p_m * s)[:, None] * u + (ns.p_u * s + ns.p_m * c)[:, None] * m + ns.p_n * n
    return np.where(small[:, None], W, Wv)


def _wrist_b(S, Wt, arm_len, margin, inner_len, inner_margin=1.05, fold_len=0.0):
    """Batch version of point_estimation.estimate_wrist_point. lo/hi use the same Python-float expressions as the scalar (fold_len = offset-side D_fold)."""
    S = np.asarray(S, float); W = np.asarray(Wt, float)
    d = W - S; dlen = _nrm_b(d)
    small = dlen < 1e-9
    hi = arm_len * margin
    lo = min(max(inner_len * inner_margin, fold_len), hi)
    dlen_c = np.minimum(np.maximum(dlen, lo), hi)
    out = S + d * (dlen_c / np.where(small, 1.0, dlen))[:, None]       # scalar `d * (dlen_c / dlen)`
    return np.where(small[:, None], W, out)


def _ee_b(rw, Rh, hand_len, ee_rest_dir):
    """Point batch of point_estimation.estimate_ee_point: ax = R@u, link = ax/n if n>1e-12 else u/(_nrm(u)+1e-12)."""
    rw = np.asarray(rw, float); u = np.asarray(ee_rest_dir, float)
    F = rw.shape[0]
    ax = _mv_b(np.asarray(Rh, float), np.broadcast_to(u, (F, 3)))
    n = _nrm_b(ax)
    ok = n > 1e-12
    link = np.where(ok[:, None], ax / np.where(ok, n, 1.0)[:, None], (u / (_pe._nrm(u) + 1e-12))[None, :])
    return rw + link * hand_len


def _elbow_raw_b(S, E, W):
    """Batch version of human2point.human_elbow_uni_vec. has False == scalar None (normal_perp < 1e-9); raw in that row is garbage, bend is 0.0."""
    S = np.asarray(S, float); E = np.asarray(E, float); W = np.asarray(W, float)
    d = W - S
    du = d / (_nrm_b(d) + 1e-12)[:, None]
    e2s = E - S
    pl = _dot3f_b(e2s, du)                                 # scalar np.dot(elbow_to_shoulder, d_vector_unit): y = fresh array -> _dot3f_b
    normal = E - (S + pl[:, None] * du)
    perp = _nrm_b(normal)
    bend = perp / (_nrm_b(e2s) + 1e-12)
    has = ~(perp < 1e-9)                                   # NaN counts as valid (not None), as in the scalar
    raw = normal / np.where(has, perp, 1.0)[:, None]
    return raw, np.where(has, bend, 0.0), has


def _elbow_scan(raw, bend, has, bend_min, cap_ang, prev0, stats=None):
    """Carry-over scan of human2point.stabilize_elbow_vec. raw rows = human_elbow_uni_vec output (unit vectors) as is; rows with has False are None.
    Returns (vec (F,3), prev_last); prev_last has the same value as the array the scalar leaves as state (the object is owned by the scan).

    Fast path (uncapped frames on the general path): the scalar _cap_unit_vec measures the angle with up = prev/_nrm(prev), ut = raw_i/_nrm(raw_i)
    and returns ut if ang ≤ cap (or < 1e-9). If the previous state's **value** is bit-equal to q_{i-1} = raw_{i-1}/_nrm, the scalar ang is
    the same expression as α̂_i = arccos(clip(p_i·q_i)), p_i = q_{i-1}/_nrm(q_{i-1}). The test keeps a relative 1e-9 margin on the cap (conservative);
    NaN, boundary and n<1e-9 cases call the scalar. Fast-path output is q_i (same expression as the scalar ut: row / _nrm).
    In-place semantics: the scalar renormalizes the state object on entry (`up /= n0`), but afterwards the state becomes a new array (ut or the slerp result),
    so the renormalized old object is discarded (hold does not call _cap_unit_vec, so no renormalization). Tracking values is therefore enough.
    Scalar-call frames pass the state object as is so the in-place renormalization also matches. prev0 is copied so the caller's array is not modified
    (final values are the same: the modified old object is either discarded or, if held to the end, never renormalized).
    stats: if a dict is given, per-path frame counts are stored under 'fast'/'scalar' (for diagnostics and tests)."""
    raw = np.asarray(raw, float); bend = np.asarray(bend, float); has = np.asarray(has, bool)
    F = raw.shape[0]
    vec = np.empty((F, 3))
    prev = None if prev0 is None else np.array(prev0, dtype=float, copy=True)
    n_fast = 0
    if F == 0:
        if stats is not None: stats.update(fast=0, scalar=0)
        return vec, prev
    general = has & ~(bend < bend_min)                       # negation of scalar (1): v_raw present and not bend < bend_min
    n1 = _nrm_b(raw)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = raw / np.where(n1 > 0, n1, 1.0)[:, None]
        fastok = np.zeros(F, dtype=bool)
        if F > 1:
            n0 = _nrm_b(q[:-1])
            p = q[:-1] / np.where(n0 > 0, n0, 1.0)[:, None]
            c = _dot3f_b(p, q[1:])                           # scalar np.dot(up, ut): y = ut fresh array -> _dot3f_b
            alpha = np.arccos(np.minimum(np.maximum(c, -1.0), 1.0))
            fastok[1:] = (general[1:] & (n1[1:] >= 1e-9) & (n0 >= 1e-9)
                          & (alpha <= cap_ang * (1.0 - 1e-9)) & ~np.isnan(alpha))
    # end (exclusive) of each fastok run: run_end[i] = first not-fastok index after i
    nf = np.flatnonzero(~fastok)
    prev_is_q = False                                        # current state value == q_{i-1} (bitwise)
    i = 0
    while i < F:
        if prev_is_q and fastok[i]:
            k = np.searchsorted(nf, i)
            j = int(nf[k]) if k < nf.size else F
            vec[i:j] = q[i:j]
            prev = q[j - 1].copy()                           # scalar state = last ut (fresh array)
            n_fast += j - i
            i = j
            continue
        ret = _stabilize_elbow_vec(raw[i].copy() if has[i] else None, float(bend[i]), prev, bend_min, cap_ang)
        prev = ret                                           # same object (on hold, the same object is renormalized in place on the next general frame)
        vec[i] = ret
        prev_is_q = bool(has[i]) and np.array_equal(ret, q[i])
        i += 1
    if stats is not None: stats.update(fast=n_fast, scalar=F - n_fast)
    return vec, prev


def _elbow_point_b(S, W, r_A, r_B, dirv, eps=1e-6):
    """Batch version of point_estimation.estimate_elbow_point. Returns (E (F,3), fail (F,)); fail = scalar ValueError (d > r_A+r_B+eps).
    Python-float `**` -> _POW, math.hypot -> _HYPOT. Parenthesization as in the scalar: C = A + (coef * (B-A)) / d.
    r_B: float or (F,) array (per-frame r_B for the offset elbow; the scalar uses a Python float r_B per frame). Return unchanged."""
    A = np.asarray(S, float); Bp = np.asarray(W, float); dirv = np.asarray(dirv, float)
    F = A.shape[0]
    d = _nrm_b(A - Bp)
    fail = d > r_A + r_B + eps
    contact = ~fail & (np.abs((r_A + r_B) - d) <= eps)
    rA2 = r_A ** 2                                            # same Python-float expression as the scalar
    if np.ndim(r_B) == 0:
        rB2 = r_B ** 2                                        # float r_B path
    else:                                                     # offset elbow: per-frame r_B; twin of the scalar Python-float `**` (libm pow)
        r_B = np.asarray(r_B, float)
        rB2 = np.fromiter(map(_mh.pow, r_B.tolist(), _it.repeat(2.0)), float, r_B.shape[0])   # = _POW(r_B, 2) (math.pow(x, 2) ≡ math.pow(x, 2.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        BA = Bp - A
        E_contact = A + r_A * (BA / d[:, None])
        d2 = np.asarray(_POW(d, 2), dtype=object).astype(float)
        coef = (rA2 - rB2 + d2) / (2 * d)
        C = A + (coef[:, None] * BA) / d[:, None]
        CA = C - A
        val = rA2 - _dot3f_b(CA, CA)                         # np.dot(C-A, C-A): y = fresh array -> _dot3f_b
        rc = np.sqrt(np.maximum(val, 0.0))
        normal = BA / d[:, None]
        ref = _EYE3[np.argmin(np.abs(normal), axis=1)]
        t1 = _cross_b(normal, ref); t1 = t1 / _nrm_b(t1)[:, None]
        t2 = _cross_b(normal, t1); t2 = t2 / _nrm_b(t2)[:, None]
        a = rc * _dot3f_b(dirv, t1)                          # y = tangent (fresh _cross array) -> _dot3f_b; alignment of x (direction) irrelevant
        b = rc * _dot3f_b(dirv, t2)
        Rr = np.asarray(_HYPOT(a, b), dtype=object).astype(float)
        small = Rr < 1e-12
        Rs = np.where(small, 1.0, Rr)
        E_gen = C + rc[:, None] * ((a / Rs)[:, None] * t1 + (b / Rs)[:, None] * t2)
        E_deg = C + rc[:, None] * t1
    E = np.where(small[:, None], E_deg, E_gen)
    E = np.where(contact[:, None], E_contact, E)
    E = np.where(fail[:, None], np.nan, E)
    return E.reshape(F, 3), fail


# ═══════════════════ Collar arm (S_target vectorized · cap/clamp scan · wrist re-clamp) ═══════════════════
_ARM_CHEST_TYPES = ('2DoF_Ori_Adj', '2DoF_Ori', 'Pos_2DoF', 'Pos_3DoF')   # _arm_chest_ori rule of human2point.step1_frame


def _point_select_idx_b(vu, sel, mask):
    """Batch version of the argmax (2 candidates) in point_estimation.point_select. vu (F,2,3) unit candidate vectors, sel (F,3), mask (F,) = frames where the scalar calls point_select.
    After the fast comparison `dp1 > dp0` (ties -> 0), mask frames whose two dot products are within 1e-12 or NaN recompute the scalar expression `np.argmax(vu @ sel)`
    as is (with NaN, np.argmax picks the first NaN, which can differ from the fast comparison)."""
    dp = (vu @ sel[:, :, None])[:, :, 0]
    idx = (dp[:, 1] > dp[:, 0]).astype(int)                    # argmax over 2 values: ties -> 0
    amb = mask & ~(np.abs(dp[:, 1] - dp[:, 0]) > 1e-12)
    for i in np.flatnonzero(amb):
        idx[i] = int(np.argmax(np.array(vu[i]) @ np.array(sel[i])))
    return idx


def _collar_target_b(ctx1, side, hp, rp, chest, H_chest_ori):
    """Batch version of steps 0)-2) of point_estimation.estimate_shoulder_point (up to S_target, return_viz=False path).
    Wrist anchor weight: intersection target W = S_rest + v_h + w·(S_h − S_rest) (frame.h_W_target in human2point); candidate selection and arm ratio r use v_h.
    Alignment rule: every y operand of a scalar np.dot is a fresh array (a, renormalized a, n, plane_normal, u1, tangents, ...) -> _dot3f_b.
    The plane-miss fallback is closed form (θ* = φ or φ+π); np.arctan2/cos/sin scalar == vector.
    Python-float `**2` (r_B, d, _nrm(C-A)) -> _POW, math.acos/sin -> _ACOS/_SIN, Python min/max -> where with the same argument order.
    Returns dict: S_target, C, Rco, a, l_RCS, S_rest (F,...), fail (F,) for frames where the scalar raises (fallback ValueError on _nrm(v_proj)<1e-8,
    sel None -> numpy matmul ValueError in point_select `vectors_unit @ None`), dbg_fallback (plane-miss fallback), dbg_nocircle (spheres do not intersect), dbg_inner (non-intersecting, inside case: farthest-point fallback)."""
    ji, hi = ctx1.ji, ctx1.hi
    cf = ctx1.collar_ns[side]
    if side == 'L':
        hi_c, hi_s, hi_w, ji_c, ji_s = hi.LeftCollar, hi.LeftShoulder, hi.LeftWrist, ji.LeftCollar, ji.LeftShoulder
    else:
        hi_c, hi_s, hi_w, ji_c, ji_s = hi.RightCollar, hi.RightShoulder, hi.RightWrist, ji.RightCollar, ji.RightShoulder
    side_cf = getattr(cf, 'side', 'R')
    margin = getattr(cf, 'reach_margin', 0.97)
    ramp_lo = getattr(cf, 'ramp_lo', 0.85)
    ramp_hi = getattr(cf, 'ramp_hi', 1.0)
    hp = np.asarray(hp, float); rp = np.asarray(rp, float)
    F = hp.shape[0]
    Rco = np.asarray(chest, float)
    a = _mv_b(Rco, np.broadcast_to(np.asarray(cf.collar_axis_local, float), (F, 3)))
    a = a / (_nrm_b(a) + 1e-12)[:, None]
    C = rp[:, ji_c].copy()
    H_S = hp[:, hi_s]
    S_rest = rp[:, ji_s].copy()
    C = C + _dot3f_b(S_rest - C, a)[:, None] * a              # circle center; scalar np.dot(S_rest−C, a): y = a fresh array -> _dot3f_b
    v_arm = hp[:, hi_w] - H_S                                  # frame.h_arm_vec = v_h (candidate selection, arm ratio r)
    W = S_rest + v_arm + ctx1.wrist_anchor_weight * (H_S - S_rest)   # frame.h_W_target = S_rest + v_h + w·(S_h − S_rest) (intersection target only)
    l_RCS = _nrm_b(S_rest - C)
    arm = cf.arm_len
    with np.errstate(divide='ignore', invalid='ignore'):
        # 0) H_reach
        Rh = np.asarray(H_chest_ori, float)
        h_collar = hp[:, hi_c if hi_c is not None else hi.Spine3]
        u_local = _mv_b(_swap(Rh), H_S - h_collar)            # Rh.T @ (H_S - h_collar)
        dir_r = _mv_b(Rco, u_local)
        dir_r = dir_r - _dot3f_b(dir_r, a)[:, None] * a        # np.dot(dir_r, a): y = a fresh array
        nrm = _nrm_b(dir_r)
        okh = nrm > 1e-9
        H_reach = np.where(okh[:, None], C + (dir_r / nrm[:, None]) * l_RCS[:, None], S_rest)

        # 1) compute_circle_of_intersection(W, arm*margin, C, l_RCS)
        r_A = arm * margin
        rA2 = r_A ** 2                                         # same type of expression as the scalar (constant)
        BA = C - W
        d = _nrm_b(BA)
        outer = d > r_A + l_RCS + 1e-6
        inner = d < np.abs(r_A - l_RCS)                       # wrist sphere contains the collar circle (fallback uses the farthest point)
        rB2 = np.asarray(_POW(l_RCS, 2), dtype=object).astype(float)
        d2 = np.asarray(_POW(d, 2), dtype=object).astype(float)
        coef = (rA2 - rB2 + d2) / (2 * d)
        Cc = W + (coef[:, None] * BA) / d[:, None]
        val = rA2 - np.asarray(_POW(_nrm_b(Cc - W), 2), dtype=object).astype(float)
        nocircle = outer | inner | (val < 0.0)                # tangent band val < 0 -> non-intersecting (scalar compute_circle_of_intersection returns None)
        whole = ~nocircle
        inner = nocircle & (d < np.maximum(r_A, l_RCS))       # fallback inside/outside = scalar _sgn test (true non-intersection matches d < |rA − l|)
        rc = np.sqrt(val)
        normal = BA / d[:, None]
        ref = _EYE3[np.argmin(np.abs(normal), axis=1)]
        t1 = _cross_b(normal, ref); t1 = t1 / _nrm_b(t1)[:, None]
        t2 = _cross_b(normal, t1); t2 = t2 / _nrm_b(t2)[:, None]

        # realign_select_vec_dyn(v_arm, a, side): normalizes a once more (changes bits, kept as in the scalar)
        a2 = a / (_nrm_b(a) + 1e-12)[:, None]
        v = v_arm - _dot3f_b(v_arm, a2)[:, None] * a2          # y = renormalized a, fresh array
        nv = _nrm_b(v)
        sel_none = nv < 1e-9
        X = v / nv[:, None]
        if side_cf == 'R':
            X = -X
        Z = _cross_b(X, a2)
        sel = (-Z) / (_nrm_b(Z) + 1e-12)[:, None]

        # circle_points_and_Plane_dyn(0, None, whole, a): n = a/(|a|+1e-12) (same expression as a2)
        n = a / (_nrm_b(a) + 1e-12)[:, None]
        vA = _dot3f_b(t1, n); vB = _dot3f_b(t2, n)             # y = n fresh array
        vC = _dot3f_b(C - Cc, n) / rc
        R_amp = np.hypot(vA, vB)
        fb = np.abs(vC) > R_amp
        phi = np.arctan2(vB, vA)
        acs = np.arccos(vC / R_amp)
        th1 = acs + phi; th2 = -acs + phi
        cand = np.stack([Cc + (rc * np.cos(th))[:, None] * t1 + (rc * np.sin(th))[:, None] * t2 for th in (th1, th2)], axis=1)  # (F,2,3)

        # point_select(cands, center, sel): norm(axis=2) == scalar (2,3) axis=1, (F,2,3)@(F,3,1) == scalar gemv.
        # Only argmax is used, so frames whose two dot products are within 1e-12 (or NaN) recompute the scalar expression as is (conservative).
        vecs = cand - Cc[:, None, :]
        vu = vecs / np.linalg.norm(vecs, axis=2, keepdims=True)
        idx = _point_select_idx_b(vu, sel, whole & ~fb & ~sel_none)
        S_sel = cand[np.arange(F), idx]

        # plane-miss fallback: closest_circle_point_to_plane(cc, n, C, rc, vA, vB, vC, phi), closed form θ* = φ or φ+π
        fb_m = whole & fb
        S_fb = np.zeros((F, 3)); fb_fail = np.zeros(F, dtype=bool)
        fi = np.flatnonzero(fb_m)
        if fi.size:
            th = phi[fi] + np.where(vC[fi] > 0, 0.0, np.pi)
            rcf = rc[fi]
            pstar = Cc[fi] + (rcf * np.cos(th))[:, None] * t1[fi] + (rcf * np.sin(th))[:, None] * t2[fi]
            pn = n[fi] / _nrm_b(n[fi])[:, None]
            Cf = C[fi]
            plane_v = pstar - Cf
            vp = plane_v - _dot3f_b(plane_v, pn)[:, None] * pn   # y = plane_normal fresh array
            nvp = _nrm_b(vp)
            fb_fail[fi] = nvp < 1e-8
            vp = vp / nvp[:, None]
            S_fb[fi] = Cf + rc[fi][:, None] * vp

        # spheres do not intersect: outside = closest point, inside = farthest point (same expression as the scalar C + (sgn·d)·l_RCS)
        dd = W - C
        dd = dd - _dot3f_b(dd, a)[:, None] * a
        dd = dd / (_nrm_b(dd) + 1e-12)[:, None]
        S_nc = C + (np.where(inner, -1.0, 1.0)[:, None] * dd) * l_RCS[:, None]

        S_reach = np.where(nocircle[:, None], S_nc, np.where(fb[:, None], S_fb, S_sel))
        vr = S_reach - C
        vr = vr - _dot3f_b(vr, a)[:, None] * a
        nr = _nrm_b(vr)
        okp = nr > 1e-9
        S_reach = np.where(okp[:, None], C + (vr / nr[:, None]) * l_RCS[:, None], S_reach)

        # 2) w_S = _smoothstep((r - lo)/max(hi - lo, 1e-9)) → _slerp_on_sphere(H_reach, S_reach, w_S, C, l_RCS)
        r = _nrm_b(v_arm) / (arm + 1e-9)
        tt = (r - ramp_lo) / max(ramp_hi - ramp_lo, 1e-9)
        tt = np.where(tt > 0.0, tt, 0.0)                       # max(0.0, t)
        tt = np.where(tt < 1.0, tt, 1.0)                       # min(1.0, ·)
        w = tt * tt * (3.0 - 2.0 * tt)
        if getattr(cf, 'dir_gate', False):                     # 2b) forward-direction gate; twin of step 2b) in the scalar estimate_shoulder_point
            f_fwd = _dot3f_b(v_arm, Rco[:, :, 2]) / (_nrm_b(v_arm) + 1e-12)
            tg = (f_fwd - cf.dir_gate_lo) / max(cf.dir_gate_hi - cf.dir_gate_lo, 1e-9)
            tg = np.where(tg > 0.0, tg, 0.0)
            tg = np.where(tg < 1.0, tg, 1.0)
            w = w * (tg * tg * (3.0 - 2.0 * tg))
        v0 = H_reach - C; v1 = S_reach - C
        n0 = _nrm_b(v0); n1 = _nrm_b(v1)
        ret_to = (n0 < 1e-9) | (n1 < 1e-9)
        u0 = v0 / n0[:, None]; u1 = v1 / n1[:, None]
        c = _dot3f_b(u0, u1)                                   # np.dot(u0, u1): y = u1 fresh array
        c = np.where(-1.0 > c, -1.0, c)                        # max(c, -1.0)
        c = np.where(1.0 < c, 1.0, c)                          # min(·, 1.0)
        ang = np.asarray(_ACOS(c), dtype=object).astype(float)
        small = ang < 1e-9
        s = np.asarray(_SIN(ang), dtype=object).astype(float)
        k0 = np.asarray(_SIN((1 - w) * ang), dtype=object).astype(float) / s
        k1 = np.asarray(_SIN(w * ang), dtype=object).astype(float) / s
        u = k0[:, None] * u0 + k1[:, None] * u1
        S_sl = C + (u / _nrm_b(u)[:, None]) * l_RCS[:, None]
        S_target = np.where(ret_to[:, None], S_reach, np.where(small[:, None], C + u1 * l_RCS[:, None], S_sl))

    fail = whole & (sel_none | (fb & fb_fail))
    return dict(S_target=S_target, C=C, Rco=Rco, a=a, l_RCS=l_RCS, S_rest=S_rest, fail=fail,
                dbg_fallback=fb_m, dbg_nocircle=nocircle, dbg_inner=inner)


def _collar_scan(tgt, cfg_ns, prev0):
    """Carry-over scan of step 3) cap + clamp in estimate_shoulder_point. Calls the scalar _cap_on_sphere and clamp_collar_point per frame as is.
    Per-frame 3-vectors are all passed as fresh copies so the y operands of np.dot inside the scalar (a, internal arithmetic results) match the scalar under the alignment rule.
    State L = Rcoᵀ @ (S_new - C) (chest-local direction). Returns (S_new (F,3), L_last). prev0 is read only."""
    max_ang = _mh.radians(getattr(cfg_ns, 'max_speed_dps', 90.0)) * getattr(cfg_ns, 'dt', 1.0 / 30.0)
    lim = getattr(cfg_ns, 'angle_limit', None)
    dsign = -1.0 if getattr(cfg_ns, 'theta_dir', 'p') == 'm' else 1.0
    S_t, C, Rco, a, l, Sr = tgt['S_target'], tgt['C'], tgt['Rco'], tgt['a'], tgt['l_RCS'], tgt['S_rest']
    F = S_t.shape[0]
    out = np.empty((F, 3))
    L = None if prev0 is None else np.asarray(prev0, float)
    for i in range(F):
        Ci = np.array(C[i]); Ri = np.array(Rco[i]); li = float(l[i])
        prev_S = (Ci + Ri @ L) if L is not None else None
        Sn = _pe._cap_on_sphere(np.array(S_t[i]), prev_S, Ci, li, max_ang)
        Sn = _pe.clamp_collar_point(Sn, np.array(Sr[i]), Ci, np.array(a[i]), li, lim, dsign)
        out[i] = Sn
        L = Ri.T @ (Sn - Ci)
    return out, L


@dataclass
class Step1BatchResult:
    human_points: np.ndarray        # (F, N_human, 3) adjusted human points
    robot_points: np.ndarray        # (F, N_robot, 3)
    chest: np.ndarray               # (F, 3, 3) robot chest orientation
    ee: dict                        # {'spine','head','l_hand','r_hand'} each (F,3,3); head/l_hand/r_hand after correction
    total_ms: float
    step2_points: Optional[np.ndarray] = None   # (F, N_robot, 3) Step2 input (offset-side Wrist row = W_v); offset-elbow configs only, otherwise None


def step1_batch(ctx1, st1, P, EE):
    """Batch version of the human2point.step1_frame frame loop (bit-identical). P (F,N_human,3) scaled human points, EE 4 keys (F,3,3).
    On success, updates the st1 carry-over state to the last-frame values and returns Step1BatchResult. If any frame has no elbow intersection (scalar ValueError),
    returns None without touching st1. For collar robots, frames where the scalar raises (collar fallback ValueError, matmul ValueError for sel None) also give None."""
    t0 = time.perf_counter()
    ji, hi = ctx1.ji, ctx1.hi
    pre = _waist_head_b(ctx1, st1, P, EE)                     # st1 read only
    hp, rp, chest, ee = pre['hp'], pre['rp'], pre['chest'], pre['ee']
    fail = np.zeros(rp.shape[0], dtype=bool)

    _inner = abs(ctx1.upperarm_len - ctx1.forearm_len)
    _w = ctx1.wrist_anchor_weight                             # wrist anchor weight (same expression as human2point.step1_frame: W = S_r + v_h + w·(S_h − S_r))
    _eo1 = ctx1.elbow_off
    _fold = {s: (_eo1[s].D_fold if (_eo1 is not None and _eo1[s] is not None) else 0.0) for s in ('L', 'R')}   # same rule as the scalar (human2point.step1_frame)
    collar_last = {}
    if ji.LeftCollar is not None:
        # as in human2point.step1_frame: per side S_target -> cap/clamp scan -> wrist re-clamp -> EE (L -> R)
        arm_chest = chest if ctx1.R_waist_type in _ARM_CHEST_TYPES else ee['spine']
        for side, hi_s, hi_w, ji_s, ji_w, ji_h, hk in [
                ('L', hi.LeftShoulder, hi.LeftWrist, ji.LeftShoulder, ji.LeftWrist, ji.LeftHand, 'l_hand'),
                ('R', hi.RightShoulder, hi.RightWrist, ji.RightShoulder, ji.RightWrist, ji.RightHand, 'r_hand')]:
            v_h = hp[:, hi_w] - hp[:, hi_s]
            tgt = _collar_target_b(ctx1, side, hp, rp, chest, arm_chest)
            S_new, collar_last[side] = _collar_scan(tgt, ctx1.collar_ns[side], st1.prev_collar_theta[side])
            fail |= tgt['fail']
            rp[:, ji_s] = S_new
            rp[:, ji_w] = _wrist_b(S_new, S_new + v_h + _w * (hp[:, hi_s] - S_new), ctx1.arm_len,
                                   ctx1.collar_cfg[side]['reach_margin'], _inner, fold_len=_fold[side])
            rp[:, ji_h] = _ee_b(rp[:, ji_w], ee[hk], ctx1.hand_len, ctx1.ee_dir[side])
    else:
        for side, hi_s, hi_w, ji_s, ji_w in [('L', hi.LeftShoulder, hi.LeftWrist, ji.LeftShoulder, ji.LeftWrist),
                                             ('R', hi.RightShoulder, hi.RightWrist, ji.RightShoulder, ji.RightWrist)]:
            v_h = hp[:, hi_w] - hp[:, hi_s]
            S_r = rp[:, ji_s]
            rp[:, ji_w] = _wrist_b(S_r, S_r + v_h + _w * (hp[:, hi_s] - S_r), ctx1.arm_len, 0.97, _inner, fold_len=_fold[side])
        for side, ji_w, ji_h, hk in [('L', ji.LeftWrist, ji.LeftHand, 'l_hand'), ('R', ji.RightWrist, ji.RightHand, 'r_hand')]:
            rp[:, ji_h] = _ee_b(rp[:, ji_w], ee[hk], ctx1.hand_len, ctx1.ee_dir[side])

    prev_last = {}
    eo = ctx1.elbow_off; wv = {}                              # offset elbow; twin of the elbow loop in the scalar step1_frame
    for side, hi_s, hi_e, hi_w, ji_s, ji_w, ji_e in [
            ('L', hi.LeftShoulder, hi.LeftElbow, hi.LeftWrist, ji.LeftShoulder, ji.LeftWrist, ji.LeftElbow),
            ('R', hi.RightShoulder, hi.RightElbow, hi.RightWrist, ji.RightShoulder, ji.RightWrist, ji.RightElbow)]:
        raw, bend, has = _elbow_raw_b(hp[:, hi_s], hp[:, hi_e], hp[:, hi_w])
        vec, prev_last[side] = _elbow_scan(raw, bend, has, ctx1.elbow_bend_min, ctx1.elbow_cap_ang, st1.prev_elbow_vec[side])
        ns = eo[side] if eo is not None else None
        if ns is None:
            Ep, f = _elbow_point_b(rp[:, ji_s], rp[:, ji_w], ctx1.upperarm_len, ctx1.forearm_len, vec)
        else:
            S_ = rp[:, ji_s]; W_ = rp[:, ji_w]; dx = W_ - S_
            _, s, c, r_B = _offset_phi_rB_b(_dot3s_b(dx, dx), ns)
            Ep, f = _elbow_point_b(S_, W_, ns.a, r_B, vec)
            with np.errstate(invalid='ignore', divide='ignore'):
                wv[ji_w] = _virtual_wrist_b(S_, Ep, W_, s, c, ns)
        rp[:, ji_e] = Ep
        fail |= f
    if fail.any():
        return None
    step2_points = None
    if wv:
        step2_points = rp.copy()
        for j, Wv in wv.items():
            step2_points[:, j] = Wv

    # Write state (on success only). prev_chest_ori: the scalar stores the object returned by estimate_waist_point (for 0DoF the int pelvis_axis array),
    # the batch stores a float copy; values are equal, so later frames/chunks are unaffected.
    st1.prev_chest_ori = pre['chest_last']
    if st1.waist_branch is not None:
        st1.waist_branch['prev'] = pre['w3_prev_last']
    for side in ('L', 'R'):
        st1.prev_elbow_vec[side] = prev_last[side]
    for side, L in collar_last.items():
        st1.prev_collar_theta[side] = L
    return Step1BatchResult(human_points=hp, robot_points=rp, chest=chest, ee=ee,
                            total_ms=(time.perf_counter() - t0) * 1000.0, step2_points=step2_points)
