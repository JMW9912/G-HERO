"""Step2 batch kernel — numerically identical to applying step2_frame to F frames in order.
Structure: loop over joints in order × vectorized over frames. Only inter-frame dependencies (bproj continuation inside a gap — cumulative sum per gap segment, slew) are scanned sequentially.
Implemented separately from the online step() path (joint_ik/point2robot) — numeric conventions follow those functions literally."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as R

from h2r.retarget.point2robot import STEP2_EE_KEYS
from h2r.retarget.ik.sp2 import _cross_e
from h2r.retarget.ik.geometric_ik import _parse_joint_type, generate_ik_entry, _AXIS_VEC
from h2r.retarget.joint_ik import (_parse_signed_order, _axis_vec, _jt_axes_and_link,
                                   _group_side, _WAIST_POLE_LO, _WAIST_POLE_HI, _SING_EPS,
                                   bproj_limit, bproj_theta, select_pole_pair, pole_static, pole_next_static)
from h2r.retarget.wrist_ik import (_GIMBAL_EPS, _PERM_SIGN, _SEL_COST_EPS, _SEL_TIE_EPS,
                                   _NEWTON_N, _S_EPS, _REACH_TOL, _REACH_COST_EPS, hysteresis_tau)

SUPPORTED_WAIST = ("0DoF", "Pos_1DoF", "Pos_2DoF", "Pos_3DoF", "5DoF")
_AXIS_IDX = {'x': 0, 'y': 1, 'z': 2}


class BatchUnsupported(ValueError):
    """This config/input cannot be reproduced exactly by the batch kernel → the caller falls back to the frame loop."""


# ── Batch primitives ─────────────────────────────────────────────────────
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def _dot(a, b):
    return (a * b).sum(-1)

def _rotmat_b(axis, th):
    """Batch version of joint_ik._rotmat: axis (F,3) unit, th (F,) rad → (F,3,3). Component form = eye + sK + (1-c)K²."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c = np.cos(th); s = np.sin(th); t = 1.0 - c
    out = np.empty((len(th), 3, 3))
    out[:, 0, 0] = 1.0 + t * (-y * y - z * z); out[:, 0, 1] = t * x * y - s * z;          out[:, 0, 2] = t * x * z + s * y
    out[:, 1, 0] = t * x * y + s * z;          out[:, 1, 1] = 1.0 + t * (-x * x - z * z); out[:, 1, 2] = t * y * z - s * x
    out[:, 2, 0] = t * x * z - s * y;          out[:, 2, 1] = t * y * z + s * x;          out[:, 2, 2] = 1.0 + t * (-x * x - y * y)
    return out

def _euler_b(R0, thetas, order):
    """Batch version of apply_local_euler_rotation. Returns the list of cumulative rotations per stage [(F,3,3)...] (= matrices)."""
    axes, signs = _parse_signed_order(order)
    if len(thetas) != len(axes):
        raise ValueError(f"number of input angles ({len(thetas)}) does not match number of rotation axes ({len(axes)}).")
    cur = R0; mats = []
    for i in range(len(axes)):
        th = np.asarray(thetas[i], float) * signs[i]
        cur = _rotmat_b(cur[:, :, _AXIS_IDX[axes[i]]], th) @ cur
        mats.append(cur)
    return mats

def _ik_entry_b(entry, ll, branch_main):
    """Batch version of solve_geometric_IK_from_entry. ll (F,3) → (t1, t2) rad."""
    P = {"x": ll[:, 0], "y": ll[:, 1], "z": ll[:, 2]}
    r = np.hypot(P[entry["r"][0]], P[entry["r"][1]])
    ev = lambda axis, sign: sign * (r if axis == "r" else P[axis])                       # noqa: E731
    t1e, t2e = entry["theta1"], entry["theta2"]
    theta1 = np.arctan2(ev(t1e[0], t1e[1]), ev(t1e[2], t1e[3]))
    theta2 = np.arctan2(ev(t2e[0], t2e[1]), ev(t2e[2], t2e[3]))
    if not branch_main:
        if entry["branch"] == "pi_m":
            theta2 = -theta2; theta1 = theta1 + math.pi
        else:
            theta2 = math.pi - theta2; theta1 = theta1 + math.pi
    return theta1, theta2

def _sp2_b(i1, s1, i2, s2, r, ll, ref1, ref2, eps=1e-9):
    """Batch version of ik.sp2.sp2_pair. r constant tuple, ll (F,3) unit, ref (F,) → (t1, t2, sing) — same formula, same tie rule (first solution wins)."""
    F = ll.shape[0]
    r_a2 = r[i2]
    rperp = [r[0], r[1], r[2]]; rperp[i2] = 0.0
    c2 = _cross_e(i2, rperp)
    A = rperp[i1]; B = c2[i1]; c = ll[:, i1]
    rho = math.hypot(A, B)
    if rho < 1e-12:
        phis2 = [np.zeros(F)]
    else:
        base = math.atan2(B, A)
        d = np.arccos(np.clip(c / rho, -1.0, 1.0))
        phis2 = [base + d, base - d]
    pp = ll.copy(); pp[:, i1] = 0.0
    npp = np.sqrt(pp[:, 0] * pp[:, 0] + pp[:, 1] * pp[:, 1] + pp[:, 2] * pp[:, 2])
    j1, j2 = (i1 + 1) % 3, (i1 + 2) % 3
    res = []
    for f2 in phis2:
        cf = np.cos(f2); sf = np.sin(f2)
        v = np.stack([cf * rperp[0] + sf * c2[0], cf * rperp[1] + sf * c2[1], cf * rperp[2] + sf * c2[2]], 1)
        v[:, i2] = v[:, i2] + r_a2
        v[:, i1] = 0.0
        nvp = np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2])
        sg = (nvp < eps) | (npp < eps)
        f1 = np.where(sg, 0.0, np.arctan2(v[:, j1] * pp[:, j2] - v[:, j2] * pp[:, j1],
                                          v[:, 0] * pp[:, 0] + v[:, 1] * pp[:, 1] + v[:, 2] * pp[:, 2]))
        t1 = s1 * _wrap(f1); t2 = s2 * _wrap(f2)
        dist = np.abs(_wrap(t1 - ref1)) + np.abs(_wrap(t2 - ref2))
        res.append((dist, t1, t2, sg))
    if len(res) == 1:
        return res[0][1], res[0][2], res[0][3]
    take = res[1][0] < res[0][0]                       # scalar: take the second solution only if strictly smaller
    return (np.where(take, res[1][1], res[0][1]), np.where(take, res[1][2], res[0][2]),
            np.where(take, res[1][3], res[0][3]))

def _theta1_args_b(entry, ll):
    """Batch version of joint_ik._theta1_args (same formula as the two θ1 arguments of _ik_entry_b) → (y(F,), x(F,))."""
    P = {"x": ll[:, 0], "y": ll[:, 1], "z": ll[:, 2]}
    r = np.hypot(P[entry["r"][0]], P[entry["r"][1]])
    t1 = entry["theta1"]
    y = t1[1] * (r if t1[0] == "r" else P[t1[0]])
    x = t1[3] * (r if t1[2] == "r" else P[t1[2]])
    return y, x

def _solve_1dof_b(axis_tok, link_tok, ll):
    """Batch version of geometric_ik._solve_1dof_ik. ll (F,3) → (F,) rad."""
    ax = _AXIS_VEC[axis_tok]; lv = _AXIS_VEC[link_tok]
    P_perp = ll - _dot(ll, ax)[:, None] * ax
    l_perp = lv - np.dot(lv, ax) * ax
    n_p = np.linalg.norm(P_perp, axis=1); n_l = np.linalg.norm(l_perp)
    ok = (n_p >= 1e-9) & (n_l >= 1e-9)
    Pn = P_perp / np.where(ok, n_p, 1.0)[:, None]
    ln = l_perp / (n_l if n_l >= 1e-9 else 1.0)
    cos_t = np.clip(Pn @ ln, -1.0, 1.0)
    sin_t = np.cross(np.broadcast_to(ln, Pn.shape), Pn) @ ax
    return np.where(ok, np.arctan2(sin_t, cos_t), 0.0)

def _twist_angle_b(Rm, axis):
    """Batch version of joint_ik._twist_angle (scipy quaternion, same algorithm). (F,) rad, wrapped."""
    q = R.from_matrix(Rm).as_quat()                                   # (F,4) [x,y,z,w]
    p = (q[:, :3] @ axis)[:, None] * axis
    tq = np.concatenate([p, q[:, 3:4]], axis=1)
    n = np.linalg.norm(tq, axis=1)
    ok = n >= 1e-9
    tqn = tq / np.where(ok, n, 1.0)[:, None]
    ang = 2.0 * np.arctan2(tqn[:, :3] @ axis, tqn[:, 3])
    return np.where(ok, (ang + np.pi) % (2 * np.pi) - np.pi, 0.0)

def _pw_twist_deg_b(Rm, axis):
    """Batch version of joint_ik._pw_twist_deg. (F,) deg, not wrapped."""
    axis = np.asarray(axis, float); axis = axis / (math.sqrt(float(axis @ axis)) + 1e-12)
    q = R.from_matrix(Rm).as_quat()
    proj = (q[:, :3] @ axis)[:, None] * axis
    tw = np.concatenate([proj, q[:, 3:4]], axis=1)
    n = np.linalg.norm(tw, axis=1); ok = n >= 1e-9
    twn = tw / np.where(ok, n, 1.0)[:, None]
    return np.where(ok, np.degrees(2.0 * np.arctan2(twn[:, :3] @ axis, twn[:, 3])), 0.0)

def _rotvec_mat_b(axis, th):
    """Batch version of R.from_rotvec(axis*th).as_matrix() — scipy is used in the batch path too (same algorithm)."""
    return R.from_rotvec(np.asarray(th, float)[:, None] * np.asarray(axis, float)[None]).as_matrix()

def _project_serial_b(Rt, axes, signs):
    """Batch version of joint_ik._project_serial (k=1,2). Returns (angles_rad list[(F,)], R_partial (F,3,3))."""
    A = [_axis_vec(a, s) for a, s in zip(axes, signs)]
    if len(A) == 1:
        t1 = _twist_angle_b(Rt, A[0])
        return [t1], _rotvec_mat_b(A[0], t1)
    a1, a2 = A[0], A[1]
    t = Rt @ a2
    e1, e2 = a2, np.cross(a1, a2)
    t1 = np.arctan2(t @ e2, t @ e1)
    R1 = _rotvec_mat_b(a1, t1)
    t2 = _twist_angle_b(np.transpose(R1, (0, 2, 1)) @ Rt, a2)
    return [t1, t2], R1 @ _rotvec_mat_b(a2, t2)

def _decompose_serial_b(R_target, joint_type_str, R_parent=None):
    """Batch version of joint_ik.decompose_serial. Returns (angles_deg (F,k), R_partial (F,3,3))."""
    Rm = np.asarray(R_target, float)
    if R_parent is not None:
        Rm = np.transpose(np.asarray(R_parent, float), (0, 2, 1)) @ Rm
    order = (joint_type_str or "").split('#')[0].strip().split('_', 1)[0]
    F = Rm.shape[0]
    if not order:
        return np.zeros((F, 0)), np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
    axes, signs = _parse_signed_order(order)
    k = len(axes)
    if k >= 3:
        seq = ''.join(axes[:3]).upper()
        ang = R.from_matrix(Rm).as_euler(seq, degrees=False)          # (F,3)
        angles = np.degrees(ang) * np.array(signs[:3], float)[None]
        return angles, R.from_euler(seq, ang).as_matrix()
    ang_rad, R_partial = _project_serial_b(Rm, axes, signs)
    return np.degrees(np.stack(ang_rad, axis=1)), R_partial

def _align_vv_b(v_from, v_to):
    """Batch version of joint_ik._align_vec_to_vec (including the zero-vector/parallel/antiparallel branches)."""
    a = np.asarray(v_from, float); b = np.asarray(v_to, float)
    na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
    zero = (na < 1e-9) | (nb < 1e-9)
    an = a / np.where(zero, 1.0, na)[:, None]; bn = b / np.where(zero, 1.0, nb)[:, None]
    v = np.cross(an, bn); c = _dot(an, bn); s = np.linalg.norm(v, axis=1)
    par = (~zero) & (s < 1e-9)
    gen = (~zero) & (~par)
    F = a.shape[0]; out = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
    if gen.any():
        vg = v[gen]; cg = c[gen]; sg = s[gen]
        K = np.zeros((gen.sum(), 3, 3))
        K[:, 0, 1] = -vg[:, 2]; K[:, 0, 2] = vg[:, 1]; K[:, 1, 0] = vg[:, 2]
        K[:, 1, 2] = -vg[:, 0]; K[:, 2, 0] = -vg[:, 1]; K[:, 2, 1] = vg[:, 0]
        out[gen] = np.eye(3) + K + (K @ K) * ((1 - cg) / (sg ** 2))[:, None, None]
    anti = par & (c <= 0)
    for i in np.flatnonzero(anti):                                  # antiparallel: rare → follow the scalar convention exactly
        ai = an[i]
        perp = np.array([1.0, 0, 0]) if abs(ai[0]) < 0.9 else np.array([0, 1.0, 0])
        axis = np.cross(ai, perp); axis /= np.linalg.norm(axis)
        out[i] = R.from_rotvec(np.pi * axis).as_matrix()
    return out

def _plane_project_angle_b(p_target, p_rest, axis):
    """Batch version of joint_ik._plane_project_angle. p_target (F,3) → (F,) rad."""
    a = np.asarray(axis, float); a = a / math.sqrt(float(a @ a))
    u = np.asarray(p_rest, float); u = u - float(u @ a) * a
    v = np.asarray(p_target, float); v = v - _dot(v, a)[:, None] * a
    nu = math.sqrt(float(u @ u)); nv = np.linalg.norm(v, axis=1)
    ang = np.arctan2(np.cross(np.broadcast_to(u, v.shape), v) @ a, v @ u)
    return np.where((nu < 1e-9) | (nv < 1e-9), 0.0, ang)

def _clamp_angles_b(angles, limits):
    """Batch version of joint_ik._clamp_angles. angles (F,k) deg."""
    out = np.array(angles, float, copy=True)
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

def _bproj_unl_b(t1, vv, upd, lim):
    """Batch version of the continuous representation for unlimited joints (h = inf) — same result as applying the unlimited
    branch of joint_ik.bproj_theta in frame order (bit-identical target, tolerance 1e-12).
    On update frames U, k_j = round((out_{j−1} − θ_j)/2π) is vectorized as the integer accumulation k_j = k_{j−1} + round((θ_{j−1} − θ_j)/2π)
    (only k_{s+1} uses the actual out_s); the candidate out = θ + 2π·k is then checked by re-applying the scalar formula round((out_prev − θ)/2π).
    At frames that disagree with the accumulation (near rounding ties) or leave the window (|out − c| > w), restart from that frame with one scalar call
    (Python loop = number of events, no per-frame loop). Singular frames = same formula w.r.t. the previous U output (first-frame formula if no state); invalid = input."""
    c, _, w = lim
    F = t1.shape[0]
    out = t1.copy()
    tp = 2 * np.pi
    U = np.flatnonzero(upd)
    n = U.size
    if n:
        tu = t1[U]; ou = np.empty(n)
        s = 0; prev = None
        while s < n:
            ou[s] = bproj_theta(float(tu[s]), {} if prev is None else {'out': prev}, lim)   # event frame: one scalar call
            if s + 1 == n:
                break
            tt = tu[s + 1:]
            dk = np.round((tu[s:-1] - tt) / tp)
            dk[0] = np.round((ou[s] - tt[0]) / tp)
            K = np.cumsum(dk)
            cand = np.where(K == 0, tt, tt + tp * K)
            prevs = np.concatenate(([ou[s]], cand[:-1]))
            bad = (np.round((prevs - tt) / tp) != K) | (np.abs(cand - c) > w)
            bi = np.flatnonzero(bad)
            if bi.size == 0:
                ou[s + 1:] = cand
                break
            m = int(bi[0])
            ou[s + 1:s + 1 + m] = cand[:m]
            prev = float(ou[s + m]); s = s + 1 + m
        out[U] = ou
    sg = vv & ~upd                                                      # singular frames (state not updated)
    if sg.any():
        last = np.maximum.accumulate(np.where(upd, np.arange(F), -1))
        th = t1[sg]; lp = last[sg]
        first = np.where(np.abs(th - c) <= np.pi, th, c + _wrap(th - c))
        pv = out[np.maximum(lp, 0)]
        k = np.round((pv - th) / tp)
        near = np.where(k == 0, th, th + tp * k)
        o = np.where(lp >= 0, near, first)
        ex = np.abs(o - c) > w
        o = np.where(ex, o - np.copysign(tp, o - c), o)
        out[sg] = o
    return out


def _bproj_theta_b(t1, valid, sing, lim):
    """Same result as applying joint_ik.bproj_theta in frame order.
    lim = (c, h, w) — result of bproj_limit. Unlimited (h = inf) goes to _bproj_unl_b (nearest to the previous output, integer k accumulation).
    Limited: on state-update frames U = valid & ~sing, d_raw = wrap(θ − c). Inside the limit (|d_raw| ≤ h), d = d_raw. For each run of in-gap frames
    that are consecutive in U order, d = d_start + cumsum(wrap(Δd_raw)) — d_start = d of the U frame just before the run (that frame is inside the limit, so = d_raw),
    or the d_raw of the run's first frame if there is none. np.cumsum adds sequentially starting from the previous value, so the addition order matches the scalar path.
    The Python loop runs once per gap segment only (no per-frame loop — batch speed).
    Singular frame d = d of the previous U frame (own d_raw if none); invalid frame = input unchanged (state not updated).
    Output = θ if |d| ≤ h and |θ − c| ≤ h; c + d if |d| ≤ h; otherwise c + copysign(h, d). valid/sing None = all frames valid/non-singular."""
    t1 = np.asarray(t1, float)
    F = t1.shape[0]
    c, h, _ = lim
    vv = np.ones(F, bool) if valid is None else np.asarray(valid, bool)
    upd = vv if sing is None else (vv & ~np.asarray(sing, bool))
    if h == math.inf:                                                   # unlimited: continuous representation
        return _bproj_unl_b(t1, vv, upd, lim)
    d = _wrap(t1 - c)                                                   # singular frame without state = own d_raw
    U = np.flatnonzero(upd)
    if U.size:
        draw = d[U]
        du = draw.copy()
        gap = np.abs(draw) > h
        if gap.any():
            w = _wrap(np.diff(draw))                                    # w[k-1] = wrap(d_raw[k] − d_raw[k−1])
            gi = np.flatnonzero(gap)
            brk = np.flatnonzero(np.diff(gi) > 1)
            starts = np.concatenate(([gi[0]], gi[brk + 1])); ends = np.concatenate((gi[brk], [gi[-1]])) + 1
            for s0, e0 in zip(starts.tolist(), ends.tolist()):          # only as many iterations as gap segments
                if s0 == 0:                                             # first U frame is inside the gap → start from the nearer end (d = d_raw)
                    du[0:e0] = np.cumsum(np.concatenate(([draw[0]], w[0:e0 - 1])))
                else:                                                   # accumulate from the previous U frame (inside the limit, d = d_raw)
                    du[s0:e0] = np.cumsum(np.concatenate(([du[s0 - 1]], w[s0 - 1:e0 - 1])))[1:]
        d[U] = du
        last = np.maximum.accumulate(np.where(upd, np.arange(F), -1))   # previous (≤i) update frame, −1 if none
        sg = vv & ~upd & (last >= 0)                                    # singular frames with state
        d[sg] = d[last[sg]]
    ad = np.abs(d)
    out = np.where(ad <= h, np.where(np.abs(t1 - c) <= h, t1, c + d), c + np.copysign(h, d))
    return np.where(vv, out, t1)

def _pair_branch_b(ik_entry, ll, branch_main, rest_pair, sing, valid, tilt):
    """Batch version of joint_ik._solve_pair_branch — (t1, t2) rad of one branch: default formula → rest-pair SP2 rule → θ1 singularity rule → add tilt.
    With sing=True the singularity rule reproduces this branch's own sequential state (previous valid non-singular θ1, else 0) via maximum.accumulate.
    Returns (t1, t2, smask(F,) bool) — smask = frames where the singularity rule held θ1 at the previous value (same as the scalar sing flag; all False if sing=False;
    invalid rows are skipped by _bproj_theta_b)."""
    t1, t2 = _ik_entry_b(ik_entry, ll, branch_main)
    smask = np.zeros(ll.shape[0], bool)          # bproj: singular mask
    if rest_pair is not None:                     # rest-pair SP2 rule (rest link not parallel to the C axis) — same rule as joint_ik.estimate_joint_motor_degree
        i1, s1, i2, s2, r = rest_pair
        t1, t2, sm = _sp2_b(i1, s1, i2, s2, r, ll, t1, t2, eps=_SING_EPS)
    else:
        sm = None
    if sing:                                      # θ1 singularity rule — same result as the sequential scalar sing_state
        if sm is None:
            y1, x1 = _theta1_args_b(ik_entry, ll)
            sm = np.hypot(y1, x1) < _SING_EPS
        smask = sm.copy()
        if sm.any():
            Fn = ll.shape[0]
            vv = np.ones(Fn, bool) if valid is None else np.asarray(valid, bool)   # valid=None → all frames valid
            src = np.where(vv & ~sm, np.arange(Fn), -1)                              # candidates: valid, non-singular frames only
            last = np.maximum.accumulate(src)                                     # previous (≤i) candidate index, −1 if none
            t1 = np.where(sm, np.where(last >= 0, t1[np.maximum(last, 0)], 0.0), t1)
    if tilt is not None:
        gap = np.radians(tilt['deg'])
        if int(tilt['theta_idx']) == 1:
            t1 = t1 + gap
        else:
            t2 = t2 + gap
    return t1, t2, smask


def _in_window_b(deg, lo, hi):
    """Batch version of joint_ik.in_limit_window (same elementwise formula)."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo >= 360.0:
        return np.ones(deg.shape[0], bool)
    return lo + ((deg - lo) % 360.0) <= hi


def _in_interval_b(deg, lo, hi):
    """Batch version of joint_ik.in_limit_interval (same elementwise formula) — interval test for the θ2/θ4 output representation."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return np.ones(deg.shape[0], bool)
    return (lo <= deg) & (deg <= hi)


def _select_pole_b(t1, t2, sm, a1, a2, am, f0, f1, psi, valid, cfg, arm_feas_b=None):
    """Bit-identical to applying joint_ik.select_pole_pair in frame order. Invalid frames: state not updated, input unchanged.
    The frame loop visits only off-pattern frames: if the state is (cur = c, prev_form = prev_out = previous valid value of candidate c) and the frame has
    neither a switch (both feasible and d_cur > d_alt + τ between formula solutions, or c infeasible and the other feasible, or both infeasible with c = 1) nor a blend (ψ < hi),
    the output is candidate c unchanged, so such runs are skipped vectorially (stay_c). Everything else (first valid frame, blend, switch, right after an invalid frame)
    calls the scalar function → the loop runs only for the fraction of blend frames (~5 %).
    Zone rule (cfg.zone ≥ 0): below = f0 ∧ |wrap(θ1_cfg)| < 90 − zone → c = 0 stays, c = 1 switches (off-pattern).
    arm_feas_b (arm_return option): None or callable(idx int array) → (arm0, arm1) (len(idx),) bool — whole-arm feasibility (_arm_feasible_b lookahead).
    In a stay run (cur = c) it is evaluated lazily only on f0 ∧ f1 ∧ ¬below frames, and the run is cut at the first frame where only the other branch is
    whole-arm feasible (arm_return, symmetric case) (current-only feasible, both feasible and both infeasible give the same result as staying). Forced-switch frames (¬f0 ∧ f1)
    do not depend on the state, so arm1 is evaluated up front (cached) and put into the pattern — arm1 → 1, otherwise → 0. Cut frames and the other scalar-call
    frames pass select_pole_pair a one-frame callable returning the same value — same call conditions and same values as the scalar path."""
    F = t1.shape[0]
    vv = np.ones(F, bool) if valid is None else np.asarray(valid, bool)
    o1 = t1.copy(); o2 = t2.copy(); om = sm.copy()
    cand = ((t1, t2, sm), (a1, a2, am)); feas = (f0, f1)
    idx = np.arange(F)
    lastv = np.maximum.accumulate(np.where(vv, idx, -1))
    prevv = np.concatenate(([-1], lastv[:-1]))                                  # last valid index < i (−1 if none)
    pv = np.maximum(prevv, 0)
    wfull = np.ones(F, bool) if cfg.hi <= 0.0 else (psi >= cfg.hi)
    zone = getattr(cfg, 'zone', -1.0)
    if cfg.branch and zone >= 0.0:                                              # same formula as joint_ik.select_pole_pair (below the shoulder line)
        below = f0 & (np.abs(_wrap(t1)) < math.radians(90.0 - zone))
    else:
        below = np.zeros(F, bool)
    use_e = cfg.branch and arm_feas_b is not None
    ecand = (f0 & f1 & ~below & vv) if use_e else None                         # frames where the E callable may be called (independent of cur, symmetric)
    fsw1 = ~f0 & f1                                                             # forced switch (→ 1) frames — state-independent
    if use_e:                                                                   # whole-arm feasibility depends only on frame geometry → per-frame cache (no re-evaluation)
        e_done = np.zeros(F, bool); e_a0 = np.zeros(F, bool); e_a1 = np.zeros(F, bool)

        def _e_eval(q):
            need = q[~e_done[q]]
            if need.size:
                r0, r1 = arm_feas_b(need)
                e_a0[need] = r0; e_a1[need] = r1; e_done[need] = True
            return e_a0[q], e_a1[q]
        qf = np.flatnonzero(fsw1 & vv)                                         # forced switch only if the other branch is whole-arm feasible → evaluate up front
        if qf.size:
            _e_eval(qf)
        fsw1_ok = fsw1 & e_a1                                                   # → 1 switch / otherwise (fsw1 ∧ ¬arm1) → 0
    else:
        fsw1_ok = fsw1
    brk = []
    for c in (0, 1):
        tc = cand[c][0]; ta = cand[1 - c][0]; fc = feas[c]; fa = feas[1 - c]
        if cfg.branch:
            dc = np.abs(_wrap(tc - tc[pv])); da = np.abs(_wrap(ta - tc[pv]))
            # joint_ik.select_pole_pair: both feasible + hysteresis | current infeasible (forced switch) | both infeasible with c = 1 (→ 0)
            sw = (fc & fa & (dc > da + cfg.tau)) | (~fc & ~fa & (c == 1))
            sw = sw | (fsw1_ok if c == 0 else (~f1 & f0)) | ((fsw1 & ~fsw1_ok) if c == 1 else False)   # forced switch (→ 1 only when arm1)
            sw = (sw & ~below) if c == 0 else (sw | below)                    # zone rule: below → 0
        else:
            sw = np.zeros(F, bool)
        stay = vv & (prevv >= 0) & wfull & ~sw
        brk.append(np.flatnonzero(~stay))
    st = {}
    i = 0
    while i < F:
        if not vv[i]:
            i += 1; continue
        cur = st.get('cur', 0)
        po = st.get('prev_out')
        if po is not None and po == st.get('prev_form') and prevv[i] >= 0 and po == cand[cur][0][prevv[i]]:
            b = brk[cur]; k = int(np.searchsorted(b, i)); j = int(b[k]) if k < b.size else F
            if use_e and j > i:                                                # arm_return (symmetric case): lazily find the first frame in the stay run where only the other branch is whole-arm feasible
                q = i + np.flatnonzero(ecand[i:j])
                s0, step = 0, 16
                while s0 < q.size:                                             # in chunks (16, 32, …) from the front — frames after the first return are not evaluated
                    qq = q[s0:s0 + step]
                    ar0, ar1 = _e_eval(qq)
                    hit = np.flatnonzero((ar1 & ~ar0) if cur == 0 else (ar0 & ~ar1))
                    if hit.size:
                        j = int(qq[hit[0]]); break
                    s0 += step; step *= 2
            if j > i:                                                          # i..j−1 all keep the pattern → candidate cur unchanged
                if cur == 1:
                    sl = slice(i, j)
                    o1[sl] = a1[sl]; o2[sl] = a2[sl]; om[sl] = am[sl]
                lv = int(lastv[j - 1])
                st = {'cur': cur, 'prev_form': float(cand[cur][0][lv]), 'prev_out': float(cand[cur][0][lv])}
                i = j; continue
        af = None
        if use_e:
            def af(_i=i):
                r0, r1 = _e_eval(np.array([_i]))
                return bool(r0[0]), bool(r1[0])
        o1[i], o2[i], om[i] = select_pole_pair((float(t1[i]), float(t2[i]), bool(sm[i])), (float(a1[i]), float(a2[i]), bool(am[i])),
                                               bool(f0[i]), bool(f1[i]), float(psi[i]), st, cfg, arm_feas=af)
        i += 1
    return o1, o2, om


def _arm_feasible_b(t1, t2, pole, local, solve_axis, order_type, tilt, lookahead=None):
    """Batch version of joint_ik.arm_feasible → (F,) bool. Shoulder θ1 window (_in_window_b) and θ2 interval (_in_interval_b) ∧ (if pole['next'] and pole['next_link'](F,3)
    exist) elbow lookahead in that branch's child frame (same _euler_b formula and tilt rule as the estimate body, ignoring clamp-angle propagation): rest-pair SP2 reach |ll[i1]| ≤ ρ ∧ θ3/θ4 window
    (_pair_branch_b(…, sing=False) — no singularity state). Unlike the scalar path, all frames are computed without short-circuiting and then ANDed (same result).
    If pole['cfg'].feas is 'pair', only the shoulder window/interval AND is used (lookahead skipped — same as the scalar call with next None).
    If lookahead is True (arm_return option), the whole arm (shoulder window + elbow lookahead) is checked regardless of feas — the caller passes only the needed frames
    (with pole['next_link'] sliced to the same rows)."""
    (lo1, hi1), (lo2, hi2) = pole['lims']
    _w1 = _in_window_b if pole.get('bproj_on', True) else _in_interval_b   # bproj off → θ1 also uses the wrapped-value interval (same formula as joint_ik.arm_feasible)
    f = _w1(np.degrees(_wrap(t1)), lo1, hi1) & _in_interval_b(np.degrees(_wrap(t2)), lo2, hi2)   # θ2: output-representation interval
    nx = pole.get('next'); nl = pole.get('next_link')
    if lookahead is None:
        lookahead = getattr(pole['cfg'], 'feas', 'arm') != 'pair'
    if nx is None or nl is None or not lookahead:
        return f
    if tilt is not None and int(tilt['theta_idx']) == 2:
        gap = np.radians(tilt['deg'])
        child = _euler_b(solve_axis, [t1, t2 - gap], order=order_type)[1]
    else:
        child = _euler_b(local, [t1, t2], order=order_type)[1]
    sa = child
    if nx['tilt'] is not None:
        axes, signs = _parse_signed_order(nx['order'])
        ti = int(nx['tilt']['theta_idx']) - 1
        lbl = ('m' if signs[ti] < 0 else '') + axes[ti]
        sa = _euler_b(child, [np.full(child.shape[0], np.radians(nx['tilt']['deg']))], order=lbl)[0]
    ll = np.einsum('fji,fj->fi', sa, np.asarray(nl, float))
    ll = ll / np.sqrt((ll * ll).sum(1))[:, None]
    if nx['rho_info'] is not None:
        i1, rho = nx['rho_info']
        if rho >= 1e-12:
            f = f & ~(np.abs(ll[:, i1]) > rho)
    e1, e2, _ = _pair_branch_b(nx['entry'], ll, nx['branch_main'], nx['rest_pair'], False, None, nx['tilt'])
    (lo3, hi3), (lo4, hi4) = nx['lims']
    _w3 = _in_window_b if nx.get('bproj_on', True) else _in_interval_b
    return f & _w3(np.degrees(_wrap(e1)), lo3, hi3) & _in_interval_b(np.degrees(_wrap(e2)), lo4, hi4)


def _arm_viol_b(q, col, arr):
    """Batch version of joint_ik.arm_branch_violation (same elementwise formula; non-finite q → inf)."""
    m = (-q if arr.sign[col] < 0 else q) - arr.offset[col]
    with np.errstate(invalid='ignore'):
        v = np.where(m < arr.lo[col], arr.lo[col] - m, np.where(m > arr.hi[col], m - arr.hi[col], 0.0))
    return np.where(np.isfinite(q), v, np.inf)


def _arm_prop_b(theta, q, col, arr):
    """Batch version of joint_ik.arm_branch_prop: inside the limit (violation 0) → theta unchanged, outside → radians(clamp_ik(q))."""
    return np.where(_arm_viol_b(q, col, arr) == 0.0, theta, np.radians(_clamp_ik_b(q, col, arr)))


def _estimate_jmd_b(link, local, jt_str, ik_entry, tilt, bproj_lim, valid, *, sing=False, rest_pair=None,
                    branch=None, pole=None):
    """Batch version of estimate_joint_motor_degree (no limits argument — not passed for arm chains).
    sing=True: θ1 singularity rule (same as the sequential scalar sing_state — singular-frame θ1 = previous valid non-singular θ1, else 0).
    branch: clamp-angle propagation {'cols', 'arr'} or None (default path, bit-identical). Child frame = clamped angles (including 1DoF).
    bproj_lim: (c, h, w) rad (joint_ik.bproj_limit) or None — limit-referenced seam for the returned θ1 (1DoF θ).
    pole: shoulder pole continuity {'cfg','lims','entry'} (joint_ik.pole_static) or None (default path, bit-identical).
    Returns (th1_deg(F,), th2_deg(F,)|None, child(F,3,3)) — child is the original function's third return value (local_axis of the next joint)."""
    joint_type, sol_type = jt_str.rsplit("_", 1)
    order_type = joint_type.split("_", 1)[0]
    branch_main = (sol_type == 'M')
    kind, value = _parse_joint_type(jt_str)
    solve_axis = local
    if tilt is not None and kind != "1dof":
        axes, signs = _parse_signed_order(order_type)
        ti = int(tilt['theta_idx']) - 1
        lbl = ('m' if signs[ti] < 0 else '') + axes[ti]
        F = local.shape[0]
        solve_axis = _euler_b(local, [np.full(F, np.radians(tilt['deg']))], order=lbl)[0]
    ll = np.einsum('fji,fj->fi', solve_axis, link)                      # solve_axis.T @ link
    ll = ll / np.sqrt((ll * ll).sum(1))[:, None]                          # link_local / _nrm
    if kind == "1dof":
        axis_tok, link_tok = value
        t1 = _solve_1dof_b(axis_tok, link_tok, ll)
        if bproj_lim is not None:                                          # bproj: same rule for the 1DoF θ
            t1 = _bproj_theta_b(t1, valid, None, bproj_lim)
        tc = t1
        if branch is not None:                                             # clamp-angle propagation: the 1DoF child is the clamped angle as well
            tc = _arm_prop_b(t1, np.degrees(t1), branch['cols'][0], branch['arr'])
        child = _euler_b(local, [tc], order=axis_tok)[0]
        return np.degrees(t1), None, child
    if ik_entry is None:
        raise BatchUnsupported(f"no ik_formula: {jt_str}")
    t1, t2, smask = _pair_branch_b(ik_entry, ll, branch_main, rest_pair, sing, valid, tilt)
    if pole is not None:                                                   # shoulder pole continuity: equivalent branches, ψ, feasibility vectors → selection loop
        a1, a2, am = _pair_branch_b(ik_entry, ll, not branch_main, rest_pair, sing, valid, tilt)
        pc = pole['cfg']
        afb = None
        if pc.branch:                                                      # branch off → feasibility unused → skip lookahead (same as joint_ik)
            f0 = _arm_feasible_b(t1, t2, pole, local, solve_axis, order_type, tilt)      # whole-arm feasibility
            f1 = _arm_feasible_b(a1, a2, pole, local, solve_axis, order_type, tilt)
            if getattr(pc, 'feas', 'arm') == 'pair' and getattr(pc, 'arm_return', False):   # arm_return: evaluate whole-arm feasibility lazily, only on the frames that need it
                def afb(q):
                    nl = pole.get('next_link')
                    pq = pole if nl is None else {**pole, 'next_link': np.asarray(nl)[q]}
                    lq, sq = local[q], solve_axis[q]
                    return (_arm_feasible_b(t1[q], t2[q], pq, lq, sq, order_type, tilt, lookahead=True),
                            _arm_feasible_b(a1[q], a2[q], pq, lq, sq, order_type, tilt, lookahead=True))
        else:
            f0 = f1 = np.ones(t1.shape[0], bool)
        if pc.hi > 0.0:                                                    # ψ is used only for blending (hi > 0)
            y1, x1 = _theta1_args_b(pole['entry'], ll)
            psi = np.degrees(np.arcsin(np.minimum(1.0, np.hypot(y1, x1))))
        else:
            psi = np.zeros(t1.shape[0])
        t1, t2, smask = _select_pole_b(t1, t2, smask, a1, a2, am, f0, f1, psi, valid, pole['cfg'], arm_feas_b=afb)
    if bproj_lim is not None:                                              # bproj: limit-referenced seam, θ2 unchanged
        t1 = _bproj_theta_b(t1, valid, smask, bproj_lim)
    p1, p2 = t1, t2                                                        # angles for the child frame
    q1 = np.degrees(t1) if bproj_lim is not None else np.degrees(_wrap(t1))   # bproj on: θ1 not wrapped — same formula as joint_ik
    if branch is not None:                                                 # clamp-angle propagation
        (c1, c2), arr = branch['cols'], branch['arr']
        q2 = np.degrees(_wrap(t2))
        p1 = _arm_prop_b(t1, q1, c1, arr); p2 = _arm_prop_b(t2, q2, c2, arr)
    if tilt is not None and int(tilt['theta_idx']) == 2:     # tilted joint axis (child-frame tilt, theta_idx 2) — same formula as joint_ik.estimate_joint_motor_degree
        gap = np.radians(tilt['deg'])
        mats = _euler_b(solve_axis, [p1, p2 - gap], order=order_type)
    else:
        mats = _euler_b(local, [p1, p2], order=order_type)
    return q1, np.degrees(_wrap(t2)), mats[1]



# ── Waist batch versions ─────────────────────────────────────────────────
def _pw_smoothstep_b(t):
    t = np.clip(t, 0.0, 1.0); return t * t * (3.0 - 2.0 * t)


def _pw_blend_deg_b(lo, hi, w):
    diff = ((hi - lo + 180.0) % 360.0) - 180.0
    return lo + w * diff


def _decompose_waist_b(w, d, chest, pel):
    """Batch version of joint_ik.decompose_waist. d (F,3) pelvis→chest, chest (F,3,3), pel (3,3). Returns (angles(F,k) deg, chest_ori(F,3,3))."""
    F = d.shape[0]
    axes, signs, link_base = w.axes, w.signs, w.link_base
    k = len(axes)
    rest = w.rest                                                     # waist_rest_link is always passed (ctx.waist_rest); the else branch uses it too
    pel_b = np.broadcast_to(pel, (F, 3, 3))
    if k >= 3 and axes[-1] == link_base and getattr(w, 'jt2', None):
        th1, th2, tilt_ori = _estimate_jmd_b(d, pel_b, w.jt2, w.entry2, None, None,
                                             np.ones(F, bool))
        iw = axes.index(link_base); ti = [i for i in range(k) if i != iw]
        a_tw = _axis_vec(link_base, signs[iw])
        tw = _twist_angle_b(np.transpose(tilt_ori, (0, 2, 1)) @ chest, a_tw)
        angles = np.zeros((F, 3)); angles[:, ti[0]] = th1; angles[:, ti[1]] = th2; angles[:, iw] = np.degrees(tw)
        angles = _clamp_angles_b(angles, w.limits)
        tilt_ori = _euler_b(pel_b, [np.radians(angles[:, ti[0]]), np.radians(angles[:, ti[1]])],
                            order=w.jt2.split('_')[0])[1]
        return angles, tilt_ori @ _rotvec_mat_b(a_tw, np.radians(angles[:, iw]))
    if k >= 3:
        # R_tgt is used only in this branch
        R_align = _align_vv_b(chest @ rest, d)
        R_tgt = pel.T @ (R_align @ chest)
        angles, _ = _decompose_serial_b(R_tgt, w.wjt)
        angles = _clamp_angles_b(angles, w.limits)
        R_partial = R.from_euler(''.join(axes[:3]).upper(),
                                 np.radians(angles) * np.array(signs[:3], float)[None]).as_matrix()
        return angles, pel @ R_partial
    if k == 2 and axes[-1] != link_base:
        jt2 = getattr(w, 'jt2', None) or w.wjt
        entry = getattr(w, 'entry2', None) or generate_ik_entry(jt2.rsplit("_", 1)[0])
        th1, th2, _ = _estimate_jmd_b(d, pel_b, jt2, entry, None, None, np.ones(F, bool))
        order = jt2.split('_')[0]
        tw_i = next((i for i, a in enumerate(axes) if a == link_base), None)
        if tw_i is not None:
            tilt_i = 1 - tw_i
            asg = _axis_vec(link_base, signs[tw_i])
            Hl = np.transpose(pel_b, (0, 2, 1)) @ chest                 # pelᵀ H (F,3,3)
            twist = _pw_twist_deg_b(Hl, asg)
            # The scalar joint_ik._pw_twist_deg runs `axis = np.asarray(axis, float); axis /= (_nrm+1e-12)`
            # which normalizes the caller's _asg in place → `_pa = pel @ _asg` in joint_ik.decompose_waist
            # uses an axis shrunk by 1/(1+1e-12). The batch path must use the same axis so that the pole angle s and blend w match.
            asg = asg / (math.sqrt(float(asg @ asg)) + 1e-12)
            # ── Branch selection — same rule as joint_ik.decompose_waist. Step2 has no branch_state → deterministic.
            #    F2 = (wrap(θ_yaw+180), −θ_tilt). φ = residual twist of the target pose w.r.t. R_F1; F2 if |φ|>90.
            #    φ is computed with the normalized asg (the scalar path also passes the _asg normalized in place by _pw_twist_deg to _twist_angle).
            F1 = np.stack([th1, th2], 1)
            F2 = np.empty_like(F1)
            F2[:, tw_i] = ((F1[:, tw_i] + 360.0) % 360.0) - 180.0
            F2[:, tilt_i] = -F1[:, tilt_i]
            R_F1 = np.transpose(pel_b, (0, 2, 1)) @ _euler_b(pel_b, [np.radians(th1), np.radians(th2)], order=order)[1]
            phi = np.degrees(_twist_angle_b(np.transpose(R_F1, (0, 2, 1)) @ Hl, asg))
            th = np.where((np.abs(phi) > 90.0)[:, None], F2, F1)
            # ── Singularity blend — blend **after** branch selection
            dn = d / (np.linalg.norm(d, axis=1) + 1e-12)[:, None]
            dd = np.clip(dn @ (pel @ asg), -1.0, 1.0)
            s = np.sqrt(np.maximum(0.0, 1.0 - dd ** 2))
            wgt = _pw_smoothstep_b((s - _WAIST_POLE_LO) / (_WAIST_POLE_HI - _WAIST_POLE_LO))
            yaw = _pw_blend_deg_b(twist, th[:, tw_i], wgt)
            angles = np.zeros((F, 2)); angles[:, tw_i] = yaw; angles[:, tilt_i] = th[:, tilt_i]
            thc = _clamp_angles_b(angles, w.limits)
        else:
            thc = _clamp_angles_b(np.stack([th1, th2], 1), w.limits)
        spine = _euler_b(pel_b, [np.radians(thc[:, 0]), np.radians(thc[:, 1])], order=order)[1]
        return thc, spine
    # Other cases (k==1, or k==2 with the link axis last): sequential axis decomposition — same as the else branch of joint_ik.decompose_waist
    H_loc = np.transpose(pel_b, (0, 2, 1)) @ chest                      # pelᵀ H
    d_loc = d @ pel                                                     # (pelᵀ d_f)ᵀ
    ang = []; R_partial = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
    for i, (ax, sg) in enumerate(zip(axes, signs)):
        a = _axis_vec(ax, sg)
        if ax == link_base:
            t = _twist_angle_b(np.transpose(R_partial, (0, 2, 1)) @ H_loc, a)
        else:
            t = _plane_project_angle_b(np.einsum('fji,fj->fi', R_partial, d_loc), rest, a)
        lim_i = [w.limits[i]] if (w.limits and i < len(w.limits) and w.limits[i]) else None
        deg = _clamp_angles_b(np.degrees(t)[:, None], lim_i)[:, 0]
        ang.append(deg)
        R_partial = R_partial @ _rotvec_mat_b(a, np.radians(deg))
    angles = np.stack(ang, 1)
    return angles, pel @ R_partial


def _spine_batch(plan, rp, ji, chest, pelvis_axis, d=None):
    """Batch version of compute_spine_thetas (supported types only). If d (F,3) is given it is used as the waist position target (waist pivot: d = spine_rot·waist_rest);
    otherwise Spine3 − Pelvis. Returns (spine_thetas(F,k) deg, spine_local(F,3,3))."""
    w = plan.waist; F = rp.shape[0]
    pel = np.asarray(pelvis_axis, float)
    if w.type == '0DoF':
        return np.zeros((F, 0)), np.broadcast_to(pel, (F, 3, 3)).copy()
    d = (rp[:, ji.Spine3, :] - rp[:, ji.Pelvis, :]) if d is None else np.asarray(d, float)
    if w.type.startswith('Pos_'):
        return _decompose_waist_b(w, d, chest, pel)
    # 5DoF
    th1, th2, first_spine = _estimate_jmd_b(d, np.broadcast_to(pel, (F, 3, 3)), w.jt2, w.entry2, None, None,
                                            np.ones(F, bool))
    apply_rot = np.transpose(first_spine, (0, 2, 1)) @ chest       # local residual X = tiltᵀ · H (same as scalar compute_spine_thetas)
    e = R.from_matrix(apply_rot).as_euler(w.seq3, degrees=True)
    return np.column_stack([th1, th2, e]), chest.copy()

# ── Plan (static precomputation) · fallback check ───────────────────────────────────────
def _batch_plan(ctx):
    """ctx (build_step2_ctx) → batch execution plan, cached in ctx._batch_plan. Raises BatchUnsupported if unsupported."""
    cached = getattr(ctx, '_batch_plan', None)
    if cached is not None:
        return cached
    if ctx.R_waist_type not in SUPPORTED_WAIST:
        raise BatchUnsupported(f"robot_waist_type '{ctx.R_waist_type}' is not supported in batch (supported: {SUPPORTED_WAIST})")
    arm = ctx.arm_cfg
    ab_pr = bool(getattr(arm, 'arm_clamp_propagate', False))            # clamp-angle propagation — same default as joint_ik._arm_prop_on
    ji = arm.joint_index
    bproj_on = bool(getattr(arm, 'boundary_proj_enable', True))
    groups = []
    for gname, cc in (arm.arm_chain_config or {}).items():
        joints = []; prev_from = None
        side = _group_side(cc["chain"])
        for ld in cc["chain"]:
            jk = ld["jt_key"]; jt = arm.joint_type.get(jk)
            fi = ji.get(ld["from"]); ti = ji.get(ld["to"])
            if jt is None or fi is None or ti is None:
                continue                                                # same continue as the frame code (prev_from not updated)
            j = SimpleNamespace(jt_key=jk, jt=jt, from_idx=fi, to_idx=ti, kind='pos', prev_from=prev_from)
            if jk == 'neck':
                j.kind = 'neck'
            elif jk in ('R_wrist', 'L_wrist'):
                j.kind = 'wrist'; j.side = jk[0]
                if (arm.wrist_specs or {}).get(j.side) is None:      # build_step2_ctx already raises ValueError → defensive
                    raise BatchUnsupported(f"{jk}: no wrist spec")
            if j.kind == 'pos':
                kind, _ = _parse_joint_type(jt)
                j.ik_entry = (arm.ik_formula or {}).get(jk)
                if kind != "1dof" and j.ik_entry is None:
                    raise BatchUnsupported(f"'{jk}'({jt}): no ik_formula → the string-case solver fallback is not supported in batch")
                j.tilt = (arm.joint_tilt or {}).get(jk)
                j.ops = (arm.joint_ops or {}).get(jk)               # for propagating the clamp-aware wrist target (same as the ee_fk plan)
                j.bproj = (bproj_limit(j.ops[0][2] if j.ops else None, ctx.theta_arr)   # bproj: same formula as the joint_ik plan
                           if bproj_on else None)
                j.rest_pair = (getattr(arm, 'arm_rest_pair', {}) or {}).get(jk)   # rest-pair SP2 rule
                j.pole = pole_static(getattr(arm, 'arm_pole', None), jk, jt, j.ops, j.ik_entry, ctx.theta_arr,
                                     bproj_on=j.bproj is not None)   # shoulder pole continuity (same formula as the joint_ik plan)
                j.next_from = j.next_to = None                      # elbow lookahead link (filled in the group post-processing below)
                j.branch = None                                     # only position joints of arm groups (with ops) — same condition as ab_cols in the joint_ik plan
                if ab_pr and side is not None and j.ops is not None:
                    j.branch = {'cols': tuple(c for (_, _, c) in j.ops), 'arr': ctx.theta_arr}
            joints.append(j); prev_from = ld["from"]
        for k, j in enumerate(joints):                              # shoulder pole: lookahead to the next pos joint (elbow pair) — same formula as joint_ik.build_chain_plan
            if j.kind != 'pos' or j.pole is None:
                continue
            nj = next((x for x in joints[k + 1:] if x.kind == 'pos'), None)
            nxt = (pole_next_static(nj.jt, nj.ik_entry, nj.tilt, nj.rest_pair, nj.ops, ctx.theta_arr, bproj_on=nj.bproj is not None)
                   if nj is not None else None)
            j.pole = pole_static(getattr(arm, 'arm_pole', None), j.jt_key, j.jt, j.ops, j.ik_entry, ctx.theta_arr, nxt=nxt,
                                 bproj_on=j.bproj is not None)
            if nxt is not None:
                j.next_from = nj.from_idx; j.next_to = nj.to_idx
        g = SimpleNamespace(name=gname, initial_spine=(cc.get("initial_axis", "spine") == "spine"),
                            joints=joints, side=side, spec=None,
                            tilt_M=(getattr(arm, 'arm_tilt_M', None) or {}).get(side) if side else None)   # arm_tilt
        spec = (arm.wrist_specs or {}).get(side) if side else None
        if spec is not None:                                        # inputs for initializing the wrist target (in the forearm frame)
            huh = arm.human_hand_axes[side]
            g.spec = spec
            g.f_h = np.asarray(huh['fingertip'], float); g.p_h = np.asarray(huh['palm'], float)
        groups.append(g)
    # waist plan
    jt_cfg = ctx.joint_type
    _wp = getattr(ctx, 'waist_pivot', None)
    waist = SimpleNamespace(type=ctx.R_waist_type, rest=np.asarray(ctx.waist_rest, float), limits=ctx.waist_limits,
                            pivot=(None if _wp is None else np.asarray(_wp, float)))
    if waist.type == '5DoF':
        waist.jt2 = jt_cfg["2D_waist"]
        waist.entry2 = generate_ik_entry(waist.jt2.rsplit("_", 1)[0])          # same entry as solve_geometric_IK(case_name)
        waist.seq3 = jt_cfg["3D_waist"]
    if waist.type.startswith('Pos_'):
        waist.wjt = jt_cfg.get("waist") or jt_cfg.get("2D_waist")
        waist.axes, waist.signs, waist.link_base = _jt_axes_and_link(waist.wjt)
        # Build the entry only in the two cases where decompose_waist uses 2DoF geometric IK.
        #   special k>=3 branch of joint_ik.decompose_waist: only when 2D_waist exists.
        #   k==2 branch of joint_ik.decompose_waist: the condition is `axes[-1] != link_base`, and
        #     `_jt = joint_type_cfg["2D_waist"] or _wjt` falls back, so for configs whose 2D_waist is None
        #     the waist formula itself becomes the 2DoF entry.
        # A 2DoF waist with axes[-1] == link_base (e.g. 'zy_s_y_M') goes to the else branch (twist/plane), so
        # no entry is needed — building one would fail generate_ik_entry's 'link axis ⊥ axis 2' check.
        if jt_cfg.get("2D_waist") or (len(waist.axes) == 2 and waist.axes[-1] != waist.link_base):
            waist.jt2 = jt_cfg.get("2D_waist") or waist.wjt
            try:
                waist.entry2 = generate_ik_entry(waist.jt2.rsplit("_", 1)[0])
            except (ValueError, KeyError) as e:
                raise BatchUnsupported(f"failed to build the 2DoF waist formula: {waist.jt2} ({e})") from e
    # theta column layout
    computed_names = []                                                      # only groups that are actually computed (0DoF → spine excluded)
    if waist.type != '0DoF' and 'spine' in (ctx.theta_groups_cfg or {}):
        computed_names += list(ctx.theta_groups_cfg['spine'])
    for g in groups:
        if g.name not in (ctx.theta_groups_cfg or {}):
            if not g.joints:                      # empty group → skip, same as the frame code
                continue
            raise BatchUnsupported(                # same message as step2_frame (point2robot.py)
                f"config theta_groups has no '{g.name}' group.")
        computed_names += list(ctx.theta_groups_cfg[g.name])
    fixed_names = list(getattr(ctx, 'fixed_names', None) or [])             # fixed group: 0 without computation — still occupies its columns
    computed_names += fixed_names
    names = sorted(set(computed_names), key=lambda k: int(k.replace("theta", "")))
    col = {n: i for i, n in enumerate(names)}
    if names != list(ctx.fk_plan.theta_names):
        # Wrist target propagation and EE FK use fk_plan's theta column indices — if the two differ, the batch path cannot reproduce.
        raise BatchUnsupported(f"theta column layout differs from fk_plan: {names} vs {list(ctx.fk_plan.theta_names)}")
    plan = SimpleNamespace(groups=groups, waist=waist, col=col, D=len(names),
                           fixed_cols=[col[n] for n in fixed_names],
                           theta_groups_cfg=ctx.theta_groups_cfg, fk=ctx.fk_plan, arr=ctx.theta_arr,
                           w=ctx.arm_cfg.wrist_w, hyst=ctx.arm_cfg.wrist_hyst_deg,
                           cont=ctx.arm_cfg.wrist_cont_deg, tau_jump=ctx.arm_cfg.wrist_tau_jump,
                           hyst_u=getattr(ctx.arm_cfg, 'wrist_unreach_hyst_deg', None))
    ctx._batch_plan = plan
    return plan


def supports_batch(ctx):
    """(ok, why) — whether the batch kernel can reproduce this config exactly. why is a human-readable reason."""
    try:
        _batch_plan(ctx)
        return True, ''
    except BatchUnsupported as e:
        return False, str(e)


# ── Assembly: step2_batch ───────────────────────────────────────────────────


def _ortho_cols_b(f, p):
    """Batch version of wrist_ik.ortho_cols. Returns (frames(F,3,3), ok(F,)) — ok False marks frames where the scalar returns None."""
    z = np.cross(f, p); p2 = np.cross(z, f)
    nf = np.linalg.norm(f, axis=1); np2 = np.linalg.norm(p2, axis=1); nz = np.linalg.norm(z, axis=1)
    ok = np.minimum(np.minimum(nf, np2), nz) >= 1e-9
    safe = lambda v, n: v / np.where(ok, n, 1.0)[:, None]                               # noqa: E731
    return np.stack([safe(f, nf), safe(p2, np2), safe(z, nz)], axis=2), ok


# ── Wrist IK batch primitives (same component formulas and operation order as scalar wrist_ik) ───────────
def _rot_axis_b(ax, th, V):
    """Batch version of wrist_ik.rotate_axis (same component formula). th (F,) rad, V (F,3). If ax is a unit 3-tuple, batch version of wrist_ik.rotate_any."""
    c = np.cos(th); s = np.sin(th); x, y, z = V[:, 0], V[:, 1], V[:, 2]
    if ax.__class__ is tuple:                                # tilted joint axis (child-frame tilt) — same formula as wrist_ik.rotate_any
        kx, ky, kz = ax
        t = (1.0 - c) * (kx * x + ky * y + kz * z)
        return np.stack([c * x + s * (ky * z - kz * y) + t * kx,
                         c * y + s * (kz * x - kx * z) + t * ky,
                         c * z + s * (kx * y - ky * x) + t * kz], 1)
    if ax == 0:
        return np.stack([x, c * y - s * z, s * y + c * z], 1)
    if ax == 1:
        return np.stack([c * x + s * z, y, -s * x + c * z], 1)
    return np.stack([c * x - s * y, s * x + c * y, z], 1)


def _apply_ops_b(ops, Q, V):
    """Batch version of ee_fk.apply_ops. Q (F,D) IK angles in deg, V (F,3)."""
    for idx in range(len(ops) - 1, -1, -1):
        ax, sg, col = ops[idx]
        V = _rot_axis_b(ax, sg * np.radians(Q[:, col]), V)
    return V


def _waist_frame_b(ops, Q):
    """Batch version of ee_fk.waist_frame → (F,3,3)."""
    F = Q.shape[0]
    cols = [_apply_ops_b(ops, Q, np.broadcast_to(e, (F, 3)).copy()) for e in np.eye(3)]
    return np.stack(cols, axis=2)


def _clamp_ik_b(th, col, arr):
    """Batch version of ee_fk.clamp_ik (apply_theta_arrays rule, no wrap)."""
    sg = arr.sign[col]
    m = (-th if sg < 0 else th) - arr.offset[col]
    m = np.minimum(np.maximum(m, arr.lo[col]), arr.hi[col]) + arr.offset[col]
    return -m if sg < 0 else m


def _pm_pi_b(a):
    return np.where(a <= 0.0, a + np.pi, a - np.pi)


def _euler_two_b(M, axes, proper):
    """Batch version of wrist_ik.euler_two_solutions (including the gimbal-lock branch) → (F,2,3) rad."""
    i, j, k = axes
    if not proper:
        eps = _PERM_SIGN[(i, j, k)]
        sb = np.clip(eps * M[:, i, k], -1.0, 1.0)
        cb = np.sqrt(np.maximum(0.0, 1.0 - sb * sb))
        gl = cb < _GIMBAL_EPS
        b = np.where(gl, np.copysign(np.pi / 2.0, sb), np.arcsin(sb))
        a = np.where(gl, 0.0, np.arctan2(-eps * M[:, j, k], M[:, k, k]))
        c = np.where(gl, eps * np.arctan2(M[:, j, i], M[:, j, j]), np.arctan2(-eps * M[:, i, j], M[:, i, i]))
        b2 = np.pi - b
        b2 = np.where(b2 > np.pi, b2 - 2.0 * np.pi, b2)
        return np.stack([np.stack([a, b, c], 1), np.stack([_pm_pi_b(a), b2, _pm_pi_b(c)], 1)], 1)
    l = 3 - i - j                                                                       # noqa: E741
    eps = _PERM_SIGN[(i, j, l)]
    cb = np.clip(M[:, i, i], -1.0, 1.0)
    sb = np.sqrt(np.maximum(0.0, 1.0 - cb * cb))
    gl = sb < _GIMBAL_EPS
    b = np.where(gl, np.where(cb > 0.0, 0.0, np.pi), np.arccos(cb))
    val = np.arctan2(-M[:, i, i] * M[:, j, l], M[:, j, j])
    a = np.where(gl, 0.0, np.arctan2(M[:, j, i], -eps * M[:, l, i]))
    c = np.where(gl, np.where(cb > 0.0, eps * val, -eps * val), np.arctan2(M[:, i, j], eps * M[:, i, l]))
    return np.stack([np.stack([a, b, c], 1), np.stack([_pm_pi_b(a), -b, _pm_pi_b(c)], 1)], 1)


def _clamp_parts_b(spec, Q):
    """Batch version of wrist_ik._clamp_one → (value(F,k), pinned(F,k), violation(F,k))."""
    Vc = np.empty(Q.shape); pinned = np.empty(Q.shape, bool); dist = np.zeros(Q.shape)
    for n in range(spec.k):
        lo, hi = spec.lo[n], spec.hi[n]; x = Q[:, n]
        inside = (x >= lo) & (x <= hi)
        if spec.finite[n]:
            a1 = x - 360.0; a2 = x + 360.0
            in1 = ~inside & (a1 >= lo) & (a1 <= hi)
            in2 = ~inside & ~in1 & (a2 >= lo) & (a2 <= hi)
            val = np.where(inside, x, np.where(in1, a1, a2)); res = inside | in1 | in2
            dlo = np.abs((x - lo + 180.0) % 360.0 - 180.0); dhi = np.abs((x - hi + 180.0) % 360.0 - 180.0)
            bound = np.where(dlo <= dhi, lo, hi); d = np.minimum(dlo, dhi)
        else:                                                   # same priority as scalar: lo=−inf first
            val = x; res = inside
            if not math.isfinite(lo):
                bound = np.full(x.shape, hi); d = np.abs(x - hi)
            else:
                bound = np.full(x.shape, lo); d = np.abs(x - lo)
        Vc[:, n] = np.where(res, val, bound); pinned[:, n] = ~res; dist[:, n] = np.where(res, 0.0, d)
    return Vc, pinned, dist


def _clamp_b(spec, Q):
    """Batch version of wrist_ik.clamp_q. Returns (Qc, pinned(F,k))."""
    Vc, pinned, _d = _clamp_parts_b(spec, Q)
    return Vc, pinned


def _wrist_fk_b(spec, Q, g):
    """Batch version of wrist_ik.wrist_fk."""
    V = np.broadcast_to(np.asarray(g, float), (Q.shape[0], 3)).copy()
    for m in range(spec.k - 1, -1, -1):
        V = _rot_axis_b(spec.axes[m], spec.signs[m] * np.radians(Q[:, m]), V)
    return V


def _cost_b(spec, Q, tf, tp, w_f, w_p):
    """Batch version of wrist_ik.wrist_cost."""
    rf = _wrist_fk_b(spec, Q, spec.g_f); rp = _wrist_fk_b(spec, Q, spec.g_p)
    return w_f * (1.0 - _dot(rf, tf)) + w_p * (1.0 - _dot(rp, tp))


def _axis_terms_b(spec, Q, n, tf, tp, w_f, w_p):
    """Batch version of wrist_ik._axis_terms (same summation order: fingertip → palm) → (A(F,), B(F,), C(F,))."""
    F = Q.shape[0]; ax = spec.axes; sg = spec.signs; e = ax[n]
    A = np.zeros(F); Bc = np.zeros(F); C = np.zeros(F)
    for w, g, t in ((w_f, spec.g_f, tf), (w_p, spec.g_p, tp)):
        u = np.broadcast_to(np.asarray(g, float), (F, 3)).copy()
        for m in range(spec.k - 1, n, -1):
            u = _rot_axis_b(ax[m], sg[m] * np.radians(Q[:, m]), u)
        v = t
        for m in range(0, n):
            v = _rot_axis_b(ax[m], -sg[m] * np.radians(Q[:, m]), v)
        cr = np.cross(u, v)[:, e]
        ue_ve = u[:, e] * v[:, e]
        A = A + w * (_dot(u, v) - ue_ve); Bc = Bc + w * cr; C = C + w * ue_ve
    return A, Bc, C


def _psi_rep_b(psi, lim):
    """Batch version of wrist_ik._psi_rep → (rep, inside). Order ψ, ψ−2π, ψ+2π (first value that lies in the interval)."""
    tp_ = 2.0 * np.pi
    in0 = (lim[0] <= psi) & (psi <= lim[1])
    m1 = psi - tp_; in1 = ~in0 & (lim[0] <= m1) & (m1 <= lim[1])
    p1 = psi + tp_; in2 = ~in0 & ~in1 & (lim[0] <= p1) & (p1 <= lim[1])
    return np.where(in0, psi, np.where(in1, m1, p1)), in0 | in1 | in2


def _psi_inside_b(A, Bv, lim):
    """Batch version of wrist_ik._psi_inside (cross-product sign test, no atan2) → bool mask. lim[8] (wide arc) is a Python bool, so a single expression is used."""
    # keep in sync with wrist_ik._psi_inside
    if lim[8]:
        return ~(((lim[6] * Bv - lim[7] * A) > 0.0) & ((A * lim[5] - Bv * lim[4]) > 0.0))
    return ((lim[4] * Bv - lim[5] * A) >= 0.0) & ((A * lim[7] - Bv * lim[6]) >= 0.0)


def _single_axis_b(spec, Q, n, tf, tp, w_f, w_p):
    """Batch version of wrist_ik.solve_single_axis (limit-aware): outside the interval → the original deg limit value of the endpoint with larger J (exact assignment)."""
    A, Bc, _C = _axis_terms_b(spec, Q, n, tf, tp, w_f, w_p)
    psi = np.arctan2(Bc, A)
    lim = spec.lim[n]
    if lim is None:
        return np.degrees(psi) * spec.signs[n]
    rep, ins_r = _psi_rep_b(psi, lim)
    ins = _psi_inside_b(A, Bc, lim) & ins_r          # same order as scalar: inside only if the cross-product test says inside and a representative exists (boundary 1 ulp → endpoint)
    hi_better = (A * lim[6] + Bc * lim[7]) > (A * lim[4] + Bc * lim[5])
    return np.where(ins, np.degrees(rep) * spec.signs[n], np.where(hi_better, lim[3], lim[2]))


def _reduced_F_derivs_b(co, phi):
    """Batch version of wrist_ik._reduced_F_derivs → (F, F1, F2), each (M,). Rows with S < _S_EPS get zero derivative for the S term (degenerate convention)."""
    c = np.cos(phi); s = np.sin(phi)
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; Ad = -A1 * s + A2 * c; Add = -(A1 * c + A2 * s)
    Bv = B0 + B1 * c + B2 * s; Bd = -B1 * s + B2 * c; Bdd = -(B1 * c + B2 * s)
    C = C0 + C1 * c + C2 * s; Cd = -C1 * s + C2 * c; Cdd = -(C1 * c + C2 * s)
    S2 = A * A + Bv * Bv; S = np.sqrt(S2)
    Fv = -C - S
    deg = S < _S_EPS
    Ssafe = np.where(deg, 1.0, S); S2safe = np.where(deg, 1.0, S2)
    P = A * Ad + Bv * Bd
    F1 = np.where(deg, -Cd, -Cd - P / Ssafe)
    F2 = np.where(deg, -Cdd, -Cdd - ((Ad * Ad + A * Add + Bd * Bd + Bv * Bdd) - P * P / S2safe) / Ssafe)
    return Fv, F1, F2


def _reduced_F_lim_cs_b(co, c, s, lim):
    """Batch version of wrist_ik._reduced_F_lim_cs. Coefficients co are (M,) or (M,1); c/s are (M,) or (1,G)·(M,G)."""
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; Bv = B0 + B1 * c + B2 * s; C = C0 + C1 * c + C2 * s
    Fi = -C - np.sqrt(A * A + Bv * Bv)
    if lim is None:
        return Fi
    Jlo = A * lim[4] + Bv * lim[5]; Jhi = A * lim[6] + Bv * lim[7]
    return np.where(_psi_inside_b(A, Bv, lim), Fi, -C - np.where(Jhi > Jlo, Jhi, Jlo))     # tie → ψlo


def _reduced_F_lim_b(co, phi, lim):
    return _reduced_F_lim_cs_b(co, np.cos(phi), np.sin(phi), lim)


def _reduced_F_lim_derivs_b(co, phi, lim):
    """Batch version of wrist_ik._reduced_F_lim_derivs: inside branch = same formula as _reduced_F_derivs_b, endpoint branch = closed form (same formula, same constants).
    cos/sin, A, B, C and the derivatives are computed once; the branches use two bool masks (inside, hi)."""
    if lim is None:
        return _reduced_F_derivs_b(co, phi)
    c = np.cos(phi); s = np.sin(phi)
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; Ad = -A1 * s + A2 * c; Add = -(A1 * c + A2 * s)
    Bv = B0 + B1 * c + B2 * s; Bd = -B1 * s + B2 * c; Bdd = -(B1 * c + B2 * s)
    C = C0 + C1 * c + C2 * s; Cd = -C1 * s + C2 * c; Cdd = -(C1 * c + C2 * s)
    S2 = A * A + Bv * Bv; S = np.sqrt(S2)
    deg = S < _S_EPS
    Ssafe = np.where(deg, 1.0, S); S2safe = np.where(deg, 1.0, S2)
    P = A * Ad + Bv * Bd
    ins = _psi_inside_b(A, Bv, lim)
    hi = (A * lim[6] + Bv * lim[7]) > (A * lim[4] + Bv * lim[5])          # tie → ψlo
    ce = np.where(hi, lim[6], lim[4]); se = np.where(hi, lim[7], lim[5])
    return (np.where(ins, -C - S, -C - (A * ce + Bv * se)),
            np.where(ins, np.where(deg, -Cd, -Cd - P / Ssafe), -Cd - (Ad * ce + Bd * se)),
            np.where(ins, np.where(deg, -Cdd, -Cdd - ((Ad * Ad + A * Add + Bd * Bd + Bv * Bdd) - P * P / S2safe) / Ssafe),
                     -Cdd - (Add * ce + Bdd * se)))


def _q_from_psi_b(spec, m, psi):
    """Batch version of wrist_ik._q_from_psi (exact endpoint assignment: ψlo first, then ψhi)."""
    q = np.degrees(psi) * spec.signs[m]
    lim = spec.lim[m]
    if lim is None:
        return q
    return np.where(psi == lim[0], lim[2], np.where(psi == lim[1], lim[3], q))


def _newton_reduced_b(co, phi0, F0, h, lim=None, bounds=None):
    """Batch version of wrist_ik._newton_reduced: every row runs exactly _NEWTON_N iterations (no mask, no early stop), with the safeguards
    δ = −copysign(h/2^{i+1}, F′) (signed zero same as scalar) → bounds clamp (non-circular) → revert if worse than the grid value.
    lim: limit of axis n (F_lim). Returns (φ, F(φ)) — before wrap."""
    phi = phi0
    for i in range(_NEWTON_N):
        _Fv, F1, F2 = _reduced_F_lim_derivs_b(co, phi, lim)
        fallback = -np.copysign(h / (2.0 ** (i + 1)), F1)
        pos = F2 > 0.0
        newton = -F1 / np.where(pos, F2, 1.0)
        d = np.where(pos & (np.abs(newton) <= h), newton, fallback)
        phi = phi + d
    if bounds is not None:
        phi = np.minimum(np.maximum(phi, bounds[0]), bounds[1])
    Fn = _reduced_F_lim_b(co, phi, lim)
    worse = Fn > F0
    return np.where(worse, phi0, phi), np.where(worse, F0, Fn)


def _two_axes_b(spec, Q, p, n, rows, tf, tp, w_f, w_p):
    """Batch version of wrist_ik.solve_two_axes: updates Q[:, p], Q[:, n] in place only on rows where rows(F,) bool is set (other rows unchanged).
    Runs _trig_coeffs → _min_reduced(K=2) → solve_single_axis in the same order with the same constants: grid _GRID_N (spec.grid[p] — circular for an
    unconstrained axis, non-circular [ψlo, ψhi] for a limited axis) → g1 → local-minimum mask (cyclic neighbors if circular; if not, one inner neighbor at the ends) → g2 →
    Newton×2 (fixed _NEWTON_N iterations each, with revert) → strictly-smaller selection → wrap (circular only) · spec.lim[n] F_lim.
    No data-dependent loops."""
    if not (0 <= p < n < spec.k):
        raise ValueError(f"_two_axes_b: requires p<n (p={p}, n={n}, k={spec.k})")
    idx = np.flatnonzero(rows)
    if idx.size == 0:
        return
    Qs = Q[idx]; tfs = tf[idx]; tps = tp[idx]
    mode = getattr(spec, 'two_axis', 'grid_newton')
    if mode != 'grid_newton':
        _two_axes_alt_b(spec, Qs, p, n, tfs, tps, w_f, w_p, mode)
        Q[idx, p] = Qs[:, p]; Q[idx, n] = Qs[:, n]
        return
    # _trig_coeffs: recover the coefficients from (A,B,C) at the 3 points φ = 0, π/2, π
    vals = []
    for phi_deg in (0.0, 90.0, 180.0):
        Qq = Qs.copy(); Qq[:, p] = phi_deg * spec.signs[p]
        vals.append(_axis_terms_b(spec, Qq, n, tfs, tps, w_f, w_p))
    co = []
    for X0, X90, X180 in zip(*vals):
        a0 = 0.5 * (X0 + X180); a1 = 0.5 * (X0 - X180); a2 = X90 - a0
        co.append((a0, a1, a2))
    # _min_reduced(K=2) — grid and limits are per-spec constants (shared across rows): spec.grid[p], spec.lim[n]
    phis, cgr, sgr, h, circ = spec.grid[p]
    phis_a = np.asarray(phis, float); cg_a = np.asarray(cgr, float); sg_a = np.asarray(sgr, float)
    lim_n = spec.lim[n]
    M = idx.size; ar = np.arange(M)
    co2 = [(a0[:, None], a1[:, None], a2[:, None]) for a0, a1, a2 in co]
    Fg = _reduced_F_lim_cs_b(co2, cg_a[None, :], sg_a[None, :], lim_n)               # (M,G) — same cos/sin constant table as scalar
    g1 = np.argmin(Fg, axis=1)                                                       # tie → smallest g (same as the scalar strict-< loop)
    if circ:
        locmin = (Fg <= np.roll(Fg, 1, axis=1)) & (Fg <= np.roll(Fg, -1, axis=1))   # F[g] ≤ F[g−1] and F[g] ≤ F[g+1] (circular)
    else:
        locmin = np.ones(Fg.shape, bool)                                             # non-circular: the ends compare only with their inner neighbor
        locmin[:, 1:] &= Fg[:, 1:] <= Fg[:, :-1]
        locmin[:, :-1] &= Fg[:, :-1] <= Fg[:, 1:]
    locmin[ar, g1] = False
    Fm = np.where(locmin, Fg, np.inf)
    g2 = np.where(locmin.any(axis=1), np.argmin(Fm, axis=1), g1)                     # tie → smallest g; g1 if none
    # Order (same as scalar): grid → g1 → local-minimum mask → g2 → Newton×2 (+clamp) → strictly-smaller selection → wrap (circular only)
    bounds = None if circ else (phis[0], phis[-1])
    phi1, F1 = _newton_reduced_b(co, phis_a[g1], Fg[ar, g1], h, lim_n, bounds)
    phi2, F2 = _newton_reduced_b(co, phis_a[g2], Fg[ar, g2], h, lim_n, bounds)
    phi = np.where(F2 < F1, phi2, phi1)
    if circ:
        phi = phi - 2.0 * np.pi * np.floor((phi + np.pi) / (2.0 * np.pi))           # [−π, π)
        phi = np.where(phi <= -np.pi, phi + 2.0 * np.pi, phi)                         # (−π, π]
    Qs[:, p] = _q_from_psi_b(spec, p, phi)
    Qs[:, n] = _single_axis_b(spec, Qs, n, tfs, tps, w_f, w_p)
    Q[idx, p] = Qs[:, p]; Q[idx, n] = Qs[:, n]


def _two_axes_alt_b(spec, Qs, p, n, tfs, tps, w_f, w_p, mode):
    """Batch version of wrist_ik._two_axes_alt: updates Qs in place (all rows)."""
    if mode == 'mix':
        Qa = Qs.copy(); _two_axes_alt_b(spec, Qa, p, n, tfs, tps, w_f, w_p, 'seq2')
        Qb = Qs.copy(); _two_axes_alt_b(spec, Qb, p, n, tfs, tps, w_f, w_p, 'sp1')
        b = _cost_b(spec, Qb, tfs, tps, w_f, w_p) < _cost_b(spec, Qa, tfs, tps, w_f, w_p)
        Qs[:, p] = np.where(b, Qb[:, p], Qa[:, p]); Qs[:, n] = np.where(b, Qb[:, n], Qa[:, n])
        return
    if mode in ('seq1', 'seq2', 'clamp'):
        for _ in range(2 if mode == 'seq2' else 1):
            Qs[:, p] = _single_axis_b(spec, Qs, p, tfs, tps, w_f, w_p)
            Qs[:, n] = _single_axis_b(spec, Qs, n, tfs, tps, w_f, w_p)
        return
    ax = spec.axes; sg = spec.signs; e = ax[n]; M = Qs.shape[0]
    phis = []
    for g, t in ((spec.g_f, tfs), (spec.g_p, tps)):
        u = np.broadcast_to(np.asarray(g, float), (M, 3)).copy()
        for m in range(spec.k - 1, n, -1):
            u = _rot_axis_b(ax[m], sg[m] * np.radians(Qs[:, m]), u)
        v0 = t
        for m in range(0, p):
            v0 = _rot_axis_b(ax[m], -sg[m] * np.radians(Qs[:, m]), v0)
        ve = []
        for phi in (0.0, 0.5 * np.pi, np.pi):
            v = _rot_axis_b(ax[p], np.full(M, -phi), v0)
            for m in range(p + 1, n):
                v = _rot_axis_b(ax[m], -sg[m] * np.radians(Qs[:, m]), v)
            ve.append(v[:, e])
        a0 = 0.5 * (ve[0] + ve[2]); a1 = 0.5 * (ve[0] - ve[2]); a2 = ve[1] - a0
        rho = np.hypot(a1, a2); deg = rho < 1e-12
        d = np.arctan2(a2, a1); r = (u[:, e] - a0) / np.where(deg, 1.0, rho)
        ac = np.arccos(np.clip(r, -1.0, 1.0))
        hi_ = r >= 1.0; lo_ = r <= -1.0
        p1 = np.where(deg, 0.0, np.where(hi_, d, np.where(lo_, d + np.pi, d + ac)))
        p2 = np.where(deg, 0.0, np.where(hi_, d, np.where(lo_, d + np.pi, d - ac)))
        phis += [p1, p2]
    lim = spec.lim[p]
    best_c = None; best_p = None; best_n = None
    cands = [('phi', x) for x in phis]
    if lim is not None:
        cands += [('q', lim[2]), ('q', lim[3])]
    for kind, x in cands:
        Qc = Qs.copy()
        if kind == 'q':
            Qc[:, p] = x
        else:
            a = x - 2.0 * np.pi * np.floor((x + np.pi) / (2.0 * np.pi))
            a = np.where(a <= -np.pi, a + 2.0 * np.pi, a)
            Qc[:, p] = np.degrees(a) * sg[p]
            Qc[:, p] = _clamp_parts_b(spec, Qc)[0][:, p]
        Qc[:, n] = _single_axis_b(spec, Qc, n, tfs, tps, w_f, w_p)
        c = _cost_b(spec, Qc, tfs, tps, w_f, w_p)
        if best_c is None:
            best_c = c; best_p = Qc[:, p].copy(); best_n = Qc[:, n].copy()
        else:
            b = c < best_c
            best_c = np.where(b, c, best_c); best_p = np.where(b, Qc[:, p], best_p); best_n = np.where(b, Qc[:, n], best_n)
    Qs[:, p] = best_p; Qs[:, n] = best_n
    if mode == 'sp1':
        Qs[:, p] = _single_axis_b(spec, Qs, p, tfs, tps, w_f, w_p)
        Qs[:, n] = _single_axis_b(spec, Qs, n, tfs, tps, w_f, w_p)


def _resolve_free_b(spec, Q, free, run, tf, tp, w_f, w_p):
    """Batch version of wrist_ik._resolve_free: per-row free-axis pattern — 2 free → _two_axes_b (mask per pair), 1 free → _single_axis_b.
    Rows with 3 free axes (nfree==3) are left untouched here — the scalar `_resolve_free` raises ValueError in that case, but
    in `_greedy_b` at least one axis is always pinned before a round starts (see the call site), so the case is unreachable."""
    if getattr(spec, 'two_axis', 'grid_newton') == 'clamp':   # no re-solve — same as wrist_ik._resolve_free
        return
    k = spec.k
    nfree = free.sum(1)
    for p in range(k):
        for n in range(p + 1, k):
            _two_axes_b(spec, Q, p, n, run & (nfree == 2) & free[:, p] & free[:, n], tf, tp, w_f, w_p)
    for n in range(k):
        rows = run & (nfree == 1) & free[:, n]
        if rows.any():
            th = _single_axis_b(spec, Q, n, tf, tp, w_f, w_p)
            Q[:, n] = np.where(rows, th, Q[:, n])


def _greedy_b(spec, Q0, tf, tp, w_f, w_p):
    """Batch version of wrist_ik._greedy: the round structure is shared by all frames; "pin only the single worst-violating axis" and the per-row break are masks.
    Returns (Q(F,k), pinned(F,k) bool) — pinned = finite axes with width < 360 sitting at an endpoint + clamp-pinned axes (targets of the opposite-endpoint
    candidates, excluded from the 2π representative candidates; same as wrist_candidates)."""
    Q = np.array(Q0, float, copy=True)
    F = Q.shape[0]
    pinned = np.zeros(Q.shape, bool)
    alive = np.ones(F, bool)                                   # rows still in the round loop (before the scalar break)
    rows = np.arange(F)
    for _round in range(2):
        free = ~pinned
        alive = alive & free.any(1)                            # `if not free: break`
        if not alive.any():
            break
        Vc, pin_now, dist = _clamp_parts_b(spec, Q)
        # Non-violating or already pinned axes get −1 → always smaller than any real violation (≥0). argmax picks the smallest index on ties,
        # so it selects the same axis as the scalar `if p and d > worst_d` (ascending axes, strict >).
        cand = np.where(pin_now & free, dist, -1.0)
        worst = np.argmax(cand, axis=1)
        alive = alive & (cand[rows, worst] > 0.0)              # `if worst_n is None: break`
        if not alive.any():
            break
        sel = rows[alive]; wn = worst[alive]
        Q[sel, wn] = Vc[sel, wn]
        pinned[sel, wn] = True
        free = ~pinned
        alive = alive & free.any(1)                            # `if not free: break`
        if not alive.any():
            break
        _resolve_free_b(spec, Q, free, alive, tf, tp, w_f, w_p)
    Qc, newly = _clamp_b(spec, Q)
    pin = pinned | newly
    for n in range(spec.k):                      # finite axes with width < 360 sitting at an endpoint are pinned too (same as wrist_ik._greedy)
        if spec.lim[n] is not None:
            pin[:, n] |= (Qc[:, n] == spec.lo[n]) | (Qc[:, n] == spec.hi[n])
    return Qc, pin


def _in_lim_exact_b(spec, Q):
    """Batch version of wrist_ik._in_lim_exact. Q (F,k) deg → (F,) bool."""
    ok = np.ones(Q.shape[0], bool)
    for n in range(spec.k):
        lo, hi = spec.lo[n], spec.hi[n]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            continue
        x = Q[:, n]; inside = np.zeros(Q.shape[0], bool)
        for d in (0.0, -360.0, 360.0):
            inside |= (x + d >= lo - _REACH_TOL) & (x + d <= hi + _REACH_TOL)
        ok &= inside
    return ok


def _wrist_candidates_b(spec, T_f, T_p, w_f, w_p, return_exact=False):
    """Batch version of wrist_ik.wrist_candidates → (cands, ok). cands = list of slots [(cost(F,), Q(F,k), present(F,), pinned(F,k))],
    in the same order as scalar (base → opp → 2π). Rows missing a slot have present=False and cost +inf. ok(F,) = target frame can be built.
    return_exact → (cands, ok, exact_in): exact_in (F,) = at least one of the two unconstrained k=3 Euler solutions is inside the limits
    (wrist_ik._wrist_candidates_r); None for k<3."""
    F = T_f.shape[0]; k = spec.k
    nf = np.linalg.norm(T_f, axis=1); npm = np.linalg.norm(T_p, axis=1)
    okn = (nf >= 1e-9) & (npm >= 1e-9)
    tf = T_f / np.where(okn, nf, 1.0)[:, None]; tp = T_p / np.where(okn, npm, 1.0)[:, None]
    U, oku = _ortho_cols_b(tf, tp); ok = okn & oku
    if k == 3:
        sols = _euler_two_b(U @ spec.G_T, spec.axes, spec.proper)
        sgn = np.array(spec.signs, float)[None]
        base = [np.degrees(sols[:, 0, :]) * sgn, np.degrees(sols[:, 1, :]) * sgn]
    elif k == 1:
        Q0 = np.zeros((F, 1)); Q0[:, 0] = _single_axis_b(spec, Q0, 0, tf, tp, w_f, w_p); base = [Q0]
    else:                                                       # k == 2: global grid reduction (same as wrist_candidates)
        Q0 = np.zeros((F, 2))
        _two_axes_b(spec, Q0, 0, 1, np.ones(F, bool), tf, tp, w_f, w_p)
        base = [Q0]
    exact_in = (_in_lim_exact_b(spec, base[0]) | _in_lim_exact_b(spec, base[1])) if (return_exact and k == 3) else None
    cands = []                                     # (cost(F,), Q(F,k), present(F,), pinned(F,k)) — same order as scalar
    for Q0 in base:
        Q, pin = _greedy_b(spec, Q0, tf, tp, w_f, w_p)
        cands.append((_cost_b(spec, Q, tf, tp, w_f, w_p), Q, np.ones(F, bool), pin))
    n_base = len(cands)
    for _c, Qb, _pr, pin in cands[:n_base]:        # opposite-endpoint candidates: base order, ascending axes
        for n in range(k):
            if not spec.finite[n] or spec.hi[n] - spec.lo[n] >= 360.0:
                continue
            m = pin[:, n]
            if not m.any():
                continue                           # skipping a slot absent on all rows keeps the relative order of valid candidates
            Q2 = Qb.copy()
            Q2[:, n] = np.where(Qb[:, n] == spec.lo[n], spec.hi[n], spec.lo[n])
            free = np.ones((F, k), bool); free[:, n] = False
            _resolve_free_b(spec, Q2, free, m, tf, tp, w_f, w_p)
            Q2c, newly = _clamp_b(spec, Q2)
            pin2 = newly.copy(); pin2[:, n] = True
            cands.append((np.where(m, _cost_b(spec, Q2c, tf, tp, w_f, w_p), np.inf), Q2c, m, pin2))
    for c, Q, _pr, pin in cands[:n_base]:          # 2π representatives only from base candidates
        for n in range(k):
            if not spec.finite[n]:
                continue
            for d in (-360.0, 360.0):
                alt = Q[:, n] + d
                mm = (alt >= spec.lo[n]) & (alt <= spec.hi[n]) & ~pin[:, n]
                if mm.any():
                    Q2 = Q.copy(); Q2[:, n] = np.where(mm, alt, Q[:, n]); cands.append((np.where(mm, c, np.inf), Q2, mm, pin))
    if return_exact:
        return cands, ok, exact_in
    return cands, ok


def _solve_wrist_b(spec, T_f, T_p, w_f, w_p, hyst_deg, valid, prev=None, cont_deg=45.0, tau_jump=None, hyst_unreach_deg=None):
    """Same as applying wrist_ik.solve_wrist to F frames in order. Candidate generation and costs are vectorized (_wrist_candidates_b); only selection (hysteresis) is scanned sequentially.
    valid=False frames are skipped (q_prev kept; the caller overwrites the row with the previous valid row). Degenerate frame → q_prev (0 if none).
    prev None (first frame) → continuity rule only (no jump branch).
    tau_jump: near-tie window of the jump branch (None → _SEL_COST_EPS, exact ties only — same convention as select_candidate).
    hyst_unreach_deg: selection window for unreachable frames (wrist.unreachable_hysteresis_deg — same rule as wrist_ik.solve_wrist). None → previous behavior."""
    F = T_f.shape[0]; k = spec.k
    if hyst_unreach_deg is None:
        cands, ok = _wrist_candidates_b(spec, T_f, T_p, w_f, w_p)
        tau_l = None
    else:
        cands, ok, exact_in = _wrist_candidates_b(spec, T_f, T_p, w_f, w_p, return_exact=True)
        if k == 3:
            reach = exact_in
        else:                                      # minimum candidate cost (absent slots +inf) < _REACH_COST_EPS — wrist_ik.wrist_reachable
            reach = np.min(np.stack([c for c, _, _, _ in cands], 1), axis=1) < _REACH_COST_EPS
        tau_r = hysteresis_tau(w_f, w_p, hyst_deg); tau_u = hysteresis_tau(w_f, w_p, hyst_unreach_deg)
        tau_l = [tau_r if r_ else tau_u for r_ in reach.tolist()]
    C = len(cands)
    cost_l = np.stack([c for c, _, _, _ in cands], 1).tolist()
    Q_l = np.stack([q for _, q, _, _ in cands], 1).tolist()
    P_l = np.stack([p for _, _, p, _ in cands], 1).tolist()
    ok_l = ok.tolist(); valid_l = np.asarray(valid, bool).tolist()
    tau = hysteresis_tau(w_f, w_p, hyst_deg)
    tj = _SEL_COST_EPS if tau_jump is None else tau_jump
    out = np.zeros((F, k)); prev = list(prev) if prev is not None else None
    zeros = [0.0] * k
    for i in range(F):
        if not valid_l[i]:
            continue
        if not ok_l[i]:                            # target frame cannot be built → keep q_prev (the scalar also stores that value as prev)
            sel = prev if prev is not None else zeros
            out[i] = sel; prev = list(sel)
            continue
        ci = cost_l[i]; pi = P_l[i]
        if tau_l is not None:
            tau = tau_l[i]
        best = min(ci[c] for c in range(C) if pi[c])
        ref = prev if prev is not None else zeros
        sel = None; sel_d = None; d_min = math.inf; win = []
        for c in range(C):
            if pi[c] and ci[c] <= best + tau:
                q = Q_l[i][c]; d = 0.0
                for n in range(k):
                    d += abs(q[n] - ref[n])
                win.append((c, d))
                if d < d_min:
                    d_min = d
                if sel is None or d < sel_d - _SEL_TIE_EPS:   # continuity: minimum distance (tie → earlier candidate, same as wrist_ik.select_candidate)
                    sel, sel_d = q, d
        if prev is not None and d_min > cont_deg:              # jump: near-tie set within the window, c ≤ best + τ_jump;
            # the first frame (no prev) has no jump branch (same convention as select_candidate — once a degenerate frame stores zeros as prev, later frames have a prev)
            sel = None; sel_d = None; lim_c = best + tj        # minimum distance within it (tie → earlier candidate, same as wrist_ik.select_candidate)
            for c, d in win:
                if ci[c] <= lim_c and (sel is None or d < sel_d - _SEL_TIE_EPS):
                    sel, sel_d = Q_l[i][c], d
        out[i] = sel; prev = list(sel)
    return out


def _hand_dirs_fk_b(plan, Q):
    """Batch version of ee_fk.hand_dirs_fk. Q (F,D) IK angles in deg → {side: {'fingertip': (F,3), 'palm': (F,3)}}."""
    out = {}
    F = Q.shape[0]
    for side, h in plan.hands.items():
        ft = _apply_ops_b(h.ops, Q, np.broadcast_to(np.asarray(h.g_f, float), (F, 3)).copy())
        pl = _apply_ops_b(h.ops, Q, np.broadcast_to(np.asarray(h.g_p, float), (F, 3)).copy())
        M = getattr(h, 'tilt', None)
        if M is not None:                                   # arm_tilt: M after arm FK — same order as ee_fk.hand_dirs_fk
            ft = ft @ M.T; pl = pl @ M.T
        if h.initial_spine and plan.spine_ops:
            ft = _apply_ops_b(plan.spine_ops, Q, ft); pl = _apply_ops_b(plan.spine_ops, Q, pl)
        out[side] = {'fingertip': ft, 'palm': pl}
    return out


def step2_batch(ctx, robot_points, ee_frame, spine_rot, *, valid=None, per_motor_max_step):
    """Step2 batch — numerically identical to applying point2robot.step2_frame to F frames in order.
    valid=False frames: the output copies the previous valid frame; the previous bproj output θ, slew and wrist hysteresis states are not updated.
    EE orientation is not produced here (the caller builds it by FK of the final command angles — `_hand_dirs_fk_b`).
    spine_rot (F,3,3) must be the Step1 spine_rot (for 5DoF this is the tilt, not EE['spine']): pivot robots (waist_pivot) build the waist position target
    d = spine_rot·waist_rest.
    Returns (thetas(F,D), thetas_raw(F,D), thetas_clamped(F,D), spine_local(F,3,3))."""
    plan = _batch_plan(ctx)
    rp = np.asarray(robot_points, float)
    if rp.ndim != 3:
        raise ValueError(f"robot_points must be (F,N,3), got {rp.shape}")
    F = rp.shape[0]
    missing = [k for k in STEP2_EE_KEYS if k not in ee_frame]
    if missing:
        raise ValueError(f"ee_frame missing keys {missing} (required: {STEP2_EE_KEYS})")
    ee = {k: np.asarray(ee_frame[k], float) for k in STEP2_EE_KEYS}
    valid = np.ones(F, bool) if valid is None else np.asarray(valid, bool)
    if not valid[0]:
        raise ValueError("valid[0] must be True")
    ji = ctx.ji
    pel = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.]])                     # point2robot.global_axis

    # Pos_* uses the Step1 chest pose (spine_rot) as the Step2 target (same as spine_rot_i in scalar compute_spine_thetas).
    # 5DoF keeps the original H (ee['spine']) — the scalar 5DoF branch does not use spine_rot_i either.
    # startswith('Pos_') differs from the scalar explicit list ('Pos_1DoF','Pos_2DoF','Pos_3DoF','1DoF'), but '1DoF' is unsupported in batch (BatchUnsupported, SUPPORTED_WAIST), so the two never diverge.
    _chest_in = np.asarray(spine_rot, float) if plan.waist.type.startswith('Pos_') else ee['spine']
    # waist pivot: position target d = spine_rot·waist_rest (for 5DoF too, spine_rot = Step1 tilt) — same as step2_frame
    _d = None if plan.waist.pivot is None else np.einsum('fij,j->fi', np.asarray(spine_rot, float), plan.waist.rest)
    spine_thetas, spine_local = _spine_batch(plan, rp, ji, _chest_in, pel, d=_d)
    # Only for 5DoF does _spine_batch return the unclamped chest (H) → build S_c by FK of the clamped command angles (same as step2_frame).
    # The arm/neck IK parent frame is also S_c. For other types S_c = spine_local (same object → bit-identical).
    S_c = spine_local
    if plan.waist.type == '5DoF' and plan.fk.spine_ops:
        Qsp = np.zeros((F, plan.D))
        for c_i, n in enumerate(plan.theta_groups_cfg['spine']):
            c = plan.col[n]; Qsp[:, c] = _clamp_ik_b(spine_thetas[:, c_i], c, plan.arr)
        S_c = _waist_frame_b(plan.fk.spine_ops, Qsp)
    computed = {"spine": spine_thetas}
    if plan.fixed_cols:
        computed["fixed"] = np.zeros((F, len(plan.fixed_cols)))             # fixed group: IK angle 0 (same as step2_frame)
    for g in plan.groups:
        local = S_c if g.initial_spine else np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
        M = g.tilt_M
        if M is not None:                                           # arm_tilt: right-multiply (F,3,3) onto the start frame
            local = local @ M
        cols = []
        vf = vp = None
        if g.spec is not None:                                      # initialize the wrist target (in the forearm frame)
            R_h = ee['l_hand' if g.side == 'L' else 'r_hand']
            vf = R_h @ g.f_h; vp = R_h @ g.p_h
            if g.initial_spine:
                vf = np.einsum('fji,fj->fi', S_c, vf); vp = np.einsum('fji,fj->fi', S_c, vp)
            if M is not None:                                       # Mᵀ·v (row vector: v @ M)
                vf = vf @ M; vp = vp @ M
        for j in g.joints:
            if j.kind == 'neck':                                    # R_parent is S_c, not the group local (the scalar step2_frame passes S_c in place of spine_local)
                th, _ = _decompose_serial_b(ee['head'], j.jt, R_parent=S_c)
                cols.append(th); continue
            if j.kind == 'wrist':
                cols.append(_solve_wrist_b(g.spec, vf, vp, plan.w[0], plan.w[1], plan.hyst, valid, cont_deg=plan.cont,
                                             tau_jump=plan.tau_jump, hyst_unreach_deg=plan.hyst_u)); continue
            link = rp[:, j.to_idx, :] - rp[:, j.from_idx, :]
            th1, th2, local = _estimate_jmd_b(link, local, j.jt, j.ik_entry, j.tilt, j.bproj, valid, sing=True,
                                                rest_pair=j.rest_pair, branch=j.branch,
                                                pole=(j.pole if (j.pole is None or j.next_from is None) else
                                                      {**j.pole, 'next_link': rp[:, j.next_to, :] - rp[:, j.next_from, :]}))
            cols.append(th1[:, None])
            if th2 is not None:
                cols.append(th2[:, None])
            if g.spec is not None:                                  # propagate the clamp-aware target: inverse rotation of the upper joints
                ths = (th1,) if th2 is None else (th1, th2)
                for (ax, sg, c), th in zip(j.ops, ths):
                    a = -sg * np.radians(_clamp_ik_b(th, c, plan.arr))
                    vf = _rot_axis_b(ax, a, vf); vp = _rot_axis_b(ax, a, vp)
        computed[g.name] = np.concatenate(cols, axis=1) if cols else np.zeros((F, 0))

    # theta column layout — same validation messages as step2_frame (point2robot.py)
    theta = np.empty((F, plan.D)); filled = np.zeros(plan.D, bool)
    for gname, vals in computed.items():
        if gname not in plan.theta_groups_cfg:
            if vals.shape[1] == 0:
                continue
            raise ValueError(f"config theta_groups has no '{gname}' group.")
        names = plan.theta_groups_cfg[gname]
        if vals.shape[1] != len(names):
            raise ValueError(f"[batch][{gname}] computed theta count ({vals.shape[1]}) != config-defined count ({len(names)})\n"
                             f"  config:   {names}\n  computed: {vals[0].tolist()}")
        for c, n in enumerate(names):
            theta[:, plan.col[n]] = vals[:, c]; filled[plan.col[n]] = True
    if not filled.all():                                  # defensive — check that the plan covers every column
        raise ValueError(f"unfilled theta columns: {[n for n, i in plan.col.items() if not filled[i]]}")

    # safety filter — batch version of safety.apply_theta_arrays / apply_slew_rate_limit
    arr = ctx.theta_arr
    D = plan.D                       # the scalar iterates over `range(len(thetas))` (safety.py) → use only as many columns as were computed
    raw = theta * arr.sign[None, :D] - arr.offset[None, :D]
    clamped = np.minimum(np.maximum(raw, arr.lo[None, :D]), arr.hi[None, :D])
    if plan.fixed_cols:                                   # fixed columns: ignore dir/offset/clamp, motor value 0 (same as step2_frame)
        raw[:, plan.fixed_cols] = 0.0; clamped[:, plan.fixed_cols] = 0.0
    step = np.asarray(per_motor_max_step, float)[:D]      # zip(…) (safety.py) also stops at the shorter one
    out = np.empty_like(clamped); out[0] = clamped[0]
    prev = clamped[0]                                   # the scalar st.prev_thetas is the slew output
    for i in range(1, F):
        if valid[i]:
            d = clamped[i] - prev                       # if |d| <= step it is exactly cur (= clamped[i]) — same as safety.apply_slew_rate_limit
            prev = np.where(d > step, prev + step, np.where(d < -step, prev - step, clamped[i]))
        out[i] = prev
    # failed frames: overwrite the 4 outputs with the previous valid row (geometric values ignored)
    if not valid.all():
        last = 0
        for i in range(F):
            if valid[i]:
                last = i; continue
            raw[i] = raw[last]; clamped[i] = clamped[last]; out[i] = out[last]; spine_local[i] = spine_local[last]
    return out, raw, clamped, spine_local
