"""Step2 joint formulas: link vectors / orientations -> joint angles (deg). Stateless (bproj_store is owned by the caller)."""
from __future__ import annotations

import math as _mh
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation as R

from h2r.retarget.ik.ik_case_table import IK_CASE_TABLE            # noqa: F401  (kept as a dependency)
from h2r.retarget.ik.geometric_ik import (solve_geometric_IK, solve_geometric_IK_from_entry,
                                          _solve_1dof_ik, _parse_joint_type, generate_ik_entry)
from h2r.retarget.safety import wrap_to_pi
from h2r.retarget.ik.sp2 import sp2_pair, _cross_e
from h2r.retarget.wrist_ik import solve_wrist, rotate_axis, rotate_any, hysteresis_tau
from h2r.retarget.ee_fk import clamp_ik          # single source of the clamp rule on the scalar path
# The rule originates in safety.apply_theta_arrays; clamp_ik reproduces it bit-identically in IK space.
# The batch path has a separate vectorized restatement, step2_batch._clamp_ik_b, so keep all three consistent.

# Human (SMPL T-pose) hand axes (code frame, x = left): per-side (fingertip, palm) world directions
_HUMAN_HAND_AXES_DEFAULT = {
    'L': {'fingertip': [ 1.0, 0.0, 0.0], 'palm': [0.0, -1.0, 0.0]},
    'R': {'fingertip': [-1.0, 0.0, 0.0], 'palm': [0.0, -1.0, 0.0]},
}

# Rotation matrices: global frame (X: right, Y: up, Z: forward)
identity_rotation = np.eye(3)

def _parse_jt(joint_type_axis):
    """Parsing done at the start of every estimate_joint_motor_degree call -> (joint_type, order_type, branch_main, kind, value).
    chain_plan (build_chain_plan) computes it once per link and passes it as parsed=."""
    joint_type, sol_type = joint_type_axis.rsplit("_", 1)
    order_type, _ = joint_type.split("_", 1)
    branch_main = (sol_type == 'M')
    kind, value = _parse_joint_type(joint_type_axis)
    return joint_type, order_type, branch_main, kind, value


_SING_EPS = 1e-9          # arm 2DoF θ1 singularity test: hypot(both θ1 atan2 arguments) < this value. Imported by step2_batch (parity contract).

def bproj_limit(col, arr):
    """θ-space limits for bproj -> (c, h, w) rad.
    Motor angle = s·θ − off, so θ_a = s·(lo + off), θ_b = s·(hi + off), θ_lo/θ_hi = min/max; c = center, h = half-width (hold),
    w = half-width of the limit window (continuous-representation window for unlimited joints). For limited joints w = h.
    col is the joint's joint_ops column (2DoF: θ1 column ops[0]; 1DoF: its θ column). col None, arr None, column outside theta_arr, or ±inf limits -> (0, inf, inf);
    width ≥ 360° -> (c, inf, half-width).
    build_chain_plan, the legacy path and step2_batch._batch_plan call it once at load with the same formula (plan/legacy/batch bit-identical)."""
    if col is None or arr is None or not (0 <= col < len(arr.lo)):   # no column info; dummy θ columns (outside DoF) of the config generator
        return (0.0, _mh.inf, _mh.inf)                                # placeholder configs also land here (bproj does not use rest_offset)
    lo, hi = float(arr.lo[col]), float(arr.hi[col])
    if not (_mh.isfinite(lo) and _mh.isfinite(hi)):
        return (0.0, _mh.inf, _mh.inf)
    s, off = float(arr.sign[col]), float(arr.offset[col])
    a = s * (lo + off); b = s * (hi + off)
    t_lo, t_hi = min(a, b), max(a, b)
    c = _mh.radians((t_lo + t_hi) / 2.0)
    half = _mh.radians((t_hi - t_lo) / 2.0)
    if t_hi - t_lo >= 360.0:
        return (c, _mh.inf, half)
    return (c, half, half)


def bproj_theta(theta, state, lim, sing=False):
    """Boundary projection: puts the seam in the middle of the limit gap (c + 180).
    theta: θ to return (rad; θ1 for 2DoF, θ for 1DoF). lim = (c, h, w) from bproj_limit (h = inf means unlimited).
    state: per-joint dict (owned by the caller, updated in place): limited {'d': continuous value inside the gap, 'prev': previous d_raw}, unlimited {'out': previous output}.
    Empty dict = no state.
    Unlimited: without state, θ if |θ − c| ≤ π, else c + wrap(θ − c). With state, θ + 2π·round((out_prev − θ)/2π)
    (k = 0 keeps θ bit-identical). If w < inf and |out − c| > w, out −= 2π·sign(out − c). Singular frames use the same formula without updating state.
    d_raw = wrap(θ − c).
    Limited: inside limits (|d_raw| ≤ h) -> d = d_raw (released immediately); inside the gap with state -> d = d_prev + wrap(d_raw − prev) (keep the entry side);
    no state -> d = d_raw (nearest end). sing=True (singular frame): state not updated, d = previous d (else d_raw).
    Returns θ unchanged (bit-identical) if |d| ≤ h and |θ − c| ≤ h; c + d (in-window representation) if |d| ≤ h; otherwise c + copysign(h, d) (end on the entry side).
    No equivalent solutions or branch switching; θ2 unchanged. step2_batch._bproj_theta_b is the batched version of the same rule."""
    c, h, w = lim
    if h == _mh.inf:                                  # unlimited: equivalent angle nearest the previous output; width ≥ 360 stays inside the window [c−w, c+w]
        prev = state.get('out')
        if prev is None:
            out = theta if abs(theta - c) <= _mh.pi else c + ((theta - c + _mh.pi) % (2 * _mh.pi) - _mh.pi)
        else:
            k = round((prev - theta) / (2 * _mh.pi))
            out = theta if k == 0 else theta + 2 * _mh.pi * k
        if w != _mh.inf and abs(out - c) > w:
            out -= _mh.copysign(2 * _mh.pi, out - c)
        if not sing:
            state['out'] = out
        return out
    d_raw = (theta - c + _mh.pi) % (2 * _mh.pi) - _mh.pi
    if sing:
        d = state.get('d')
        if d is None:
            d = d_raw
    else:
        if abs(d_raw) <= h:                           # inside limits -> release immediately
            d = d_raw
        elif state.get('d') is not None:              # inside the gap -> continuous tracking (keep the entry side)
            d = state['d'] + ((d_raw - state['prev'] + _mh.pi) % (2 * _mh.pi) - _mh.pi)
        else:                                         # first frame inside the gap -> nearest end
            d = d_raw
        state['d'] = d
        state['prev'] = d_raw
    if abs(d) <= h:
        if abs(theta - c) <= h:
            return theta
        return c + d
    return c + _mh.copysign(h, d)


def _theta1_args(entry, Px, Py, Pz):
    """The two θ1 = atan2(y, x) arguments (y, x) of solve_geometric_IK_from_entry, same formula (same r, same sign product)."""
    P = {"x": Px, "y": Py, "z": Pz}
    r = _mh.hypot(P[entry["r"][0]], P[entry["r"][1]])
    t1 = entry["theta1"]
    y = t1[1] * (r if t1[0] == "r" else P[t1[0]])
    x = t1[3] * (r if t1[2] == "r" else P[t1[2]])
    return y, x


def _solve_pair_branch(ik_entry, joint_type, Px, Py, Pz, branch_main, kind, rest_pair, sing_state, tilt):
    """Solution (θ1, θ2) rad for one 2DoF branch (branch_main): standard formula -> sp2_pair (seeded by the standard solution) -> θ1 singularity rule -> tilt offset. Returns (θ1, θ2, sing); sing = frame where the singularity rule held θ1 at its previous value (bproj state not updated).
    Operation order is fixed (bit-identical results).
    sing_state is the state of this branch (None = no rule)."""
    if ik_entry is not None:
        # use the pre-computed formula (no generate_ik_entry call per frame)
        pri_theta1, pri_theta2 = solve_geometric_IK_from_entry(ik_entry, Px, Py, Pz, branch_main)
    else:
        # fallback when the config has no ik_formula
        pri_theta1, pri_theta2 = solve_geometric_IK(joint_type, Px, Py, Pz, branch_main=branch_main)

    _sg_rule = False                              # marks frames where the singularity rule changed θ1 (for bproj)
    if rest_pair is not None and kind != "1dof":  # rest link not parallel to C axis -> SP2 closed form, solution nearest the standard formula (keeps branch meaning)
        _i1, _s1, _i2, _s2, _r = rest_pair
        pri_theta1, pri_theta2, _sg = sp2_pair(_i1, _s1, _i2, _s2, _r, (Px, Py, Pz), pri_theta1, pri_theta2,
                                               eps=_SING_EPS)
        if sing_state is not None:                # singularity rule, SP2 version: p ∥ e1 -> θ1 = last non-singular value
            if _sg:
                pri_theta1 = sing_state.get('theta1', 0.0)
                _sg_rule = True
            else:
                sing_state['theta1'] = pri_theta1
    elif sing_state is not None:                  # θ1 singularity rule: link ∥ first rotation axis -> θ1 undefined -> keep last non-singular value
        _ent = ik_entry if ik_entry is not None else generate_ik_entry(joint_type)
        _y, _x = _theta1_args(_ent, Px, Py, Pz)
        if _mh.hypot(_y, _x) < _SING_EPS:
            pri_theta1 = sing_state.get('theta1', 0.0)
            _sg_rule = True
        else:
            sing_state['theta1'] = pri_theta1     # value after branch correction, before tilt offset

    # axis tilt correction: add deg to the absorbing motor (theta_idx)
    if tilt is not None:
        _gap = np.radians(tilt['deg'])
        if int(tilt['theta_idx']) == 1:
            pri_theta1 += _gap
        else:
            pri_theta2 += _gap
    return pri_theta1, pri_theta2, _sg_rule


# ── clamped-angle propagation, scalar primitives (step2_batch restates them with the same formula) ──
def arm_branch_violation(q_deg, col, arr):
    """Limit violation of one joint (deg, ≥ 0): exact form of |q − clamp_ik(q, col, arr)|.
    With the same motor-space value as clamp_ik, m = (−q if sign<0 else q) − offset: m < lo -> lo − m, m > hi -> m − hi, else 0.0 (exactly 0, so
    round-trip rounding residue of clamp_ik does not disturb the propagation test (== 0.0)). q is the returned angle (deg after tilt offset; 2DoF θ2 after wrap_to_pi, θ1 not wrapped when bproj is on).
    Non-finite q (NaN/±inf) -> math.inf. step2_batch._arm_viol_b applies the same formula elementwise."""
    if not _mh.isfinite(q_deg):                  # NaN/±inf angle -> maximal violation (m < lo is False for NaN, which would otherwise give 0.0)
        return _mh.inf
    m = -q_deg if arr.sign[col] < 0 else q_deg
    m = m - arr.offset[col]
    if m < arr.lo[col]:
        return float(arr.lo[col] - m)
    if m > arr.hi[col]:
        return float(m - arr.hi[col])
    return 0.0


def arm_branch_prop(theta_rad, q_deg, col, arr):
    """Clamped-angle propagation: angle (rad) to use for the child frame. Inside limits (arm_branch_violation == 0) returns theta_rad unchanged
    (bit-identical); outside returns np.radians(clamp_ik(q_deg, col, arr)). theta_rad and q_deg are the same joint angle (q = deg(wrap(θ)), etc.)."""
    if arm_branch_violation(q_deg, col, arr) == 0.0:
        return theta_rad
    return np.radians(clamp_ik(q_deg, col, arr))


def estimate_joint_motor_degree(link, local_axis, joint_type_axis, ik_entry=None, tilt=None, limits=None, bproj=None,
                                *, parsed=None, sing_state=None, rest_pair=None, branch=None, pole=None):
    """sing_state: θ1 singularity state of one joint (dict {'theta1': rad}, owned by the caller). None = no rule.
    For 2DoF, if hypot(both θ1 atan2 arguments) < _SING_EPS, θ1 (after branch correction, before tilt) = last non-singular value (0 if none); θ2 unchanged.
    rest_pair: (i1, s1, i2, s2, r) built by point2robot._arm_rest_chain. None = standard formula (bit-identical).
    branch: clamped-angle propagation {'cols': (col1[, col2]), 'arr': theta_arr} or None (default path, bit-identical). If given, child frames use the clamped angle (arm_branch_prop, 1DoF included). Return format unchanged.
    bproj: boundary projection {'store': caller-owned dict, 'key': jt_key, 'lim': (c, h, w) rad (bproj_limit)} or None (no-op).
    pole: shoulder pole continuity {'cfg','lims','entry','state','alt_sing'} or None (default, bit-identical).
          For 2DoF, builds the equivalent-branch candidate, selects/blends with select_pole_pair, then applies bproj. alt_sing = singularity state for the equivalent branch only (separate dict)."""

    joint_type, order_type, branch_main, kind, value = _parse_jt(joint_type_axis) if parsed is None else parsed

    solve_axis = local_axis
    if tilt is not None and kind != "1dof":
        _axes, _signs = _parse_signed_order(order_type)          # noqa: F821
        _ti  = int(tilt['theta_idx']) - 1                        # 0-based
        _lbl = ('m' if _signs[_ti] < 0 else '') + _axes[_ti]     # signed axis label
        solve_axis, _ = apply_local_euler_rotation(              # noqa: F821
            local_axis, [np.radians(tilt['deg'])], order=_lbl)

    link_local = solve_axis.T @ link # vector into the local frame
    link_local = link_local / _nrm(link_local)
    Px, Py, Pz = link_local[0], link_local[1], link_local[2]

    if kind == "1dof":
        axis_tok, link_tok = value           # e.g. ("y", "mx")
        theta1_rad = _solve_1dof_ik(axis_tok, link_tok, link_local)
        if bproj is not None:                                 # bproj: same rule for 1DoF θ
            theta1_rad = bproj_theta(theta1_rad, bproj['store'].setdefault(bproj['key'], {}), bproj['lim'])
        _th_child = theta1_rad
        if branch is not None:                                 # clamped-angle propagation: 1DoF child frame also uses the clamped angle
            _th_child = arm_branch_prop(theta1_rad, np.degrees(theta1_rad), branch['cols'][0], branch['arr'])
        child_axis, _ = apply_local_euler_rotation(
            local_axis, [_th_child], order=axis_tok)
        return (np.degrees(theta1_rad), None,
                child_axis, child_axis)

    pri_theta1, pri_theta2, _sg = _solve_pair_branch(ik_entry, joint_type, Px, Py, Pz, branch_main, kind,
                                                     rest_pair, sing_state, tilt)
    if pole is not None:                                     # shoulder pole continuity: equivalent-branch candidate -> select -> blend, before bproj
        _a1, _a2, _asg = _solve_pair_branch(ik_entry, joint_type, Px, Py, Pz, not branch_main, kind,
                                            rest_pair, pole['alt_sing'], tilt)
        _nx = pole.get('next'); _nl = pole.get('next_link')        # whole-arm feasibility: shoulder window + elbow lookahead
        _pc = pole['cfg']; _b1 = pole.get('bproj_on', True)
        _af = None                                               # arm_return: whole-arm feasibility in pair mode, lazily evaluated callable
        if _pc.branch:                                           # with branch off, feasibility is unused (select_pole_pair) -> skip lookahead
            if getattr(_pc, 'feas', 'arm') == 'pair':             # pair: branch test uses only shoulder-pair θ1/θ2 limits; lookahead only inside the arm_return callable
                _f0 = arm_feasible(pri_theta1, pri_theta2, pole['lims'], local_axis, solve_axis, order_type, tilt, None, None, bproj_on=_b1)
                _f1 = arm_feasible(_a1, _a2, pole['lims'], local_axis, solve_axis, order_type, tilt, None, None, bproj_on=_b1)
                if getattr(_pc, 'arm_return', False):             # arm_return; off -> no callable (bit-identical to pair mode without it)
                    def _af(_p1=pri_theta1, _p2=pri_theta2, _q1=_a1, _q2=_a2):
                        return (arm_feasible(_p1, _p2, pole['lims'], local_axis, solve_axis, order_type, tilt, _nx, _nl, bproj_on=_b1),
                                arm_feasible(_q1, _q2, pole['lims'], local_axis, solve_axis, order_type, tilt, _nx, _nl, bproj_on=_b1))
            else:
                _f0 = arm_feasible(pri_theta1, pri_theta2, pole['lims'], local_axis, solve_axis, order_type, tilt, _nx, _nl, bproj_on=_b1)
                _f1 = arm_feasible(_a1, _a2, pole['lims'], local_axis, solve_axis, order_type, tilt, _nx, _nl, bproj_on=_b1)
        else:
            _f0 = _f1 = True
        _psi = pole_angle_deg(pole['entry'], Px, Py, Pz) if _pc.hi > 0.0 else 0.0   # ψ is used only by the blend (hi > 0)
        pri_theta1, pri_theta2, _sg = select_pole_pair((pri_theta1, pri_theta2, _sg), (_a1, _a2, _asg), _f0, _f1,
                                                       _psi, pole['state'], _pc, arm_feas=_af)
    if bproj is not None:                                    # bproj: limit-based seam, θ2 unchanged
        pri_theta1 = bproj_theta(pri_theta1, bproj['store'].setdefault(bproj['key'], {}), bproj['lim'], sing=_sg)

    parent_theta = [pri_theta1, pri_theta2]
    if limits is not None:                                   # angle limit clamp (only when limits are passed)
        for i in range(min(len(parent_theta), len(limits))):
            lim = limits[i]
            if lim is None:
                continue
            low, high, dr = lim
            deg = np.degrees(parent_theta[i])
            m   = -deg if dr == 'm' else deg
            m = ((m + 180.0) % 360.0) - 180.0
            m   = min(max(m, low), high)
            parent_theta[i] = np.radians(-m if dr == 'm' else m)

    # bproj on: returned θ1 is not wrapped; the in-window representation chosen by bproj (may exceed 180) or the held limit end goes to safety as is.
    # bproj off: standard wrap (bit-identical, e.g. with rest_offset). θ2 is always wrapped.
    _q1 = np.degrees(pri_theta1) if bproj is not None else np.degrees(wrap_to_pi(pri_theta1))
    if branch is not None:                                   # clamped-angle propagation: child frame = clamped angle (original angle when inside limits)
        _cols, _arr = branch['cols'], branch['arr']
        _q = (_q1, np.degrees(wrap_to_pi(pri_theta2)))      # angle before limits clamp (same representation as the returned angle)
        for i in range(2):
            parent_theta[i] = arm_branch_prop(parent_theta[i], _q[i], _cols[i], _arr)

    child_second_local_axis, child_first_local_axis = _pair_child_axis(local_axis, solve_axis, order_type, tilt,
                                                                       parent_theta[0], parent_theta[1])
    return (_q1, np.degrees(wrap_to_pi(pri_theta2)),
            child_second_local_axis, child_first_local_axis)


def _pair_child_axis(local_axis, solve_axis, order_type, tilt, t1, t2):
    """Child frame of a 2DoF pair -> (child_second, child_first); same formula as in estimate_joint_motor_degree (bit-identical).
    t1, t2 = angles for the child frame (rad, after tilt offset). If tilt theta_idx is 2: URDF = L·R(e2,t)·R(e1,θ1)·R(e2,θ2), so
    angles before the gap in the tilt frame (solve_axis); otherwise (theta_idx 1: R(e1,t)·R(e1,θ1) commute, so the standard formula is exact) [θ1, θ2] in local_axis.
    arm_feasible's elbow lookahead uses this function to build the child frame of a candidate branch."""
    if tilt is not None and int(tilt['theta_idx']) == 2:
        _gap = np.radians(tilt['deg'])
        child_first_local_axis, child_second_local_axis, _, _ = apply_local_euler_rotation(
            solve_axis, [t1, t2 - _gap], order=order_type)
    else:
        child_first_local_axis, child_second_local_axis, _, _ = apply_local_euler_rotation(
            local_axis, [t1, t2], order=order_type)
    return child_second_local_axis, child_first_local_axis

def _arm_prop_on(arm_cfg):
    """Clamped-angle propagation toggle. Defaults to off for an arm_cfg that did not go through build_step2_ctx."""
    return bool(getattr(arm_cfg, 'arm_clamp_propagate', False))


def build_pole_cfg(robot_c):
    """retarget.arm_pole -> SimpleNamespace(branch, tau[rad], lo[deg], hi[deg], feas, zone[deg]).
    zone = zone_margin_deg: margin m of the shoulder-line zone rule; if |θ1_cfg| < 90 − m, force the config branch (entry and return).
    Negative (default −1.0 when the key is missing) = zone rule off. The shipped yaml files use 10.0.
    arm_return: enables the symmetric rule (when both pairs are feasible and only one branch is whole-arm feasible, take that branch). Missing key = False.
    No-op with feasibility 'arm'.
    feas = feasibility ('arm' default | 'pair'): scope of branch feasibility; arm = whole arm (shoulder window + elbow lookahead), pair = shoulder-pair θ1/θ2 limits only
    (roll limit contact is excluded from the branch test). Other values -> ValueError.
    None = feature fully off (shoulder_branch false and cone_hi_deg ≤ 0) -> bit-identical path (rec.pole None).
    cone_hi_deg 0 disables the blend regardless of cone_lo_deg. Negative or 0 < hi < lo -> ValueError; track_hand_twist true -> NotImplementedError.
    Defaults for missing keys = hw mode values: shoulder_branch false, cone_lo_deg 4, cone_hi_deg 0 (default off -> None);
    the free control file turns shoulder_branch on (in hw mode, feasibility toggling at limit boundaries increases flips)."""
    d = getattr(robot_c, 'arm_pole', None) or {}
    branch = bool(d.get('shoulder_branch', False))
    tau = float(d.get('branch_hysteresis_deg', 30.0))
    lo = float(d.get('cone_lo_deg', 4.0)); hi = float(d.get('cone_hi_deg', 0.0))
    feas = d.get('feasibility', 'arm')
    zone = float(d.get('zone_margin_deg', -1.0))
    arm_return = bool(d.get('arm_return', False))
    if feas not in ('arm', 'pair'):
        raise ValueError(f"retarget.arm_pole.feasibility: must be 'arm' or 'pair' ({feas!r})")
    if d.get('track_hand_twist', False):
        raise NotImplementedError("retarget.arm_pole.track_hand_twist: not implemented (placeholder); set it to false")
    if tau < 0.0 or lo < 0.0 or hi < 0.0:
        raise ValueError(f"retarget.arm_pole: branch_hysteresis_deg/cone_lo_deg/cone_hi_deg  must be non-negative ({tau}, {lo}, {hi})")
    if 0.0 < hi < lo:
        raise ValueError(f"retarget.arm_pole: 0 < cone_hi_deg({hi}) < cone_lo_deg({lo}) — need hi ≥ lo or hi = 0 (blend off)")
    if not branch and hi <= 0.0:
        return None
    return SimpleNamespace(branch=branch, tau=_mh.radians(tau), lo=lo, hi=hi, feas=feas, zone=zone, arm_return=arm_return)


def _wrap_pi(a):
    """[−π, π) wrap (exactly π maps to −π); same formula as bproj_theta (python float). Callers use it only for magnitudes and interpolation."""
    return (a + _mh.pi) % (2 * _mh.pi) - _mh.pi


def pole_limits(cols, arr):
    """theta_arr columns -> IK-space limit tuples (lo_deg, hi_deg), one per column. Same formula as the wrist limit conversion in point2robot.build_step2_ctx and bproj_limit
    (a = s·(lo+off), b = s·(hi+off) -> (min, max)). Column out of range, arr None or non-finite -> (−inf, inf)."""
    out = []
    for c in cols:
        if arr is None or not (0 <= c < len(arr.lo)):
            out.append((-_mh.inf, _mh.inf)); continue
        lo, hi = float(arr.lo[c]), float(arr.hi[c])
        if not (_mh.isfinite(lo) and _mh.isfinite(hi)):
            out.append((-_mh.inf, _mh.inf)); continue
        s, off = float(arr.sign[c]), float(arr.offset[c])
        a = s * (lo + off); b = s * (hi + off)
        out.append((min(a, b), max(a, b)))
    return tuple(out)


def in_limit_window(deg, lo, hi):
    """True if some 360° equivalent of θ (deg) lies in [lo, hi] (width ≥ 360 or unlimited -> always). step2_batch._in_window_b uses the same formula."""
    if not (_mh.isfinite(lo) and _mh.isfinite(hi)) or hi - lo >= 360.0:
        return True
    return lo + ((deg - lo) % 360.0) <= hi


def in_limit_interval(deg, lo, hi):
    """True if θ (deg, in its output representation, i.e. wrapped) lies in [lo, hi] (unlimited -> always). Used for the θ2/θ4 tests in arm_feasible:
    the pipeline outputs θ2/θ4 via wrap_to_pi (bproj window representation applies only to θ1/θ3) and the safety clamp acts on that value, so 360° equivalents must not be accepted
    (e.g. with a θ2 window (−194.8, 21.8), 175.3° is 'inside' as −184.7° but the clamp sends it to 21.8). step2_batch._in_interval_b uses the same formula."""
    if not (_mh.isfinite(lo) and _mh.isfinite(hi)):
        return True
    return lo <= deg <= hi


def pole_angle_deg(entry, Px, Py, Pz):
    """Pole angle ψ (deg) = angle between the link and the first rotation axis α = asin(hypot(both θ1 atan2 arguments)) (link_local is a unit vector -> hypot = r = sin ψ, independent of branch and tilt;
    equals npp (norm without the first-axis component) of the rest_pair singularity test). ψ -> 0 at both poles (±α)."""
    y, x = _theta1_args(entry, Px, Py, Pz)
    return _mh.degrees(_mh.asin(min(1.0, _mh.hypot(y, x))))


def select_pole_pair(cand0, cand1, feas0, feas1, psi_deg, state, cfg, arm_feas=None):
    """Shoulder-pair branch selection + pole blend. cand = (θ1, θ2, sing) rad; 0 = config branch, 1 = equivalent branch.
    feas0/feas1 = **whole-arm** feasibility of that branch (arm_feasible: shoulder θ1/θ2 window ∧ elbow SP2 reach ∧ elbow θ3/θ4 window, via child-frame lookahead).
    With cfg.feas 'pair' the caller passes only shoulder-pair θ1 window ∧ θ2 interval (roll, elbow and reach excluded); the rule here is the same.
    state (caller-owned, updated in place) {'cur': 0|1, 'prev_form': formula θ1 of the previously selected branch, 'prev_out': previous final output θ1}; empty dict = first frame.
    Branch selection (cfg.branch), every frame:
      - only one feasible -> that branch (forced switch allowed regardless of previous state);
      - both feasible -> continuity hysteresis: if prev_form exists, d_cur = |wrap(θ1_cur − prev_form)|, d_alt likewise; switch only when d_cur > d_alt + τ
        (comparing formula solutions -> only on pole crossings (π jumps); no prev_form = first frame -> keep cur);
      - neither feasible -> cur = 0 (config branch, same as with the feature off).
    Because feasibility includes the elbow roll/bend windows and SP2 reach, forced switches are safe: on robots whose config-branch rest is flipped,
    switching to the opposite branch when its roll would leave the window is infeasible, so the arm stays. Per frame, if the config branch is feasible
    the pose equals the off pose; if only the opposite branch is feasible it is better than off; if neither, it is the same branch as off.
    Blend (cfg.hi > 0, prev_out present): w = 1 (ψ ≥ hi) / 0 (ψ ≤ lo) / (ψ−lo)/(hi−lo); if w < 1, θ1 = prev_out + w·wrap(θ1 − prev_out)
    (rad version of joint_ik._pw_blend_deg; w = 0 -> hold). θ2 and sing are the selected branch values. Returns (θ1, θ2, sing).
    With cfg.branch False and cfg.hi ≤ 0, returns cand0 unchanged (bit-identical). step2_batch._select_pole_b gives the same result in frame order.
    Zone rule (cfg.zone ≥ 0): if feas0 and |wrap(θ1_cfg)| < 90 − zone (deg), the arm is 'below the shoulder line' -> cur = 0
    (config branch forced on entry and return; the opposite branch is used only in the upper hemisphere; checked before the rules above). cfg.zone < 0 (default −1) -> off.
    arm_feas (arm_return, symmetric): None or a lazily evaluated callable () -> (arm0, arm1) (whole-arm feasibility of both branches, including arm_feasible lookahead).
    Called only on frames where both pairs are feasible and not below (regardless of cur) and on forced-switch frames; if only one branch is whole-arm feasible, take it (entry and return, no hysteresis);
    if both or neither, use hysteresis. On forced-switch frames (config pair infeasible, opposite pair feasible), if arm_feas is given it is called once
    and the switch happens only when the opposite branch is whole-arm feasible; otherwise stay on the config branch (off pose; avoids a switch that roll clamping would make worse than off). The caller passes it only when feas 'pair' ∧ cfg.arm_return ∧ cfg.branch ('arm' already includes it -> no-op).
    With zone < 0 and arm_feas None (arm_return false), results are bit-identical to the rule without these two options."""
    cands = (cand0, cand1)
    cur = state.get('cur', 0)
    if cfg.branch:
        zone = getattr(cfg, 'zone', -1.0)
        below = zone >= 0.0 and feas0 and abs(_wrap_pi(cand0[0])) < _mh.radians(90.0 - zone)   # below the shoulder line (only when the config pair is feasible)
        if below:                                         # zone rule: config branch forced on entry and return
            cur = 0
        elif feas0 != feas1:                              # only one feasible -> that branch (forced switch allowed)
            if feas1 and arm_feas is not None:            # forced switch to the opposite branch only if it is whole-arm feasible
                cur = 1 if bool(arm_feas()[1]) else 0     # infeasible -> config branch (= off pose)
            else:
                cur = 0 if feas0 else 1
        elif feas0:                                       # both feasible -> arm_return rule or continuity hysteresis
            pf = state.get('prev_form')
            e = _e_pick(arm_feas) if arm_feas is not None else None
            if e is not None:                             # symmetric rule: only one branch whole-arm feasible -> that branch (regardless of cur, entry and return)
                cur = e
            elif pf is not None:
                alt = 1 - cur
                d_cur = abs(_wrap_pi(cands[cur][0] - pf)); d_alt = abs(_wrap_pi(cands[alt][0] - pf))
                if d_cur > d_alt + cfg.tau:
                    cur = alt
        else:                                             # neither feasible -> config branch (same as off)
            cur = 0
    t1, t2, sg = cands[cur]
    form = t1
    if cfg.hi > 0.0:
        po = state.get('prev_out')
        if po is not None:
            if psi_deg >= cfg.hi:
                w = 1.0
            elif psi_deg <= cfg.lo:
                w = 0.0
            else:
                w = (psi_deg - cfg.lo) / (cfg.hi - cfg.lo)
            if w < 1.0:
                t1 = po + w * _wrap_pi(t1 - po)
    state['cur'] = cur; state['prev_form'] = form; state['prev_out'] = t1
    return t1, t2, sg


def _e_pick(arm_feas):
    """arm_return rule (symmetric): arm_feas() = (arm0, arm1) -> the branch (0|1) if only one is whole-arm feasible; both or neither -> None (hysteresis)."""
    a0, a1 = arm_feas()
    a0 = bool(a0); a1 = bool(a1)
    return None if a0 == a1 else (0 if a0 else 1)


def pole_next_static(jt_str, ik_entry, tilt, rest_pair, ops, arr, bproj_on=True):
    """Static part of the lookahead for the next pos joint after the shoulder pair (elbow pair); computed once at load.
    -> {'jt': joint_type (without solution suffix), 'entry': ik_formula (None -> string fallback in _solve_pair_branch), 'order', 'branch_main', 'kind',
       'tilt', 'rest_pair', 'lims': pole_limits (θ3/θ4 columns), 'rho_info': (i1, ρ) or None (no rest_pair)}.
    ρ uses the same formula as ik.sp2.sp2_pair (rperp = r, rperp[i2] = 0, c2 = e_i2 × rperp, ρ = hypot(rperp[i1], c2[i1])).
    'bproj_on' = whether bproj is on for the elbow joint (on -> θ3 window test (360° equivalents), off -> interval test on the wrapped value; without bproj the output θ3 is wrapped).
    1DoF, ops not two columns, or unparsable -> None (elbow term = true)."""
    if ops is None or len(ops) != 2:
        return None
    try:
        joint_type, order_type, branch_main, kind, _ = _parse_jt(jt_str)
    except (ValueError, KeyError, AttributeError):
        return None
    if kind == '1dof':
        return None
    rho_info = None
    if rest_pair is not None:
        i1, _s1, i2, _s2, r = rest_pair
        rperp = [r[0], r[1], r[2]]; rperp[i2] = 0.0
        c2 = _cross_e(i2, rperp)
        rho_info = (i1, _mh.hypot(rperp[i1], c2[i1]))
    return {'jt': joint_type, 'entry': ik_entry, 'order': order_type, 'branch_main': branch_main, 'kind': kind,
            'tilt': tilt, 'rest_pair': rest_pair, 'lims': pole_limits([c for (_, _, c) in ops], arr), 'rho_info': rho_info,
            'bproj_on': bool(bproj_on)}


def arm_feasible(theta1, theta2, lims, local_axis, solve_axis, order_type, tilt, pole_next, next_link, bproj_on=True):
    """Whole-arm feasibility of a candidate branch (θ1, θ2) (rad, after tilt offset, as returned by _solve_pair_branch):
    win(θ1) ∧ ivl(θ2) ∧ reach ∧ win(θ3) ∧ ivl(θ4); win = in_limit_window(deg(wrap(θ)), lims) (360° equivalents; bproj outputs θ1/θ3 in window representation),
    ivl = in_limit_interval(deg(wrap_to_pi(θ)), lims) (interval on the output representation; θ2/θ4 are clamped as wrapped values).
    Elbow term: build the child frame of that branch with the same formula as estimate_joint_motor_degree (_pair_child_axis, tilt rule), ignoring clamped-angle propagation
    (arm_branch, default off); solve frame from the elbow tilt, ll = solveᵀ·next_link normalized; with rest_pair, reach = |ll[i1]| ≤ ρ
    (ρ < 1e-12 -> true), (θ3, θ4) = _solve_pair_branch(…, sing_state None, no singularity state). Windows are the two elbow ops columns.
    pole_next None (1DoF, no elbow) or next_link None -> shoulder window only. If the shoulder window is false, the lookahead is skipped (short circuit).
    If bproj_on (shoulder) / pole_next['bproj_on'] (elbow) is false, θ1 / θ3 also use ivl (interval on the wrapped value); without bproj the output is wrapped and has no window representation."""
    (_l1, _l2) = lims
    _w1 = in_limit_window if bproj_on else in_limit_interval
    if not (_w1(_mh.degrees(_wrap_pi(theta1)), *_l1) and in_limit_interval(np.degrees(wrap_to_pi(theta2)), *_l2)):
        return False
    if pole_next is None or next_link is None:
        return True
    nx = pole_next
    child, _ = _pair_child_axis(local_axis, solve_axis, order_type, tilt, theta1, theta2)
    sa = child
    if nx['tilt'] is not None:                                       # elbow tilt solve frame (same formula as the top of estimate_joint_motor_degree)
        _axes, _signs = _parse_signed_order(nx['order'])
        _ti = int(nx['tilt']['theta_idx']) - 1
        _lbl = ('m' if _signs[_ti] < 0 else '') + _axes[_ti]
        sa, _ = apply_local_euler_rotation(child, [np.radians(nx['tilt']['deg'])], order=_lbl)
    ll = sa.T @ next_link
    ll = ll / _nrm(ll)
    if nx['rho_info'] is not None:
        _i1, _rho = nx['rho_info']
        if _rho >= 1e-12 and abs(ll[_i1]) > _rho:
            return False
    t3, t4, _ = _solve_pair_branch(nx['entry'], nx['jt'], ll[0], ll[1], ll[2], nx['branch_main'], nx['kind'],
                                   nx['rest_pair'], None, nx['tilt'])
    (_l3, _l4) = nx['lims']
    _w3 = in_limit_window if nx.get('bproj_on', True) else in_limit_interval
    return bool(_w3(_mh.degrees(_wrap_pi(t3)), *_l3) and in_limit_interval(np.degrees(wrap_to_pi(t4)), *_l4))


def pole_static(cfg, jt_key, jt_str, ops, ik_entry, arr, nxt=None, bproj_on=True):
    """For a shoulder pair (jt_key R_/L_shoulder, 2DoF, 2 joint_ops columns) with cfg (arm_cfg.arm_pole), the static part of the pole argument of estimate_joint_motor_degree
    {'cfg', 'lims': pole_limits (θ1/θ2 columns), 'entry': ik_formula or generate_ik_entry(case name), 'next': nxt}; computed once at load (build_chain_plan).
    nxt = pole_next_static (next pos joint = elbow pair) or None (shoulder window only, no elbow term). The caller attaches 'next_link' (elbow link vector) every frame.
    'bproj_on' = whether bproj is on for the shoulder joint (θ1 test in arm_feasible: on -> window, off -> interval on the wrapped value).
    Anything else (elbow, 1DoF, neck, wrist, cfg None) -> None (default path)."""
    if cfg is None or jt_key not in ('R_shoulder', 'L_shoulder') or ops is None or len(ops) != 2:
        return None
    kind, value = _parse_joint_type(jt_str)
    if kind != '2dof':
        return None
    entry = ik_entry if ik_entry is not None else generate_ik_entry(value)
    return {'cfg': cfg, 'lims': pole_limits([c for (_, _, c) in ops], arr), 'entry': entry, 'next': nxt,
            'bproj_on': bool(bproj_on)}


def build_chain_plan(arm_cfg):
    """Does once the constant work that compute_arm_head_thetas used to do every frame (getattr, dict lookups, joint_type parsing, bproj dict, hand-axis arrays).
    Links are skipped under the same condition (jt_str/from/to is None) as the continue in the original loop. Call it **after** build_step2_ctx has
    filled wrist_specs and joint_ops. rec.pole = pole_static(arm_cfg.arm_pole, …) (static part of shoulder pole continuity; None when off or not a shoulder)."""
    pole_cfg = getattr(arm_cfg, 'arm_pole', None)
    ik_formulas = getattr(arm_cfg, 'ik_formula', {}) or {}
    arm_chain_cfg = getattr(arm_cfg, 'arm_chain_config', {}) or {}
    joint_tilts = getattr(arm_cfg, 'joint_tilt', {}) or {}
    ji_dict = arm_cfg.joint_index
    wrist_specs = getattr(arm_cfg, 'wrist_specs', {}) or {}
    joint_ops = getattr(arm_cfg, 'joint_ops', {}) or {}
    rest_pairs = getattr(arm_cfg, 'arm_rest_pair', {}) or {}            # filled by build_step2_ctx
    huh = getattr(arm_cfg, 'human_hand_axes', {}) or {}
    bproj_on = bool(getattr(arm_cfg, 'boundary_proj_enable', True))
    arr = getattr(arm_cfg, 'theta_arr', None)
    plan = {}
    for group_name, chain_cfg in arm_chain_cfg.items():
        side = _group_side(chain_cfg["chain"])
        spec = wrist_specs.get(side) if side else None
        links = []
        for link_def in chain_cfg["chain"]:
            jt_key = link_def["jt_key"]
            jt_str = arm_cfg.joint_type.get(jt_key)
            from_idx = ji_dict.get(link_def["from"]); to_idx = ji_dict.get(link_def["to"])
            if jt_str is None or from_idx is None or to_idx is None:
                continue
            kind = 'neck' if jt_key == 'neck' else ('wrist' if jt_key in ('R_wrist', 'L_wrist') else 'pos')
            try:
                parsed = _parse_jt(jt_str)
            except (ValueError, KeyError, AttributeError):   # formats that do not use position IK (neck etc.) -> parsed at call time as before (same exception)
                parsed = None
            ops = joint_ops.get(jt_key)
            bp = ({'key': jt_key, 'lim': bproj_limit(ops[0][2] if ops else None, arr)}   # bproj: once at load
                  if (bproj_on and kind == 'pos') else None)                   # position joints only (neck/wrist do not use bproj; same condition as the step2_batch plan)
            ab_cols = (tuple(c for (_, _, c) in ops) if (side is not None and kind == 'pos' and ops is not None)
                       else None)                                      # clamped-angle propagation: theta_arr columns of the arm-group position joints
            links.append(SimpleNamespace(jt_key=jt_key, jt_str=jt_str, kind=kind, from_idx=from_idx, to_idx=to_idx,
                                         ik_entry=ik_formulas.get(jt_key), tilt=joint_tilts.get(jt_key),
                                         parsed=parsed, bproj=bp, ops=ops,
                                         rest_pair=rest_pairs.get(jt_key), ab_cols=ab_cols,
                                         pole=(pole_static(pole_cfg, jt_key, jt_str, ops, ik_formulas.get(jt_key), arr,
                                                           bproj_on=bp is not None)
                                               if kind == 'pos' else None),
                                         next_from_idx=None, next_to_idx=None))
        for k, rec in enumerate(links):                                  # shoulder pole: lookahead to the next pos joint (elbow pair)
            if rec.pole is None:
                continue
            nrec = next((r for r in links[k + 1:] if r.kind == 'pos'), None)
            nxt = (pole_next_static(nrec.jt_str, nrec.ik_entry, nrec.tilt, nrec.rest_pair, nrec.ops, arr,
                                    bproj_on=nrec.bproj is not None)
                   if nrec is not None else None)
            rec.pole = pole_static(pole_cfg, rec.jt_key, rec.jt_str, rec.ops, rec.ik_entry, arr, nxt=nxt,
                                   bproj_on=rec.bproj is not None)
            if nxt is not None:
                rec.next_from_idx = nrec.from_idx; rec.next_to_idx = nrec.to_idx
        hand_f = hand_p = None
        if spec is not None:
            hand_f = np.asarray(huh[side]['fingertip'], float); hand_p = np.asarray(huh[side]['palm'], float)
        plan[group_name] = SimpleNamespace(init_spine=(chain_cfg.get("initial_axis", "spine") == "spine"), side=side,
                                           spec=spec, links=links, hand_f=hand_f, hand_p=hand_p,
                                           tilt_M=(getattr(arm_cfg, 'arm_tilt_M', None) or {}).get(side) if side else None)
    return plan


def compute_arm_head_thetas(i, all_robot_points, arm_cfg, spine_local, human_EE_ori, *, bproj_store,
                            prev_wrist=None, spine_clamped=None, ik_state=None, pole_state=None):
    """Compute the arm/neck group thetas in arm_chain_config order (arguments as in _compute_arm_head_thetas_legacy).
    Uses the plan path when arm_cfg.chain_plan (build_step2_ctx) exists, else the legacy path; both give bit-identical results."""
    plan = getattr(arm_cfg, 'chain_plan', None)
    if plan is None:
        return _compute_arm_head_thetas_legacy(i, all_robot_points, arm_cfg, spine_local, human_EE_ori,
                                               bproj_store=bproj_store, prev_wrist=prev_wrist,
                                               spine_clamped=spine_clamped, ik_state=ik_state, pole_state=pole_state)
    human_head_ori = human_EE_ori['head']
    arr = arm_cfg.theta_arr
    w_f, w_p = arm_cfg.wrist_w
    hyst = arm_cfg.wrist_hyst_deg
    tau = arm_cfg.wrist_tau
    cont = arm_cfg.wrist_cont_deg
    tau_jump = arm_cfg.wrist_tau_jump
    tau_u = getattr(arm_cfg, 'wrist_tau_unreach', None)                # selection window for unreachable frames (wrist.unreachable_hysteresis_deg; None -> previous behavior)
    S_c = spine_local if spine_clamped is None else spine_clamped
    ab_pr = _arm_prop_on(arm_cfg)                                       # clamped-angle propagation toggle; off -> branch=None (default)

    result = {}
    for group_name, gp in plan.items():
        local_axis = spine_local if gp.init_spine else np.eye(3)
        M = gp.tilt_M
        if M is not None:                                               # arm_tilt: right-multiply the arm start frame
            local_axis = local_axis @ M
        group_thetas = []
        spec = gp.spec
        v_f = v_p = None
        if spec is not None:                                            # initialize the wrist target (forearm frame)
            R_h = human_EE_ori['l_hand' if gp.side == 'L' else 'r_hand'][i]
            wf = R_h @ gp.hand_f
            wp = R_h @ gp.hand_p
            if gp.init_spine:
                wf = S_c.T @ wf; wp = S_c.T @ wp
            if M is not None:                                           # start frame (S_c·M)ᵀ = Mᵀ·S_cᵀ
                wf = M.T @ wf; wp = M.T @ wp
            v_f = (float(wf[0]), float(wf[1]), float(wf[2])); v_p = (float(wp[0]), float(wp[1]), float(wp[2]))

        for rec in gp.links:
            if rec.kind == 'neck' and human_head_ori is not None and spine_local is not None:
                group_thetas.extend(compute_neck_thetas(human_head_ori[i], rec.jt_str, R_parent=spine_local))
                continue
            if rec.kind == 'wrist':
                if spec is None:
                    raise ValueError(f"{rec.jt_key}: no wrist spec; arm_cfg must go through build_step2_ctx")
                q_prev = prev_wrist.get(gp.side) if prev_wrist is not None else None
                q = solve_wrist(spec, v_f, v_p, q_prev, w_f, w_p, hyst, tau=tau, d_cont=cont, tau_jump=tau_jump,
                                tau_unreach=tau_u)
                if prev_wrist is not None:
                    prev_wrist[gp.side] = q
                group_thetas.extend(q)
                continue

            link = all_robot_points[i, rec.to_idx, :] - all_robot_points[i, rec.from_idx, :]
            sst = ik_state.setdefault(rec.jt_key, {}) if ik_state is not None else None
            brn = ({'cols': rec.ab_cols, 'arr': arr} if ab_pr and rec.ab_cols is not None else None)
            pl = ({**rec.pole, 'state': pole_state.setdefault(rec.jt_key, {}),
                   'alt_sing': ik_state.setdefault(rec.jt_key + '#alt', {}) if ik_state is not None else None,   # None = no singularity rule (same as config branch)
                   'next_link': (all_robot_points[i, rec.next_to_idx, :] - all_robot_points[i, rec.next_from_idx, :]
                                 if getattr(rec, 'next_from_idx', None) is not None else None)}
                  if (pole_state is not None and getattr(rec, 'pole', None) is not None) else None)   # copied per call
            if bproj_store is not None and rec.bproj is not None:
                bp = {**rec.bproj, 'store': bproj_store}                    # copied per call; ctx never references caller state
                th1, th2, local_axis, _ = estimate_joint_motor_degree(
                    link, local_axis, rec.jt_str, ik_entry=rec.ik_entry, tilt=rec.tilt, bproj=bp, parsed=rec.parsed,
                    sing_state=sst, rest_pair=rec.rest_pair, branch=brn, pole=pl)
            else:
                th1, th2, local_axis, _ = estimate_joint_motor_degree(
                    link, local_axis, rec.jt_str, ik_entry=rec.ik_entry, tilt=rec.tilt, bproj=None, parsed=rec.parsed,
                    sing_state=sst, rest_pair=rec.rest_pair, branch=brn, pole=pl)
            group_thetas.append(th1)
            if th2 is not None:
                group_thetas.append(th2)
            if spec is not None:                                        # propagate the clamp-aware target: inverse rotation of parent joints
                ths = (th1,) if th2 is None else (th1, th2)
                ops = rec.ops if rec.ops is not None else arm_cfg.joint_ops[rec.jt_key]   # missing -> same KeyError as the legacy path
                for (ax, sg, col), q_raw in zip(ops, ths):
                    a = -sg * _mh.radians(clamp_ik(q_raw, col, arr))
                    v_f = rotate_any(ax, a, v_f); v_p = rotate_any(ax, a, v_p)

        result[group_name] = group_thetas
    return result


def _compute_arm_head_thetas_legacy(i, all_robot_points, arm_cfg, spine_local, human_EE_ori, *, bproj_store,
                                    prev_wrist=None, spine_clamped=None, ik_state=None, pole_state=None):
    """For an arm_cfg without chain_plan (verifier, standalone calls); bit-identical to the plan path.
    Computes the arm/neck group thetas in arm_chain_config order.
    bproj_store : required keyword (boundary-projection unwrap history, caller-owned dict).
    prev_wrist  : {side: [q…]} previous wrist hysteresis solution (caller-owned, updated here). None -> no q_prev and nothing stored.
                  With None (no state), every call has no q_prev -> no jump branch (continuity rule only).
    spine_clamped: clamp-aware waist frame S_c (3,3); used only to move the wrist target into the forearm frame.
                  None -> spine_local (for 0DoF/Pos_* spine_local is already clamp-aware).
                  step2_frame also passes S_c as spine_local for 5DoF (arm/neck parent = clamp-aware chest), so both arguments hold the same value.
    ik_state    : {jt_key: {'theta1': …}} singularity rule state (caller-owned, same lifetime as bproj_store). None -> no rule (verifier, standalone calls).
                  With shoulder pole continuity on, a separate equivalent-branch state jt_key + '#alt' is also stored here.
    pole_state  : {jt_key: {'cur','prev_form','prev_out'}} shoulder pole continuity state (caller-owned).
                  None -> no rule (same convention as ik_state). With arm_cfg.arm_pole None (off) no state is created.
    Wrist (R_wrist/L_wrist): wrist_ik.solve_wrist instead of position IK; the target t = L_cᵀ R_h f_h/p_h is propagated as a vector:
      group start v = S_cᵀ(R_h f_h), and for each parent joint v ← R_a(−s·q_c) v with the clamped IK angle. ee_ori is not filled here."""
    ik_formulas   = getattr(arm_cfg, 'ik_formula', {}) or {}
    arm_chain_cfg = getattr(arm_cfg, 'arm_chain_config', {}) or {}
    joint_tilts   = getattr(arm_cfg, 'joint_tilt', {}) or {}
    ji_dict       = arm_cfg.joint_index
    human_head_ori = human_EE_ori['head']
    wrist_specs = getattr(arm_cfg, 'wrist_specs', {}) or {}
    joint_ops   = getattr(arm_cfg, 'joint_ops', {}) or {}
    arr         = getattr(arm_cfg, 'theta_arr', None)
    huh         = getattr(arm_cfg, 'human_hand_axes', {}) or {}
    w_f, w_p    = getattr(arm_cfg, 'wrist_w', (1.0, 0.5))
    hyst        = getattr(arm_cfg, 'wrist_hyst_deg', 5.0)
    cont        = getattr(arm_cfg, 'wrist_cont_deg', 45.0)
    tau_jump    = getattr(arm_cfg, 'wrist_tau_jump', None)
    if tau_jump is None:                                   # arm_cfg that did not go through build_step2_ctx -> config default (2.5°)
        tau_jump = hysteresis_tau(w_f, w_p, getattr(arm_cfg, 'wrist_jump_deg', 2.5))
    S_c = spine_local if spine_clamped is None else spine_clamped
    ab_pr = _arm_prop_on(arm_cfg)                                       # clamped-angle propagation; same rule as the plan path

    result = {}
    for group_name, chain_cfg in arm_chain_cfg.items():
        init_spine   = chain_cfg.get("initial_axis", "spine") == "spine"
        local_axis   = spine_local if init_spine else np.eye(3)
        group_thetas = []
        side = _group_side(chain_cfg["chain"])
        M = (getattr(arm_cfg, 'arm_tilt_M', None) or {}).get(side) if side else None
        if M is not None:                                               # arm_tilt; same formula as the plan path
            local_axis = local_axis @ M
        spec = wrist_specs.get(side) if side else None
        v_f = v_p = None
        if spec is not None:                                            # initialize the wrist target (forearm frame)
            R_h = human_EE_ori['l_hand' if side == 'L' else 'r_hand'][i]
            wf = R_h @ np.asarray(huh[side]['fingertip'], float)
            wp = R_h @ np.asarray(huh[side]['palm'], float)
            if init_spine:
                wf = S_c.T @ wf; wp = S_c.T @ wp
            if M is not None:
                wf = M.T @ wf; wp = M.T @ wp
            v_f = (float(wf[0]), float(wf[1]), float(wf[2])); v_p = (float(wp[0]), float(wp[1]), float(wp[2]))

        _chain = chain_cfg["chain"]
        for _k, link_def in enumerate(_chain):
            jt_key   = link_def["jt_key"]
            jt_str   = arm_cfg.joint_type.get(jt_key)
            from_idx = ji_dict.get(link_def["from"])
            to_idx   = ji_dict.get(link_def["to"])
            if jt_str is None or from_idx is None or to_idx is None:
                continue
            if jt_key == 'neck' and human_head_ori is not None and spine_local is not None:
                group_thetas.extend(compute_neck_thetas(human_head_ori[i], jt_str, R_parent=spine_local))
                continue
            if jt_key in ('R_wrist', 'L_wrist'):
                if spec is None:
                    raise ValueError(f"{jt_key}: no wrist spec; arm_cfg must go through build_step2_ctx")
                q_prev = prev_wrist.get(side) if prev_wrist is not None else None
                q = solve_wrist(spec, v_f, v_p, q_prev, w_f, w_p, hyst, d_cont=cont, tau_jump=tau_jump,
                                hyst_unreach_deg=getattr(arm_cfg, 'wrist_unreach_hyst_deg', None))
                if prev_wrist is not None:
                    prev_wrist[side] = q
                group_thetas.extend(q)
                continue

            link     = all_robot_points[i, to_idx, :] - all_robot_points[i, from_idx, :]
            ik_entry = ik_formulas.get(jt_key)
            tilt     = joint_tilts.get(jt_key)
            _bp_on = bool(getattr(arm_cfg, 'boundary_proj_enable', True))   # plan's bproj_on and kind == 'pos' (shoulder/elbow are pos)
            _pole_s = pole_static(getattr(arm_cfg, 'arm_pole', None), jt_key, jt_str, joint_ops.get(jt_key), ik_entry, arr,
                                  bproj_on=_bp_on)
            _nlink = None
            if _pole_s is not None:                                      # same lookahead as the plan path: next pos joint (elbow pair)
                _nd = None
                for _ld in _chain[_k + 1:]:
                    _nk = _ld["jt_key"]
                    if (arm_cfg.joint_type.get(_nk) is None or ji_dict.get(_ld["from"]) is None or ji_dict.get(_ld["to"]) is None
                            or _nk in ('neck', 'R_wrist', 'L_wrist')):
                        continue
                    _nd = _ld; break
                _nxt = None
                if _nd is not None:
                    _nk = _nd["jt_key"]
                    _nxt = pole_next_static(arm_cfg.joint_type[_nk], ik_formulas.get(_nk), joint_tilts.get(_nk),
                                            (getattr(arm_cfg, 'arm_rest_pair', {}) or {}).get(_nk), joint_ops.get(_nk), arr,
                                            bproj_on=_bp_on)
                _pole_s = pole_static(getattr(arm_cfg, 'arm_pole', None), jt_key, jt_str, joint_ops.get(jt_key), ik_entry, arr, nxt=_nxt,
                                      bproj_on=_bp_on)
                if _nxt is not None:
                    _nlink = all_robot_points[i, ji_dict[_nd["to"]], :] - all_robot_points[i, ji_dict[_nd["from"]], :]
            pl = ({**_pole_s, 'state': pole_state.setdefault(jt_key, {}),
                   'alt_sing': ik_state.setdefault(jt_key + '#alt', {}) if ik_state is not None else None,
                   'next_link': _nlink}
                  if (pole_state is not None and _pole_s is not None) else None)
            _bproj = None
            if bproj_store is not None and getattr(arm_cfg, 'boundary_proj_enable', True):
                _ops = joint_ops.get(jt_key)                         # bproj: same formula as the plan -> lim bit-identical
                _bproj = {'key': jt_key, 'store': bproj_store,
                          'lim': bproj_limit(_ops[0][2] if _ops else None, arr)}
            sst = ik_state.setdefault(jt_key, {}) if ik_state is not None else None
            brn = ({'cols': tuple(c for (_, _, c) in joint_ops[jt_key]), 'arr': arr}           # clamped-angle propagation: arm-group position joints only
                   if ab_pr and side is not None and joint_ops.get(jt_key) is not None else None)
            th1, th2, local_axis, _ = estimate_joint_motor_degree(
                link, local_axis, jt_str, ik_entry=ik_entry, tilt=tilt, bproj=_bproj,
                sing_state=sst,
                rest_pair=(getattr(arm_cfg, 'arm_rest_pair', {}) or {}).get(jt_key), branch=brn, pole=pl)
            group_thetas.append(th1)
            if th2 is not None:
                group_thetas.append(th2)
            if spec is not None:                                        # propagate the clamp-aware target: inverse rotation of parent joints
                ths = (th1,) if th2 is None else (th1, th2)
                for (ax, sg, col), q_raw in zip(joint_ops[jt_key], ths):
                    a = -sg * _mh.radians(clamp_ik(q_raw, col, arr))
                    v_f = rotate_any(ax, a, v_f); v_p = rotate_any(ax, a, v_p)

        result[group_name] = group_thetas
    return result

def compute_spine_thetas(R_waist_type, joint_type_cfg, robot_points_pelvis, robot_points_spine, 
                         human_chest_ori_frame, pelvis_axis, spine_rot_i=None, waist_rest_link=None, waist_limits=None,
                         waist_ik_entry=None, target_vec=None):
    """target_vec: waist position target d (3,); when given, the 2DoF / Pos / 5DoF branches use it instead of robot_points_spine − robot_points_pelvis
    (waist pivot: Step2 recovers d = R·waist_rest from the Step1 chest orientation). None = standard formula (verifier, standalone calls)."""
    if R_waist_type == '0DoF':
        return [], np.asarray(pelvis_axis, float)
    
    elif R_waist_type in ('2DoF', '2DoF_Ori_Adj'):
        _d = (robot_points_spine - robot_points_pelvis) if target_vec is None else np.asarray(target_vec, float)
        waist_th1, waist_th2, spine, _ = estimate_joint_motor_degree(
            _d,
            pelvis_axis, joint_type_cfg["2D_waist"], ik_entry=waist_ik_entry)
        return [waist_th1, waist_th2], spine
    
    elif R_waist_type == '2DoF_Ori':
        angles, R_partial = decompose_serial(human_chest_ori_frame, joint_type_cfg["2D_waist"], R_parent=pelvis_axis)
        spine = np.asarray(pelvis_axis, float) @ R_partial      # reachable chest orientation (unused axes = 0)
        return angles, spine

    elif R_waist_type in ('3DoF', '3DoF_Pos_Adj'):
        apply_rot = human_chest_ori_frame @ pelvis_axis.T
        rot = R.from_matrix(apply_rot)
        waist_th1, waist_th2, waist_th3 = rot.as_euler(
            joint_type_cfg["3D_waist"], degrees=True)
        spine = human_chest_ori_frame
        return [waist_th1, waist_th2, waist_th3], spine
    
    elif R_waist_type in ('Pos_1DoF', 'Pos_2DoF', 'Pos_3DoF', '1DoF'):
        # Step2 orientation target = final Step1 chest orientation (with cap, clamp and branch applied). Standalone calls (verifier etc.) use the original H.
        _H = np.asarray(spine_rot_i, float) if spine_rot_i is not None else human_chest_ori_frame
        _d = ((np.asarray(robot_points_spine, float) - np.asarray(robot_points_pelvis, float))
              if target_vec is None else np.asarray(target_vec, float))
        return decompose_waist(joint_type_cfg, _d,
                               _H, pelvis_axis, waist_rest_link=waist_rest_link, limits=waist_limits)

    elif R_waist_type == '5DoF':
        _d = (robot_points_spine - robot_points_pelvis) if target_vec is None else np.asarray(target_vec, float)
        waist_th1, waist_th2, first_spine, _ = estimate_joint_motor_degree(
            _d,
            pelvis_axis, joint_type_cfg["2D_waist"], ik_entry=waist_ik_entry)
        apply_rot = first_spine.T @ human_chest_ori_frame          # local residual X: H = tilt · X (URDF chain order R_2D · R_3D)
        rot = R.from_matrix(apply_rot)
        waist_th3, waist_th4, waist_th5 = rot.as_euler(
            joint_type_cfg["3D_waist"], degrees=True)
        spine = human_chest_ori_frame
        return [waist_th1, waist_th2, waist_th3, waist_th4, waist_th5], spine

    else:
        raise ValueError(f"unsupported robot_waist_type: {R_waist_type}")

##########################################[Waist]##########################################
# ─── Pos_2DoF / Pos_3DoF position-first waist solver ───────────────────────────
def _clamp_angles(angles, limits):
    """Motor clamp: apply dir (raw -> motor) -> [low, high] -> undo dir (motor -> raw). limits = [(low, high, dir)...] | None."""
    if not limits:
        return list(angles)
    out = list(angles)
    for i in range(len(out)):
        lim = limits[i] if i < len(limits) else None
        if not lim:
            continue
        low, high, dr = lim
        m = -out[i] if dr == 'm' else out[i]
        m = ((m + 180.0) % 360.0) - 180.0
        m = min(max(m, low), high)
        out[i] = -m if dr == 'm' else m
    return out

_WAIST_POLE_LO, _WAIST_POLE_HI = 0.10, 0.30   # sin thresholds of the polar angle for the waist yaw blend (upright <-> bent)

def _pw_smoothstep(t):
    t = min(1.0, max(0.0, t)); return t * t * (3.0 - 2.0 * t)

def _pw_blend_deg(angle_low, angle_high, w):              # blend along the shortest arc
    diff = ((angle_high - angle_low + 180.0) % 360.0) - 180.0
    return angle_low + w * diff

def _pw_twist_deg(R_mat, axis):                           # swing-twist: twist about axis [deg]
    axis = np.asarray(axis, float); axis /= (_nrm(axis) + 1e-12)
    q = R.from_matrix(R_mat).as_quat()
    qa = q[0]*axis[0] + q[1]*axis[1] + q[2]*axis[2]
    proj = qa * axis
    tw = np.array([proj[0], proj[1], proj[2], q[3]]); n = _nrm(tw)
    if n < 1e-9: return 0.0
    tw /= n
    twa = tw[0]*axis[0] + tw[1]*axis[1] + tw[2]*axis[2]
    return np.degrees(2.0 * _mh.atan2(twa, tw[3]))

def decompose_waist(joint_type_cfg, target_vec, human_chest_ori_frame, pelvis_axis,
                    waist_rest_link=None, limits=None, branch_state=None, hysteresis_deg=0.0):
    """Position-first waist decomposition (shared by Pos_1DoF/2DoF/3DoF and 1DoF, single source).
       step-1 -> chest_ori, step-2 -> angles. target_vec = pelvis -> chest vector (Sp-P).
       branch_state: Step1 only, {'prev': 0|1|None} (branch carry-over for the yaw-tilt type, updated in place). None for Step2.
       Returns (angles_deg [parent -> child], chest_ori)."""
    _wjt = joint_type_cfg.get("waist") or joint_type_cfg.get("2D_waist")
    axes, signs, link_base = _jt_axes_and_link(_wjt)
    k = len(axes)
    d   = np.asarray(target_vec, float)
    pel = np.asarray(pelvis_axis, float)

    if k >= 3 and axes[-1] == link_base and joint_type_cfg.get("2D_waist"):
        _tj  = joint_type_cfg["2D_waist"]
        th1, th2, tilt_ori, _ = estimate_joint_motor_degree(d, pel, _tj)
        _iw  = axes.index(link_base)
        _ti  = [i for i in range(k) if i != _iw]
        a_tw = _axis_vec(link_base, signs[_iw])
        tw   = _twist_angle(np.asarray(tilt_ori, float).T @ np.asarray(human_chest_ori_frame, float), a_tw)
        angles = [0.0] * 3
        angles[_ti[0]], angles[_ti[1]] = th1, th2
        angles[_iw] = float(np.degrees(tw))
        angles = _clamp_angles(angles, limits)                                  # apply limits
        tilt_ori = apply_local_euler_rotation(                                  # rebuild the clamped tilt
            pel, [np.radians(angles[_ti[0]]), np.radians(angles[_ti[1]])], order=_tj.split('_')[0])[1]
        tw_c = np.radians(angles[_iw])                            # clamped twist
        return angles, np.asarray(tilt_ori, float) @ R.from_rotvec(a_tw * tw_c).as_matrix()
    if k >= 3:
        # R_tgt is used only by this branch
        _rest = (np.asarray(waist_rest_link, float) if waist_rest_link is not None
                 else np.array([0.0, _nrm(d), 0.0]))
        R_align = _align_vec_to_vec(np.asarray(human_chest_ori_frame, float) @ _rest, d)
        R_tgt = pel.T @ (R_align @ np.asarray(human_chest_ori_frame, float))
        angles, _ = decompose_serial(R_tgt, _wjt)
        angles = _clamp_angles(angles, limits)
        R_partial = R.from_euler(''.join(axes[:3]).upper(),
                                 [np.radians(angles[i]) * signs[i] for i in range(3)]).as_matrix()
    elif k == 2 and axes[-1] != link_base:
        _jt = joint_type_cfg["2D_waist"] or _wjt
        th1, th2, spine, _ = estimate_joint_motor_degree(d, pel, _jt)
        _order = _jt.split('_')[0]
        _tw = next((i for i, a in enumerate(axes) if a == link_base), None)
        if _tw is not None:
            # ── branch selection: the main branch F1 has sinθ_tilt ≥ 0, so it solves a backward lean as yaw+180.
            #    F2 = F1·Rot(link axis, π) = (wrap(θ_yaw+180), −θ_tilt) reaches the same chest point. If the residual F1 twist φ of the target orientation H
            #    satisfies |φ| ≤ 90, use F1, else F2 (no limit-feasibility gate).
            #    Only Step1 carries the previous branch through branch_state (kept while ||φ|−90| < hyst). Step2 is deterministic.
            _tilt = 1 - _tw
            _asg  = _axis_vec(link_base, signs[_tw])                 # signed link (twist) axis (local)
            H_loc = pel.T @ np.asarray(human_chest_ori_frame, float)
            _twist = _pw_twist_deg(H_loc, _asg)                      # (note) normalizes _asg in place; the batch version uses the same axis
            F1 = [th1, th2]
            F2 = [0.0, 0.0]
            F2[_tw]   = ((F1[_tw] + 360.0) % 360.0) - 180.0         # wrap(θ_yaw + 180)
            F2[_tilt] = -F1[_tilt]
            R_F1 = pel.T @ apply_local_euler_rotation(pel, [np.radians(th1), np.radians(th2)], order=_order)[1]
            phi = float(np.degrees(_twist_angle(R_F1.T @ H_loc, _asg)))
            use_f2 = abs(phi) > 90.0
            if branch_state is not None:
                _prev = branch_state.get('prev')
                if _prev is not None and abs(abs(phi) - 90.0) < hysteresis_deg:
                    use_f2 = bool(_prev)
                branch_state['prev'] = int(use_f2)
            _th = F2 if use_f2 else F1
            # ── singularity blend: near upright -> twist (orientation), when tilted -> yaw of the selected branch. Blend **after** branch selection.
            _dn = d / (_nrm(d) + 1e-12)
            _pa = pel @ _asg
            _dd = _dn[0]*_pa[0] + _dn[1]*_pa[1] + _dn[2]*_pa[2]
            _dd = -1.0 if _dd < -1.0 else (1.0 if _dd > 1.0 else _dd)
            _s  = _mh.sqrt(max(0.0, 1.0 - _dd * _dd))  # sin(polar angle)
            _w  = _pw_smoothstep((_s - _WAIST_POLE_LO) / (_WAIST_POLE_HI - _WAIST_POLE_LO))
            _yaw = _pw_blend_deg(_twist, _th[_tw], _w)
            angles = [0.0, 0.0]; angles[_tw] = _yaw; angles[_tilt] = _th[_tilt]
            thc = _clamp_angles(angles, limits)
        else:
            thc = _clamp_angles([th1, th2], limits)                  # pure-tilt 2DoF without a link axis -> standard path
        spine = apply_local_euler_rotation(pel, [np.radians(thc[0]), np.radians(thc[1])],
                                           order=_order)[1]
        return thc, spine
    else:
        # ── sequential per-axis decomposition (2-DoF tilt -> link axis / Pos_1DoF tilt / 1-DoF twist)
        #    tilt axis: projection of the chest-point direction d onto the plane normal to the axis. Link axis: residual twist of the target orientation H, no R_align.
        #    Each axis is clamped immediately and R_partial is propagated with the clamped angle, so Step1 = Step2 even on frames with active limits.
        H_loc = pel.T @ np.asarray(human_chest_ori_frame, float)
        d_loc = pel.T @ d
        _rl = (np.asarray(waist_rest_link, float) if waist_rest_link is not None
               else np.array([0.0, _nrm(d), 0.0]))
        angles = []; R_partial = np.eye(3)
        for i, (ax, sg) in enumerate(zip(axes, signs)):
            a = _axis_vec(ax, sg)
            if ax == link_base:
                t = _twist_angle(R_partial.T @ H_loc, a)
            else:
                t = _plane_project_angle(R_partial.T @ d_loc, _rl, a)
            lim_i = [limits[i]] if (limits and i < len(limits) and limits[i]) else None
            deg = _clamp_angles([float(np.degrees(t))], lim_i)[0]
            angles.append(deg)
            R_partial = R_partial @ R.from_rotvec(a * np.radians(deg)).as_matrix()
    return angles, pel @ R_partial

def _align_vec_to_vec(v_from, v_to):
    """Minimal rotation matrix taking v_from to the direction of v_to (Rodrigues)."""
    a = np.asarray(v_from, float); na = _nrm(a)
    b = np.asarray(v_to, float);   nb = _nrm(b)
    if na < 1e-9 or nb < 1e-9:
        return np.eye(3)
    a, b = a / na, b / nb
    v, c = _cross(a, b), a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    s = _nrm(v)
    if s < 1e-9:                                  # parallel / anti-parallel
        if c > 0:
            return np.eye(3)
        # anti-parallel: 180° about an arbitrary axis perpendicular to a
        perp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        axis = _cross(a, perp); axis /= _nrm(axis)
        return R.from_rotvec(np.pi * axis).as_matrix()
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s ** 2))

def compute_neck_thetas(R_target, joint_type_neck, R_parent=None):
    angles, _ = decompose_serial(R_target, joint_type_neck, R_parent=R_parent)
    return angles

def _axis_vec(letter, sign):
    v = np.zeros(3)
    v['xyz'.index(letter)] = sign
    return v

def _twist_angle(R_mat, axis):
    """Angle [rad] of the best approximation of R_mat by a rotation about axis (twist component)."""
    q = R.from_matrix(R_mat).as_quat()          # [x, y, z, w]
    v, w = q[:3], q[3]
    pa = v[0]*axis[0] + v[1]*axis[1] + v[2]*axis[2]
    p = pa * axis                                # project only the axis component of the rotation vector
    tq = np.array([p[0], p[1], p[2], w], float)
    if _nrm(tq) < 1e-9:          # test on the norm actually divided by
        return 0.0
    tq /= _nrm(tq)
    ang = 2.0 * _mh.atan2(tq[0]*axis[0] + tq[1]*axis[1] + tq[2]*axis[2], tq[3])
    ang = float((ang + np.pi) % (2 * np.pi) - np.pi)
    return ang

def _project_serial(R_target, axes, signs):
    """
    Analytic closest R(a1,t1)·R(a2,t2) (intrinsic) to R_target.
    The axes are signed principal axes (x/y/z), so the two axes are always orthogonal and a closed form exists.
    For k = 1, 2 only (k = 3 is decomposed exactly by the caller).
    Returns (angles_rad [list], R_partial)
    """
    A  = [_axis_vec(a, s) for a, s in zip(axes, signs)]
    Rt = np.asarray(R_target, float)

    if len(A) == 1:
        t1 = _twist_angle(Rt, A[0])
        return [t1], R.from_rotvec(A[0] * t1).as_matrix()

    a1, a2 = A[0], A[1]
    t = Rt @ a2                                  # direction the target sends a2 to
    e1, e2 = a2, _cross(a1, a2)                # orthonormal basis of the plane normal to a1
    t1 = float(np.arctan2(np.dot(t, e2), np.dot(t, e1)))
    R1 = R.from_rotvec(a1 * t1).as_matrix()
    t2 = _twist_angle(R1.T @ Rt, a2)             # a2 component of the remaining rotation
    return [t1, t2], R1 @ R.from_rotvec(a2 * t2).as_matrix()

def _jt_axes_and_link(jt_str):
    """joint_type 'zy_s_y_M' → (axes=['z','y'], signs=[1,1], link_base='y')."""
    parts = (jt_str or "").split('#')[0].strip().split('_')
    axes, signs = _parse_signed_order(parts[0])
    link_base = parts[2].replace('m', '') if len(parts) >= 3 and parts[2] else None
    return axes, signs, link_base

def _plane_project_angle(p_target, p_rest, axis):
    """
    Angle [rad] of a 1-DoF rotation about axis that brings p_rest closest to p_target. Used for the waist.

    The trajectory is a circle in the plane normal to axis, and in
        ‖p_t − q(θ)‖² = (axis-component difference)² + (in-plane distance)²
    the axis component is constant in θ. Minimizing the full distance is therefore equivalent to in-plane
    azimuth alignment, which has a closed-form, globally optimal solution.
    """
    a = np.asarray(axis, float); a = a / _nrm(a)
    u = np.asarray(p_rest, float);   u = u - (u[0]*a[0] + u[1]*a[1] + u[2]*a[2]) * a
    v = np.asarray(p_target, float); v = v - (v[0]*a[0] + v[1]*a[1] + v[2]*a[2]) * a
    if _nrm(u) < 1e-9 or _nrm(v) < 1e-9:
        return 0.0
    cuv = _cross(u, v)
    return float(_mh.atan2(a[0]*cuv[0] + a[1]*cuv[1] + a[2]*cuv[2], u[0]*v[0] + u[1]*v[1] + u[2]*v[2]))

def decompose_serial(R_target, joint_type_str, R_parent=None):
    """
    Treat R_target as a rotation relative to R_parent and decompose it in the serial axis order of joint_type.
    Shared by head/waist(/wrist). Returns:
    angles    : serial-axis angles [deg, signs applied]            <- step2 motor angles
    R_partial : 'reachable' rotation realized by the serial axes only (unused axes = 0), relative to R_parent <- for step1 reconstruction
    absolute orientation = R_parent @ R_partial.
    """
    R_mat = np.asarray(R_target, float)
    if R_parent is not None:
        R_mat = np.asarray(R_parent, float).T @ R_mat
    order = (joint_type_str or "").split('#')[0].strip().split('_', 1)[0]
    if not order:                 # empty / no neck -> identity rotation
        return [], np.eye(3)
    axes, signs = _parse_signed_order(order)
    k = len(axes)
    if k >= 3:                       # exact decomposition possible -> standard path
        seq = ''.join(axes[:3]).upper()
        ang = R.from_matrix(R_mat).as_euler(seq, degrees=False)
        angles    = [float(np.degrees(ang[i])) * signs[i] for i in range(3)]
        R_partial = R.from_euler(seq, ang).as_matrix()
        return angles, R_partial

    # k < 3: analytically project onto the reachable rotation closest to the target.
    ang_rad, R_partial = _project_serial(R_mat, axes, signs)
    angles = [float(np.degrees(ang_rad[i])) for i in range(k)]
    return angles, R_partial


_AXIS_IDX = {'x': 0, 'y': 1, 'z': 2}

def apply_local_euler_rotation(original_rotation, theta_rad, order="xz"):
    axes, signs = _parse_signed_order(order)
    if len(theta_rad) != len(axes):
        raise ValueError(f"number of angles ({len(theta_rad)}) does not match number of rotation axes ({len(axes)}).")
    current_rotation = original_rotation
    matrices = []; thetas = []
    for i in range(len(axes)):
        theta = theta_rad[i] * signs[i]
        thetas.append(theta)
        current_rotation = _rotmat(current_rotation[:, _AXIS_IDX[axes[i]]], theta) @ current_rotation
        matrices.append(current_rotation)
    if len(axes) == 1:
        return matrices[0], thetas[0]
    elif len(axes) == 2:
        return matrices[0], matrices[1], thetas[0], thetas[1]
    return matrices[0], matrices[1], matrices[2], thetas[0], thetas[1], thetas[2]

def _rotmat(axis_vec, th):
    """Rotation by th [rad] about axis_vec (unit 3-vector) = np.eye(3) + s*K + (1-c)*(K@K).

    Scalar expansion without array creation or 3×3 matmul, but it **mimics the evaluation structure of the original formula (association order, zero terms, np.cos/np.sin)**
    so it gives bit-identical values to the matrix form (np.array_equal over random and axis/angle edge cases,
    including the sign of -0.0). Rearranging or distributing terms changes the last bit, and that difference
    can flip the Euler decomposition branch on near-gimbal frames.
    So do not "simplify" away the 0.0 multiplications and additions."""
    x = float(axis_vec[0]); y = float(axis_vec[1]); z = float(axis_vec[2])
    c = float(np.cos(th)); s = float(np.sin(th)); t = 1 - c
    mx = -x; my = -y; mz = -z                                    # K = [[0, mz, y], [z, 0, mx], [my, x, 0]]
    k00 = (0.0*0.0 + mz*z) + y*my                                # (K@K)[i][j] = ((Ki0*K0j + Ki1*K1j) + Ki2*K2j)
    k01 = (0.0*mz + mz*0.0) + y*x
    k02 = (0.0*y + mz*mx) + y*0.0
    k10 = (z*0.0 + 0.0*z) + mx*my
    k11 = (z*mz + 0.0*0.0) + mx*x
    k12 = (z*y + 0.0*mx) + mx*0.0
    k20 = (my*0.0 + x*z) + 0.0*my
    k21 = (my*mz + x*0.0) + 0.0*x
    k22 = (my*y + x*mx) + 0.0*0.0
    return np.array([[(1.0 + s*0.0) + t*k00, (0.0 + s*mz) + t*k01, (0.0 + s*y) + t*k02],
                     [(0.0 + s*z) + t*k10, (1.0 + s*0.0) + t*k11, (0.0 + s*mx) + t*k12],
                     [(0.0 + s*my) + t*k20, (0.0 + s*x) + t*k21, (1.0 + s*0.0) + t*k22]])

def _cross(a, b):
    return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
def _nrm(v):
    return _mh.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])

def _group_side(chain):
    """Determine 'R'/'L' from the chain jt_key prefix. None if absent (head etc.)."""
    for ld in chain:
        k = ld.get("jt_key", "")
        if k.startswith("R_"):
            return 'R'
        if k.startswith("L_"):
            return 'L'
    return None


@lru_cache(maxsize=None)
def _parse_signed_order(order: str):
    s = order.strip().lower() # normalize input
    axes = []
    signs = []
    i = 0
    while i < len(s):
        sign = +1
        if s[i] == 'm':
            sign = -1
            i += 1
            if i >= len(s):
                raise ValueError("order string ends with 'm'; 'm' must be followed by an axis (x/y/z).")
        if s[i] not in ('x','y','z'):
            raise ValueError(f"unknown character in order: '{s[i]}'")
        axes.append(s[i])
        signs.append(sign)
        i += 1

    if not (1 <= len(axes) <= 3):
        raise ValueError(f"only 1-, 2- and 3-axis rotations are supported (got {len(axes)} axes).")
    return tuple(axes), tuple(signs)