"""Closed-form wrist orientation solver. Pure Python math; no scipy or 3×3 compositions at runtime.
Convention: wrist rotation R_w(q) = R_{a1}(s1·q1)·R_{a2}(s2·q2)·R_{a3}(s3·q3) (intrinsic, same as apply_local_euler_rotation),
q in deg with signs applied (decompose_serial return convention). Cost c(q) = w_f(1 − R_w g_f·t̂_f) + w_p(1 − R_w g_p·t̂_p)."""
from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

AXIS_IDX = {'x': 0, 'y': 1, 'z': 2}
_PERM_SIGN = {(0, 1, 2): 1.0, (1, 2, 0): 1.0, (2, 0, 1): 1.0, (0, 2, 1): -1.0, (2, 1, 0): -1.0, (1, 0, 2): -1.0}
_PI = math.pi


def rotate_axis(ax, th, v):
    """Apply a rotation by th [rad] about principal axis ax (0/1/2) to the 3-vector v (4 multiplications per component)."""
    c = math.cos(th); s = math.sin(th); x, y, z = v
    if ax == 0:
        return (x, c * y - s * z, s * y + c * z)
    if ax == 1:
        return (c * x + s * z, y, -s * x + c * z)
    return (c * x - s * y, s * x + c * y, z)


def rotate_any(ax, th, v):
    """General form of rotate_axis: if ax is a unit 3-tuple, Rodrigues about that axis; otherwise rotate_axis unchanged (bit-identical).
    Only the first op axis of a joint_tilt theta_idx 2 pair (a1′ = R(e2, s2·t)·e1) is a tuple."""
    if ax.__class__ is not tuple:
        return rotate_axis(ax, th, v)
    kx, ky, kz = ax; x, y, z = v
    c = math.cos(th); s = math.sin(th); t = (1.0 - c) * (kx * x + ky * y + kz * z)
    return (c * x + s * (ky * z - kz * y) + t * kx,
            c * y + s * (kz * x - kx * z) + t * ky,
            c * z + s * (kx * y - ky * x) + t * kz)


def _rot_cs(ax, c, s, v):
    """Same formula as rotate_axis with cos/sin passed in. rotate_axis(ax, th, v) == _rot_cs(ax, cos th, sin th, v)
    bit-identically; use only to reuse the cos/sin of one angle across several vectors or calls (rotate_axis is kept for ee_fk and other callers)."""
    x, y, z = v
    if ax == 0:
        return (x, c * y - s * z, s * y + c * z)
    if ax == 1:
        return (c * x + s * z, y, -s * x + c * z)
    return (c * x - s * y, s * x + c * y, z)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _nrm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def unit(v):
    """Normalize. None if the norm < 1e-9."""
    n = _nrm(v)
    if n < 1e-9:
        return None
    return (v[0] / n, v[1] / n, v[2] / n)


def ortho_cols(f, p):
    """Fingertip f, palm p -> (3,3) with columns [f̂ | ((f×p)×f)^ | (f×p)^]. Not constructible (fingertip ∥ palm, zero vector) -> None."""
    z = _cross(f, p); p2 = _cross(z, f)
    nf, np2, nz = _nrm(f), _nrm(p2), _nrm(z)
    if min(nf, np2, nz) < 1e-9:
        return None
    return np.array([[f[0] / nf, p2[0] / np2, z[0] / nz],
                     [f[1] / nf, p2[1] / np2, z[1] / nz],
                     [f[2] / nf, p2[2] / np2, z[2] / nz]])


def _clip1(x):
    return 1.0 if x > 1.0 else (-1.0 if x < -1.0 else x)


def _pm_pi(a):
    """The one of a ± π that lies in (−π, π]."""
    return a + _PI if a <= 0.0 else a - _PI


_GIMBAL_EPS = 1e-6                                                            # margin above the cancellation error floor of sqrt(1 − sin²) (~1e-8)


def euler_two_solutions(M, axes, proper):
    """Two solutions of the intrinsic Euler decomposition (rad, signs not applied). axes=(i,j,k) axis indices.
    Tait-Bryan (three distinct axes): b=asin(ε M[i,k]), a=atan2(−ε M[j,k], M[k,k]), c=atan2(−ε M[i,j], M[i,i]); second solution (a±π, π−b, c±π).
    proper (i,j,i): l = remaining axis, ε=perm(i,j,l): b=acos(M[i,i]), a=atan2(M[j,i], −ε M[l,i]), c=atan2(M[i,j], ε M[i,l]); second solution (a±π, −b, c±π).
    At gimbal lock (|cos b|≈0, i.e. Tait-Bryan b=±π/2, or sin b≈0, i.e. proper b∈{0,π}) a and c are coupled only as a sum/difference and the formulas above
    degenerate to atan2(0,0); fix a=0 and recover the combined angle from the other component pair (j,i)/(j,j) (same rotation)."""
    m = M.tolist() if hasattr(M, "tolist") else M
    i, j, k = axes
    if not proper:
        eps = _PERM_SIGN[(i, j, k)]
        sb = _clip1(eps * m[i][k])
        cb = math.sqrt(max(0.0, 1.0 - sb * sb))
        if cb < _GIMBAL_EPS:
            b = math.copysign(_PI / 2.0, sb)
            a = 0.0
            c = eps * math.atan2(m[j][i], m[j][j])
        else:
            b = math.asin(sb)
            a = math.atan2(-eps * m[j][k], m[k][k])
            c = math.atan2(-eps * m[i][j], m[i][i])
        b2 = _PI - b
        if b2 > _PI:
            b2 -= 2.0 * _PI
        return (a, b, c), (_pm_pi(a), b2, _pm_pi(c))
    l = 3 - i - j
    eps = _PERM_SIGN[(i, j, l)]
    cb = _clip1(m[i][i])
    sb = math.sqrt(max(0.0, 1.0 - cb * cb))
    if sb < _GIMBAL_EPS:
        b = 0.0 if cb > 0.0 else _PI
        a = 0.0
        val = math.atan2(-m[i][i] * m[j][l], m[j][j])
        c = eps * val if cb > 0.0 else -eps * val
    else:
        b = math.acos(cb)
        a = math.atan2(m[j][i], -eps * m[l][i])
        c = math.atan2(m[i][j], eps * m[i][l])
    return (a, b, c), (_pm_pi(a), -b, _pm_pi(c))


def _axis_lim(lo, hi, sign, finite):
    """Axis limits -> interval of ψ = s·q [rad]. Infinite or width hi−lo ≥ 360 -> None (unconstrained).
    Returns (ψlo, ψhi, q(ψlo), q(ψhi), cos ψlo, sin ψlo, cos ψhi, sin ψhi, wide). q(·) is the **original deg limit value** at that end (so substituting the
    end solution exactly makes the pinned test q == lo/hi hold). wide = width ψhi−ψlo > π (wide arc; selects the cross-product test in _psi_branch).
    |ψlo| or |ψhi| > 3π -> ValueError; the _psi_inside cross-product test is equivalent to atan2 + _psi_rep only under this bound (checked when the spec is built, not on the hot path)."""
    if not finite or hi - lo >= 360.0:
        return None
    a = sign * lo; b = sign * hi
    plo = math.radians(min(a, b)); phi = math.radians(max(a, b))
    if phi > 3.0 * _PI or plo < -3.0 * _PI:
        raise ValueError(f"wrist axis limit |ψ| > 3π: lo={lo} hi={hi} sign={sign}; violates the _psi_inside cross-product assumption (config defect)")
    q_lo, q_hi = (lo, hi) if sign > 0 else (hi, lo)
    return (plo, phi, q_lo, q_hi, math.cos(plo), math.sin(plo), math.cos(phi), math.sin(phi), (phi - plo) > _PI)


def _axis_grid(lim):
    """Reduction grid of axis p: unconstrained -> circular _circ_grid(_GRID_N). Finite with width < 360 -> non-circular φ_g = ψlo + (ψhi−ψlo)·g/(G−1),
    g = 0..G−1 (both ends included, the last point is ψhi exactly), h = (ψhi−ψlo)/(G−1). Returns (phis, cos, sin, h, circular)."""
    if lim is None:
        return _circ_grid(_GRID_N)
    plo, phi = lim[0], lim[1]; G = _GRID_N
    phis = [plo + (phi - plo) * g / (G - 1) for g in range(G)]
    phis[-1] = phi
    return (tuple(phis), tuple(math.cos(x) for x in phis), tuple(math.sin(x) for x in phis), (phi - plo) / (G - 1), False)


TWO_AXIS_MODES = ('grid_newton', 'seq1', 'seq2', 'sp', 'sp1', 'mix', 'clamp')
# Method of the two-free-axis step. The config path (point2robot, control*.yaml) defaults to seq1 (scalar and batch alike —
# the batch step2_batch reads spec.two_axis directly). The make_wrist_spec argument default stays grid_newton (for primitive
# tests that check the old two-free-axis reduction directly — the product path always passes two_axis explicitly from the config):
#   grid_newton — previous default: 16-point grid on the reduced F(φ) + 6 Newton steps x2 (fixed iterations).
#   seq1/seq2   — single-axis closed form (solve_single_axis) for axis p then axis n, 1/2 passes (start from the current q; no iteration / fixed 2 passes).
#                 seq1 = default: after the greedy round pins the most-violating axis to its limit, the remaining two axes are each re-solved
#                 once in Euler order by the limit-aware single-axis closed form (atan2; the endpoint with larger J if outside the range) —
#                 each step is the exact minimum along that axis, so the cost never increases.
#   sp          — geometric closed-form candidates: the φ values that exactly match the fingertip and the palm vector (axis-n alignment
#                 condition = first-order trigonometric equation in φ, atan2/acos), 2 each, + the 2 limit endpoints of axis p -> for each
#                 candidate clamp axis p -> single-axis closed form for axis n -> minimum weighted cost.
#   sp1         — sp + one fixed refinement pass (single-axis closed form for axis p then axis n; each step is the exact minimum along
#                 that axis, so the cost never increases).
#   mix         — the smaller weighted cost of the seq2 and sp1 results (tie -> seq2).
#   clamp       — axes that violate a limit are only clamped; the other axes keep the unconstrained Euler closed form (_resolve_free does
#                 nothing — no re-solve). Opposite-end candidates also only swap the endpoint without a re-solve. The k=2 base solution
#                 (no unconstrained closed form) falls back to seq1 (no shipped config has k=2).


def make_wrist_spec(axes_letters, signs, g_f, g_p, lo, hi, cols, two_axis='grid_newton'):
    """axes_letters: ('y','z','x') etc. (result of _parse_signed_order), signs: ±1, g_f/g_p: fingertip/palm in the wrist output frame
    (Bᵀd, Bᵀp, normalized), lo/hi: IK-space limits in deg (±inf allowed), cols: indices into the full theta vector (length k).
    two_axis: method of the two-free-axis step (TWO_AXIS_MODES). The argument default grid_newton is for primitive tests — the config path defaults to seq1 (point2robot)."""
    if two_axis not in TWO_AXIS_MODES:
        raise ValueError(f"wrist two_axis={two_axis!r}: must be one of {TWO_AXIS_MODES}")
    axes = tuple(AXIS_IDX[a] for a in axes_letters)
    k = len(axes)
    if k not in (1, 2, 3) or len(signs) != k or len(lo) != k or len(hi) != k or len(cols) != k:
        raise ValueError(f"wrist spec length mismatch: axes={axes_letters} signs={signs} lo={lo} hi={hi} cols={cols}")
    proper = (k == 3 and axes[0] == axes[2])
    if k == 3 and not proper and len(set(axes)) != 3:
        raise ValueError(f"wrist axis order {axes_letters}: Tait-Bryan needs three distinct axes")
    if k == 2 and axes[0] == axes[1]:
        raise ValueError(f"wrist axis order {axes_letters}: repeated consecutive axis")
    gf = unit(tuple(float(x) for x in g_f)); gp = unit(tuple(float(x) for x in g_p))
    if gf is None or gp is None:
        raise ValueError("ee_rest dir/palm is a zero vector")
    G = ortho_cols(gf, gp)
    if G is None:
        raise ValueError("ee_rest dir ∥ palm; cannot build the hand frame (config defect)")
    lo = [float(x) for x in lo]; hi = [float(x) for x in hi]
    for n in range(k):
        if lo[n] > hi[n]:
            raise ValueError(f"wrist limit lo>hi: {lo[n]} > {hi[n]}")
    sgn = tuple(float(s) for s in signs)
    fin = [math.isfinite(lo[n]) and math.isfinite(hi[n]) for n in range(k)]
    lim = [_axis_lim(lo[n], hi[n], sgn[n], fin[n]) for n in range(k)]       # ψ intervals for the limit-aware reduction
    grid = [_axis_grid(lim[n]) for n in range(k)]                           # reduction grid constant tables
    return SimpleNamespace(k=k, axes=axes, signs=sgn, proper=proper, g_f=gf, g_p=gp,
                           G_T=np.ascontiguousarray(G.T), lo=lo, hi=hi, finite=fin, lim=lim, grid=grid,
                           cols=[int(c) for c in cols], order=''.join(axes_letters), two_axis=two_axis)


def wrist_fk(spec, q, v):
    """R_w(q) v, applied from the innermost (last) axis."""
    for m in range(spec.k - 1, -1, -1):
        v = rotate_axis(spec.axes[m], spec.signs[m] * math.radians(q[m]), v)
    return v


def wrist_cost(spec, q, t_f, t_p, w_f, w_p):
    """c(q) = w_f(1 − R_w g_f·t_f) + w_p(1 − R_w g_p·t_p). t_f, t_p are unit vectors. (Bit-identical to two wrist_fk calls, one cos/sin per axis.)"""
    ax = spec.axes; sg = spec.signs
    rf = spec.g_f; rp = spec.g_p
    for m in range(spec.k - 1, -1, -1):
        th = sg[m] * math.radians(q[m]); c = math.cos(th); s = math.sin(th)
        rf = _rot_cs(ax[m], c, s, rf); rp = _rot_cs(ax[m], c, s, rp)
    return (w_f * (1.0 - (rf[0] * t_f[0] + rf[1] * t_f[1] + rf[2] * t_f[2]))
            + w_p * (1.0 - (rp[0] * t_p[0] + rp[1] * t_p[1] + rp[2] * t_p[2])))


def _clamp_one(q, lo, hi, finite):
    """Returns (value, pinned flag, violation [when pinned, circular distance to the nearest bound in deg, else 0])."""
    if lo <= q <= hi:
        return q, False, 0.0
    if finite:
        for alt in (q - 360.0, q + 360.0):
            if lo <= alt <= hi:
                return alt, False, 0.0
    if not math.isfinite(lo):
        return hi, True, abs(q - hi)
    if not math.isfinite(hi):
        return lo, True, abs(q - lo)
    dlo = abs((q - lo + 180.0) % 360.0 - 180.0)
    dhi = abs((q - hi + 180.0) % 360.0 - 180.0)
    return (lo if dlo <= dhi else hi), True, min(dlo, dhi)


def clamp_q(spec, q):
    """_clamp_one on every axis. Returns (q_clamped, indices of axes pinned to a bound in this call, ascending)."""
    out = []; pinned = []
    for n in range(spec.k):
        v, p, _d = _clamp_one(q[n], spec.lo[n], spec.hi[n], spec.finite[n])
        out.append(v)
        if p:
            pinned.append(n)
    return out, pinned


def _axis_terms(spec, q, n, t_f, t_p, w_f, w_p):
    """Closed-form internal quantities of axis n. u_x = In·g_x (inner rotations n+1..k−1 applied), v_x = Outᵀ·t_x (outer rotations 0..n−1 inverted), e = axis n.
    A = Σ w(u·v − u_e v_e), B = Σ w e·(u×v), C = Σ w u_e v_e. Summation order: fingertip term -> palm term (parity contract).
    cos/sin are computed once per axis and applied to both vectors."""
    ax = spec.axes; sg = spec.signs; e = ax[n]
    cin = []
    for m in range(spec.k - 1, n, -1):
        th = sg[m] * math.radians(q[m]); cin.append((ax[m], math.cos(th), math.sin(th)))
    cout = []
    for m in range(0, n):
        th = -sg[m] * math.radians(q[m]); cout.append((ax[m], math.cos(th), math.sin(th)))
    A = 0.0; B = 0.0; C = 0.0
    for w, g, t in ((w_f, spec.g_f, t_f), (w_p, spec.g_p, t_p)):
        u = g
        for a, c, s in cin:
            u = _rot_cs(a, c, s, u)
        v = t
        for a, c, s in cout:
            v = _rot_cs(a, c, s, v)
        cr = _cross(u, v)
        ue_ve = u[e] * v[e]
        A += w * ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) - ue_ve)
        B += w * cr[e]
        C += w * ue_ve
    return A, B, C


def _psi_rep(psi, lim):
    """First of ψ, ψ−2π, ψ+2π that lies in [ψlo, ψhi] (same order convention as q, q−360, q+360 in _clamp_one); None if none."""
    for x in (psi, psi - 2.0 * _PI, psi + 2.0 * _PI):
        if lim[0] <= x <= lim[1]:
            return x
    return None


def _psi_inside(A, B, lim):
    """Whether the angle of d = (A, B) (ψ* = atan2(B,A)) lies in the closed arc from ψlo counter-clockwise to ψhi; geometrically equivalent to atan2 + _psi_rep
    (for |ψlo|, |ψhi| ≤ 3π). By cross-product signs: narrow arc (width ≤ π) cross(u_lo, d) ≥ 0 and cross(d, u_hi) ≥ 0; wide arc = not in the open interior of the
    complementary arc (ψhi -> ψlo, width < π). A = B = 0 is always inside (whether ψ* = 0 is included; with S = 0 both branches give the same F and may differ only in
    derivatives; measure zero, same rule for scalar and batch). The hot paths (_reduced_F_lim_cs, _reduced_F_lim_derivs, _newton_reduced, _grid_F_lim)
    inline this formula; if it changes, keep those four and step2_batch._psi_inside_b in sync."""
    if lim[8]:
        return not ((lim[6] * B - lim[7] * A) > 0.0 and (A * lim[5] - B * lim[4]) > 0.0)
    return (lim[4] * B - lim[5] * A) >= 0.0 and (A * lim[7] - B * lim[6]) >= 0.0


def _psi_branch(A, B, lim):
    """Limit-aware branch of axis n: 0 = ψ* (=atan2(B,A), including 2π representatives) is inside the interval, 1 = ψlo end, 2 = ψhi end.
    The end is the one with larger J = A cos e + B sin e; tie -> ψlo. Inclusion is tested without atan2 via _psi_inside (cross-product sign)."""
    if _psi_inside(A, B, lim):
        return 0
    return 2 if (A * lim[6] + B * lim[7]) > (A * lim[4] + B * lim[5]) else 1


def solve_single_axis(spec, q, n, t_f, t_p, w_f, w_p):
    """Weighted closed-form solution with only axis n free and the other q fixed, limit-aware: if the unconstrained φ* = atan2(B, A)
    (including 2π representatives) lies in the limit interval, use it; otherwise the original deg limit value of the end with larger J. Unconstrained axes (spec.lim[n] None) are unchanged."""
    A, B, _C = _axis_terms(spec, q, n, t_f, t_p, w_f, w_p)
    lim = spec.lim[n]
    if lim is None:
        return math.degrees(math.atan2(B, A)) * spec.signs[n]
    rep = _psi_rep(math.atan2(B, A), lim) if _psi_inside(A, B, lim) else None   # skip atan2 when an end is chosen
    if rep is None:                 # end (at an exact boundary, within 1 ulp, cross product = inside but representative = outside still gives the end)
        return lim[3] if (A * lim[6] + B * lim[7]) > (A * lim[4] + B * lim[5]) else lim[2]
    return math.degrees(rep) * spec.signs[n]


# ── closed reduction over 2 free axes ────────────────────────────────────
_GRID_N = 16                                                                  # number of grid points of the reduced function F(φ) (22.5° spacing)
_NEWTON_N = 6                                                                 # fixed number of Newton iterations from the grid minimum
_S_EPS = 1e-12                                                                # degeneracy test for S=√(A²+B²) (inner axis undefined)
# _GRID_N/_NEWTON_N are part of the scalar/batch parity contract: step2_batch imports _NEWTON_N to run the same number of iterations, and the grid
# is the spec.grid[p] built by make_wrist_spec with _GRID_N (no masks, no early stopping).


def _trig_coeffs(spec, q, p, n, t_f, t_p, w_f, w_p):
    """Set φ = s_p·q_p to 0, π/2, π, evaluate (A,B,C), and recover the a0 + a1 cosφ + a2 sinφ coefficients exactly.
    Returns [(a0,a1,a2)_A, (a0,a1,a2)_B, (a0,a1,a2)_C].
    The inner rotation u and the outer rotations of axes 0..p−1, which do not depend on φ, are computed once (shared by the three φ)."""
    ax = spec.axes; sg = spec.signs; e = ax[n]
    cin = []
    for m in range(spec.k - 1, n, -1):                          # inner rotations (axes n+1..k−1), independent of q[p]
        th = sg[m] * math.radians(q[m]); cin.append((ax[m], math.cos(th), math.sin(th)))
    cpre = []
    for m in range(0, p):                                       # outer rotations before axis p (0..p−1), independent of φ
        th = -sg[m] * math.radians(q[m]); cpre.append((ax[m], math.cos(th), math.sin(th)))
    cpost = []
    for m in range(p + 1, n):                                   # outer rotations after axis p (p+1..n−1); only cos/sin are shared
        th = -sg[m] * math.radians(q[m]); cpost.append((ax[m], math.cos(th), math.sin(th)))
    pre = []
    for g, t in ((spec.g_f, t_f), (spec.g_p, t_p)):
        u = g
        for a, c, s in cin:
            u = _rot_cs(a, c, s, u)
        v = t
        for a, c, s in cpre:
            v = _rot_cs(a, c, s, v)
        pre.append((u, v))
    (u_f, v_f0), (u_p, v_p0) = pre
    vals = []
    for phi_deg in (0.0, 90.0, 180.0):
        th = -sg[p] * math.radians(phi_deg * sg[p])             # qq[p] = φ·s_p, rotated by −s_p·rad(qq[p]) as in _axis_terms
        cp = math.cos(th); sp = math.sin(th)
        A = 0.0; B = 0.0; C = 0.0
        for w, u, v in ((w_f, u_f, v_f0), (w_p, u_p, v_p0)):
            v = _rot_cs(ax[p], cp, sp, v)
            for a, c, s in cpost:
                v = _rot_cs(a, c, s, v)
            cr = _cross(u, v)
            ue_ve = u[e] * v[e]
            A += w * ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) - ue_ve)
            B += w * cr[e]
            C += w * ue_ve
        vals.append((A, B, C))
    out = []
    for X0, X90, X180 in zip(*vals):
        a0 = 0.5 * (X0 + X180); a1 = 0.5 * (X0 - X180); a2 = X90 - a0
        out.append((a0, a1, a2))
    return out


def _reduced_F_cs(co, c, s):
    """F = −C − √(A²+B²) from cos φ, sin φ (to reuse grid constant tables). _reduced_F(co, φ) == _reduced_F_cs(co, cos φ, sin φ)."""
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; B = B0 + B1 * c + B2 * s; C = C0 + C1 * c + C2 * s
    return -C - math.sqrt(A * A + B * B)


def _reduced_F(co, phi):
    """F(φ) = −C(φ) − √(A(φ)²+B(φ)²): cost after optimizing axis n in closed form, minus (w_f+w_p)."""
    return _reduced_F_cs(co, math.cos(phi), math.sin(phi))


def _reduced_F_derivs(co, phi):
    """(F, F′, F″). If S < _S_EPS the derivatives of the S term are 0 (degenerate convention)."""
    c = math.cos(phi); s = math.sin(phi)
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; Ad = -A1 * s + A2 * c; Add = -(A1 * c + A2 * s)
    B = B0 + B1 * c + B2 * s; Bd = -B1 * s + B2 * c; Bdd = -(B1 * c + B2 * s)
    C = C0 + C1 * c + C2 * s; Cd = -C1 * s + C2 * c; Cdd = -(C1 * c + C2 * s)
    S2 = A * A + B * B; S = math.sqrt(S2)
    F = -C - S
    if S < _S_EPS:
        return F, -Cd, -Cdd
    P = A * Ad + B * Bd
    F1 = -Cd - P / S
    F2 = -Cdd - ((Ad * Ad + A * Add + Bd * Bd + B * Bdd) - P * P / S2) / S
    return F, F1, F2


def _reduced_F_lim_cs(co, c, s, lim):
    """Limit-aware reduction F_lim: interior branch −C − √(A²+B²), end branch −C − (A cos e + B sin e).
    lim None -> same formula as _reduced_F_cs. The branch test is _psi_branch inlined (cross-product sign, no atan2); same formula, same result."""
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; B = B0 + B1 * c + B2 * s; C = C0 + C1 * c + C2 * s
    if lim is not None:
        if lim[8]:   # keep in sync with _psi_inside
            ins = not ((lim[6] * B - lim[7] * A) > 0.0 and (A * lim[5] - B * lim[4]) > 0.0)
        else:
            ins = (lim[4] * B - lim[5] * A) >= 0.0 and (A * lim[7] - B * lim[6]) >= 0.0
        if not ins:
            Jlo = A * lim[4] + B * lim[5]; Jhi = A * lim[6] + B * lim[7]
            return -C - (Jhi if Jhi > Jlo else Jlo)                # tie -> ψlo
    return -C - math.sqrt(A * A + B * B)


def _reduced_F_lim(co, phi, lim):
    return _reduced_F_lim_cs(co, math.cos(phi), math.sin(phi), lim)


def _reduced_F_lim_derivs(co, phi, lim):
    """(F_lim, F′, F″); the branch is re-evaluated on every call. Interior -> same formula as _reduced_F_derivs; end e fixed ->
    F = −C − (A cos e + B sin e), F′ = −C′ − (A′ cos e + B′ sin e), F″ = −C″ − (A″ cos e + B″ sin e).
    branch test inlined (cross-product sign) and the interior branch uses the same A, B, C and derivatives without a nested call, in the same operation order as _reduced_F_derivs."""
    if lim is None:
        return _reduced_F_derivs(co, phi)
    c = math.cos(phi); s = math.sin(phi)
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    A = A0 + A1 * c + A2 * s; Ad = -A1 * s + A2 * c; Add = -(A1 * c + A2 * s)
    B = B0 + B1 * c + B2 * s; Bd = -B1 * s + B2 * c; Bdd = -(B1 * c + B2 * s)
    C = C0 + C1 * c + C2 * s; Cd = -C1 * s + C2 * c; Cdd = -(C1 * c + C2 * s)
    if lim[8]:   # keep in sync with _psi_inside
        ins = not ((lim[6] * B - lim[7] * A) > 0.0 and (A * lim[5] - B * lim[4]) > 0.0)
    else:
        ins = (lim[4] * B - lim[5] * A) >= 0.0 and (A * lim[7] - B * lim[6]) >= 0.0
    if ins:
        S2 = A * A + B * B; S = math.sqrt(S2)
        F = -C - S
        if S < _S_EPS:
            return F, -Cd, -Cdd
        P = A * Ad + B * Bd
        F1 = -Cd - P / S
        F2 = -Cdd - ((Ad * Ad + A * Add + Bd * Bd + B * Bdd) - P * P / S2) / S
        return F, F1, F2
    if (A * lim[6] + B * lim[7]) > (A * lim[4] + B * lim[5]):
        ce = lim[6]; se = lim[7]
    else:
        ce = lim[4]; se = lim[5]                                   # tie -> ψlo
    return -C - (A * ce + B * se), -Cd - (Ad * ce + Bd * se), -Cdd - (Add * ce + Bdd * se)


def _q_from_psi(spec, m, psi):
    """ψ of axis m -> q (deg). Exactly at a limit end -> the original deg limit value (exact end substitution), else deg(ψ)·s_m."""
    lim = spec.lim[m]
    if lim is not None:
        if psi == lim[0]:
            return lim[2]
        if psi == lim[1]:
            return lim[3]
    return math.degrees(psi) * spec.signs[m]


def _newton_reduced(co, phi0, F0, h, lim=None, bounds=None):
    """From φ0 (grid point, F0 = F(φ0)), _NEWTON_N Newton steps (safeguard: if F″≤0 or |δ|>h then δ = −sign(F′)·h/2^{i+1}); if bounds are given, clamp
    to [lo, hi] (non-circular grid, no wrap); revert if the result is worse than the grid value. lim: limits of axis n (F_lim). Returns (φ, F(φ)) before wrapping.
    With lim/bounds None the operations match the unconstrained version. Derivatives are _reduced_F_lim_derivs inlined (co unpacked once; F itself
    is not used in the step and is skipped); F′ and F″ use the same formula and operation order, so results are bit-identical."""
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    if lim is not None:
        clo, slo, chi, shi, wide = lim[4], lim[5], lim[6], lim[7], lim[8]
    phi = phi0
    for i in range(_NEWTON_N):
        c = math.cos(phi); s = math.sin(phi)
        A = A0 + A1 * c + A2 * s; Ad = -A1 * s + A2 * c; Add = -(A1 * c + A2 * s)
        B = B0 + B1 * c + B2 * s; Bd = -B1 * s + B2 * c; Bdd = -(B1 * c + B2 * s)
        Cd = -C1 * s + C2 * c; Cdd = -(C1 * c + C2 * s)
        if lim is None:
            ins = True
        elif wide:   # keep in sync with _psi_inside
            ins = not ((chi * B - shi * A) > 0.0 and (A * slo - B * clo) > 0.0)
        else:
            ins = (clo * B - slo * A) >= 0.0 and (A * shi - B * chi) >= 0.0
        if ins:
            S2 = A * A + B * B; S = math.sqrt(S2)
            if S < _S_EPS:
                F1 = -Cd; F2 = -Cdd
            else:
                P = A * Ad + B * Bd
                F1 = -Cd - P / S
                F2 = -Cdd - ((Ad * Ad + A * Add + Bd * Bd + B * Bdd) - P * P / S2) / S
        else:
            if (A * chi + B * shi) > (A * clo + B * slo):
                ce = chi; se = shi
            else:
                ce = clo; se = slo                                     # tie -> ψlo
            F1 = -Cd - (Ad * ce + Bd * se); F2 = -Cdd - (Add * ce + Bdd * se)
        fallback = -math.copysign(h / (2.0 ** (i + 1)), F1)
        if F2 > 0.0:
            d = -F1 / F2
            if abs(d) > h:
                d = fallback
        else:
            d = fallback
        phi = phi + d
    if bounds is not None:
        phi = min(max(phi, bounds[0]), bounds[1])
    Fn = _reduced_F_lim(co, phi, lim)
    if Fn > F0:
        return phi0, F0
    return phi, Fn


def _grid_F_lim(co, cg, sg, lim):
    """F_lim over the whole grid; same formula and result as [_reduced_F_lim_cs(co, c, s, lim) for c, s in zip(cg, sg)] (hot path:
    co unpacked and lim branch resolved once, no function calls)."""
    (A0, A1, A2), (B0, B1, B2), (C0, C1, C2) = co
    out = []
    if lim is None:
        for c, s in zip(cg, sg):
            A = A0 + A1 * c + A2 * s; B = B0 + B1 * c + B2 * s; C = C0 + C1 * c + C2 * s
            out.append(-C - math.sqrt(A * A + B * B))
        return out
    clo, slo, chi, shi = lim[4], lim[5], lim[6], lim[7]
    wide = lim[8]
    for c, s in zip(cg, sg):
        A = A0 + A1 * c + A2 * s; B = B0 + B1 * c + B2 * s; C = C0 + C1 * c + C2 * s
        if wide:   # keep in sync with _psi_inside
            ins = not ((chi * B - shi * A) > 0.0 and (A * slo - B * clo) > 0.0)
        else:
            ins = (clo * B - slo * A) >= 0.0 and (A * shi - B * chi) >= 0.0
        if ins:
            out.append(-C - math.sqrt(A * A + B * B))
        else:
            Jlo = A * clo + B * slo; Jhi = A * chi + B * shi
            out.append(-C - (Jhi if Jhi > Jlo else Jlo))
    return out


@lru_cache(maxsize=None)
def _circ_grid(G):
    """Circular grid constant tables: (tuple φ_g = −π + h·g, cos tuple, sin tuple, h = 2π/G, circular=True)."""
    h = 2.0 * _PI / G
    phis = tuple(-_PI + h * g for g in range(G))
    return (phis, tuple(math.cos(x) for x in phis), tuple(math.sin(x) for x in phis), h, True)


def _min_reduced(co, grid=None, lim_n=None):
    """Evaluate F_lim(lim_n) on the grid (grid = spec.grid[p], None -> circular _circ_grid(_GRID_N))
    -> g1 = minimum (tie: smaller g) -> local-minimum mask (circular: F[g] ≤ F[g−1] and F[g] ≤ F[g+1] with circular neighbours / non-circular: g=0 compares only with g=1,
    g=G−1 only with g=G−2), g2 = minimum excluding g1 (tie: smaller g; none -> g2 = g1) -> _newton_reduced from φ_g1 and φ_g2 (fixed _NEWTON_N steps,
    clamped to [φ_0, φ_{G−1}] if non-circular, with revert) -> φ2 if F2 < F1 (strict) else φ1 -> wrap to (−π, π] if circular, no wrap otherwise.
    The second start point handles two valleys whose difference is below the grid sampling error (near ties), where the grid minimum lands in the shallower one.
    Exactly 2·_NEWTON_N Newton steps per call; no data-dependent loops (no batch masks needed).
    With no arguments (circular, unconstrained) results are bit-identical to the unconstrained version."""
    phis, cg, sg, h, circular = _circ_grid(_GRID_N) if grid is None else grid   # _GRID_N is read at call time (allows monkeypatching)
    G = len(phis)
    Fg = _grid_F_lim(co, cg, sg, lim_n)
    g1 = 0
    for g in range(1, G):
        if Fg[g] < Fg[g1]:
            g1 = g
    g2 = -1
    for g in range(G):
        if g == g1:
            continue
        if circular:
            lm = Fg[g] <= Fg[g - 1] and Fg[g] <= Fg[(g + 1) % G]
        else:
            lm = (g == 0 or Fg[g] <= Fg[g - 1]) and (g == G - 1 or Fg[g] <= Fg[g + 1])
        if lm and (g2 < 0 or Fg[g] < Fg[g2]):
            g2 = g
    if g2 < 0:
        g2 = g1
    # order (same as the batch twin): grid -> g1 -> local-minimum mask -> g2 -> Newton×2 (+clamp) -> strict-less selection -> wrap (circular only)
    bounds = None if circular else (phis[0], phis[-1])
    phi1, F1 = _newton_reduced(co, phis[g1], Fg[g1], h, lim_n, bounds)
    phi2, F2 = _newton_reduced(co, phis[g2], Fg[g2], h, lim_n, bounds)
    phi = phi2 if F2 < F1 else phi1
    if circular:
        phi = phi - 2.0 * _PI * math.floor((phi + _PI) / (2.0 * _PI))        # [−π, π)
        if phi <= -_PI:
            phi = phi + 2.0 * _PI                                             # (−π, π]
    return phi


def solve_two_axes(spec, q, p, n, t_f, t_p, w_f, w_p):
    """Only two axes p < n free, other q fixed: minimize F(φ) with p as the reduction variable, then recover n in closed form. Updates q[p], q[n] in place.
    Axis p uses the non-circular grid over its limit interval (finite, width < 360) and axis n uses F_lim (limit-aware), so both axes end inside their limits."""
    if not (0 <= p < n < spec.k):
        raise ValueError(f"solve_two_axes: need p<n (p={p}, n={n}, k={spec.k})")
    mode = getattr(spec, 'two_axis', 'grid_newton')
    if mode != 'grid_newton':
        _two_axes_alt(spec, q, p, n, t_f, t_p, w_f, w_p, mode)
        return
    co = _trig_coeffs(spec, q, p, n, t_f, t_p, w_f, w_p)
    phi = _min_reduced(co, spec.grid[p], spec.lim[n])
    q[p] = _q_from_psi(spec, p, phi)
    q[n] = solve_single_axis(spec, q, n, t_f, t_p, w_f, w_p)


def _sp_phis(spec, q, p, n, t_f, t_p):
    """Candidate φ for sp (ψ space, rad): for each vector x ∈ (fingertip, palm), the 2 solutions of the axis-n alignment condition
    v_e(φ) = u_e (the axis-p equation of Paden–Kahan subproblem 2, v_e(φ) = a0 + a1 cos φ + a2 sin φ) (no solution -> the nearest one
    duplicated; degenerate ρ<1e-12 -> 0 duplicated) + the 2 limit endpoints of axis p (finite, width < 360).
    u = g_x with the inner rotations (axes n+1..) applied, v(φ) = t_x with the inverse rotations of axes p+1..n−1, R_p(−φ) and the inverse
    rotations of axes 0..p−1 applied (same convention as _trig_coeffs)."""
    ax = spec.axes; sg = spec.signs; e = ax[n]
    cin = [(ax[m], sg[m] * math.radians(q[m])) for m in range(spec.k - 1, n, -1)]
    cpre = [(ax[m], -sg[m] * math.radians(q[m])) for m in range(0, p)]
    cpost = [(ax[m], -sg[m] * math.radians(q[m])) for m in range(p + 1, n)]
    out = []
    for g, t in ((spec.g_f, t_f), (spec.g_p, t_p)):
        u = g
        for a, th in cin:
            u = rotate_axis(a, th, u)
        v0 = t
        for a, th in cpre:
            v0 = rotate_axis(a, th, v0)
        ve = []
        for phi in (0.0, 0.5 * _PI, _PI):
            v = rotate_axis(ax[p], -phi, v0)
            for a, th in cpost:
                v = rotate_axis(a, th, v)
            ve.append(v[e])
        a0 = 0.5 * (ve[0] + ve[2]); a1 = 0.5 * (ve[0] - ve[2]); a2 = ve[1] - a0
        rho = math.hypot(a1, a2)
        if rho < 1e-12:
            out += [0.0, 0.0]
            continue
        d = math.atan2(a2, a1); r = (u[e] - a0) / rho
        if r >= 1.0:
            out += [d, d]
        elif r <= -1.0:
            out += [d + _PI, d + _PI]
        else:
            ac = math.acos(r); out += [d + ac, d - ac]
    lim = spec.lim[p]
    if lim is not None:
        out += [lim[0], lim[1]]
    return out


def _wrap_pi(a):
    a = a - 2.0 * _PI * math.floor((a + _PI) / (2.0 * _PI))
    return a + 2.0 * _PI if a <= -_PI else a


def _two_axes_alt(spec, q, p, n, t_f, t_p, w_f, w_p, mode):
    """Non-iterative alternatives for the two-free-axis step. Updates q[p], q[n] in place. Both axes end inside the limits."""
    if mode == 'mix':
        qa = list(q); _two_axes_alt(spec, qa, p, n, t_f, t_p, w_f, w_p, 'seq2')
        qb = list(q); _two_axes_alt(spec, qb, p, n, t_f, t_p, w_f, w_p, 'sp1')
        qs = qb if wrist_cost(spec, qb, t_f, t_p, w_f, w_p) < wrist_cost(spec, qa, t_f, t_p, w_f, w_p) else qa
        q[p] = qs[p]; q[n] = qs[n]
        return
    if mode in ('seq1', 'seq2', 'clamp'):
        for _ in range(2 if mode == 'seq2' else 1):
            q[p] = solve_single_axis(spec, q, p, t_f, t_p, w_f, w_p)
            q[n] = solve_single_axis(spec, q, n, t_f, t_p, w_f, w_p)
        return
    lim = spec.lim[p]
    best = None
    for k_, phi in enumerate(_sp_phis(spec, q, p, n, t_f, t_p)):
        if lim is not None and k_ >= 4:
            qp = lim[2] if k_ == 4 else lim[3]                      # endpoints take the original deg limit values exactly
        else:
            qp = _clamp_one(math.degrees(_wrap_pi(phi)) * spec.signs[p], spec.lo[p], spec.hi[p], spec.finite[p])[0]
        qq = list(q); qq[p] = qp
        qq[n] = solve_single_axis(spec, qq, n, t_f, t_p, w_f, w_p)
        c = wrist_cost(spec, qq, t_f, t_p, w_f, w_p)
        if best is None or c < best[0]:
            best = (c, qq[p], qq[n])
    q[p] = best[1]; q[n] = best[2]
    if mode == 'sp1':
        q[p] = solve_single_axis(spec, q, p, t_f, t_p, w_f, w_p)
        q[n] = solve_single_axis(spec, q, n, t_f, t_p, w_f, w_p)


def _resolve_free(spec, q, free, t_f, t_p, w_f, w_p):
    """Re-solve the free axis set free (ascending): 2 -> solve_two_axes, 1 -> solve_single_axis, 0 -> nothing.
    3 is never called (k=3 unconstrained uses the exact Euler solution); ValueError as a guard.
    If two_axis == 'clamp', do nothing (no re-solve — axes that are not pinned keep their input values)."""
    if getattr(spec, 'two_axis', 'grid_newton') == 'clamp':
        return
    if len(free) == 2:
        solve_two_axes(spec, q, free[0], free[1], t_f, t_p, w_f, w_p)
    elif len(free) == 1:
        q[free[0]] = solve_single_axis(spec, q, free[0], t_f, t_p, w_f, w_p)
    elif len(free) == 3:
        raise ValueError("no re-solve for 3 free axes (exact Euler solution)")


def _greedy(spec, q0, t_f, t_p, w_f, w_p):
    """Greedy active set (prevents premature pinning through coupling): each round pins only the "most violated" axis to its bound
    and re-solves the remaining free angles together (2 free -> closed reduction, 1 free -> closed form; ≤ 2 rounds). After the round loop, clamp_q is applied once more
    (covering the case where the last free axis, never pinned during the 2 rounds, left its own limits) so that every axis ends inside its limits;
    since k ≤ 3, this final clamp also covers the case where all three axes end up pinned.
    Returns (q, pinned): pinned = indices of finite, width < 360 axes at an end value (lo/hi) plus axes pinned by clamping (targets for opposite-end candidates,
    and excluded from 2π-representative candidates; passed to wrist_candidates).
    (Clamping all violated axes at once would let temporary values of other free angles, not yet converged, pin axes near a bound prematurely and
    break the optimality of the re-solve. Pinning only the worst axis lets the rest re-converge before the next round re-checks. On equal violation
    the axis checked first (ascending) is pinned, matching the ascending convention of clamp_q.)"""
    q = list(q0)
    pinned = set()
    for _round in range(2):
        free = [n for n in range(spec.k) if n not in pinned]
        if not free:
            break
        worst_n = None; worst_d = 0.0; worst_v = None
        for n in free:
            v, p, d = _clamp_one(q[n], spec.lo[n], spec.hi[n], spec.finite[n])
            if p and d > worst_d:
                worst_n, worst_d, worst_v = n, d, v
        if worst_n is None:
            break
        q[worst_n] = worst_v
        pinned.add(worst_n)
        free = [n for n in range(spec.k) if n not in pinned]
        if not free:
            break
        _resolve_free(spec, q, free, t_f, t_p, w_f, w_p)
    q, newly = clamp_q(spec, q)
    pinned |= set(newly)
    for n in range(spec.k):                       # finite, width < 360 axes where the re-solve chose an end are also pinned (opposite-end candidate targets)
        if spec.lim[n] is not None and (q[n] == spec.lo[n] or q[n] == spec.hi[n]):
            pinned.add(n)
    return q, pinned


def wrist_candidates(spec, t_f, t_p, w_f, w_p):
    """Candidate list only (first return value of _wrist_candidates_r) — see _wrist_candidates_r for the description."""
    r = _wrist_candidates_r(spec, t_f, t_p, w_f, w_p)
    return None if r is None else r[0]


_REACH_TOL = 1e-6                                                             # slack (deg) for the exact-solution-inside-limits test
_REACH_COST_EPS = 1e-9                                                        # k<3: an exact solution exists if the minimum cost is below this
# Hysteresis for unreachable frames (wrist.unreachable_hysteresis_deg):
# k=3 — 'reachable' if, for at least one of the two unconstrained Euler solutions (signed deg, before greedy clamping), every axis with
# finite limits has one of x, x−360, x+360 inside [lo − 1e-6, hi + 1e-6]. k<3 — 'reachable' if the minimum candidate cost < 1e-9.
# Only on unreachable frames is the selection window τ replaced by unreachable_hysteresis_deg (the jump near-tie window and the
# continuity threshold are unchanged). Same convention as the batch path in step2_batch.


def _in_lim_exact(spec, q):
    """Whether every finite-limit axis of q (deg, length k) has one of x, x−360, x+360 inside [lo−tol, hi+tol] (axes with infinite limits are not checked)."""
    for n in range(spec.k):
        lo = spec.lo[n]; hi = spec.hi[n]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            continue
        x = q[n]; inside = False
        for d in (0.0, -360.0, 360.0):
            if (x + d >= lo - _REACH_TOL) and (x + d <= hi + _REACH_TOL):
                inside = True
                break
        if not inside:
            return False
    return True


def _wrist_candidates_r(spec, t_f, t_p, w_f, w_p):
    """(candidate list, exact_in) — exact_in: for k=3, whether at least one of the two unconstrained Euler solutions is inside the limits
    (_in_lim_exact); None for k<3.
    Candidate (cost, q) list in deterministic order: greedy result of each unconstrained solution (k=3: two branches; k=1,2: one solution) ->
    opposite-end candidates (for each pinned finite, width < 360 axis, the opposite bound + re-solve of the remaining axes, depth 1, cost recomputed) ->
    2π representatives (base candidates only):
    2π-representative candidates of each base candidate (only for axes with finite limits that were not pinned in this call and whose representative lies in [lo,hi],
    ascending axis order, −360 then +360; cost copied from the base candidate). t_f, t_p are unit vectors.
    Target frame not constructible -> None.
    (A representative is added only if it lies in [lo,hi]: solve_wrist outputs joint commands directly, so values outside the limits must never be selectable.
    In practice the filter only adds candidates when an axis is at least 360° wide (with width < 360 the representative is unique). Axes with ±inf
    limits have spec.finite[n] False and are excluded. For an axis of exactly [-180,180] (width 360), q±360 is inside only when q is exactly ∓180;
    base candidates lie in (-180,180] by the atan2/±π formulas, and _clamp_one maps other values back first. Exactly ±180 is rare but reachable,
    also outside the gimbal-lock branch: a pure 180° rotation aligned with an Euler axis gives atan2 with a negative second argument and a first argument
    near ±0, i.e. exactly ±π. The limit filter keeps any such candidate inside the limits, so this is correct behavior.)"""
    U = ortho_cols(t_f, t_p)
    if U is None:
        return None
    base = []                                                # [(q, pinned), ...]
    exact_in = None
    if spec.k == 3:
        M = U @ spec.G_T
        exact_in = False
        for ang in euler_two_solutions(M, spec.axes, spec.proper):
            q0 = [math.degrees(ang[n]) * spec.signs[n] for n in range(3)]
            exact_in = exact_in or _in_lim_exact(spec, q0)
            base.append(_greedy(spec, q0, t_f, t_p, w_f, w_p))
    elif spec.k == 1:
        q0 = [solve_single_axis(spec, [0.0], 0, t_f, t_p, w_f, w_p)]
        base.append(_greedy(spec, q0, t_f, t_p, w_f, w_p))
    else:                                                   # k == 2: global grid reduction
        q0 = [0.0, 0.0]
        solve_two_axes(spec, q0, 0, 1, t_f, t_p, w_f, w_p)
        base.append(_greedy(spec, q0, t_f, t_p, w_f, w_p))
    opp = []                                                 # opposite-end candidates [(q, pinned)], in base order and ascending axis order
    for q, pinned in base:
        for n in sorted(pinned):
            if not spec.finite[n] or spec.hi[n] - spec.lo[n] >= 360.0:
                continue
            q2 = list(q)
            q2[n] = spec.hi[n] if q[n] == spec.lo[n] else spec.lo[n]
            _resolve_free(spec, q2, [m for m in range(spec.k) if m != n], t_f, t_p, w_f, w_p)
            q2, newly = clamp_q(spec, q2)
            opp.append((q2, {n} | set(newly)))
    cands = [(wrist_cost(spec, q, t_f, t_p, w_f, w_p), q, pinned) for q, pinned in base]
    cands += [(wrist_cost(spec, q, t_f, t_p, w_f, w_p), q, pinned) for q, pinned in opp]
    for c, q, pinned in cands[:len(base)]:                   # 2π representatives from base candidates only
        for n in range(spec.k):
            if not spec.finite[n] or n in pinned:
                continue
            for alt in (q[n] - 360.0, q[n] + 360.0):
                if spec.lo[n] <= alt <= spec.hi[n]:
                    q2 = list(q); q2[n] = alt
                    cands.append((c, q2, pinned))
    return [(c, q) for c, q, _ in cands], exact_in


def hysteresis_tau(w_f, w_p, hyst_deg):
    return (w_f + w_p) * (1.0 - math.cos(math.radians(hyst_deg)))


_SEL_TIE_EPS = 1e-9                                                           # tie slack for candidate selection (sum of deg)
# Why: the hysteresis distance Σ|q − q_prev| is structurally often **exactly** equal for two candidates
# (when two Euler branches are pinned to opposite bounds of symmetric limits and the reference angle lies between them, the distances are equal by construction).
# With a strict comparison (<), the ~1e-16 arithmetic difference between the scalar (select_candidate) and batch (_solve_wrist_b)
# paths could break such ties in opposite directions, and since the selected candidate becomes the next q_prev, the paths would keep diverging rather than
# differ for one frame. With the slack, exact ties resolve deterministically to the "earlier candidate" in both paths. It does not mask numerical
# differences: real selection gaps are many orders of magnitude larger than this slack, so no actual decision changes.
# Like _NEWTON_N, it is part of the scalar/batch parity contract; step2_batch imports this constant.

_SEL_COST_EPS = 1e-12                                                         # exact-tie slack for jump selection when tau_jump=None (cost units)
# The jump branch picks, among in-window candidates with "cost ≤ best + τ_jump", the one closest to q_prev. Real calls
# pass the ctx τ_jump (jump_hysteresis_deg 2.5° -> ≈1.43e-3); with tau_jump=None this value becomes the window width, i.e. exact ties only
# (a slack covering the ~1e-15 cost difference between scalar and batch, e.g. two branches that tie exactly at a yzy singularity).
# It is several orders of magnitude below real candidate cost gaps. Like _SEL_TIE_EPS, part of the parity contract; step2_batch imports it.


def select_candidate(cands, q_prev, tau, d_cont=45.0, tau_jump=None):
    """Distance d = Σ|q_n − q_prev,n| (unwrapped) of candidates inside the window c ≤ c* + τ (no q_prev -> reference zero vector, **continuity rule only** (no jump
    branch; the zero vector is an arbitrary reference, so d_min > d_cont is not a 'jump')).
    d_min ≤ d_cont -> continuous: minimal d (tie < _SEL_TIE_EPS -> earlier candidate). With q_prev and d_min > d_cont -> jump: within the near-tie set
    c ≤ best + τ_jump of the window, minimal d (tie -> earlier candidate; branches the cost cannot distinguish are decided by continuity).
    tau_jump None -> _SEL_COST_EPS (exact ties only). Even if τ_jump > τ, out-of-window candidates are not in win, so the effect is min(τ_jump, τ).
    The near-tie boundary c ≤ best + τ_jump has the same property as the τ window boundary (the ~1e-15 cost difference between paths could split a boundary candidate, but real gaps are much larger).
    d_cont is the continuity threshold (default 45°); d_cont = ∞ disables the jump branch."""
    best = min(c for c, _ in cands)
    k = len(cands[0][1])
    ref = q_prev if q_prev is not None else [0.0] * k
    sel = None; sel_d = None; d_min = math.inf; win = []
    for c, q in cands:
        if c <= best + tau:
            d = 0.0
            for n in range(k):
                d += abs(q[n] - ref[n])
            win.append((c, q, d))
            if d < d_min:
                d_min = d
            if sel is None or d < sel_d - _SEL_TIE_EPS:
                sel, sel_d = q, d
    if q_prev is not None and d_min > d_cont:                 # first frame (no q_prev): no jump branch
        lim_c = best + (_SEL_COST_EPS if tau_jump is None else tau_jump)
        sel = None; sel_d = None
        for c, q, d in win:
            if c <= lim_c and (sel is None or d < sel_d - _SEL_TIE_EPS):
                sel, sel_d = q, d
    return list(sel)


def wrist_reachable(spec, cands, exact_in):
    """Reachability test (see the _REACH_TOL comment): k=3 -> exact_in, k<3 -> minimum candidate cost < _REACH_COST_EPS."""
    if spec.k == 3:
        return bool(exact_in)
    return min(c for c, _ in cands) < _REACH_COST_EPS


def solve_wrist(spec, t_f, t_p, q_prev, w_f, w_p, hyst_deg, *, tau=None, d_cont=45.0, tau_jump=None,
                hyst_unreach_deg=None, tau_unreach=None):
    """Wrist IK angles q (deg, signs applied, length k). t_f/t_p: target fingertip/palm in the forearm (wrist parent) frame (normalized here).
    q_prev: previous frame solution (None if absent). Target frame not constructible -> q_prev (0 if absent) unchanged (no exception).
    tau: hysteresis window (None -> hysteresis_tau(w_f, w_p, hyst_deg); compute_arm_head_thetas passes the value computed once in ctx).
    d_cont: continuous/jump threshold (Σ|Δq| deg, see select_candidate; compute_arm_head_thetas passes arm_cfg.wrist_cont_deg).
    tau_jump: near-tie window of the jump branch (None -> exact ties only, see select_candidate; compute_arm_head_thetas passes arm_cfg.wrist_tau_jump).
    hyst_unreach_deg / tau_unreach: selection window for unreachable frames (wrist_reachable False; wrist.unreachable_hysteresis_deg).
    Both None -> bit-identical to the previous behavior (the test is not run at all). tau_unreach takes precedence if given (value computed once in ctx)."""
    tf = unit(t_f); tp = unit(t_p)
    if hyst_unreach_deg is None and tau_unreach is None:
        cands = None if (tf is None or tp is None) else wrist_candidates(spec, tf, tp, w_f, w_p)
        if cands is None:
            return list(q_prev) if q_prev is not None else [0.0] * spec.k
        return select_candidate(cands, q_prev, hysteresis_tau(w_f, w_p, hyst_deg) if tau is None else tau, d_cont,
                                tau_jump)
    r = None if (tf is None or tp is None) else _wrist_candidates_r(spec, tf, tp, w_f, w_p)
    if r is None:
        return list(q_prev) if q_prev is not None else [0.0] * spec.k
    cands, exact_in = r
    if wrist_reachable(spec, cands, exact_in):
        t = hysteresis_tau(w_f, w_p, hyst_deg) if tau is None else tau
    else:
        t = hysteresis_tau(w_f, w_p, hyst_unreach_deg) if tau_unreach is None else tau_unreach
    return select_candidate(cands, q_prev, t, d_cont, tau_jump)
