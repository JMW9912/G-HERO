"""Closed-form solution for a 2-axis pair whose rest link is not parallel to the joint_type C axis.
Paden-Kahan subproblem 2 with principal axes e_i1 ⟂ e_i2. With φk = sk·θk, solves R(e_i1, φ1)·R(e_i2, φ2)·r = p (r and p are unit vectors in the solve frame).
step2_batch._sp2_b is the batched version of the same formula (Step2 parity 1e-9°); change both together."""
import math
from h2r.retarget.safety import wrap_to_pi

_IDX = {'x': 0, 'y': 1, 'z': 2}


def c_axis(jt_str):
    """C field of joint_type 'A_B_C_D' (zero-angle link direction of the standard 2-axis formula) -> local unit vector tuple."""
    tok = jt_str.split('_')[2]
    v = [0.0, 0.0, 0.0]
    v[_IDX[tok[-1]]] = -1.0 if tok.startswith('m') else 1.0
    return (v[0], v[1], v[2])


def _cross_e(i, v):
    """e_i × v (component form)."""
    x, y, z = v
    if i == 0:
        return (0.0, -z, y)
    if i == 1:
        return (z, 0.0, -x)
    return (-y, x, 0.0)


def sp2_pair(i1, s1, i2, s2, r, p, ref1, ref2, eps=1e-9):
    """Of the two solutions, pick the one with smaller Σ|wrap(θ − ref)| (tie: first solution base+d) -> (θ1, θ2, sing) rad.
    Unreachable targets (|p·e1| > ρ) clip the acos argument, giving the nearest solution. sing = p or that solution's v is parallel
    to e_i1 (θ1 undefined) -> θ1 = 0; the caller replaces it with the singularity-hold state."""
    r_a2 = r[i2]
    rperp = [r[0], r[1], r[2]]; rperp[i2] = 0.0
    c2 = _cross_e(i2, rperp)
    A = rperp[i1]; B = c2[i1]; c = p[i1]
    rho = math.hypot(A, B)
    if rho < 1e-12:
        phis2 = (0.0,)
    else:
        base = math.atan2(B, A)
        d = math.acos(max(-1.0, min(1.0, c / rho)))
        phis2 = (base + d, base - d)
    pp = [p[0], p[1], p[2]]; pp[i1] = 0.0
    npp = math.sqrt(pp[0] * pp[0] + pp[1] * pp[1] + pp[2] * pp[2])
    j1, j2 = (i1 + 1) % 3, (i1 + 2) % 3
    best = None
    for f2 in phis2:
        cf = math.cos(f2); sf = math.sin(f2)
        v = [cf * rperp[0] + sf * c2[0], cf * rperp[1] + sf * c2[1], cf * rperp[2] + sf * c2[2]]
        v[i2] = v[i2] + r_a2
        v[i1] = 0.0
        nvp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        sing = nvp < eps or npp < eps
        if sing:
            f1 = 0.0
        else:
            f1 = math.atan2(v[j1] * pp[j2] - v[j2] * pp[j1], v[0] * pp[0] + v[1] * pp[1] + v[2] * pp[2])
        t1 = s1 * wrap_to_pi(f1); t2 = s2 * wrap_to_pi(f2)
        dist = abs(wrap_to_pi(t1 - ref1)) + abs(wrap_to_pi(t2 - ref2))
        if best is None or dist < best[0]:
            best = (dist, t1, t2, sing)
    return best[1], best[2], best[3]
