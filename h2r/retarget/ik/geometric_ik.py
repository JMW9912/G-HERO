"""Geometric IK formulas (URDF joint_type string -> atan2 formulas)."""
import math
import numpy as np
from itertools import product
from typing import Dict, Tuple, Optional

AXES = ("x", "y", "z")
_AXIS_VEC = {
    "x":  np.array([1., 0., 0.]),  "mx": np.array([-1., 0., 0.]),
    "y":  np.array([0., 1., 0.]),  "my": np.array([0., -1., 0.]),
    "z":  np.array([0., 0., 1.]),  "mz": np.array([0., 0., -1.]),
}

# Levi-civita symbol: Even (cyclic) permutations of (x, y, z) -> epsilon = +1, Odd permutations -> epsilon = -1
EVEN_PERMUTATIONS = {("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")}

def _parse_joint_type(jt: str):
    """
    "mxmy_s_mx_M" → ("2dof", "mxmy_s_mx")
    "y_N_mx_M"    → ("1dof", ("y", "mx"))

    The D field (M/A) is ignored here; the branch is passed separately as a solve_ik() argument.
    """
    parts = jt.strip().split("_")
    if len(parts) < 4:
        raise ValueError(f"invalid joint_type format: '{jt}' (expected A_B_C_D)")
    A, B, C = parts[0], parts[1], parts[2]   # D=parts[-1] ignored
    if B == "N":
        return "1dof", (A, C)
    return "2dof", f"{A}_{B}_{C}"

def parse_axis_token(token: str) -> Tuple[str, int]:
    """
    Parse a single axis token 
        'x'  -> ('x', +1)
        'mx' -> ('x', -1)
    """
    if token.startswith("m"):
        return token[1], -1
    return token, +1

def split_axis_pair(token: str) -> Tuple[str, str]:
    """
    Split the first portion of a case name into two axis tokens.
        'mzmx'  -> ('mz', 'mx')
        'yx'    -> ('y',  'x')
    """
    # Axis1
    if token.startswith("m"):
        axis1, rest = token[:2], token[2:]
    else:
        axis1, rest = token[:1], token[1:]
    # Axis2 (whatever remains)
    return axis1, rest

def epsilon(alpha: str, beta: str, delta: str) -> int:
    """Levi-Civita sign of permutation (alpha, beta, delta) over (x, y, z)."""
    return +1 if (alpha, beta, delta) in EVEN_PERMUTATIONS else -1

def parse_case_name(name: str) -> Dict:
    """
    Parse a case name like 'mxy_s_mx' into its metadata dict:
        {
            'alpha': 'x', 's1': -1,
            'beta':  'y', 's2': +1,
            'delta': 'z',
            'gamma': 'x', 'sl': -1,
            'case': 's', 'eps': +1,
        }
    """
    parts = name.split("_")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid case name '{name}': expected "
            f"'<axes>_<s|c>_<link>' format."
        )
    axes_part, case_type, link_part = parts

    if case_type not in ("s", "c"):
        raise ValueError(
            f"Invalid case '{case_type}' in '{name}': must be 's' or 'c'."
        )

    axis1_tok, axis2_tok = split_axis_pair(axes_part)
    alpha, s1 = parse_axis_token(axis1_tok)
    beta,  s2 = parse_axis_token(axis2_tok)
    gamma, sl = parse_axis_token(link_part)

    # Sanity: axes must be orthogonal (different letters)
    if alpha == beta:
        raise ValueError(
            f"In '{name}': axes alpha and beta cannot be the same axis "
            f"(both '{alpha}')."
        )

    # The third (remaining) axis
    delta = next(a for a in AXES if a != alpha and a != beta)

    # Link must be perpendicular to the 2nd rotation axis -> gamma != beta
    if gamma == beta:
        raise ValueError(
            f"In '{name}': link axis '{gamma}' must be perpendicular "
            f"to second rotation axis '{beta}'."
        )

    # Determine s/c consistency
    if case_type == "s" and gamma != alpha:
        raise ValueError(
            f"In '{name}': declared 's' case but link axis '{gamma}' "
            f"is not equal to first rotation axis '{alpha}'."
        )
    if case_type == "c" and gamma != delta:
        raise ValueError(
            f"In '{name}': declared 'c' case but link axis '{gamma}' "
            f"is not the third axis '{delta}'."
        )

    eps = epsilon(alpha, beta, delta)

    return {
        "alpha": alpha, "s1": s1,
        "beta":  beta,  "s2": s2,
        "delta": delta,
        "gamma": gamma, "sl": sl,
        "case":  case_type,
        "eps":   eps,
    }

# ---------------------------------------------------------------------------
# Generalized IK formula
# ---------------------------------------------------------------------------

def generate_ik_entry(name: str) -> Dict:
    """
    Case 's' (gamma = alpha):
      r       = hypot(P_beta, P_delta)
      theta2  = atan2(+r,              ,  s_l       * P_alpha)
      theta1  = atan2(s1*s2*sl * P_beta, -s2*sl*eps * P_delta )

    Case 'c' (gamma = delta):
      r       = hypot(P_beta, P_delta)
      theta2  = atan2(s2*sl*eps * P_alpha,           +r       )
      theta1  = atan2(-s1*sl*eps * P_beta,  sl      * P_delta)
    """
    m = parse_case_name(name)
    alpha, beta, delta = m["alpha"], m["beta"], m["delta"]
    s1, s2, sl, eps    = m["s1"], m["s2"], m["sl"], m["eps"]
    case               = m["case"]
    r_axes = (beta, delta)

    if case == "s":
        # theta2 = atan2(+r, sl * P_alpha)
        theta2 = ("r", +1, alpha, sl)
        # theta1 = atan2(s1*s2*sl * P_beta, -s2*sl*eps * P_delta)
        theta1 = (beta, s1 * s2 * sl, delta, -s2 * sl * eps)
        branch = "pi_m"
    else:  # 'c'
        # theta2 = atan2(s2*sl*eps * P_alpha, +r)
        theta2 = (alpha, s2 * sl * eps, "r", +1)
        # theta1 = atan2(-s1*sl*eps * P_beta, sl * P_delta)
        theta1 = (beta, -s1 * sl * eps, delta, sl)
        branch = "pi_pi"

    return {
        "theta1": theta1,
        "r":      r_axes,
        "theta2": theta2,
        "branch": branch,
    }

def _solve_1dof_ik(axis_tok: str, link_tok: str, P) -> float:
    """
    Angle (rad) of a single rotation axis (axis_tok) that aligns the link (link_tok) with direction P.
    P is projected onto the plane normal to the axis, then the signed angle is computed.
    """
    ax = _AXIS_VEC[axis_tok]; lv = _AXIS_VEC[link_tok]
    px, py, pz = float(P[0]), float(P[1]), float(P[2])
    pa = px*ax[0] + py*ax[1] + pz*ax[2]
    P_perp = (px - pa*ax[0], py - pa*ax[1], pz - pa*ax[2])
    la = lv[0]*ax[0] + lv[1]*ax[1] + lv[2]*ax[2]
    l_perp = (lv[0] - la*ax[0], lv[1] - la*ax[1], lv[2] - la*ax[2])
    n_p = math.sqrt(P_perp[0]**2 + P_perp[1]**2 + P_perp[2]**2)
    n_l = math.sqrt(l_perp[0]**2 + l_perp[1]**2 + l_perp[2]**2)
    if n_p < 1e-9 or n_l < 1e-9:
        return 0.0
    P_perp = (P_perp[0]/n_p, P_perp[1]/n_p, P_perp[2]/n_p)
    l_perp = (l_perp[0]/n_l, l_perp[1]/n_l, l_perp[2]/n_l)
    cos_t = l_perp[0]*P_perp[0] + l_perp[1]*P_perp[1] + l_perp[2]*P_perp[2]
    cos_t = -1.0 if cos_t < -1.0 else (1.0 if cos_t > 1.0 else cos_t)
    cx = l_perp[1]*P_perp[2] - l_perp[2]*P_perp[1]
    cy = l_perp[2]*P_perp[0] - l_perp[0]*P_perp[2]
    cz = l_perp[0]*P_perp[1] - l_perp[1]*P_perp[0]
    sin_t = cx*ax[0] + cy*ax[1] + cz*ax[2]
    return math.atan2(sin_t, cos_t)


def solve_geometric_IK_from_entry(entry, Px: float, Py: float, Pz: float,
                                   branch_main: bool = True):
    """
    IK from a pre-computed entry loaded from the config.
    entry : dict  — config ik_formula[joint_name]
        {"theta1": [a,sa,b,sb], "r": [p,q], "theta2": [a,sa,b,sb], "branch": str}
    branch_main=True  → Branch 1 (main solution, sin θ₂ ≥ 0)
    branch_main=False → Branch 2 (alter solution)
      pi_m  case: θ₂ → −θ₂,       θ₁ → θ₁ + π
      pi_pi case: θ₂ → π − θ₂,    θ₁ → θ₁ + π
    """
    P = {"x": Px, "y": Py, "z": Pz}
    r = math.hypot(P[entry["r"][0]], P[entry["r"][1]])

    def _ev(axis, sign):
        return sign * (r if axis == "r" else P[axis])

    t1 = entry["theta1"]
    theta1 = math.atan2(_ev(t1[0], t1[1]), _ev(t1[2], t1[3]))

    t2 = entry["theta2"]
    theta2 = math.atan2(_ev(t2[0], t2[1]), _ev(t2[2], t2[3]))

    if not branch_main:
        if entry["branch"] == "pi_m":
            theta2 = -theta2
            theta1 = theta1 + math.pi
        else:  # "pi_pi"
            theta2 = math.pi - theta2
            theta1 = theta1 + math.pi

    return theta1, theta2

def solve_geometric_IK(case_name: str, Px: float, Py: float, Pz: float,
                    branch_main: bool = True) -> Tuple[float, float]:
    """
    Closed-form IK: given target point P on the unit sphere, return (θ₁, θ₂) in radians.

    branch_main=True  → Branch 1 (main solution, sin θ₂ ≥ 0)
    branch_main=False → Branch 2 (alter solution)
      pi_m  case: θ₂ → −θ₂,       θ₁ → θ₁ + π
      pi_pi case: θ₂ → π − θ₂,    θ₁ → θ₁ + π
    """
    entry = generate_ik_entry(case_name)
    P = {"x": Px, "y": Py, "z": Pz}
    r = math.hypot(P[entry["r"][0]], P[entry["r"][1]])

    def _ev(axis, sign):
        return sign * (r if axis == "r" else P[axis])

    t1 = entry["theta1"]
    theta1 = math.atan2(_ev(t1[0], t1[1]), _ev(t1[2], t1[3]))

    t2 = entry["theta2"]
    theta2 = math.atan2(_ev(t2[0], t2[1]), _ev(t2[2], t2[3]))

    if not branch_main:
        if entry["branch"] == "pi_m":
            theta2 = -theta2
            theta1 = theta1 + math.pi
        else:  # "pi_pi"
            theta2 = math.pi - theta2
            theta1 = theta1 + math.pi

    return theta1, theta2


def build_ik_formula_section(joint_type_dict: dict) -> dict:
    """
    Pre-compute the IK formulas of the 2-DoF joints in a config joint_type dict.
    The return value can be used directly as the ik_formula section of the config YAML.

    Parameters
    ----------
    joint_type_dict : dict  — full robot_config.joint_type
        e.g. {"R_shoulder": "mxy_s_mx_M", "L_elbow": "xz_s_x_M", ...}

    Returns
    -------
    dict
        {"R_shoulder": {"theta1": [...], "r": [...], "theta2": [...], "branch": "..."}, ...}
        null, 1-DoF (B="N") and Euler-type (B not s/c) joints are skipped.
        Tuples are converted to lists (YAML serialization).

    Example (in a config generation script):
        joint_types = cfg["joint_type"]
        cfg["ik_formula"] = build_ik_formula_section(joint_types)
        # cfg is the top-level dict of config/robots/<robot>.yaml (robot-specific keys only; control/human are separate files)
    """
    result = {}
    for joint_name, jt_str in joint_type_dict.items():
        if jt_str is None:
            continue
        jt_clean = str(jt_str).split("#")[0].strip()
        parts = jt_clean.split("_")
        if len(parts) < 4:
            continue
        B = parts[1]
        if B not in ("s", "c"):   # skip N (1-DoF), Euler-type, etc.
            continue
        case_name = "_".join(parts[:3])
        try:
            entry = generate_ik_entry(case_name)   # defined in this file
        except (ValueError, KeyError):
            continue
        result[joint_name] = {
            "theta1": list(entry["theta1"]),
            "r":      list(entry["r"]),
            "theta2": list(entry["theta2"]),
            "branch": entry["branch"],
        }
    return result
