"""Safety filter — causal per-frame filter applied to the Step2 IK output.
Order (point2robot.step2_frame): dir/offset(+limit) → slew-rate."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def wrap_to_pi(a):
    # wrap to (-pi, pi]
    return (a + np.pi) % (2*np.pi) - np.pi


def apply_theta_with_config(*thetas, config, clamping=True):
    results = []
    for i, theta in enumerate(thetas, 1):
        dir_key = f"theta{i}_dir"
        limit_key = f"theta{i}_limit"

        # direction (p/m)
        direction = config.get(dir_key, 'p')
        if direction == 'm':
            theta = -theta

        # rest_offset: URDF rest (= motor 0) correction — after dir, before clamp (real = dir(θ) − Δ); clamp after conversion
        theta = theta - config.get(f"theta{i}_offset", 0.0)

        if clamping == True:
            # clamp to the limits [min, max]
            limits = config.get(limit_key, None)
            if limits:
                low, high = limits
                if theta < low:
                    theta = low
                elif theta > high:
                    theta = high

        results.append(theta)
    return results


def theta_arrays_from_config(config: dict, D: int):
    """Expand theta{i}_dir/_offset/_limit (i=1..D) into arrays up front. No limit / empty list → ±inf."""
    sign = np.ones(D); offset = np.zeros(D); lo = np.full(D, -np.inf); hi = np.full(D, np.inf)
    for i in range(1, D + 1):
        if config.get(f"theta{i}_dir", 'p') == 'm':
            sign[i - 1] = -1.0
        offset[i - 1] = float(config.get(f"theta{i}_offset", 0.0))
        limits = config.get(f"theta{i}_limit", None)
        if limits:
            lo[i - 1], hi[i - 1] = float(limits[0]), float(limits[1])
    return SimpleNamespace(sign=sign, offset=offset, lo=lo, hi=hi)


def apply_theta_arrays(thetas, arr, clamping=True):
    """Same values as apply_theta_with_config (list of Python floats). Scalar path that keeps the loop but drops the dict lookups."""
    sign, offset, lo, hi = arr.sign, arr.offset, arr.lo, arr.hi
    out = []
    for i in range(len(thetas)):
        theta = thetas[i]
        if sign[i] < 0:
            theta = -theta
        theta = theta - offset[i]
        if clamping:
            if theta < lo[i]:
                theta = lo[i]
            elif theta > hi[i]:
                theta = hi[i]
        out.append(theta)
    return out


def apply_slew_rate_limit(thetas_deg, prev_thetas_deg, max_step_deg_list):
    """
    Slew rate limiter: moves toward the target without hold, limiting only the speed.
    max_step_deg_list: per-motor maximum change (deg)
    """
    if prev_thetas_deg is None:
        return list(thetas_deg)
    out = []
    for cur, prev, step in zip(thetas_deg, prev_thetas_deg, max_step_deg_list):
        d = cur - prev
        if d > step:
            out.append(prev + step)
        elif d < -step:
            out.append(prev - step)
        else:
            out.append(cur)
    return out
