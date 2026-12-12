"""Smoothing — batch only (Butterworth filtfilt, upsampling) and causal (OneEuro)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp


def upsample_motion(data, input_fps, output_fps):
    """
    Upsample motion position data from a lower to a higher FPS.
    PCHIP interpolation: no overshoot, continuous velocity (no kinks), passes through the original keyframes.

    Parameters
    ----------
    data       : np.ndarray, shape (N_frames, ...)
    input_fps  : float
    output_fps : float  (must be greater than input_fps)

    Returns
    -------
    np.ndarray, shape (N_out_frames, ...)
    """
    N = data.shape[0]
    if N < 2:
        raise ValueError("at least 2 frames are required.")
    if output_fps <= input_fps:
        raise ValueError(f"output_fps ({output_fps}) must be > input_fps ({input_fps}).")

    t_in  = np.linspace(0.0, (N - 1) / input_fps, N)
    N_out = int(round((N - 1) * output_fps / input_fps)) + 1
    t_out = np.linspace(0.0, (N - 1) / input_fps, N_out)

    orig_shape = data.shape
    f = PchipInterpolator(t_in, data.reshape(N, -1), axis=0)
    return f(t_out).reshape(N_out, *orig_shape[1:])


def upsample_rotations(rot_mats, input_fps, output_fps):
    """
    Upsample an array of rotation matrices with SLERP.
    Every output frame is a valid rotation matrix (SO(3)).

    Parameters
    ----------
    rot_mats   : np.ndarray, shape (N_frames, 3, 3)
    input_fps  : float
    output_fps : float  (must be greater than input_fps)

    Returns
    -------
    np.ndarray, shape (N_out_frames, 3, 3)
    """
    N = rot_mats.shape[0]
    if N < 2:
        raise ValueError("at least 2 frames are required.")
    if output_fps <= input_fps:
        raise ValueError(f"output_fps ({output_fps}) must be > input_fps ({input_fps}).")

    t_in  = np.linspace(0.0, (N - 1) / input_fps, N)
    N_out = int(round((N - 1) * output_fps / input_fps)) + 1
    t_out = np.linspace(0.0, (N - 1) / input_fps, N_out)

    rotations = Rotation.from_matrix(rot_mats)
    slerp_fn  = Slerp(t_in, rotations)
    return slerp_fn(t_out).as_matrix()          # (N_out, 3, 3)


def smooth_motion_butterworth(data, fps, cutoff_hz=6.0, order=4):
    """
    Butterworth zero-phase low-pass smoothing filter.
    filtfilt (forward + backward pass) gives zero phase delay.

    Parameters
    ----------
    data      : np.ndarray, shape (N_frames, ...)
    fps       : float — data FPS
    cutoff_hz : float — cutoff frequency (Hz). Suggested SMPL=6.0, BVH=10.0.
    order     : int   — filter order (effectively 2×order with filtfilt). Default 4.

    Returns
    -------
    np.ndarray, same shape as the input
    """
    nyquist = fps / 2.0
    if cutoff_hz >= nyquist:
        raise ValueError(f"cutoff_hz({cutoff_hz}) >= Nyquist({nyquist}). "
                         f"cutoff_hz must be < {nyquist}.")

    normal_cutoff = cutoff_hz / nyquist          # normalized frequency [0, 1]
    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    orig_shape = data.shape
    data_2d = data.reshape(orig_shape[0], -1)    # (N_frames, N_features)
    smoothed_2d = filtfilt(b, a, data_2d, axis=0)
    return smoothed_2d.reshape(orig_shape)


def _orth(R):
    """Nearest rotation matrices (SVD, with the determinant sign fixed to +1). R: (N, 3, 3)."""
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)[None].repeat(len(R), 0); D[:, 2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def filter_ee_ori(ee_ori, fps, cutoff_hz):
    """Input-rotation filter: the 9 elements of every EE rotation array (hands, forearms, head, spine) get the same
    zero-phase Butterworth low-pass as the points (order 4, cutoff `cutoff_hz`), then each frame is projected back
    to a rotation matrix (_orth). Returns a new dict."""
    return {k: _orth(smooth_motion_butterworth(np.asarray(v, float), fps, cutoff_hz=cutoff_hz, order=4))
            for k, v in ee_ori.items()}


def smooth_clip_arrays(points, ee_ori, fps, *, cutoff_hz=4.0, order=4, upsample=False, output_fps=120,
                       ee_ori_filter_hz=None):
    """Smooth (and optionally upsample) clip points and EE rotations; the rest frame is not included. ee_ori is returned as a new dict.
    ee_ori_filter_hz: cutoff (Hz) of the input-rotation filter (filter_ee_ori), applied to ee_ori first; None or 0 = off
    (EE rotations are then only copied, or resampled when upsampling)."""
    if ee_ori_filter_hz:
        ee_ori = filter_ee_ori(ee_ori, fps, float(ee_ori_filter_hz))
    out_pts = smooth_motion_butterworth(points, fps, cutoff_hz=cutoff_hz, order=order)
    out_ee = {k: np.array(v, copy=True) for k, v in ee_ori.items()}
    out_fps = fps
    if upsample:
        out_pts = upsample_motion(out_pts, fps, output_fps)
        out_fps = output_fps
        out_ee = {k: upsample_rotations(v, fps, output_fps) for k, v in out_ee.items()}
    return out_pts, out_ee, out_fps


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """Per-channel filter for arrays of any shape. `filter(x, t)` → same shape."""

    def __init__(self, min_cutoff=1.0, beta=1.0, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._t = None          # previous timestamp (s)
        self._x = None          # previous filtered value
        self._dx = None         # previous filtered derivative

    def reset(self):
        self._t = self._x = self._dx = None

    def set_params(self, min_cutoff=None, beta=None):
        if min_cutoff is not None:
            self.min_cutoff = float(min_cutoff)
        if beta is not None:
            self.beta = float(beta)

    def filter(self, x, t):
        x = np.asarray(x, float)
        if self._x is None:                 # first frame — pass through
            self._t, self._x = float(t), x.copy()
            self._dx = np.zeros_like(x)
            return x
        dt = float(t) - self._t
        if dt <= 0:                         # no time elapsed → keep previous value
            return self._x
        # low-pass the derivative (velocity) first
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx
        # raise cutoff with speed → fast motion is smoothed less (lower lag)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._t, self._x, self._dx = float(t), x_hat, dx_hat
        return x_hat
