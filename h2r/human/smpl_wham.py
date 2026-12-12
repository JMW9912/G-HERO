"""WHAM output (pkl, SMPL pose) → HumanClip."""
from __future__ import annotations

import os

import numpy as np

from h2r.config import REPO_ROOT
from h2r.human.frame import HumanClip
from h2r.human.orientation import calculate_ee_orientations
from h2r.human.smoothing import smooth_clip_arrays

DEFAULT_SMPL_PATH = REPO_ROOT / "data" / "body_models" / "smpl" / "SMPL_NEUTRAL.pkl"


def default_smpl_path():
    """Default SMPL model path: env var G_HERO_SMPL_MODEL > <repo>/data/body_models/smpl/SMPL_NEUTRAL.pkl."""
    return os.environ.get("G_HERO_SMPL_MODEL") or DEFAULT_SMPL_PATH


def load_clip(pkl_path, human_c, *, smpl_model_path=None, fps=30.0,
              smooth=True, preprocess="None") -> HumanClip:
    import joblib
    import torch
    from smplx import SMPL

    if smpl_model_path is None:
        smpl_model_path = default_smpl_path()
    data = joblib.load(str(pkl_path))[0]
    smpl = SMPL(model_path=str(smpl_model_path), gender="neutral")
    smpl_pose = torch.tensor(data["pose"])                                   # (F,72)
    zero_pose = torch.zeros((1, 72), dtype=smpl_pose.dtype, device=smpl_pose.device)
    smpl_pose = torch.cat([zero_pose, smpl_pose], dim=0)                     # rest + F
    num_frames = smpl_pose.shape[0]
    smpl_betas = torch.zeros((num_frames, 10))
    smpl_trans = torch.zeros((num_frames, 3))
    smpl_pose[:, 0:3] = 0.0
    if preprocess == "spine":
        smpl_pose[:, 9:12] = 0.0; smpl_pose[:, 18:21] = 0.0; smpl_pose[:, 27:30] = 0.0

    out = smpl.forward(body_pose=smpl_pose[:, 3:], global_orient=smpl_pose[:, :3],
                       betas=smpl_betas, transl=smpl_trans)
    joints = out.joints[:, :24, :]
    joints = joints - joints[:, 0:1, :]                                      # Pelvis origin
    joints = joints.detach().cpu().numpy().astype(np.float64)

    ee = calculate_ee_orientations(smpl_pose[1:, :], human_c.smpl_kinematic_chain, human_c.smpl_joint_index)
    ee = {k: np.asarray(v, dtype=np.float64) for k, v in ee.items()}
    rest, pts = joints[0], joints[1:]
    if smooth:
        pts, ee, fps = smooth_clip_arrays(pts, ee, fps, ee_ori_filter_hz=getattr(human_c, "ee_ori_filter_hz", None))
    return HumanClip(points=pts, ee_ori=ee, rest_points=rest,
                     joint_index=dict(human_c.smpl_joint_index), fps=float(fps), source="smpl_wham")
