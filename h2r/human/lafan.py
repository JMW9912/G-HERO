"""Lafan1(Ubisoft) BVH → HumanClip.

In the Lafan rig the zero-rotation pose is not a T-pose but a straight line (every offset along local +X). Therefore
  (1) the per-joint rest world rotation is set from the rig-specific axis convention LAFAN_REST_AXES, and offsets are
      propagated to build a canonical T-pose rest (x=left, y=up, z=forward, Pelvis origin);
  (2) the EE orientation is the FK world rotation relative to rest, R_g · R_restᵀ
      (identity at rest — same meaning as the chain product in the SMPL adapter).
Joint mapping uses the bone-name table LAFAN_JOINTS by default; human_c.lafan_joint_names takes precedence if present.
The rest-axis table can also be overridden with `human_c.lafan_rest_axes` (tokens such as `'+x'`).
Assumption: in the canonical T-pose the palm faces −Y (down) — same as the SMPL default human_hand_axes.
(3) heading: every frame is expressed in the pelvis frame (same as SMPL global_orient=0) — the actor's world yaw and
    pelvis tilt are removed, leaving only upper-body motion relative to the pelvis.
"""
from __future__ import annotations

import numpy as np

from h2r.human.bvh import load_bvh, fk_transforms
from h2r.human.frame import HumanClip
from h2r.human.smoothing import smooth_clip_arrays

CM_TO_M = 0.01                      # Lafan offset/position unit = cm

# semantic name → Lafan bone name. None = no such joint (hands are End Sites, not joints; Step1 does not use human hand indices).
LAFAN_JOINTS = {
    'Pelvis': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Spine3': 'Spine2',
    'Neck': 'Neck', 'Head': 'Head',
    'LeftShoulderBase': None, 'RightShoulderBase': None,
    'LeftCollar': 'LeftShoulder', 'RightCollar': 'RightShoulder',        # Lafan 'Shoulder' = clavicle
    'LeftShoulder': 'LeftArm', 'RightShoulder': 'RightArm',
    'LeftElbow': 'LeftForeArm', 'RightElbow': 'RightForeArm',
    'LeftWrist': 'LeftHand', 'RightWrist': 'RightHand',                  # Lafan 'Hand' = wrist joint
    'LeftHand': None, 'RightHand': None,
}

# world directions (columns) of joint local axes (x,y,z) at rest (canonical T-pose). Rig-specific convention.
_X, _Y, _Z = np.eye(3)
_SPINE = np.column_stack([_Y, _Z, _X])        # spine/head: x→up(+Y), y→forward(+Z), z→left(+X)
_LARM = np.column_stack([_X, -_Z, _Y])        # left arm: bone axis x→left(+X)
_RARM = np.column_stack([-_X, -_Z, -_Y])      # right arm: bone axis x→right(−X)
_LEG = np.column_stack([-_Y, _Z, -_X])        # leg: bone axis x→down(−Y)
LAFAN_REST_AXES = {
    **{n: _SPINE for n in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head')},
    **{n: _LARM for n in ('LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand')},
    **{n: _RARM for n in ('RightShoulder', 'RightArm', 'RightForeArm', 'RightHand')},
    **{n: _LEG for n in ('LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToe',
                         'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToe')},
}

_AXIS_VEC = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def rest_axes_from_tokens(table: dict) -> dict:
    """{'Hips': ['+y','+z','+x'], …} → {'Hips': 3x3} (columns = world directions of local x,y,z). Bad token / non-rotation → ValueError."""
    out = {}
    for bone, toks in table.items():
        if len(toks) != 3:
            raise ValueError(f"lafan rest_axes['{bone}']: 3 tokens required, got {toks}")
        cols = []
        for t in toks:
            t = str(t).strip()
            if len(t) != 2 or t[0] not in "+-" or t[1] not in _AXIS_VEC:
                raise ValueError(f"lafan rest_axes['{bone}']: bad token '{t}' (expected like '+x', '-z')")
            cols.append((1.0 if t[0] == "+" else -1.0) * _AXIS_VEC[t[1]])
        M = np.column_stack(cols)
        if not np.isclose(np.linalg.det(M), 1.0):
            raise ValueError(f"lafan rest_axes['{bone}']: {toks} is not a proper rotation (det={np.linalg.det(M):+.0f})")
        out[bone] = M
    return out


def joint_index_from_names(joints, names_table=None) -> dict:
    """Semantic name → BVH joint index (via the bone-name table). A bone in the table missing from the BVH → ValueError.
    If names_table is given, its key set must equal that of LAFAN_JOINTS exactly (missing or extra keys are errors)."""
    if names_table is not None:
        expected, got = set(LAFAN_JOINTS), set(names_table)
        if got != expected:
            missing, extra = sorted(expected - got), sorted(got - expected)
            raise ValueError(f"lafan: joint-name table must define exactly {sorted(LAFAN_JOINTS)}; missing={missing} extra={extra}")
    table = dict(names_table) if names_table is not None else LAFAN_JOINTS
    by_name = {j.name: i for i, j in enumerate(joints)}
    out = {}
    for sem, bone in table.items():
        if bone is None:
            out[sem] = None
            continue
        if bone not in by_name:
            raise ValueError(f"lafan: bone '{bone}' (for '{sem}') not in BVH; available: {sorted(by_name)}")
        out[sem] = by_name[bone]
    return out


def rest_transforms(joints, rest_axes=None):
    """Build the canonical T-pose. Offsets are propagated with per-joint rest world rotation rot[j] = rest_axes[name].
       return (pos (J,3) Pelvis origin, BVH units; rot (J,3,3)). Bones not in the table inherit the parent rotation (root: identity)."""
    axes = rest_axes if rest_axes is not None else LAFAN_REST_AXES
    J = len(joints)
    rot = np.zeros((J, 3, 3)); pos = np.zeros((J, 3))
    for i, j in enumerate(joints):                                   # parse order = parents before children
        if j.parent >= i:
            raise ValueError("BVH joints must be in parent-first order")
        default = np.eye(3) if j.parent < 0 else rot[j.parent]
        # Bones not in the axes table silently inherit the parent rotation (unlike joint_index_from_names, no error),
        # to tolerate rig variants. Caution: if a bone used as an EE is missing from the table, its rest comes out
        # straight (same rotation as the parent) without raising.
        rot[i] = np.asarray(axes.get(j.name, default), float)
        pos[i] = 0.0 if j.parent < 0 else pos[j.parent] + rot[j.parent] @ j.offset
    return pos, rot


def _ee_bones(joint_index) -> dict:
    """EE key → joint index. If there is no separate hand joint, the wrist joint frame is used (equivalent, since SMPL hand-joint rotation is ~0)."""
    return {'spine': joint_index['Spine3'], 'head': joint_index['Head'],
            'l_hand': joint_index['LeftHand'] if joint_index.get('LeftHand') is not None else joint_index['LeftWrist'],
            'r_hand': joint_index['RightHand'] if joint_index.get('RightHand') is not None else joint_index['RightWrist'],
            'l_forearm': joint_index['LeftElbow'], 'r_forearm': joint_index['RightElbow']}


def load_clip(bvh_path, human_c=None, *, smooth=True, upsample=False) -> HumanClip:
    joints, frames, frame_time = load_bvh(str(bvh_path))
    if frame_time <= 0:
        raise ValueError(f"BVH Frame Time must be > 0, got {frame_time}")
    names_table = getattr(human_c, 'lafan_joint_names', None) if human_c is not None else None
    joint_index = joint_index_from_names(joints, names_table)
    root = joint_index['Pelvis']
    if joints[root].parent != -1:
        raise ValueError(f"lafan: joint_index['Pelvis']={root} is not the parsed BVH root "
                          f"(joints[{root}].parent={joints[root].parent}, expected -1)")
    tok = getattr(human_c, 'lafan_rest_axes', None) if human_c is not None else None
    rest_axes = rest_axes_from_tokens(tok) if tok else LAFAN_REST_AXES
    rest_pos, rest_rot = rest_transforms(joints, rest_axes)
    ee_bones = _ee_bones(joint_index)
    for k, bi in ee_bones.items():
        if joints[bi].name not in rest_axes:
            raise ValueError(f"lafan: EE bone '{joints[bi].name}' ({k}) has no entry in rest axes table")
    xyz, rot = fk_transforms(joints, frames)                          # (F,J,3), (F,J,3,3) world
    # ── heading normalization (same meaning as global_orient=0 in the SMPL adapter): express every frame in the pelvis frame.
    #    C(t) = R_rest[root] · R_g[root](t)ᵀ  — world rotation taking the current pelvis frame back to the canonical rest pelvis frame.
    #    At the rest (T-pose) frame C = I, so points equal rest_points and EE rotations are identity.
    C = rest_rot[root][None] @ np.swapaxes(rot[:, root], 1, 2)        # (F,3,3)
    pts = np.einsum('fij,fkj->fki', C, xyz - xyz[:, [root], :]) * CM_TO_M   # (F,J,3) pelvis origin, pelvis frame
    ee = {k: C @ rot[:, bi] @ rest_rot[bi].T for k, bi in ee_bones.items()}   # rest → current rotation (pelvis frame)
    fps = 1.0 / float(frame_time)
    if smooth:
        filt = getattr(human_c, 'ee_ori_filter_hz', None) if human_c is not None else None
        pts, ee, fps = smooth_clip_arrays(pts, ee, fps, upsample=upsample, ee_ori_filter_hz=filt)
    return HumanClip(points=np.asarray(pts, float), ee_ori={k: np.asarray(v, float) for k, v in ee.items()},
                     rest_points=np.asarray(rest_pos * CM_TO_M, float), joint_index=joint_index,
                     fps=float(fps), source="lafan")
