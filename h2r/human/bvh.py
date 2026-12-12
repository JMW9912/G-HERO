"""BVH (CMU MoCap) → HumanClip."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from h2r.human.frame import HumanClip
from h2r.human.orientation import calculate_ee_orientations, calculate_spine_orientations_manual_xy
from h2r.human.smoothing import smooth_clip_arrays


# -----------------------------
# Rotation helpers
# -----------------------------
def rot_x(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s,  c]], dtype=float)

def rot_y(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]], dtype=float)

def rot_z(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=float)

ROT_FUNCS = {
    "Xrotation": rot_x,
    "Yrotation": rot_y,
    "Zrotation": rot_z,
}

def apply_euler_from_channels(channel_names, channel_values) -> np.ndarray:
    """
    Apply rotations in the order listed in the BVH CHANNELS line.
    The order can differ between BVH files, so following the channel order as written is the safe choice.
    """
    R = np.eye(3)
    for ch, v in zip(channel_names, channel_values):
        if ch in ROT_FUNCS:
            # Right multiplication: R = R @ R_axis
            # Some implementations use a different left/right multiplication convention;
            # accumulating rotations in channel order is the most common BVH practice.
            R = R @ ROT_FUNCS[ch](v)
    return R

# -----------------------------
# 3) frames(T,C) + joints meta -> rotvec(T,J,3)
# -----------------------------
def frames_to_local_rotvec(frames: np.ndarray, joints) -> np.ndarray: # convert BVH (z_pos, y_pos, x_pos, z_deg, y_deg, x_deg, ...) channel data to axis-angle
    T, C = frames.shape
    J = len(joints)
    rotvec = np.zeros((T, J, 3), dtype=float)

    for j_idx, j in enumerate(joints):
        rot_cols, axes = [], []
        for k, ch in enumerate(j.channels):
            if ch.endswith("rotation"):
                rot_cols.append(j.channel_start + k); axes.append(ch[0])
        if not rot_cols: continue
        seq = ''.join(axes).upper()   # intrinsic = same as channel order
        ang = frames[:, rot_cols]     # (T, n) deg
        rotvec[:, j_idx] = R.from_euler(seq, ang, degrees=True).as_rotvec()

    return rotvec

# -----------------------------
# BVH data structures
# -----------------------------
class Joint:
    def __init__(self, name, parent=-1):
        self.name = name
        self.parent = parent
        self.children = []
        self.offset = np.zeros(3, dtype=float)
        self.channels = []          # e.g. ["Xposition","Yposition","Zposition","Zrotation","Xrotation","Yrotation"]
        self.channel_start = None   # global channel index start in MOTION row

def load_bvh(path: str):
    """
    Returns:
      joints: list[Joint] in parse order
      frames: np.ndarray shape (T, C) where C = total channels
      frame_time: float
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.rstrip("\n") for ln in f]

    # --- Parse hierarchy ---
    joints = []
    stack = []           # joint indices stack
    channel_cursor = 0
    i = 0

    def new_joint(name, parent_idx):
        j = Joint(name, parent=parent_idx)
        idx = len(joints)
        joints.append(j)
        if parent_idx >= 0:
            joints[parent_idx].children.append(idx)
        return idx

    # Expect "HIERARCHY"
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    if i >= len(lines) or lines[i].strip().upper() != "HIERARCHY":
        raise ValueError("BVH parse error: missing HIERARCHY")
    i += 1

    # Parse until MOTION
    while i < len(lines):
        tok = lines[i].strip()
        if tok.upper() == "MOTION":
            break

        parts = tok.split()
        if not parts:
            i += 1
            continue

        head = parts[0].upper()

        if head == "ROOT":
            name = parts[1]
            idx = new_joint(name, parent_idx=-1)
            stack.append(idx)
            i += 1

        elif head == "JOINT":
            name = parts[1]
            parent = stack[-1]
            idx = new_joint(name, parent_idx=parent)
            stack.append(idx)
            i += 1

        elif head == "END":
            # "End Site" is usually a terminal point with only an offset (end-effector position), not a joint.
            # The joint count J excludes End Sites, so they are not added to joints.
            i += 1  # next line should be "{"
            # consume until matching "}"
            # read OFFSET inside
            while i < len(lines) and lines[i].strip() != "{":
                i += 1
            if i < len(lines) and lines[i].strip() == "{":
                i += 1
            # find OFFSET
            while i < len(lines):
                t2 = lines[i].strip()
                if t2.upper().startswith("OFFSET"):
                    # ignore but could be stored if needed
                    i += 1
                elif t2 == "}":
                    i += 1
                    break
                else:
                    i += 1

        elif tok == "{":
            i += 1

        elif tok == "}":
            stack.pop()
            i += 1

        elif head == "OFFSET":
            # OFFSET x y z
            idx = stack[-1]
            joints[idx].offset = np.array(list(map(float, parts[1:4])), dtype=float)
            i += 1

        elif head == "CHANNELS":
            # CHANNELS n <names...>
            idx = stack[-1]
            n = int(parts[1])
            ch_names = parts[2:2+n]
            joints[idx].channels = ch_names
            joints[idx].channel_start = channel_cursor
            channel_cursor += n
            i += 1

        else:
            i += 1

    ### MOTION
    if i >= len(lines) or lines[i].strip().upper() != "MOTION":
        raise ValueError("BVH parse error: missing MOTION")
    i += 1

    # --- Parse motion header ---
    # Frames: N
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    if i >= len(lines) or not lines[i].strip().lower().startswith("frames:"):
        raise ValueError("BVH parse error: missing Frames:")
    T = int(lines[i].split(":")[1].strip())
    i += 1

    # Frame Time: dt
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    if i >= len(lines) or "frame time" not in lines[i].strip().lower():
        raise ValueError("BVH parse error: missing Frame Time:")
    frame_time = float(lines[i].split(":")[1].strip())
    i += 1

    C = channel_cursor
    frames = np.zeros((T, C), dtype=float)

    # --- Read frame rows ---
    t = 0
    while i < len(lines) and t < T:
        row = lines[i].strip()
        i += 1
        if row == "":
            continue
        vals = row.split()
        if len(vals) != C:
            raise ValueError(f"BVH parse error: frame {t} has {len(vals)} values, expected {C}")
        frames[t] = np.array(list(map(float, vals)), dtype=float)
        t += 1

    if t != T:
        raise ValueError(f"BVH parse error: expected {T} frames, got {t}")

    return joints, frames, frame_time # joints: Joint objects (parent/children, offset, ...), frames: channel values, frame_time: seconds per frame

def remove_joint_rotations(motion_data, target_joints):
    """
    Set the rotation channels of the given joints to zero in the motion data.
    """
    modified_data = motion_data.copy()

    for joint_idx in target_joints:
        # start column of joint N's rotation data: (N+1) * 3
        start_idx = (joint_idx + 1) * 3
        # rotation data has 3 axes (X, Y, Z), so end = start + 3
        end_idx = start_idx + 3
        modified_data[:, start_idx:end_idx] = 0.0

    return modified_data

# -----------------------------
# Forward Kinematics
# -----------------------------
def fk_transforms(joints, frames):
    """
    Compute global joint positions AND rotations for all frames.
    Returns:
      xyz: np.ndarray (T, J, 3)
      rot: np.ndarray (T, J, 3, 3)   rot[t, j] = world rotation of joint j (root: Rlocal, child: Rg[parent] @ Rlocal)
    """
    T, C = frames.shape
    J = len(joints)
    xyz = np.zeros((T, J, 3), dtype=float)
    rot = np.zeros((T, J, 3, 3), dtype=float)

    # Precompute traversal order (parents before children)
    order = []
    root = None
    for idx, j in enumerate(joints):
        if j.parent == -1:
            root = idx
            break
    if root is None:
        raise ValueError("No ROOT joint found")

    # Simple DFS
    stack = [root]
    while stack:
        u = stack.pop()
        order.append(u)
        for ch in reversed(joints[u].children):
            stack.append(ch)

    # For each frame, compute global transforms
    # Store global rotation + position
    for t in range(T):
        Rg = [np.eye(3) for _ in range(J)]
        pg = [np.zeros(3) for _ in range(J)]

        for j_idx in order:
            j = joints[j_idx]
            ch0 = j.channel_start
            ch_names = j.channels

            # extract this joint's channel values in this frame
            if ch0 is None:
                local_vals = []
            else:
                local_vals = frames[t, ch0: ch0 + len(ch_names)]

            # root may have position channels
            local_translation = np.zeros(3)
            local_rot_vals = []
            local_rot_names = []

            for name, val in zip(ch_names, local_vals):
                if name.endswith("position"):
                    if name == "Xposition":
                        local_translation[0] = val
                    elif name == "Yposition":
                        local_translation[1] = val
                    elif name == "Zposition":
                        local_translation[2] = val
                elif name.endswith("rotation"):
                    local_rot_names.append(name)
                    local_rot_vals.append(val)

            Rlocal = apply_euler_from_channels(local_rot_names, local_rot_vals)

            if j.parent == -1:
                # root: global position = root translation, then apply offset
                # the BVH root usually has position channels.
                Rg[j_idx] = Rlocal
                pg[j_idx] = local_translation  # root pos
                # NOTE: root OFFSET is usually (0,0,0) but can differ between files.
                pg[j_idx] = pg[j_idx] + Rg[j_idx] @ j.offset
            else:
                p = j.parent
                # child global transform
                Rg[j_idx] = Rg[p] @ Rlocal
                pg[j_idx] = pg[p] + Rg[p] @ j.offset

            xyz[t, j_idx] = pg[j_idx]
            rot[t, j_idx] = Rg[j_idx]

    return xyz, rot


def fk_positions(joints, frames):
    """Compute global joint positions for all frames. Returns xyz (T, J, 3). = fk_transforms(...)[0]"""
    return fk_transforms(joints, frames)[0]


def _rotation_cols(joint) -> list[int]:
    """Column indices (in the MOTION row) of the joint's `*rotation` channels. Position channels are excluded."""
    if joint.channel_start is None:
        return []
    return [joint.channel_start + k for k, ch in enumerate(joint.channels) if ch.endswith("rotation")]


def prepare_frames(joints, frames, human_c, *, zero_joints=(), drop_first_frame=None) -> np.ndarray:
    """load_bvh frames (as in the file, (F, C)) → zero-channel rest row + motion frames (1+F', C). The input array is not modified.
    Used by `load_clip`. Steps:
      (1) if drop_first_frame (None → human_c.bvh_drop_first_frame), drop file frame 0 (CMU calibration T-pose)
      (2) zero_joints — preprocess="spine" index convention ((N+1)*3, `remove_joint_rotations`)
      (3) if human_c.bvh_root_rot_zero, zero the root joint's `*rotation` channels (position channels kept) = pelvis-frame normalization
          (same definition as SMPL global_orient=0 and LAFAN C(t) — joint world rotations Rg[root]ᵀ·Rg[j], points Rg[root]ᵀ(p_j − p_root))
      (4) zero the `*rotation` channels of the joints named in human_c.bvh_zero_rot_joints (unknown name → ValueError). human.yaml default = empty list
          (cgspeed FingerBase is the actual wrist bend, so it is not zeroed by default; only the mechanism is kept)
      (5) prepend the zero-channel rest row.
    If the keys for (3)(4) are absent (e.g. a SimpleNamespace), those steps are skipped."""
    if drop_first_frame is None:
        drop_first_frame = bool(getattr(human_c, "bvh_drop_first_frame", False))
    if drop_first_frame:
        if frames.shape[0] < 2:
            raise ValueError(f"cannot drop frame 0 from a clip with {frames.shape[0]} frame(s) (use --bvh-keep-first).")
        frames = frames[1:]
    frames = remove_joint_rotations(frames, list(zero_joints))           # always a copy
    cols = []
    if getattr(human_c, "bvh_root_rot_zero", False):
        cols += [c for j in joints if j.parent == -1 for c in _rotation_cols(j)]
    names = list(getattr(human_c, "bvh_zero_rot_joints", None) or [])
    if names:
        by_name = {j.name: j for j in joints}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"bvh_zero_rot_joints: joints not in the BVH {missing}")
        cols += [c for n in names for c in _rotation_cols(by_name[n])]
    if cols:
        frames[:, cols] = 0.0
    zero_frame = np.zeros((1, frames.shape[1]), dtype=frames.dtype)
    return np.concatenate((zero_frame, frames), axis=0)


_EE_JOINT_KEYS = ("head", "l_forearm", "l_hand", "r_forearm", "r_hand")


def _check_ee_joint(ee_joint, n_joints: int) -> None:
    """Validate human.yaml `bvh.ee_joint` — exactly the 5 required keys (head, l/r_forearm, l/r_hand); unknown key (typo) → ValueError.
    Values: 0 ≤ int < number of joints. `spine` is not allowed (computed by its own formula)."""
    if not isinstance(ee_joint, dict):
        raise ValueError(f"bvh.ee_joint: must be a dict, got {type(ee_joint).__name__}")
    if "spine" in ee_joint:
        raise ValueError("bvh.ee_joint: 'spine' is not allowed (computed from the shoulder line and spine points — calculate_spine_orientations_manual_xy)")
    unknown = [k for k in ee_joint if k not in _EE_JOINT_KEYS]
    if unknown:
        raise ValueError(f"bvh.ee_joint: unknown keys {unknown} (allowed: {list(_EE_JOINT_KEYS)})")
    missing = [k for k in _EE_JOINT_KEYS if k not in ee_joint]
    if missing:
        raise ValueError(f"bvh.ee_joint: missing required keys {missing} (required: {list(_EE_JOINT_KEYS)})")
    for k, j in ee_joint.items():
        if isinstance(j, bool) or not isinstance(j, (int, np.integer)) or not 0 <= int(j) < n_joints:
            raise ValueError(f"bvh.ee_joint[{k!r}] = {j!r}: must be an integer with 0 ≤ value < number of joints {n_joints}")


def load_clip(bvh_path, human_c, *, smooth=True, upsample=False, preprocess="None", zero_joints=None,
              drop_first_frame=None) -> HumanClip:
    """drop_first_frame: None → human_c.bvh_drop_first_frame (human.yaml `bvh_drop_first_frame`). If True, file frame 0
    (calibration T-pose in the CMU cgspeed conversion) is dropped from the motion frames, before the zero-channel rest frame
    is prepended and before smoothing.
    Frame preprocessing (root rotation zeroing, bvh_zero_rot_joints) is done in `prepare_frames`. If human_c.bvh_ee_joint
    (human.yaml `bvh.ee_joint`) is set, EE rotations are taken directly from the FK world rotations of the listed joints
    (CMU default hands = FingerBase 21·28 = actual wrist bend; Hand 20·27 only carry forearm twist); otherwise the
    chain product (calculate_ee_orientations) is used."""
    joints, frames_pre, frame_time = load_bvh(str(bvh_path))
    if frame_time <= 0:
        raise ValueError(f"BVH Frame Time must be > 0, got {frame_time}")
    if preprocess == "spine":
        zero_joint = list(zero_joints) if zero_joints is not None else [0, 11, 12, 13]
    else:
        zero_joint = []
    try:
        frames = prepare_frames(joints, frames_pre, human_c, zero_joints=zero_joint, drop_first_frame=drop_first_frame)
    except ValueError as e:
        raise ValueError(f"{bvh_path}: {e}") from e
    ee_joint = getattr(human_c, "bvh_ee_joint", None)
    if ee_joint:
        try:
            _check_ee_joint(ee_joint, len(joints))
        except ValueError as e:
            raise ValueError(f"{bvh_path}: {e}") from e
        joint_pos, rot = fk_transforms(joints, frames)                 # (1+F, J, 3), (1+F, J, 3, 3)
        joint_pos = joint_pos - joint_pos[:, [0], :]                   # Pelvis origin
        ee = {k: rot[1:, int(j)].copy() for k, j in ee_joint.items()}
    else:
        joint_pos = fk_positions(joints, frames)                       # (1+F, J, 3)
        joint_pos = joint_pos - joint_pos[:, [0], :]                   # Pelvis origin
        rv = frames_to_local_rotvec(frames, joints).reshape(frames.shape[0], -1)
        ee = calculate_ee_orientations(rv[1:, :], human_c.bvh_kinematic_chain, human_c.bvh_joint_index)
    ee["spine"] = calculate_spine_orientations_manual_xy(joint_pos[1:])
    fps = 1.0 / float(frame_time)
    rest, pts = joint_pos[0], joint_pos[1:]
    if smooth:
        pts, ee, fps = smooth_clip_arrays(pts, ee, fps, upsample=upsample,
                                          ee_ori_filter_hz=getattr(human_c, "ee_ori_filter_hz", None))
    return HumanClip(points=np.asarray(pts, float), ee_ori={k: np.asarray(v, float) for k, v in ee.items()},
                     rest_points=np.asarray(rest, float), joint_index=dict(human_c.bvh_joint_index),
                     fps=float(fps), source="bvh")
