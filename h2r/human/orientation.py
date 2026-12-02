"""EE orientation — axis-angle chain propagation."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def calculate_ee_orientations(axis_angle, kinematic_chains_list, joint_index):

    num_frames, num_angle = axis_angle.shape
    num_joint = int(num_angle / 3)
    # if h_data_type == 'smpl':
    # axis-angle (F, 72) --> (F, 24, 3), then batched conversion to rotation matrices
    aa_reshaped = axis_angle.reshape(num_frames, num_joint, 3)
    rot_mats = R.from_rotvec(aa_reshaped.reshape(-1, 3)).as_matrix().reshape(num_frames, num_joint, 3, 3)

    # select target chains
    target_ees = {
        'spine': joint_index['Spine3'],
        'head': joint_index['Head'],
        'l_hand': joint_index['LeftHand'],
        'r_hand': joint_index['RightHand']
    }

    chains = {}
    for chain in kinematic_chains_list:
        # check whether the chain's last element (chain[-1]) is the EE index we want
        for name, target_idx in target_ees.items():
            if chain[-1] == target_idx:
                chains[name] = chain

    global_rots = {}

    # spine global orientation (cached) ---
    spine_chain = chains['spine']
    curr_global = rot_mats[:, spine_chain[0]] # start at index 0

    for idx in spine_chain[1:]:
        curr_global = curr_global @ rot_mats[:, idx]

    global_rots['spine'] = curr_global  # store spine result

    # head and both arms (derived from the spine joint) ---
    target_names = ['head', 'l_hand', 'r_hand']

    for name in target_names:
        chain = chains[name]
        curr_global = global_rots['spine']           # spine orientation
        sub = chain[1:]
        for k, idx in enumerate(sub):
            curr_global = curr_global @ rot_mats[:, idx]
            # forearm = chain up to the elbow (before wrist and hand) = reference frame for wrist bend
            if name in ('l_hand', 'r_hand') and k == len(sub) - 3:
                global_rots[name.replace('hand', 'forearm')] = curr_global.copy()
        global_rots[name] = curr_global

    return global_rots


def calculate_spine_orientations_manual_xy(robot_point):
    ### spine orientation for CMU MoCap data
    p25 = robot_point[:, 25, :]  # X-axis start - Right Shoulder
    p18 = robot_point[:, 18, :]  # X-axis end - Left Shoulder
    v_x_raw = p18 - p25          # (F, 3)

    p12 = robot_point[:, 12, :]  # provisional Y-axis start - Spine2
    p13 = robot_point[:, 13, :]  # provisional Y-axis end - Spine3
    v_y_raw = p13 - p12          # (F, 3)

    # --- safe normalization helper for batched arrays ---
    def safe_normalize_batch(v, eps=1e-6):
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        # for near-zero length, use 1.0 to avoid division by zero
        safe_norms = np.where(norms < eps, 1.0, norms)
        # normalize (near-zero vectors are left as is rather than set to zero,
        # so the local frame axes do not collapse)
        return v / safe_norms

    # normalize x axis
    x_axis = safe_normalize_batch(v_x_raw) # (F, 3)

    # Z axis: cross product of X and provisional Y
    z_axis_raw = np.cross(x_axis, v_y_raw)
    z_axis = safe_normalize_batch(z_axis_raw) # (F, 3)

    # actual Y axis (cross product of Z and X)
    y_axis_raw = np.cross(z_axis, x_axis)
    y_axis = safe_normalize_batch(y_axis_raw) # (F, 3)

    # assemble rotation matrix
    R_matrices = np.stack([x_axis, y_axis, z_axis], axis=-1)

    return R_matrices
