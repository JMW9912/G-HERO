# ik_case_table.py

IK_CASE_TABLE = {
    # ----- yz-plane based r (r_yz) -----
    "mxy_s_mx": {
        "theta1": ("y", +1, "z", +1),   # atan2(+y, +z)
        "r":      ("y", "z"),           # hypot(y, z)
        "theta2": ("r", +1, "x", -1),   # atan2(+r, -x)
        "branch": "pi_m",
    },
    "xy_s_x": {
        "theta1": ("y", +1, "z", -1),   # atan2(+y, -z)
        "r":      ("y", "z"),           # hypot(y, z)  (same as hypot(y, -z))
        "theta2": ("r", +1, "x", +1),   # atan2(+r, +x)
        "branch": "pi_m",
    },
    "mxz_s_mx": {
        "theta1": ("z", +1, "y", -1),   # atan2(+z, -y)
        "r":      ("y", "z"),           # hypot(y, z)  (same as hypot(-y, z))
        "theta2": ("r", +1, "x", -1),   # atan2(+r, -x)
        "branch": "pi_m",
    },
    "xz_s_x": {
        "theta1": ("z", +1, "y", +1),   # atan2(+z, +y)
        "r":      ("y", "z"),           # hypot(y, z)
        "theta2": ("r", +1, "x", +1),   # atan2(+r, +x)
        "branch": "pi_m",
    },
    "xz_c_my": {
        "theta1": ("z", -1, "y", -1),   # atan2(-z, -y)
        "r":      ("y", "z"),           # hypot(y, z)  (same as hypot(-y, -z))
        "theta2": ("x", +1, "r", +1),   # atan2(+x, +r)
        "branch": "pi_pi",
    },
    "mxz_c_my": {
        "theta1": ("z", +1, "y", -1),   # atan2(+z, -y)
        "r":      ("y", "z"),           # hypot(y, z)  (same as hypot(-y, z))
        "theta2": ("x", +1, "r", +1),   # atan2(+x, +r)
        "branch": "pi_pi",
    },
    "mxz_c_y": {        # Poppy Waist
        "theta1": ("z", -1, "y", 1),   # atan2(-z, y)
        "r":      ("y", "z"),           # hypot(y, z)  (same as hypot(-y, z))
        "theta2": ("x", -1, "r", +1),   # atan2(+x, +r)
        "branch": "pi_pi",
    },

    # ----- xz-plane based r (r_xz) -----
    "myx_c_z": {
        "theta1": ("x", -1, "z", +1),   # atan2(-x, +z)
        "r":      ("x", "z"),           # hypot(x, z)  (same as hypot(-x, z))
        "theta2": ("y", -1, "r", +1),   # atan2(-y, +r_xz)
        "branch": "pi_pi",
    },
    "myx_s_my": {
        "theta1": ("x", +1, "z", -1),   # atan2(+x, -z)
        "r":      ("x", "z"),           # hypot(x, z)
        "theta2": ("r", +1, "y", -1),   # atan2(+r_xz, -y)
        "branch": "pi_m",
    },
    "myz_c_x": {
        "theta1": ("z", +1, "x", +1),   # atan2(+z, +x)
        "r":      ("x", "z"),           # hypot(x, z)
        "theta2": ("y", +1, "r", +1),   # atan2(+y, +r_xz)
        "branch": "pi_pi",
    },
    "myz_c_mx": {
        "theta1": ("z", -1, "x", -1),   # atan2(-z, -x)
        "r":      ("x", "z"),           # hypot(x, z)  (same as hypot(-x, -z))
        "theta2": ("y", -1, "r", +1),   # atan2(-y, +r_xz)
        "branch": "pi_pi",
    },
    "yx_s_y": {
        "theta1": ("x", +1, "z", +1),   # atan2(x, z)
        "r":      ("x", "z"),           # hypot(x, z)
        "theta2": ("r", +1, "y", +1),   # atan2(+r_xz, y)
        "branch": "pi_m",
    },

    # ----- xy-plane based r (r_xy) -----
    "mzx_c_my": {
        "theta1": ("x", -1, "y", -1),   # atan2(-x, -y)
        "r":      ("x", "y"),           # hypot(x, y)  (same as hypot(-x, -y))
        "theta2": ("z", -1, "r", +1),   # atan2(-z, +r_xy)
        "branch": "pi_pi",
    },
    "mzmx_c_my": {
        "theta1": ("x", -1, "y", -1),   # atan2(-x, -y)
        "r":      ("x", "y"),           # hypot(x, y)
        "theta2": ("z", +1, "r", +1),   # atan2(+z, +r_xy)
        "branch": "pi_pi",
    },
}