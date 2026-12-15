# Section S2 — operation counts per arm solve (G-HERO vs IK-Geo)

Calls of sin, cos, atan2, acos (trigonometric) and square root per arm solve, counted without limit
handling, with the URDF forward-kinematics points of 200 random joint configurations of each robot as
targets. Values are the median over the 200 targets; left and right arms give the same median. IK-Geo
counts are from a NumPy port of its MATLAB subproblem expressions (checked against the official Rust
implementation, ik_geo 1.0.3). Only the six main-text robots with a 7-DoF arm of the form IK-Geo handles
are listed.

| File | Content |
|---|---|
| `operation_counts_per_arm_solve.csv` | Per robot: `ghero_trig`, `ghero_sqrt`, `ikgeo_trig`, `ikgeo_sqrt`, their totals, and `ikgeo_over_ghero` (IK-Geo total / G-HERO total). |

Verification: G-HERO 62 to 94 calls (45 to 71 trigonometric, 17 to 23 square roots), IK-Geo 172 (99 and
73), 1.8 to 2.8 times as many — as in section S2. The higher G-HERO counts (71 / 23) are on Alex, G1, GR3
and H1.
