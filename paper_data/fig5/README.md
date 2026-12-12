# Fig. 5 — real-robot teleoperation (numeric logs)

Live teleoperation from a single camera on Poppy (10 sessions) and Avatar (3 sessions), 30 fps. Only
numeric logs are included (no images, video or photos).

| File | Panel | Content |
|---|---|---|
| `fig5B_poppy_right_arm_command_encoder.csv` | B | Poppy right-arm motors (shoulder y, shoulder x, arm z, elbow y): commanded angle and measured encoder angle (deg) over the plotted window (`t_s`, s). |
| `fig5B_avatar_right_arm_command_encoder.csv` | B | Avatar right-arm motors (shoulder pitch, shoulder roll, arm yaw, elbow), same layout. |
| `fig5B_poppy_wrist_error_per_frame.csv.gz` | B | Poppy, all 10 sessions, per frame: distance (mm) between the commanded wrist position and the wrist position from the measured encoder angles, as measured and after shifting the command by the 110 ms latency. |
| `fig5B_wrist_error_summary.csv` | B (bars) | Mean, SD (over frames), median and frame count of that error for Poppy and Avatar, as measured and latency-compensated (Poppy 110 ms, Avatar 77.5 ms). Avatar per-frame values are not included (summary only). |
| `fig5B_avatar_latency_per_motor.csv` | B | Avatar per motor: latency that minimises the command–encoder error, and the error at 0 ms and at that latency (deg). |
| `fig5C_poppy_stage_times_per_frame.csv.gz` | C | Poppy, 10 sessions, per frame time of each stage (ms): 2D keypoints (`p2d`, with person detection; `p2d_nodet` without the detection frames, `det_box` = detection), image features (`feat`), 3D pose (`wham`) and body model (`smpl`) with their sum `pose3d_smpl`, retargeting (`ghero`), `other`, estimation total (`est`) and frame total (`total`). The panel-C time series is session 8. |
| `fig5C_stage_time_means.csv` | C (stacked bars) | Mean time per stage for Poppy (10 sessions) and Avatar (3 sessions), and as % of the 33.3 ms frame budget at 30 fps. |

## Verification
The figure script was re-run with its plotting calls recorded; the staged command/encoder series, bar
values and the session-8 stage series are exactly the plotted data. From the staged per-frame file, Poppy
wrist error = 30.647 ± 21.006 mm as measured and 8.196 ± 6.556 mm compensated (49,980 frames); Avatar 9.69 ±
5.63 / 1.25 ± 1.11 mm (15,161 frames). Poppy stage means from the per-frame file 3.705 / 12.337 / 6.741 /
0.607 / 0.853 ms equal the stacked bars.
