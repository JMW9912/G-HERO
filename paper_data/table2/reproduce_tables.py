"""Recompute Table 2 / table S3 / table S4 (upper block) from clip_metrics_{hw,free}.csv.gz.

usage: python reproduce_tables.py hw|free [path/to/clip_metrics_<cond>.csv.gz]
Per robot: mean over the 304 clips (clips with a non-finite value skipped). Method value = mean over robots;
G-HERO also SD across robots (ddof 1). [k/n] = robots on which G-HERO's robot mean is lower.
Clip-level test: for each clip, average G-HERO and the baseline over the robots both have, then a two-sided
Wilcoxon signed-rank test (n = 304); Holm correction over a family of 16 measures per baseline.
"""
import sys
import numpy as np, pandas as pd
from scipy import stats as st

cond = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else f"clip_metrics_{cond}.csv.gz"
d = pd.read_csv(path)
FAMILY = ["wrist_pos_err_human_scale_mm", "wrist_pos_err_robot_scale_mm", "pa_mpjpe_all_human_scale_mm",
          "inter_hand_vec_err_chest_mm", "inter_hand_vec_err_pelvis_mm", "rel_hand_ori_err_deg", "inter_hand_dist_err_mm",
          "hand_body_err_chest_mm", "hand_body_err_pelvis_mm", "mean_joint_speed_deg_s", "near_sing_arm_speed_mean_deg_s",
          "jumps_gt20_per_1000", "jumps_gt20_and_gt3x_human_per_1000", "jumps_gt90_all_per_1000", "jumps_gt90_arm_per_1000",
          "jumps_gt90_wrist_per_1000"]
BASE = ["Pink_human_kp", "PyRoki_human_kp", "GMR", "SEW-Mimic"]


def wilc(a, b):
    x = np.asarray(b, float) - np.asarray(a, float); x = x[np.isfinite(x)]
    if x.size < 2 or np.all(x == 0):
        return np.nan
    nz = x[x != 0]
    meth = "exact" if (x.size <= 50 and nz.size == np.unique(np.abs(nz)).size and (x == 0).sum() == 0) else "approx"
    return float(st.wilcoxon(x, zero_method="wilcox", alternative="two-sided", method=meth).pvalue)


def holm(p):
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); okm = np.isfinite(p)
    q = p[okm]; o = np.argsort(q); m = len(q); adj = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (m - i) * q[k])); adj[k] = run
    out[okm] = adj
    return out


rows = []
for b in BASE:
    for m in FAMILY:
        a = d[d.method == b][["robot", "clip_id", m]]
        g = d[d.method == "G-HERO"][["robot", "clip_id", m]]
        jj = a.merge(g, on=["robot", "clip_id"], suffixes=("", "_g")).dropna()
        rm = jj.groupby("robot")[[m, m + "_g"]].mean()
        cm = jj.groupby("clip_id")[[m, m + "_g"]].mean()
        rows.append(dict(baseline=b, measure=m, n_robots=len(rm), ghero_lower=int((rm[m + "_g"] < rm[m]).sum()),
                         ghero_mean_same_robots=rm[m + "_g"].mean(), baseline_mean=rm[m].mean(),
                         diff_baseline_minus_ghero=rm[m].mean() - rm[m + "_g"].mean(),
                         n_clips=len(cm), p_clip=wilc(cm[m + "_g"].values, cm[m].values)))
T = pd.DataFrame(rows)
T["p_clip_holm"] = np.nan
for b, idx in T.groupby("baseline").groups.items():
    T.loc[idx, "p_clip_holm"] = holm(T.loc[idx, "p_clip"].values)
T["ns"] = T.p_clip_holm >= 0.05
gh = d[d.method == "G-HERO"].groupby("robot")[FAMILY].mean()
G = pd.DataFrame({"ghero_mean": gh.mean(), "ghero_sd": gh.std(ddof=1), "n_robots": gh.notna().sum()})
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(G.round(2))
print(T.round(4).to_string(index=False))
T.to_csv(f"recomputed_tests_{cond}.csv", index=False)
