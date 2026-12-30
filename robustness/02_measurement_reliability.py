#!/usr/bin/env python3
"""02_measurement_reliability.py

Analysis 3: Measurement Reliability.
  (a) Inter-view agreement (v1 vs v2) across the 105 dual-view subjects for all 15 spatiotemporal
      parameters: ICC(2,1), ICC(3,1) with 95% CIs, Bland-Altman bias/LoA/proportional bias,
      SEM, MDC95, and Koo & Li (2016) interpretation.
  (b) Within-video test-retest reliability across repeated walking passes/segments:
      - Split-half passes (first half [0:T/2] vs second half [T/2:T])
      - Non-turn straight passes ([0:42.5%T] vs [57.5%T:T])
      Computed on MediaPipe pose_full sequences using src/gait_features.py, aggregated per subject
      and also reported at video level: ICC(2,1), ICC(3,1), SEM, MDC95, Bland-Altman.

Outputs study_uid only; zero PII or video_key values.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist, pearsonr

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
LEAK = ROOT / "results" / "leakfree_2026-12"
OUT = ROOT / "results" / "robustness_2026-12"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gait_features import features_from_pose

SPATIO_15 = [
    "cadence_spm", "step_time_asym", "enbloc_duration_s",
    "arm_swing_rom", "arm_swing_asym", "step_width_norm",
    "ankle_vert_rom", "knee_asym", "hip_sway_norm",
    "trunk_var", "path_smoothness",
    "enbloc_steps_proxy", "enbloc_path_efficiency",
    "enbloc_peak_yaw_rate", "enbloc_trunk_yaw_coupling",
]

WALK_10 = [
    "cadence_spm", "step_time_asym", "arm_swing_rom", "arm_swing_asym",
    "step_width_norm", "ankle_vert_rom", "knee_asym", "hip_sway_norm",
    "trunk_var", "path_smoothness",
]


def make_uid(group: str, sid: int) -> str:
    return f"{'P' if group == 'patient' else 'C'}_{int(sid):03d}"


def koo_li_label(icc: float) -> str:
    if not np.isfinite(icc):
        return "NA"
    if icc < 0.50:
        return "Poor (<0.50)"
    if icc < 0.75:
        return "Moderate (0.50-0.75)"
    if icc < 0.90:
        return "Good (0.75-0.90)"
    return "Excellent (>=0.90)"


def compute_icc_and_ba(x: np.ndarray, y: np.ndarray) -> dict:
    """Computes ICC(2,1) absolute agreement, ICC(3,1) consistency, 95% CIs (McGraw & Wong 1996),
    SEM, MDC95, and Bland-Altman statistics for paired measurements (k=2 raters/views/passes)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5:
        return {"n": int(n), "icc21": np.nan}

    Y = np.column_stack([x, y])  # (n, 2)
    k = 2
    grand_mean = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)

    ss_r = k * np.sum((row_means - grand_mean) ** 2)
    ss_c = n * np.sum((col_means - grand_mean) ** 2)
    ss_t = np.sum((Y - grand_mean) ** 2)
    ss_e = ss_t - ss_r - ss_c

    df_r = n - 1
    df_c = k - 1
    df_e = (n - 1) * (k - 1)

    ms_r = ss_r / df_r
    ms_c = ss_c / df_c
    ms_e = ss_e / df_e

    # ICC(3,1) consistency
    denom31 = ms_r + (k - 1) * ms_e
    icc31 = (ms_r - ms_e) / denom31 if denom31 > 0 else np.nan
    F_obs = ms_r / max(ms_e, 1e-12)
    FL = F_obs / f_dist.ppf(0.975, df_r, df_e)
    FU = F_obs * f_dist.ppf(0.975, df_e, df_r)
    icc31_lo = (FL - 1.0) / (FL + k - 1.0)
    icc31_hi = (FU - 1.0) / (FU + k - 1.0)

    # ICC(2,1) absolute agreement
    denom21 = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    icc21 = (ms_r - ms_e) / denom21 if denom21 > 0 else np.nan
    # McGraw & Wong (1996) approximate 95% CI for ICC(A,1)
    Fj = ms_c / max(ms_e, 1e-12)
    a = (k * icc21) / (n * (1.0 - icc21)) if (np.isfinite(icc21) and icc21 < 0.9999) else 0.0
    b = 1.0 + (k * icc21 * (n - 1.0)) / (n * (1.0 - icc21)) if (np.isfinite(icc21) and icc21 < 0.9999) else 1.0
    v_num = (a * Fj + b) ** 2
    v_den = ((a * Fj) ** 2) / max(k - 1, 1) + (b ** 2) / max(df_e, 1)
    v = max(1.0, v_num / max(v_den, 1e-12))
    F_star_L = f_dist.ppf(0.975, df_r, v)
    F_star_U = f_dist.ppf(0.975, v, df_r)
    icc21_lo = (n * (ms_r - F_star_L * ms_e)) / (
        F_star_L * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r
    )
    icc21_hi = (n * (F_star_U * ms_r - ms_e)) / (
        k * ms_c + (k * n - k - n) * ms_e + n * F_star_U * ms_r
    )

    # Bland-Altman
    diff = x - y
    avg = 0.5 * (x + y)
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_lo = bias - 1.96 * sd_diff
    loa_hi = bias + 1.96 * sd_diff
    prop_r, prop_p = pearsonr(avg, diff) if np.std(avg) > 1e-12 and np.std(diff) > 1e-12 else (np.nan, np.nan)
    r_val, r_p = pearsonr(x, y) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else (np.nan, np.nan)

    # SEM and MDC95 (using pooled SD and ICC(2,1), plus within-subject SD_diff/sqrt(2))
    sd_pooled = float(np.std(np.concatenate([x, y]), ddof=1))
    sem_icc = sd_pooled * np.sqrt(max(0.0, 1.0 - icc21)) if np.isfinite(icc21) else np.nan
    sem_diff = sd_diff / np.sqrt(2.0)
    mdc95_icc = 1.96 * np.sqrt(2.0) * sem_icc if np.isfinite(sem_icc) else np.nan
    mdc95_diff = 1.96 * np.sqrt(2.0) * sem_diff

    return {
        "n": int(n),
        "mean_1": float(np.mean(x)),
        "sd_1": float(np.std(x, ddof=1)),
        "mean_2": float(np.mean(y)),
        "sd_2": float(np.std(y, ddof=1)),
        "icc21": float(icc21),
        "icc21_lo": float(icc21_lo),
        "icc21_hi": float(icc21_hi),
        "icc21_grade": koo_li_label(icc21),
        "icc31": float(icc31),
        "icc31_lo": float(icc31_lo),
        "icc31_hi": float(icc31_hi),
        "icc31_grade": koo_li_label(icc31),
        "pearson_r": float(r_val),
        "ba_bias": bias,
        "ba_sd_diff": sd_diff,
        "ba_loa_lo": float(loa_lo),
        "ba_loa_hi": float(loa_hi),
        "ba_prop_r": float(prop_r),
        "ba_prop_p": float(prop_p),
        "sem_icc": float(sem_icc),
        "mdc95_icc": float(mdc95_icc),
        "sem_within": float(sem_diff),
        "mdc95_within": float(mdc95_diff),
    }


def main():
    t0 = time.time()
    os.chdir(ROOT)

    df_lock = pd.read_csv(LEAK / "cohort_locked_111.csv")
    pv = pd.read_csv(LEAK / "features_per_video_111.csv")
    locked_uids = set(df_lock["study_uid"])

    # 3(a) Inter-view agreement (105 dual-view subjects: v1 vs v2)
    v1 = pv[pv["view_tag"] == "v1"].groupby("study_uid")[SPATIO_15].mean()
    v2 = pv[pv["view_tag"] == "v2"].groupby("study_uid")[SPATIO_15].mean()
    dual_uids = sorted(set(v1.index) & set(v2.index))
    print(f"3(a) Dual-view subjects: n={len(dual_uids)}")

    iv_rows = []
    for feat in SPATIO_15:
        res = compute_icc_and_ba(v1.loc[dual_uids, feat].values, v2.loc[dual_uids, feat].values)
        res["feature"] = feat
        iv_rows.append(res)
    iv_df = pd.DataFrame(iv_rows)
    iv_df.to_csv(TAB / "02_interview_reliability_105.csv", index=False)

    # Save per-subject v1/v2 pairs for Bland-Altman plotting (key features)
    ba_pairs = pd.DataFrame({"study_uid": dual_uids})
    for feat in ["arm_swing_rom", "arm_swing_asym", "step_width_norm", "trunk_var", "enbloc_duration_s", "enbloc_path_efficiency", "cadence_spm"]:
        ba_pairs[f"{feat}_v1"] = v1.loc[dual_uids, feat].values
        ba_pairs[f"{feat}_v2"] = v2.loc[dual_uids, feat].values
    ba_pairs.to_csv(TAB / "02_interview_pairs_deid.csv", index=False)

    # 3(b) Within-video test-retest reliability (Pass 1 vs Pass 2)
    pq = pd.DataFrame(json.loads((ROOT / "data/pose_full/pose_qc.json").read_text()))
    pq = pq[pq["ok"]].copy()
    pq["study_uid"] = [make_uid(g, s) for g, s in zip(pq["group"], pq["subject_id"])]
    pq = pq[pq["study_uid"].isin(locked_uids)].reset_index(drop=True)
    pq = pq.iloc[json.loads((LEAK / "dedup_kept_indices.json").read_text())["kept_indices_in_222"]].reset_index(drop=True)

    pass_half_rows = []
    pass_nonturn_rows = []
    for _, row in pq.iterrows():
        npy = Path(row["npy"])
        if not npy.exists():
            continue
        arr = np.load(npy)
        T = arr.shape[0]
        fps = float(row.get("fps") or 25.0)
        stride = int(row.get("stride") or 2)
        fps_eff = fps / max(stride, 1)
        if T < 24:
            continue

        # Split-half: [0:T//2] vs [T//2:T]
        mid = T // 2
        f1 = features_from_pose(arr[:mid], fps_eff)
        f2 = features_from_pose(arr[mid:], fps_eff)
        rh = {"study_uid": row["study_uid"]}
        for c in WALK_10:
            rh[f"{c}_p1"] = f1.get(c, np.nan)
            rh[f"{c}_p2"] = f2.get(c, np.nan)
        pass_half_rows.append(rh)

        # Non-turn straight passes: [0:42.5%] vs [57.5%:100%]
        e1 = int(round(0.425 * T))
        s2 = int(round(0.575 * T))
        if e1 >= 15 and (T - s2) >= 15:
            fn1 = features_from_pose(arr[:e1], fps_eff)
            fn2 = features_from_pose(arr[s2:], fps_eff)
            rn = {"study_uid": row["study_uid"]}
            for c in WALK_10:
                rn[f"{c}_p1"] = fn1.get(c, np.nan)
                rn[f"{c}_p2"] = fn2.get(c, np.nan)
            pass_nonturn_rows.append(rn)

    df_half_vid = pd.DataFrame(pass_half_rows)
    df_half_subj = df_half_vid.groupby("study_uid").mean().reset_index()
    df_nt_vid = pd.DataFrame(pass_nonturn_rows)
    df_nt_subj = df_nt_vid.groupby("study_uid").mean().reset_index()

    tr_half_subj, tr_half_vid, tr_nt_subj = [], [], []
    for c in WALK_10:
        r1 = compute_icc_and_ba(df_half_subj[f"{c}_p1"], df_half_subj[f"{c}_p2"])
        r1["feature"] = c
        tr_half_subj.append(r1)

        r2 = compute_icc_and_ba(df_half_vid[f"{c}_p1"], df_half_vid[f"{c}_p2"])
        r2["feature"] = c
        tr_half_vid.append(r2)

        r3 = compute_icc_and_ba(df_nt_subj[f"{c}_p1"], df_nt_subj[f"{c}_p2"])
        r3["feature"] = c
        tr_nt_subj.append(r3)

    pd.DataFrame(tr_half_subj).to_csv(TAB / "02_test_retest_splithalf_subject_111.csv", index=False)
    pd.DataFrame(tr_half_vid).to_csv(TAB / "02_test_retest_splithalf_video_216.csv", index=False)
    pd.DataFrame(tr_nt_subj).to_csv(TAB / "02_test_retest_nonturn_subject_111.csv", index=False)

    summary = {
        "n_dual_view_subjects": len(dual_uids),
        "n_splithalf_videos": len(df_half_vid),
        "n_splithalf_subjects": len(df_half_subj),
        "n_nonturn_subjects": len(df_nt_subj),
        "interview_summary": iv_rows,
        "test_retest_splithalf_subject": tr_half_subj,
        "test_retest_nonturn_subject": tr_nt_subj,
    }
    (TAB / "02_measurement_reliability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float)
    )

    print("=== Inter-view ICC(2,1) top summary ===")
    print(iv_df[["feature", "n", "icc21", "icc21_lo", "icc21_hi", "icc31", "icc21_grade"]].round(3).to_string(index=False))
    print("\n=== Test-retest Split-Half (Subject n=111) ===")
    print(pd.DataFrame(tr_half_subj)[["feature", "n", "icc21", "icc21_lo", "icc21_hi", "sem_icc", "mdc95_icc", "icc21_grade"]].round(3).to_string(index=False))
    print(f"DONE Analysis 3 in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
