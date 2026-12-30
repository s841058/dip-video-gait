#!/usr/bin/env python3
"""03_openpose_robustness.py

Analysis 4: Pose Estimator Robustness (OpenPose Body25 vs MediaPipe).
  - Aligns gait_features_openpose_per_video.csv (216 distinct videos, 111 locked subjects) to MediaPipe
    features_per_video_111.csv via study_uid (no PII/video_key written).
  - Computes subject-level (n=111) agreement for all 10 shared spatiotemporal parameters:
    ICC(2,1), ICC(3,1) with 95% CIs, Pearson r, Spearman rho, Bland-Altman bias & 95% LoA.
  - Fits the pre-specified walking parsimonious L2 Logistic Regression model (5 walking features:
    arm_swing_rom, arm_swing_asym, step_width_norm, trunk_var, cadence_spm) AND all-10 shared
    walking features (L2-LR & RF) with nested LOSO on OpenPose vs MediaPipe (raw and age/sex
    residualized), and performs paired DeLong + bootstrap AUROC comparison.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
LEAK = ROOT / "results" / "leakfree_2026-12"
OUT = ROOT / "results" / "robustness_2026-12"
OOF = OUT / "oof"
TAB = OUT / "tables"
OOF.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dual_view_fuse import tag_view

spec_p02 = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
p02 = importlib.util.module_from_spec(spec_p02)
spec_p02.loader.exec_module(p02)
p02.OOF_DIR = OOF

spec_r02 = importlib.util.spec_from_file_location("r02", str(Path(__file__).resolve().parents[1] / "robustness" / "02_measurement_reliability.py"))
r02 = importlib.util.module_from_spec(spec_r02)
spec_r02.loader.exec_module(r02)

SHARED_10 = [
    "cadence_spm", "step_time_asym", "arm_swing_rom", "arm_swing_asym",
    "step_width_norm", "hip_sway_norm", "knee_asym", "ankle_vert_rom",
    "trunk_var", "path_smoothness",
]

PARSIMONIOUS_WALK5 = [
    "arm_swing_rom", "arm_swing_asym", "step_width_norm", "trunk_var", "cadence_spm",
]


def make_uid(group: str, sid: int) -> str:
    return f"{'P' if group == 'patient' else 'C'}_{int(sid):03d}"


def delong_paired_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """Fast DeLong test for two correlated ROC curves (Sun & Xu 2014)."""
    y = np.asarray(y_true, dtype=int)
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())

    def structural_components(scores):
        s_pos = scores[pos]
        s_neg = scores[neg]
        # V10[i] = mean_j I(s_pos[i] > s_neg[j]) + 0.5 I(=)
        diff = s_pos[:, None] - s_neg[None, :]
        v10 = (diff > 0).mean(axis=1) + 0.5 * (diff == 0).mean(axis=1)
        v01 = (diff > 0).mean(axis=0) + 0.5 * (diff == 0).mean(axis=0)
        auc = float(v10.mean())
        return auc, v10, v01

    auc1, v10_1, v01_1 = structural_components(np.asarray(p1, dtype=float))
    auc2, v10_2, v01_2 = structural_components(np.asarray(p2, dtype=float))

    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    S = s10 / m + s01 / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    diff_auc = auc1 - auc2
    if var_diff <= 1e-12:
        z, p = 0.0, 1.0
    else:
        z = diff_auc / np.sqrt(var_diff)
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"auc1": auc1, "auc2": auc2, "diff": float(diff_auc), "z": float(z), "p_delong": p}


def paired_bootstrap_auc_diff(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx]))
    diffs = np.asarray(diffs)
    p_boot = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "boot_diff_mean": float(diffs.mean()),
        "boot_ci_lo": float(np.percentile(diffs, 2.5)),
        "boot_ci_hi": float(np.percentile(diffs, 97.5)),
        "p_boot": min(1.0, p_boot),
    }


def main():
    t0 = time.time()
    os.chdir(ROOT)

    df_lock = pd.read_csv(LEAK / "cohort_locked_111.csv").sort_values("study_uid").reset_index(drop=True)
    pv_mp = pd.read_csv(LEAK / "features_per_video_111.csv")
    st_df = pd.read_csv(LEAK / "recording_setting_subject_level_deid.csv")
    gei = np.load(LEAK / "gei_video_embeddings_216x432.npy")

    op_pv = pd.read_csv(ROOT / "data/features/gait_features_openpose_per_video.csv")
    op_pv["study_uid"] = [make_uid(g, s) for g, s in zip(op_pv["group"], op_pv["subject_id"])]
    op_pv = op_pv[op_pv["study_uid"].isin(set(df_lock["study_uid"]))].copy()
    # Deduplicate OpenPose rows to exact 216 kept videos via (pose_id, round(fps_eff, 4))
    _pq = pd.DataFrame(json.loads((ROOT / "data/pose_full/pose_qc.json").read_text()))
    _pq = _pq[_pq["ok"]].copy()
    _pq["study_uid"] = [make_uid(g, s) for g, s in zip(_pq["group"], _pq["subject_id"])]
    _pq = _pq[_pq["study_uid"].isin(set(df_lock["study_uid"]))].reset_index(drop=True)
    _pq = _pq.iloc[json.loads((LEAK / "dedup_kept_indices.json").read_text())["kept_indices_in_222"]].reset_index(drop=True)
    _kept_op_keys = set(zip(_pq["pose_id"], (_pq["fps"] / _pq["stride"]).round(4)))
    op_pv["_k"] = list(zip(op_pv["pose_id"], op_pv["fps_eff"].round(4)))
    op_pv = op_pv[op_pv["_k"].isin(_kept_op_keys)].drop_duplicates("_k", keep="first").drop(columns=["_k"]).reset_index(drop=True)
    assert len(op_pv) == 216, f"Expected 216 dedup OpenPose videos, got {len(op_pv)}"
    op_pv["view_tag"] = [tag_view(vk) for vk in op_pv["video_key"]]

    # Subject-level means for OpenPose and MediaPipe
    op_subj = op_pv.groupby("study_uid")[SHARED_10].mean().reset_index()
    mp_subj = pv_mp.groupby("study_uid")[SHARED_10].mean().reset_index()

    common_uids = sorted(set(op_subj["study_uid"]) & set(mp_subj["study_uid"]))
    print(f"OpenPose vs MediaPipe matched subjects: n={len(common_uids)}, OpenPose videos: {len(op_pv)}")

    op_al = op_subj.set_index("study_uid").loc[common_uids]
    mp_al = mp_subj.set_index("study_uid").loc[common_uids]

    # 1. Agreement metrics
    agr_rows = []
    for feat in SHARED_10:
        x = mp_al[feat].values
        y = op_al[feat].values
        res = r02.compute_icc_and_ba(x, y)
        mask = np.isfinite(x) & np.isfinite(y)
        rho, sp_p = spearmanr(x[mask], y[mask]) if mask.sum() >= 5 else (np.nan, np.nan)
        res["feature"] = feat
        res["spearman_rho"] = float(rho)
        res["spearman_p"] = float(sp_p)
        agr_rows.append(res)
    agr_df = pd.DataFrame(agr_rows)
    agr_df.to_csv(TAB / "03_openpose_vs_mediapipe_agreement_111.csv", index=False)

    # Save aligned pairs (de-identified) for plotting
    pair_df = pd.DataFrame({"study_uid": common_uids})
    for feat in PARSIMONIOUS_WALK5:
        pair_df[f"{feat}_mp"] = mp_al[feat].values
        pair_df[f"{feat}_op"] = op_al[feat].values
    pair_df.to_csv(TAB / "03_openpose_mediapipe_pairs_deid.csv", index=False)

    # 2. Nested LOSO model comparisons (OpenPose vs MediaPipe on exact same subjects & feature lists)
    meta_cols = ["study_uid", "group", "y_dip", "age", "sex",
                 "mean_key_visibility", "mean_detection_rate", "min_detection_rate", "mean_n_frames", "n_videos"]
    d_meta = df_lock[meta_cols].merge(st_df.drop(columns=["y_dip"]), on="study_uid", how="left")
    d_op = d_meta.merge(op_subj, on="study_uid", how="inner").sort_values("study_uid").reset_index(drop=True)
    d_mp = d_meta.merge(mp_subj, on="study_uid", how="inner").sort_values("study_uid").reset_index(drop=True)
    assert list(d_op["study_uid"]) == list(d_mp["study_uid"])

    COV_AGE_SEX = ["age", "sex"]
    COV_QC_SET = [
        "age", "sex",
        "mean_key_visibility", "mean_detection_rate", "min_detection_rate", "mean_n_frames", "n_videos",
        "brightness_mean", "contrast_sd", "background_border_luma",
    ]

    model_specs = [
        ("op_walk5_logreg_loso", d_op, PARSIMONIOUS_WALK5, "logreg", None),
        ("mp_walk5_logreg_loso", d_mp, PARSIMONIOUS_WALK5, "logreg", None),
        ("op_walk5_resid_agesex_logreg_loso", d_op, PARSIMONIOUS_WALK5, "logreg", COV_AGE_SEX),
        ("mp_walk5_resid_agesex_logreg_loso", d_mp, PARSIMONIOUS_WALK5, "logreg", COV_AGE_SEX),
        ("op_walk5_resid_qcset_logreg_loso", d_op, PARSIMONIOUS_WALK5, "logreg", COV_QC_SET),
        ("mp_walk5_resid_qcset_logreg_loso", d_mp, PARSIMONIOUS_WALK5, "logreg", COV_QC_SET),
        ("op_walk10_logreg_loso", d_op, SHARED_10, "logreg", None),
        ("mp_walk10_logreg_loso", d_mp, SHARED_10, "logreg", None),
        ("op_walk10_rf_loso", d_op, SHARED_10, "rf", None),
        ("mp_walk10_rf_loso", d_mp, SHARED_10, "rf", None),
    ]

    model_res = {}
    oof_map = {}
    for nm, dat, fcols, mtype, resid in model_specs:
        oof_df, met = p02.run_nested_cv(
            nm, dat, "y_dip", fcols, pv_mp, gei,
            model_type=mtype, use_gei_pca=False, include_dual_pca=False,
            resid_cols=resid, cv_mode="loso",
        )
        model_res[nm] = met
        oof_map[nm] = oof_df.sort_values("study_uid").reset_index(drop=True)
        print(f"  {nm}: AUROC={met['auroc']:.3f} [{met['auroc_ci_lo']:.3f}, {met['auroc_ci_hi']:.3f}]")

    # Paired comparisons (MediaPipe vs OpenPose)
    pairs_to_test = [
        ("walk5_logreg_raw", "mp_walk5_logreg_loso", "op_walk5_logreg_loso"),
        ("walk5_logreg_resid_agesex", "mp_walk5_resid_agesex_logreg_loso", "op_walk5_resid_agesex_logreg_loso"),
        ("walk5_logreg_resid_qcset", "mp_walk5_resid_qcset_logreg_loso", "op_walk5_resid_qcset_logreg_loso"),
        ("walk10_logreg_raw", "mp_walk10_logreg_loso", "op_walk10_logreg_loso"),
        ("walk10_rf_raw", "mp_walk10_rf_loso", "op_walk10_rf_loso"),
    ]
    comp_rows = {}
    for tag, m1, m2 in pairs_to_test:
        o1, o2 = oof_map[m1], oof_map[m2]
        assert list(o1["study_uid"]) == list(o2["study_uid"])
        y = o1["y_true"].values
        dl = delong_paired_test(y, o1["y_prob_raw"].values, o2["y_prob_raw"].values)
        bt = paired_bootstrap_auc_diff(y, o1["y_prob_raw"].values, o2["y_prob_raw"].values)
        comp_rows[tag] = {**dl, **bt, "model_mp": m1, "model_op": m2}
        print(f"  Compare {tag}: MP={dl['auc1']:.3f} vs OP={dl['auc2']:.3f}, diff={dl['diff']:+.3f}, DeLong p={dl['p_delong']:.4f}")

    out_json = {
        "n_subjects": len(common_uids),
        "n_openpose_videos": int(len(op_pv)),
        "agreement": agr_rows,
        "models": model_res,
        "paired_comparisons": comp_rows,
    }
    (TAB / "03_openpose_robustness_summary.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False, default=float)
    )

    print("\n=== OpenPose vs MediaPipe Agreement ===")
    print(agr_df[["feature", "icc21", "icc21_lo", "icc21_hi", "icc31", "pearson_r", "spearman_rho", "icc21_grade"]].round(3).to_string(index=False))
    print(f"DONE Analysis 4 in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
