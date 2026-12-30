#!/usr/bin/env python3
"""04_parsimonious_and_stats.py

Analysis 5: Pre-specified Parsimonious Interpretable Model (7 features, L2 Logistic Regression,
nested LOSO, calibration slope/intercept/ECE, DeLong & paired bootstrap vs RF, covariate residualization).

Analysis 6: Statistical Reinforcement:
  (a) Permutation test: 1,000 permutations for Parsimonious L2-LR (nested LOSO);
      200 permutations for RF (stratified 5-fold CV, justified by runtime).
  (b) Learning curve: AUROC vs training sample size (n=20, 35, 50, 65, 80, 95; 50 repeats each)
      for Parsimonious L2-LR and Skeleton-Dual RF.
  (c) Negative-control features:
      - Synthetic 7-D i.i.d. N(0,1) noise run through the exact nested LOSO pipeline (leakage check).
      - Signed lateral arm-swing bias (L - R) / (0.5*(L + R)) (biomechanical directional negative control).

Outputs study_uid only; zero PII or video_key values.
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
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu, norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
LEAK = ROOT / "results" / "leakfree_2026-12"
OUT = ROOT / "results" / "robustness_2026-12"
OOF = OUT / "oof"
TAB = OUT / "tables"
OOF.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

spec_p02 = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
p02 = importlib.util.module_from_spec(spec_p02)
spec_p02.loader.exec_module(p02)
p02.OOF_DIR = OOF

# Pre-specified 7 interpretable features (fixed before evaluation; zero QC/frame/GEI features):
# 6 spatiotemporal parameters surviving age/sex + FDR adjustment + canonical cadence_spm
PARSIMONIOUS_7 = [
    "arm_swing_rom",
    "arm_swing_asym",
    "step_width_norm",
    "trunk_var",
    "enbloc_duration_s",
    "enbloc_path_efficiency",
    "cadence_spm",
]

PARSIMONIOUS_6_FDR = [
    "arm_swing_rom",
    "arm_swing_asym",
    "step_width_norm",
    "trunk_var",
    "enbloc_duration_s",
    "enbloc_path_efficiency",
]

COV_AGE_SEX = ["age", "sex"]
COV_QC = ["mean_key_visibility", "mean_detection_rate", "min_detection_rate", "mean_n_frames", "n_videos"]
COV_QC_SET = COV_AGE_SEX + COV_QC + ["brightness_mean", "contrast_sd", "background_border_luma"]


def delong_paired_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=int)
    pos, neg = (y == 1), (y == 0)
    m, n = int(pos.sum()), int(neg.sum())

    def comp(scores):
        s_pos, s_neg = scores[pos], scores[neg]
        diff = s_pos[:, None] - s_neg[None, :]
        v10 = (diff > 0).mean(axis=1) + 0.5 * (diff == 0).mean(axis=1)
        v01 = (diff > 0).mean(axis=0) + 0.5 * (diff == 0).mean(axis=0)
        return float(v10.mean()), v10, v01

    a1, v10_1, v01_1 = comp(np.asarray(p1, dtype=float))
    a2, v10_2, v01_2 = comp(np.asarray(p2, dtype=float))
    S = np.cov(np.vstack([v10_1, v10_2])) / m + np.cov(np.vstack([v01_1, v01_2])) / n
    var_d = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    diff_auc = a1 - a2
    if var_d <= 1e-12:
        z, p = 0.0, 1.0
    else:
        z = diff_auc / np.sqrt(var_d)
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"auc1": a1, "auc2": a2, "diff": float(diff_auc), "z": float(z), "p_delong": p}


def paired_bootstrap_auc(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n = len(y)
    diffs = []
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


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Computes calibration intercept, calibration slope, Brier score, and ECE."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p))
    # Logistic calibration: logit(P(Y=1)) = alpha + beta * logit(p)
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    brier = float(brier_score_loss(y, p))
    # 10-bin quantile/uniform ECE
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (p >= edges[i]) & (p < edges[i + 1])
        else:
            m = (p >= edges[i]) & (p <= edges[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return {"cal_intercept": intercept, "cal_slope": slope, "brier": brier, "ece_10bin": float(ece)}


def fast_loso_logreg_auc(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> float:
    """Fast leak-free LOSO L2 Logistic Regression AUROC (imputation + scaling inside each fold)."""
    n = len(y)
    probs = np.empty(n, dtype=float)
    for i in range(n):
        tr = np.arange(n) != i
        Xtr, Xte = X[tr], X[i:i + 1]
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_i = np.where(np.isfinite(Xtr), Xtr, med)
        Xte_i = np.where(np.isfinite(Xte), Xte, med)
        mu = Xtr_i.mean(axis=0)
        sd = Xtr_i.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        Xtr_s = (Xtr_i - mu) / sd
        Xte_s = (Xte_i - mu) / sd
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500)
        clf.fit(Xtr_s, y[tr])
        probs[i] = clf.predict_proba(Xte_s)[0, 1]
    return float(roc_auc_score(y, probs))


def fast_5fold_rf_auc(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    """Leak-free stratified 5-fold RF AUROC for permutation testing."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = np.empty(len(y), dtype=float)
    for tr, te in skf.split(X, y):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr])
        Xte = imp.transform(X[te])
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=1,
            max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1,
        )
        clf.fit(Xtr, y[tr])
        probs[te] = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(y, probs))


def main():
    t0 = time.time()
    os.chdir(ROOT)

    df_lock = pd.read_csv(LEAK / "cohort_locked_111.csv").sort_values("study_uid").reset_index(drop=True)
    pv = pd.read_csv(LEAK / "features_per_video_111.csv")
    gei = np.load(LEAK / "gei_video_embeddings_222x432.npy")
    st_df = pd.read_csv(LEAK / "recording_setting_subject_level_deid.csv")
    d = df_lock.merge(st_df.drop(columns=["y_dip"]), on="study_uid", how="left")
    cols_map = p02.build_feature_sets(df_lock)

    # =========================================================================
    # ANALYSIS 5: PARSIMONIOUS INTERPRETABLE MODEL (L2 LOGISTIC REGRESSION)
    # =========================================================================
    print("=== ANALYSIS 5: PARSIMONIOUS MODEL ===")
    p_specs = [
        ("parsimonious7_logreg_loso", PARSIMONIOUS_7, None),
        ("parsimonious7_resid_agesex_logreg_loso", PARSIMONIOUS_7, COV_AGE_SEX),
        ("parsimonious7_resid_qc_logreg_loso", PARSIMONIOUS_7, COV_QC),
        ("parsimonious7_resid_qcset_logreg_loso", PARSIMONIOUS_7, COV_QC_SET),
        ("parsimonious6_fdr_logreg_loso", PARSIMONIOUS_6_FDR, None),
        ("parsimonious6_fdr_resid_qcset_logreg_loso", PARSIMONIOUS_6_FDR, COV_QC_SET),
    ]

    p_metrics = {}
    p_oofs = {}
    for nm, fcols, resid in p_specs:
        oof_df, met = p02.run_nested_cv(
            nm, d, "y_dip", fcols, pv, gei,
            model_type="logreg", use_gei_pca=False, include_dual_pca=False,
            resid_cols=resid, cv_mode="loso",
        )
        oof_df = oof_df.sort_values("study_uid").reset_index(drop=True)
        cal_raw = calibration_metrics(oof_df["y_true"].values, oof_df["y_prob_raw"].values)
        cal_platt = calibration_metrics(oof_df["y_true"].values, oof_df["y_prob_cal"].values)
        met["calibration_raw"] = cal_raw
        met["calibration_platt"] = cal_platt
        p_metrics[nm] = met
        p_oofs[nm] = oof_df
        print(f"  {nm}: AUROC={met['auroc']:.3f} [{met['auroc_ci_lo']:.3f}, {met['auroc_ci_hi']:.3f}] "
              f"Sens={met['sens']:.3f} Spec={met['spec']:.3f} Brier(cal)={met['brier_cal']:.3f} "
              f"CalSlope={cal_platt['cal_slope']:.2f} ECE={cal_platt['ece_10bin']:.3f}")

    # Standardized L2-LR coefficients across LOSO folds (for interpretability table)
    X7 = d[PARSIMONIOUS_7].values.astype(float)
    y = d["y_dip"].values.astype(int)
    coefs = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X7[tr]))
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        clf.fit(Xtr, y[tr])
        coefs.append(clf.coef_[0])
    coefs = np.asarray(coefs)
    coef_df = pd.DataFrame({
        "feature": PARSIMONIOUS_7,
        "beta_mean": coefs.mean(axis=0),
        "beta_sd": coefs.std(axis=0),
        "or_per_sd": np.exp(coefs.mean(axis=0)),
    })
    coef_df.to_csv(TAB / "04_parsimonious7_coefficients.csv", index=False)

    # Paired comparisons: Parsimonious-7 L2-LR vs Full Leak-free IMCDF RF & Skeleton-Dual RF
    rf_imcdf = pd.read_csv(LEAK / "oof" / "imcdf_rf_loso.csv").sort_values("study_uid").reset_index(drop=True)
    rf_skel = pd.read_csv(LEAK / "oof" / "ablation_skeleton_dual_rf_loso.csv").sort_values("study_uid").reset_index(drop=True)
    rf_imcdf_qcset = pd.read_csv(LEAK / "oof" / "imcdf_resid_age_sex_qc_setting_rf_loso.csv").sort_values("study_uid").reset_index(drop=True)
    o_p7 = p_oofs["parsimonious7_logreg_loso"]
    o_p7_qcset = p_oofs["parsimonious7_resid_qcset_logreg_loso"]
    assert list(o_p7["study_uid"]) == list(rf_imcdf["study_uid"]) == list(rf_skel["study_uid"])

    comparisons = {}
    for tag, a_df, b_df in [
        ("parsimonious7_vs_imcdf_rf", o_p7, rf_imcdf),
        ("parsimonious7_vs_skeleton_dual_rf", o_p7, rf_skel),
        ("parsimonious7_qcset_vs_imcdf_qcset_rf", o_p7_qcset, rf_imcdf_qcset),
    ]:
        dl = delong_paired_test(y, a_df["y_prob_raw"].values, b_df["y_prob_raw"].values)
        bt = paired_bootstrap_auc(y, a_df["y_prob_raw"].values, b_df["y_prob_raw"].values)
        comparisons[tag] = {**dl, **bt}
        print(f"  Compare {tag}: {dl['auc1']:.3f} vs {dl['auc2']:.3f}, diff={dl['diff']:+.3f}, DeLong p={dl['p_delong']:.4f}, Boot p={bt['p_boot']:.4f}")

    # =========================================================================
    # ANALYSIS 6(a): PERMUTATION TESTS
    # =========================================================================
    print("\n=== ANALYSIS 6(a): PERMUTATION TESTS ===")
    t_perm = time.time()
    obs_p7_fast = fast_loso_logreg_auc(X7, y, C=1.0)
    rng_p = np.random.default_rng(2026)
    perm_ys_1000 = [rng_p.permutation(y) for _ in range(1000)]
    null_p7 = np.asarray(Parallel(n_jobs=8)(
        delayed(fast_loso_logreg_auc)(X7, yp, 1.0) for yp in perm_ys_1000
    ))
    p_perm_p7 = float((1 + np.sum(null_p7 >= obs_p7_fast)) / (1 + len(null_p7)))
    print(f"  Parsimonious-7 L2-LR (1000 perms): obs={obs_p7_fast:.4f}, null={null_p7.mean():.4f} +/- {null_p7.std():.4f}, "
          f"95th={np.percentile(null_p7, 95):.4f}, p={p_perm_p7:.4f} ({time.time() - t_perm:.1f}s)")

    # RF permutation test (200 perms, stratified 5-fold CV on skeleton_dual features)
    t_perm_rf = time.time()
    X_skel = d[cols_map["skeleton_dual"]].values.astype(float)
    obs_rf_5f = fast_5fold_rf_auc(X_skel, y, seed=42)
    perm_ys_200 = [rng_p.permutation(y) for _ in range(200)]
    null_rf = np.asarray(Parallel(n_jobs=8)(
        delayed(fast_5fold_rf_auc)(X_skel, yp, 100 + k) for k, yp in enumerate(perm_ys_200)
    ))
    p_perm_rf = float((1 + np.sum(null_rf >= obs_rf_5f)) / (1 + len(null_rf)))
    print(f"  Skeleton-Dual RF (200 perms, 5-fold CV): obs={obs_rf_5f:.4f}, null={null_rf.mean():.4f} +/- {null_rf.std():.4f}, "
          f"95th={np.percentile(null_rf, 95):.4f}, p={p_perm_rf:.4f} ({time.time() - t_perm_rf:.1f}s)")

    np.savez(TAB / "04_permutation_nulls.npz", null_p7=null_p7, obs_p7=obs_p7_fast, null_rf=null_rf, obs_rf=obs_rf_5f)

    # =========================================================================
    # ANALYSIS 6(b): LEARNING CURVE
    # =========================================================================
    print("\n=== ANALYSIS 6(b): LEARNING CURVE ===")
    t_lc = time.time()
    train_sizes = [20, 35, 50, 65, 80, 95]
    n_repeats = 50

    def eval_lc_size(n_tr: int):
        sss = StratifiedShuffleSplit(n_splits=n_repeats, train_size=n_tr, random_state=42 + n_tr)
        aucs_p7, aucs_rf = [], []
        for tr, te in sss.split(X7, y):
            if len(np.unique(y[te])) < 2:
                continue
            # Parsimonious 7 L2-LR
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            Xtr7 = sc.fit_transform(imp.fit_transform(X7[tr]))
            Xte7 = sc.transform(imp.transform(X7[te]))
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500)
            lr.fit(Xtr7, y[tr])
            aucs_p7.append(roc_auc_score(y[te], lr.predict_proba(Xte7)[:, 1]))

            # Skeleton-dual RF
            imp2 = SimpleImputer(strategy="median")
            Xtr_s = imp2.fit_transform(X_skel[tr])
            Xte_s = imp2.transform(X_skel[te])
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=5, min_samples_leaf=1,
                max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1,
            )
            rf.fit(Xtr_s, y[tr])
            aucs_rf.append(roc_auc_score(y[te], rf.predict_proba(Xte_s)[:, 1]))
        return {
            "n_train": int(n_tr),
            "n_test": int(len(y) - n_tr),
            "n_repeats": int(len(aucs_p7)),
            "p7_mean": float(np.mean(aucs_p7)),
            "p7_sd": float(np.std(aucs_p7)),
            "p7_ci_lo": float(np.percentile(aucs_p7, 2.5)),
            "p7_ci_hi": float(np.percentile(aucs_p7, 97.5)),
            "rf_mean": float(np.mean(aucs_rf)),
            "rf_sd": float(np.std(aucs_rf)),
            "rf_ci_lo": float(np.percentile(aucs_rf, 2.5)),
            "rf_ci_hi": float(np.percentile(aucs_rf, 97.5)),
        }

    lc_rows = Parallel(n_jobs=6)(delayed(eval_lc_size)(sz) for sz in train_sizes)
    lc_df = pd.DataFrame(lc_rows)
    lc_df.to_csv(TAB / "04_learning_curve.csv", index=False)
    print(lc_df[["n_train", "p7_mean", "p7_sd", "rf_mean", "rf_sd"]].round(3).to_string(index=False))
    print(f"  Learning curve done in {time.time() - t_lc:.1f}s")

    # =========================================================================
    # ANALYSIS 6(c): NEGATIVE-CONTROL FEATURES
    # =========================================================================
    print("\n=== ANALYSIS 6(c): NEGATIVE CONTROLS ===")
    rng_nc = np.random.default_rng(42)
    d_nc = d[["study_uid", "group", "y_dip"]].copy()
    noise_cols = [f"neg_noise_{k}" for k in range(7)]
    for k, c in enumerate(noise_cols):
        d_nc[c] = rng_nc.normal(0.0, 1.0, size=len(d_nc))

    # Biomechanical directional negative control: signed lateral arm-swing bias (L - R) / (0.5*(L + R))
    al = d["arm_swing_l"].astype(float)
    ar = d["arm_swing_r"].astype(float)
    d_nc["neg_signed_arm_bias"] = (al - ar) / (0.5 * (al + ar) + 1e-6)

    # Group comparison for signed arm bias
    g_dip = d_nc.loc[d_nc["y_dip"] == 1, "neg_signed_arm_bias"].dropna().values
    g_ctrl = d_nc.loc[d_nc["y_dip"] == 0, "neg_signed_arm_bias"].dropna().values
    u_stat, u_p = mannwhitneyu(g_dip, g_ctrl, alternative="two-sided")
    pooled_sd = np.sqrt(((len(g_dip) - 1) * np.var(g_dip, ddof=1) + (len(g_ctrl) - 1) * np.var(g_ctrl, ddof=1)) / (len(g_dip) + len(g_ctrl) - 2))
    d_signed = float((g_dip.mean() - g_ctrl.mean()) / max(pooled_sd, 1e-9))

    # Run nested LOSO on negative controls
    _, met_nc_noise_lr = p02.run_nested_cv(
        "negctrl_noise7_logreg_loso", d_nc, "y_dip", noise_cols, pv, gei,
        model_type="logreg", use_gei_pca=False, include_dual_pca=False, cv_mode="loso",
    )
    _, met_nc_noise_rf = p02.run_nested_cv(
        "negctrl_noise7_rf_loso", d_nc, "y_dip", noise_cols, pv, gei,
        model_type="rf", use_gei_pca=False, include_dual_pca=False, cv_mode="loso",
    )
    _, met_nc_signed_lr = p02.run_nested_cv(
        "negctrl_signed_arm_bias_logreg_loso", d_nc, "y_dip", ["neg_signed_arm_bias"], pv, gei,
        model_type="logreg", use_gei_pca=False, include_dual_pca=False, cv_mode="loso",
    )

    neg_ctrl = {
        "synthetic_noise7_logreg_loso": met_nc_noise_lr,
        "synthetic_noise7_rf_loso": met_nc_noise_rf,
        "signed_arm_bias": {
            "dip_mean": float(g_dip.mean()),
            "dip_sd": float(g_dip.std(ddof=1)),
            "ctrl_mean": float(g_ctrl.mean()),
            "ctrl_sd": float(g_ctrl.std(ddof=1)),
            "cohen_d": d_signed,
            "mannwhitney_p": float(u_p),
            "logreg_loso": met_nc_signed_lr,
        },
    }
    print(f"  Noise-7 LR LOSO AUROC={met_nc_noise_lr['auroc']:.3f} [{met_nc_noise_lr['auroc_ci_lo']:.3f}, {met_nc_noise_lr['auroc_ci_hi']:.3f}]")
    print(f"  Noise-7 RF LOSO AUROC={met_nc_noise_rf['auroc']:.3f} [{met_nc_noise_rf['auroc_ci_lo']:.3f}, {met_nc_noise_rf['auroc_ci_hi']:.3f}]")
    print(f"  Signed Arm Bias: DIP={g_dip.mean():+.3f} vs Ctrl={g_ctrl.mean():+.3f}, d={d_signed:+.3f}, p={u_p:.4f}, LR AUROC={met_nc_signed_lr['auroc']:.3f}")

    summary = {
        "parsimonious_7_features": PARSIMONIOUS_7,
        "parsimonious_models": p_metrics,
        "paired_comparisons": comparisons,
        "permutation_tests": {
            "parsimonious7_logreg_loso_1000": {
                "n_perm": 1000,
                "observed_auroc": obs_p7_fast,
                "nested_cv_auroc": p_metrics["parsimonious7_logreg_loso"]["auroc"],
                "null_mean": float(null_p7.mean()),
                "null_sd": float(null_p7.std()),
                "null_p95": float(np.percentile(null_p7, 95)),
                "p_value": p_perm_p7,
            },
            "skeleton_dual_rf_5fold_200": {
                "n_perm": 200,
                "cv_scheme": "stratified_5fold_fixed_hp",
                "observed_auroc": obs_rf_5f,
                "null_mean": float(null_rf.mean()),
                "null_sd": float(null_rf.std()),
                "null_p95": float(np.percentile(null_rf, 95)),
                "p_value": p_perm_rf,
            },
        },
        "learning_curve": lc_rows,
        "negative_controls": neg_ctrl,
    }
    (TAB / "04_parsimonious_and_stats_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float)
    )
    print(f"DONE Analyses 5 & 6 in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
