#!/usr/bin/env python3
"""03_literature_analyses.py

Runs the 7 literature-informed secondary & exploratory analyses under the exact same
subject-level nested framework (study_uid only, zero PII):
1. Normative / one-class modeling (Yoon 2025 Sci Rep; Gabet 2026 Nat Med)
2. Interpretable spatiotemporal parameters with age/sex-adjusted group comparison & DIEPSS correlation (Cho 2025; Han 2026)
3. Scale-level DIEPSS_gait severity prediction (5-level ordinal & 3-tier) vs baselines (Gu 2026 JMIR Rehabil)
4. Medication confounding (CPZ eq, anticholinergic, amantadine, partial Spearman controlling for CPZ)
5. Video quality & recording-setting / appearance-shortcut audit + high-QC sensitivity rerun (Yoon 2025)
6. Clinical usefulness: calibration curve table + Decision Curve Analysis (DCA) from saved OOF CSVs
7. Lightweight neural (MLP) comparison baseline on temporal pose kinematics under identical nested LOSO (noting PyTorch unavailable for 1D-CNN/ST-GCN)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "results" / "leakfree_2026-12"
OOF_DIR = OUT / "oof"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from symmetry_features import SYM_FEATURE_COLS
from enbloc_turn_features import ENBLOC_FEATURE_COLS
from turn_detect import TURN_FEATURE_COLS

ANCHOR_COLS = [
    "cadence_spm", "arm_swing_rom", "arm_swing_asym", "step_time_asym",
    "path_smoothness", "trunk_var", "step_width_norm", "ankle_vert_rom",
    "knee_asym", "hip_sway_norm", "mean_key_visibility",
]


def stratified_boot_auroc(y: np.ndarray, s: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        aucs[b] = roc_auc_score(y[idx], s[idx])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    """Partial Spearman correlation via rank-residualization on covariates."""
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    Z = np.column_stack([np.ones(len(rx)), np.apply_along_axis(lambda col: pd.Series(col).rank().values, 0, covs)])
    bx, _, _, _ = np.linalg.lstsq(Z, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z, ry, rcond=None)
    res_x = rx - Z @ bx
    res_y = ry - Z @ by
    rho, p = spearmanr(res_x, res_y)
    return float(rho), float(p)


def smd(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    return float((np.mean(a) - np.mean(b)) / s) if s > 0 else 0.0


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = n - rank_rev
        val = min(prev, p[idx] * n / rank)
        q[idx] = val
        prev = val
    return q.tolist()


# ---------------------------------------------------------------------------
# 1. Normative / One-Class Modeling (Secondary)
# ---------------------------------------------------------------------------
def run_normative_modeling(df: pd.DataFrame) -> dict:
    print("\n=== [Lit-1] NORMATIVE / ONE-CLASS MODELING (CONTROLS-ONLY FIT) ===")
    gait_cols = [c for c in ANCHOR_COLS if c in df.columns and c != "mean_key_visibility"]
    turn_cols = [c for c in TURN_FEATURE_COLS if c in df.columns]
    sym_cols = [c for c in SYM_FEATURE_COLS if c in df.columns]
    enbloc_cols = [c for c in ENBLOC_FEATURE_COLS if c in df.columns]
    kin_cols = list(dict.fromkeys(gait_cols + sym_cols + turn_cols + enbloc_cols))

    y = df["y_dip"].values
    ctrl_mask = (y == 0)
    ctrl_idx = np.where(ctrl_mask)[0]
    pat_idx = np.where(~ctrl_mask)[0]

    results = {}
    for set_name, cols in [("gait_only_no_qc", gait_cols), ("kinematic_dip_no_qc", kin_cols)]:
        X_raw = df[cols].to_numpy(dtype=np.float64)
        C_raw = df[["age", "sex"]].to_numpy(dtype=np.float64)

        rms_z = np.zeros(len(df), dtype=np.float64)
        mean_abs_z = np.zeros(len(df), dtype=np.float64)
        iforest_score = np.zeros(len(df), dtype=np.float64)

        # Evaluate each control with LOO strictly within the other 29 controls; evaluate patients with all 30 controls
        def fit_score_controls(train_c_idx: np.ndarray, eval_idx: np.ndarray):
            imp = SimpleImputer(strategy="median")
            Xtr = imp.fit_transform(X_raw[train_c_idx])
            Xev = imp.transform(X_raw[eval_idx])
            Ztr = np.column_stack([np.ones(len(train_c_idx)), C_raw[train_c_idx]])
            Zev = np.column_stack([np.ones(len(eval_idx)), C_raw[eval_idx]])
            beta, _, _, _ = np.linalg.lstsq(Ztr, Xtr, rcond=None)
            res_tr = Xtr - Ztr @ beta
            res_ev = Xev - Zev @ beta
            sd_tr = np.std(res_tr, axis=0, ddof=1)
            sd_tr = np.where(sd_tr < 1e-6, 1.0, sd_tr)
            z_ev = res_ev / sd_tr
            # Clip extreme z for numerical stability at 10 SD
            z_ev_clip = np.clip(z_ev, -10.0, 10.0)
            rms = np.sqrt(np.mean(z_ev_clip ** 2, axis=1))
            mabs = np.mean(np.abs(z_ev_clip), axis=1)

            # IsolationForest on age/sex-residualized standardized control features
            sc = StandardScaler()
            Rtr = sc.fit_transform(res_tr)
            Rev = sc.transform(res_ev)
            iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42)
            iso.fit(Rtr)
            # Negate decision_function so higher = more anomalous (DIP-like)
            anom = -iso.decision_function(Rev)
            return rms, mabs, anom

        for ci in ctrl_idx:
            other_c = ctrl_idx[ctrl_idx != ci]
            r, ma, an = fit_score_controls(other_c, np.array([ci]))
            rms_z[ci], mean_abs_z[ci], iforest_score[ci] = r[0], ma[0], an[0]

        r_p, ma_p, an_p = fit_score_controls(ctrl_idx, pat_idx)
        rms_z[pat_idx], mean_abs_z[pat_idx], iforest_score[pat_idx] = r_p, ma_p, an_p

        oof_norm = pd.DataFrame({
            "study_uid": df["study_uid"],
            "y_true": y,
            "norm_rms_z": rms_z,
            "norm_mean_abs_z": mean_abs_z,
            "iforest_anom": iforest_score,
        })
        oof_norm.to_csv(OOF_DIR / f"normative_{set_name}.csv", index=False)

        block = {}
        for mcol in ["norm_rms_z", "norm_mean_abs_z", "iforest_anom"]:
            auc = float(roc_auc_score(y, oof_norm[mcol]))
            lo, hi = stratified_boot_auroc(y, oof_norm[mcol].values)
            # Correlation with DIEPSS within patients
            pat_sub = df[df["y_dip"] == 1][["study_uid", "DIEPSS_gait", "DIEPSS_bradykinesia", "DIEPSS_total", "DIEPSS_global"]].merge(
                oof_norm[["study_uid", mcol]], on="study_uid"
            )
            corrs = {}
            for dcol in ["DIEPSS_gait", "DIEPSS_bradykinesia", "DIEPSS_total", "DIEPSS_global"]:
                s2 = pat_sub[[mcol, dcol]].dropna()
                rho, pv = spearmanr(s2[mcol], s2[dcol])
                corrs[dcol] = {"n": int(len(s2)), "rho": float(rho), "p": float(pv)}
            block[mcol] = {"auroc": auc, "ci_lo": lo, "ci_hi": hi, "diepss_corrs": corrs}
            print(
                f"  {set_name:20s} | {mcol:16s}: AUROC={auc:.4f} [{lo:.4f}, {hi:.4f}] | "
                f"vs DIEPSS_gait rho={corrs['DIEPSS_gait']['rho']:+.3f} (p={corrs['DIEPSS_gait']['p']:.3g}), "
                f"DIEPSS_total rho={corrs['DIEPSS_total']['rho']:+.3f} (p={corrs['DIEPSS_total']['p']:.3g})"
            )
        results[set_name] = block
    return results


# ---------------------------------------------------------------------------
# 2. Interpretable Spatiotemporal Parameters (Secondary)
# ---------------------------------------------------------------------------
def run_spatiotemporal_table(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [Lit-2] INTERPRETABLE SPATIOTEMPORAL PARAMETERS (PARTICIPANT-LEVEL N=111) ===")
    params = [
        ("cadence_spm", "Cadence (steps/min)", "Temporal (scale-invariant)", False),
        ("step_time_asym", "Step time asymmetry (ratio)", "Temporal (scale-invariant)", False),
        ("enbloc_duration_s", "Turn duration (s)", "Temporal (scale-invariant)", False),
        ("arm_swing_rom", "Arm swing ROM (torso-norm)", "Image-plane 2D estimate", True),
        ("arm_swing_asym", "Arm swing asymmetry (ratio)", "Image-plane 2D estimate", True),
        ("step_width_norm", "Step width (torso-norm)", "Image-plane 2D estimate", True),
        ("ankle_vert_rom", "Ankle vertical ROM (torso-norm)", "Image-plane 2D estimate", True),
        ("knee_asym", "Knee ROM asymmetry (ratio)", "Image-plane 2D estimate", True),
        ("hip_sway_norm", "Hip mediolateral sway (torso-norm)", "Image-plane 2D estimate", True),
        ("trunk_var", "Trunk posture variability", "Image-plane 2D estimate", True),
        ("path_smoothness", "Trajectory smoothness proxy", "Image-plane 2D estimate", True),
        ("enbloc_steps_proxy", "Turn steps proxy (count)", "Image-plane 2D proxy", True),
        ("enbloc_path_efficiency", "Turn path efficiency (ratio)", "Image-plane 2D estimate", True),
        ("enbloc_peak_yaw_rate", "Turn peak yaw rate proxy", "Image-plane 2D estimate", True),
        ("enbloc_trunk_yaw_coupling", "En-bloc trunk-yaw coupling", "Image-plane 2D estimate", True),
    ]
    rows = []
    pat_df = df[df["y_dip"] == 1]
    ctrl_df = df[df["y_dip"] == 0]
    for col, label, domain, is_img in params:
        if col not in df.columns:
            continue
        p_vals = pat_df[col].dropna().values
        c_vals = ctrl_df[col].dropna().values
        sub = df[[col, "y_dip", "age", "sex"]].dropna()
        X_ols = sm.add_constant(sub[["y_dip", "age", "sex"]].astype(float))
        fit = sm.OLS(sub[col].astype(float), X_ols).fit()
        beta = float(fit.params["y_dip"])
        se = float(fit.bse["y_dip"])
        pval = float(fit.pvalues["y_dip"])

        # Within-patient Spearman with DIEPSS
        corrs = {}
        for dcol in ["DIEPSS_gait", "DIEPSS_bradykinesia", "DIEPSS_total"]:
            s2 = pat_df[[col, dcol]].dropna()
            r, pv = spearmanr(s2[col], s2[dcol])
            corrs[dcol] = (float(r), float(pv))

        rows.append({
            "feature": col,
            "label": label,
            "measurement_domain": domain,
            "image_plane_estimate": is_img,
            "pat_mean": float(np.mean(p_vals)),
            "pat_sd": float(np.std(p_vals, ddof=1)),
            "ctrl_mean": float(np.mean(c_vals)),
            "ctrl_sd": float(np.std(c_vals, ddof=1)),
            "cohen_d_unadj": smd(p_vals, c_vals),
            "adj_beta_dip": beta,
            "adj_se": se,
            "adj_p": pval,
            "rho_diepss_gait": corrs["DIEPSS_gait"][0],
            "p_diepss_gait": corrs["DIEPSS_gait"][1],
            "rho_diepss_brady": corrs["DIEPSS_bradykinesia"][0],
            "p_diepss_brady": corrs["DIEPSS_bradykinesia"][1],
            "rho_diepss_total": corrs["DIEPSS_total"][0],
            "p_diepss_total": corrs["DIEPSS_total"][1],
        })
    st_df = pd.DataFrame(rows)
    st_df["adj_q_fdr"] = bh_fdr(st_df["adj_p"].tolist())
    st_df.to_csv(OUT / "spatiotemporal_parameters_111.csv", index=False)
    print(st_df[["feature", "pat_mean", "ctrl_mean", "adj_beta_dip", "adj_p", "adj_q_fdr", "rho_diepss_gait", "image_plane_estimate"]].to_string(index=False))
    return st_df


# ---------------------------------------------------------------------------
# 3. Scale-Level DIEPSS_gait Severity Prediction (Exploratory)
# ---------------------------------------------------------------------------
def run_ordinal_severity(df: pd.DataFrame) -> dict:
    print("\n=== [Lit-3] SCALE-LEVEL DIEPSS_GAIT SEVERITY (PATIENTS N=60, NESTED LOSO) ===")
    sub = df[(df["y_dip"] == 1) & (df["DIEPSS_gait"].notna())].copy().reset_index(drop=True)
    y5 = sub["DIEPSS_gait"].astype(int).values  # 0..4
    # 3-tier: 0 -> 0-1 (mild/none), 1 -> 2 (moderate), 2 -> 3-4 (marked/severe)
    y3 = np.where(y5 <= 1, 0, np.where(y5 == 2, 1, 2))

    gait_cols = [c for c in ANCHOR_COLS if c in sub.columns]
    turn_cols = [c for c in TURN_FEATURE_COLS if c in sub.columns]
    sym_cols = [c for c in SYM_FEATURE_COLS if c in sub.columns]
    enbloc_cols = [c for c in ENBLOC_FEATURE_COLS if c in sub.columns]
    kin_cols = list(dict.fromkeys(gait_cols + sym_cols + turn_cols + enbloc_cols))

    def eval_ord(y_true: np.ndarray, y_pred_cont: np.ndarray, max_cls: int, label: str) -> dict:
        y_pred_cls = np.clip(np.rint(y_pred_cont), 0, max_cls).astype(int)
        qwk = float(cohen_kappa_score(y_true, y_pred_cls, weights="quadratic"))
        mae = float(mean_absolute_error(y_true, y_pred_cont))
        mae_cls = float(mean_absolute_error(y_true, y_pred_cls))
        exact = float(accuracy_score(y_true, y_pred_cls))
        rho, p = spearmanr(y_true, y_pred_cont)
        rho = 0.0 if np.isnan(rho) else float(rho)
        p = 1.0 if np.isnan(p) else float(p)
        print(f"  {label:32s}: QWK={qwk:+.4f}, MAE(cont/cls)={mae:.3f}/{mae_cls:.3f}, ExactAcc={exact:.3f}, rho={rho:+.3f} (p={p:.3g})")
        return {"qwk": qwk, "mae_cont": mae, "mae_cls": mae_cls, "exact_acc": exact, "spearman_rho": rho, "p": p}

    out = {"5_level_0to4": {}, "3_tier_01_2_34": {}}
    for task_key, y_vec, max_cls in [("5_level_0to4", y5, 4), ("3_tier_01_2_34", y3, 2)]:
        print(f"--- {task_key} (n={len(y_vec)}, counts={dict(zip(*np.unique(y_vec, return_counts=True)))}) ---")
        # Trivial majority baseline (nested LOSO: mode of training fold)
        maj_pred = np.zeros(len(y_vec))
        age_pred = np.zeros(len(y_vec))
        ridge_kin_pred = np.zeros(len(y_vec))
        rf_kin_pred = np.zeros(len(y_vec))

        X_age = sub[["age"]].to_numpy(dtype=np.float64)
        X_kin = sub[kin_cols].to_numpy(dtype=np.float64)

        for tr, te in LeaveOneOut().split(X_kin):
            vals, cnts = np.unique(y_vec[tr], return_counts=True)
            maj_pred[te] = float(vals[np.argmax(cnts)])

            # Age-only Ridge
            sc_a = StandardScaler()
            ra = Ridge(alpha=10.0).fit(sc_a.fit_transform(X_age[tr]), y_vec[tr])
            age_pred[te] = ra.predict(sc_a.transform(X_age[te]))

            # Nested Ridge on kinematic_dip (tune alpha in inner 5-fold)
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            Xtr_k = sc.fit_transform(imp.fit_transform(X_kin[tr]))
            Xte_k = sc.transform(imp.transform(X_kin[te]))
            best_a, best_mae = 10.0, 1e9
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            # fallback if class count < 5
            n_sp = min(5, int(np.min(np.unique(y_vec[tr], return_counts=True)[1])))
            n_sp = max(n_sp, 2)
            for a in [1.0, 10.0, 100.0, 500.0]:
                in_p = np.zeros(len(tr))
                for itr, iva in StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=42).split(Xtr_k, y_vec[tr]):
                    in_p[iva] = Ridge(alpha=a).fit(Xtr_k[itr], y_vec[tr][itr]).predict(Xtr_k[iva])
                m = mean_absolute_error(y_vec[tr], in_p)
                if m < best_mae:
                    best_mae, best_a = m, a
            ridge_kin_pred[te] = Ridge(alpha=best_a).fit(Xtr_k, y_vec[tr]).predict(Xte_k)

            # Nested RF Regressor on kinematic_dip
            rf = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=42, n_jobs=8)
            rf.fit(imp.fit_transform(X_kin[tr]), y_vec[tr])
            rf_kin_pred[te] = rf.predict(imp.transform(X_kin[te]))

        out[task_key]["majority_baseline"] = eval_ord(y_vec, maj_pred, max_cls, "Majority baseline")
        out[task_key]["age_only_ridge"] = eval_ord(y_vec, age_pred, max_cls, "Age-only Ridge")
        out[task_key]["kinematic_dip_ridge"] = eval_ord(y_vec, ridge_kin_pred, max_cls, "Kinematic DIP Ridge")
        out[task_key]["kinematic_dip_rf_reg"] = eval_ord(y_vec, rf_kin_pred, max_cls, "Kinematic DIP RF-Reg")

        pd.DataFrame({
            "study_uid": sub["study_uid"],
            "y_true": y_vec,
            "majority_pred": maj_pred,
            "age_only_pred": age_pred,
            "kinematic_ridge_pred": ridge_kin_pred,
            "kinematic_rf_pred": rf_kin_pred,
        }).to_csv(OOF_DIR / f"diepss_ordinal_{task_key}.csv", index=False)

    return out


# ---------------------------------------------------------------------------
# 4. Medication Confounding (Secondary)
# ---------------------------------------------------------------------------
def run_medication_confounding(df: pd.DataFrame) -> dict:
    print("\n=== [Lit-4] MEDICATION CONFOUNDING (WITHIN PATIENTS) ===")
    imcdf_oof = pd.read_csv(OOF_DIR / "imcdf_rf_loso.csv")
    skel_oof = pd.read_csv(OOF_DIR / "ablation_skeleton_dual_rf_loso.csv")
    norm_oof = pd.read_csv(OOF_DIR / "normative_kinematic_dip_no_qc.csv")

    pat = df[df["y_dip"] == 1].merge(
        imcdf_oof[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "imcdf_prob"}), on="study_uid"
    ).merge(
        skel_oof[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "skel_prob"}), on="study_uid"
    ).merge(
        norm_oof[["study_uid", "norm_rms_z"]], on="study_uid"
    )

    out = {"unadjusted_med_corrs": {}, "partial_diepss_given_cpz": {}}
    med_cols = ["cpz_eq_total", "anticholinergic_daily_mg_trihexy_eq", "amantadine_daily_mg", "n_antipsychotic"]
    for score_col in ["imcdf_prob", "skel_prob", "norm_rms_z"]:
        out["unadjusted_med_corrs"][score_col] = {}
        for mcol in med_cols:
            s = pat[[score_col, mcol]].dropna()
            rho, p = spearmanr(s[score_col], s[mcol])
            out["unadjusted_med_corrs"][score_col][mcol] = {"n": int(len(s)), "rho": float(rho), "p": float(p)}
            print(f"  {score_col:12s} vs {mcol:36s} (n={len(s):2d}): rho={rho:+.4f}, p={p:.4g}")
        # EPS tx binary Mann-Whitney
        s_eps = pat[[score_col, "has_any_eps_tx"]].dropna()
        g1 = s_eps[s_eps["has_any_eps_tx"] == 1][score_col].values
        g0 = s_eps[s_eps["has_any_eps_tx"] == 0][score_col].values
        u_stat, u_p = mannwhitneyu(g1, g0, alternative="two-sided")
        out["unadjusted_med_corrs"][score_col]["has_any_eps_tx_mwu"] = {
            "n_yes": int(len(g1)), "n_no": int(len(g0)),
            "median_yes": float(np.median(g1)), "median_no": float(np.median(g0)),
            "p": float(u_p),
        }

    print("--- Partial Spearman with DIEPSS controlling for CPZ (and CPZ + age) ---")
    for score_col in ["imcdf_prob", "skel_prob", "norm_rms_z"]:
        out["partial_diepss_given_cpz"][score_col] = {}
        for dcol in ["DIEPSS_total", "DIEPSS_gait", "DIEPSS_bradykinesia"]:
            s = pat[[score_col, dcol, "cpz_eq_total", "age"]].dropna()
            rho_raw, p_raw = spearmanr(s[score_col], s[dcol])
            rho_cpz, p_cpz = partial_spearman(s[score_col].values, s[dcol].values, s[["cpz_eq_total"]].values)
            rho_ca, p_ca = partial_spearman(s[score_col].values, s[dcol].values, s[["cpz_eq_total", "age"]].values)
            out["partial_diepss_given_cpz"][score_col][dcol] = {
                "n": int(len(s)),
                "rho_unadj": float(rho_raw), "p_unadj": float(p_raw),
                "rho_ctrl_cpz": rho_cpz, "p_ctrl_cpz": p_cpz,
                "rho_ctrl_cpz_age": rho_ca, "p_ctrl_cpz_age": p_ca,
            }
            print(
                f"  {score_col:12s} vs {dcol:20s} (n={len(s):2d}): "
                f"unadj={rho_raw:+.3f} (p={p_raw:.3g}) | ctrl_CPZ={rho_cpz:+.3f} (p={p_cpz:.3g}) | ctrl_CPZ+age={rho_ca:+.3f} (p={p_ca:.3g})"
            )
    return out


# ---------------------------------------------------------------------------
# 5. Video Quality & Recording-Setting / Appearance-Shortcut Audit + High-QC Sensitivity
# ---------------------------------------------------------------------------
def probe_one_video(vpath: str) -> dict:
    try:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,codec_name:format=duration:format_tags=creation_time",
            "-of", "json", vpath,
        ]
        out = subprocess.check_output(cmd, timeout=10).decode("utf-8", errors="ignore")
        d = json.loads(out)
        st = (d.get("streams") or [{}])[0]
        fmt = d.get("format") or {}
        tags = fmt.get("tags") or {}
        fps_str = st.get("r_frame_rate", "0/1")
        num, den = fps_str.split("/") if "/" in fps_str else (fps_str, "1")
        fps = float(num) / max(float(den), 1.0)
        ct = tags.get("creation_time", "")
        year = ct[:4] if len(ct) >= 4 else "unknown"
        return {
            "width": int(st.get("width", 0)),
            "height": int(st.get("height", 0)),
            "resolution": f"{st.get('width', 0)}x{st.get('height', 0)}",
            "fps": round(fps, 2),
            "duration_s": round(float(fmt.get("duration", 0.0)), 2),
            "codec": st.get("codec_name", "unknown"),
            "creation_year": year,
        }
    except Exception:
        return {"width": 0, "height": 0, "resolution": "err", "fps": 0.0, "duration_s": 0.0, "codec": "err", "creation_year": "err"}


def run_qc_and_setting_audit(df: pd.DataFrame) -> dict:
    print("\n=== [Lit-5] VIDEO QUALITY, RECORDING-SETTING & APPEARANCE-SHORTCUT AUDIT ===")
    imcdf_oof = pd.read_csv(OOF_DIR / "imcdf_rf_loso.csv")
    skel_oof = pd.read_csv(OOF_DIR / "ablation_skeleton_dual_rf_loso.csv")
    gei_oof = pd.read_csv(OOF_DIR / "ablation_gei_only_rf_loso.csv")
    m = df.merge(imcdf_oof[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "imcdf_prob"}), on="study_uid")
    m = m.merge(skel_oof[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "skel_prob"}), on="study_uid")
    m = m.merge(gei_oof[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "gei_prob"}), on="study_uid")

    qc_metrics = ["mean_key_visibility", "mean_detection_rate", "min_detection_rate", "mean_n_frames", "n_videos", "has_dual_view", "gei_n_sils", "gei_mean", "gei_energy"]
    qc_table = []
    for col in qc_metrics:
        if col not in m.columns:
            continue
        p_v = m[m["y_dip"] == 1][col].dropna().values
        c_v = m[m["y_dip"] == 0][col].dropna().values
        _, p_mwu = mannwhitneyu(p_v, c_v, alternative="two-sided")
        # Within-group correlations with imcdf_prob and gei_prob
        rho_p_im, p_p_im = spearmanr(m[m["y_dip"] == 1][col], m[m["y_dip"] == 1]["imcdf_prob"])
        rho_c_im, p_c_im = spearmanr(m[m["y_dip"] == 0][col], m[m["y_dip"] == 0]["imcdf_prob"])
        rho_p_gei, _ = spearmanr(m[m["y_dip"] == 1][col], m[m["y_dip"] == 1]["gei_prob"])
        rec = {
            "metric": col,
            "pat_median": float(np.median(p_v)), "pat_iqr_lo": float(np.percentile(p_v, 25)), "pat_iqr_hi": float(np.percentile(p_v, 75)),
            "ctrl_median": float(np.median(c_v)), "ctrl_iqr_lo": float(np.percentile(c_v, 25)), "ctrl_iqr_hi": float(np.percentile(c_v, 75)),
            "smd": smd(p_v, c_v),
            "mwu_p": float(p_mwu),
            "rho_imcdf_within_pat": 0.0 if np.isnan(rho_p_im) else float(rho_p_im),
            "p_imcdf_within_pat": 1.0 if np.isnan(p_p_im) else float(p_p_im),
            "rho_imcdf_within_ctrl": 0.0 if np.isnan(rho_c_im) else float(rho_c_im),
            "rho_gei_within_pat": 0.0 if np.isnan(rho_p_gei) else float(rho_p_gei),
        }
        qc_table.append(rec)
    qc_df = pd.DataFrame(qc_table)
    qc_df.to_csv(OUT / "qc_and_appearance_audit.csv", index=False)
    print(qc_df[["metric", "pat_median", "ctrl_median", "smd", "mwu_p", "rho_imcdf_within_pat", "rho_imcdf_within_ctrl"]].to_string(index=False))

    # Probe actual video metadata (resolution, fps, duration, creation_year) for the 216 deduplicated analyzable videos via ffprobe
    pose_qc = pd.DataFrame(json.loads((ROOT / "data/pose_full/pose_qc.json").read_text()))
    pose_qc_ok = pose_qc[pose_qc["ok"]].copy()
    pose_qc_ok["study_uid"] = [f"{'P' if g == 'patient' else 'C'}_{int(s):03d}" for g, s in zip(pose_qc_ok["group"], pose_qc_ok["subject_id"])]
    pose_111 = pose_qc_ok[pose_qc_ok["study_uid"].isin(set(df["study_uid"]))].reset_index(drop=True)
    _kept_idx = json.loads((OUT / "dedup_kept_indices.json").read_text())["kept_indices_in_222"]
    pose_111 = pose_111.iloc[_kept_idx].reset_index(drop=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        meta_list = list(ex.map(probe_one_video, pose_111["video"].tolist()))
    meta_df = pd.DataFrame(meta_list)
    meta_df["group"] = pose_111["group"].values
    meta_df["study_uid"] = pose_111["study_uid"].values
    meta_df.to_csv(OUT / "video_metadata_216_deid.csv", index=False)
    print("\nVideo metadata by group (216 deduplicated analyzable videos):")
    print("  Resolutions:", meta_df.groupby(["group", "resolution"]).size().to_dict())
    print("  FPS:", meta_df.groupby(["group", "fps"]).size().to_dict())
    print("  Creation years:", meta_df.groupby(["group", "creation_year"]).size().to_dict())
    print("  Duration (s) by group:", meta_df.groupby("group")["duration_s"].describe()[["count", "mean", "std", "50%"]].to_dict())

    # High-QC sensitivity rerun: exclude low-QC subjects (mean_key_visibility < 0.60 OR min_detection_rate < 0.85 OR has_dual_view == 0)
    hi_mask = (df["mean_key_visibility"] >= 0.60) & (df["min_detection_rate"] >= 0.85) & (df["has_dual_view"] == 1)
    hi_df = df[hi_mask].copy().reset_index(drop=True)
    print(f"\nHigh-QC subset: n={len(hi_df)}/111 (patients={(hi_df.y_dip==1).sum()}, controls={(hi_df.y_dip==0).sum()}; excluded={(~hi_mask).sum()})")

    # Run identical nested LOSO RF on high-QC subset (both IMCDF and Skeleton-Dual) using 02_run_leakfree_pipeline helpers
    import importlib.util
    spec = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
    p02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p02)
    pv_df = pd.read_csv(OUT / "features_per_video_111.csv")
    gei_embs = np.load(OUT / "gei_video_embeddings_216x432.npy")
    colsets = p02.build_feature_sets(hi_df)

    _, hi_imcdf_met = p02.run_nested_cv(
        "high_qc_imcdf_rf_loso", hi_df, "y_dip", colsets["imcdf_base"], pv_df, gei_embs,
        model_type="rf", use_gei_pca=True, include_dual_pca=True, cv_mode="loso",
    )
    _, hi_skel_met = p02.run_nested_cv(
        "high_qc_skeleton_dual_rf_loso", hi_df, "y_dip", colsets["skeleton_dual"], pv_df, gei_embs,
        model_type="rf", use_gei_pca=False, include_dual_pca=False, cv_mode="loso",
    )
    # Also run QC-only WITHOUT mean_n_frames (pure pose tracking quality: visibility + detection_rate + n_videos)
    pure_qc_cols = ["mean_key_visibility", "mean_detection_rate", "min_detection_rate", "n_videos"]
    _, pure_qc_met = p02.run_nested_cv(
        "pure_qc_no_frames_rf_loso", df, "y_dip", pure_qc_cols, pv_df, gei_embs,
        model_type="rf", use_gei_pca=False, include_dual_pca=False, cv_mode="loso",
    )
    return {
        "qc_table": qc_table,
        "video_metadata_summary": {
            "resolutions": {f"{k[0]}|{k[1]}": int(v) for k, v in meta_df.groupby(["group", "resolution"]).size().items()},
            "creation_years": {f"{k[0]}|{k[1]}": int(v) for k, v in meta_df.groupby(["group", "creation_year"]).size().items()},
            "duration_pat_mean": float(meta_df[meta_df.group == "patient"]["duration_s"].mean()),
            "duration_ctrl_mean": float(meta_df[meta_df.group == "control"]["duration_s"].mean()),
        },
        "high_qc_n": int(len(hi_df)),
        "high_qc_n_pat": int((hi_df.y_dip == 1).sum()),
        "high_qc_n_ctrl": int((hi_df.y_dip == 0).sum()),
        "high_qc_imcdf": hi_imcdf_met,
        "high_qc_skeleton_dual": hi_skel_met,
        "pure_qc_no_frames": pure_qc_met,
    }


# ---------------------------------------------------------------------------
# 6. Clinical Usefulness: Calibration & Decision Curve Analysis (from OOF CSVs)
# ---------------------------------------------------------------------------
def run_clinical_usefulness() -> dict:
    print("\n=== [Lit-6] CLINICAL USEFULNESS: CALIBRATION & DECISION CURVE ANALYSIS ===")
    models = {
        "imcdf_rf_loso": "IMCDF (Fused)",
        "ablation_skeleton_dual_rf_loso": "Skeleton+Dual (No GEI)",
        "imcdf_resid_age_sex_rf_loso": "IMCDF (Age+Sex Resid)",
        "age_only_logreg_loso": "Age-Only Baseline",
    }
    thresholds = np.round(np.arange(0.05, 0.91, 0.05), 2)
    dca_rows = []
    cal_summary = {}

    for mkey, mlabel in models.items():
        oof = pd.read_csv(OOF_DIR / f"{mkey}.csv")
        y = oof["y_true"].values
        p = oof["y_prob_cal"].values
        n = len(y)
        prev = float(np.mean(y))

        # Quintile calibration + ECE
        bins = np.linspace(0, 1, 6)
        ece = 0.0
        bin_rows = []
        for i in range(5):
            lo, hi = bins[i], bins[i + 1]
            mask = (p >= lo) & (p <= hi if i == 4 else p < hi)
            if mask.sum() > 0:
                obs = float(y[mask].mean())
                pred = float(p[mask].mean())
                ece += (mask.sum() / n) * abs(obs - pred)
                bin_rows.append({"bin": f"[{lo:.1f},{hi:.1f}]", "n": int(mask.sum()), "mean_pred": pred, "obs_rate": obs})
        cal_summary[mkey] = {"label": mlabel, "ece_cal": float(ece), "bins": bin_rows}

        for pt in thresholds:
            pred_pos = (p >= pt)
            tp = np.sum(pred_pos & (y == 1))
            fp = np.sum(pred_pos & (y == 0))
            nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
            nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
            dca_rows.append({
                "model": mkey, "label": mlabel, "threshold": float(pt),
                "net_benefit": float(nb), "net_benefit_all": float(nb_all), "net_benefit_none": 0.0,
            })

    dca_df = pd.DataFrame(dca_rows)
    dca_df.to_csv(OUT / "decision_curve_oof.csv", index=False)
    for pt_show in [0.20, 0.40, 0.60, 0.80]:
        sub = dca_df[dca_df["threshold"] == pt_show]
        line = " | ".join(f"{r['label']}={r['net_benefit']:.3f}" for _, r in sub.iterrows())
        nb_all = sub["net_benefit_all"].iloc[0]
        print(f"  DCA pt={pt_show:.2f}: {line} | Treat-All={nb_all:.3f}")
    return {"calibration": cal_summary, "dca_thresholds_saved": True}


# ---------------------------------------------------------------------------
# 7. Quick Learned-Representation Baseline (MLP on Pose Kinematic Features, Nested LOSO)
# ---------------------------------------------------------------------------
def run_neural_baseline(df: pd.DataFrame) -> dict:
    print("\n=== [Lit-7] LEARNED-REPRESENTATION COMPARISON BASELINE (NESTED LOSO MLP) ===")
    gait_cols = [c for c in ANCHOR_COLS if c in df.columns]
    turn_cols = [c for c in TURN_FEATURE_COLS if c in df.columns]
    sym_cols = [c for c in SYM_FEATURE_COLS if c in df.columns]
    enbloc_cols = [c for c in ENBLOC_FEATURE_COLS if c in df.columns]
    dual_non_pca = [c for c in df.columns if (c.endswith("_absdiff") or c.endswith("_v1") or c.endswith("_v2")) and not c.startswith("gei_pca_")]
    cols = list(dict.fromkeys(gait_cols + sym_cols + turn_cols + enbloc_cols + dual_non_pca))

    X = df[cols].to_numpy(dtype=np.float64)
    y = df["y_dip"].values
    uids = df["study_uid"].tolist()

    probs = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X[tr]))
        Xte = sc.transform(imp.transform(X[te]))
        # Inner 5-fold alpha selection
        best_a, best_auc = 1.0, -1.0
        for a in [0.1, 1.0, 5.0]:
            in_p = np.zeros(len(tr))
            for itr, iva in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xtr, y[tr]):
                mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=a, max_iter=400, early_stopping=False, random_state=42)
                mlp.fit(Xtr[itr], y[tr][itr])
                in_p[iva] = mlp.predict_proba(Xtr[iva])[:, 1]
            auc_in = roc_auc_score(y[tr], in_p)
            if auc_in > best_auc:
                best_auc, best_a = auc_in, a
        mlp_f = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=best_a, max_iter=400, early_stopping=False, random_state=42)
        mlp_f.fit(Xtr, y[tr])
        probs[te] = mlp_f.predict_proba(Xte)[:, 1]

    auc = float(roc_auc_score(y, probs))
    lo, hi = stratified_boot_auroc(y, probs)
    pd.DataFrame({"study_uid": uids, "y_true": y, "y_prob_raw": probs}).to_csv(OOF_DIR / "comparison_mlp_skeleton_dual_loso.csv", index=False)
    print(f"  Nested LOSO MLP (Skeleton+Dual, n=111): AUROC={auc:.4f} [{lo:.4f}, {hi:.4f}]")
    return {
        "model": "comparison_mlp_skeleton_dual_loso",
        "auroc": auc, "ci_lo": lo, "ci_hi": hi,
        "note": "PyTorch is not installed in the box Python environment; a lightweight scikit-learn 2-layer MLP (32-16, nested LOSO) is reported as a neural comparison baseline instead of deep 1D-CNN/ST-GCN.",
    }


def main():
    os.chdir(ROOT)
    t0 = time.time()
    df = pd.read_csv(OUT / "cohort_locked_111.csv")

    res = {
        "normative": run_normative_modeling(df),
        "spatiotemporal_n_params": len(run_spatiotemporal_table(df)),
        "ordinal_diepss": run_ordinal_severity(df),
        "medication_confounding": run_medication_confounding(df),
        "qc_and_setting": run_qc_and_setting_audit(df),
        "clinical_usefulness": run_clinical_usefulness(),
        "neural_baseline": run_neural_baseline(df),
        "wall_sec": round(time.time() - t0, 2),
    }
    (OUT / "literature_analyses_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nALL LITERATURE ANALYSES DONE in {res['wall_sec']:.1f}s!")


if __name__ == "__main__":
    main()
