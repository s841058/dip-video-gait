#!/usr/bin/env python3
"""02_run_leakfree_pipeline.py

Unified, fully nested, leak-free evaluation pipeline for the DIP camera-gait study.
Everything (imputation, scaling, GEI PCA, OLS residualization, hyperparameter tuning,
Platt calibration, and Youden-J threshold selection) is fitted strictly inside training folds.

All reported numbers, CIs, paired comparisons, operating points, calibration metrics,
and downstream figures are derived from the saved per-subject OOF CSVs in oof/.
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
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "results" / "leakfree_2026-12"
OOF_DIR = OUT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from symmetry_features import SYM_FEATURE_COLS
from enbloc_turn_features import ENBLOC_FEATURE_COLS
from turn_detect import TURN_FEATURE_COLS

ANCHOR_COLS = [
    "cadence_spm", "arm_swing_rom", "arm_swing_asym", "step_time_asym",
    "path_smoothness", "trunk_var", "step_width_norm", "ankle_vert_rom",
    "knee_asym", "hip_sway_norm", "mean_key_visibility",
]

QC_COLS = [
    "mean_key_visibility", "mean_detection_rate", "min_detection_rate",
    "mean_n_frames", "n_videos",
]


def build_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    gait = [c for c in ANCHOR_COLS if c in df.columns]
    turns = [c for c in TURN_FEATURE_COLS + ["turn_score_best", "turn_strong_any"] if c in df.columns]
    sym = [c for c in SYM_FEATURE_COLS if c in df.columns]
    enbloc = [c for c in ENBLOC_FEATURE_COLS if c in df.columns]
    gei_summary = [c for c in ("gei_mean", "gei_energy", "gei_emb_mean", "gei_emb_std") if c in df.columns]
    dual_non_pca = [
        c for c in df.columns
        if (c.endswith("_absdiff") or c.endswith("_v1") or c.endswith("_v2"))
        and not c.startswith("gei_pca_")
    ]
    if "has_dual_view" in df.columns:
        dual_non_pca = ["has_dual_view"] + dual_non_pca

    def uniq(xs):
        seen, out = set(), []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    kinematic_dip = uniq(gait + sym + turns + enbloc)
    return {
        "gait_only": uniq(gait),
        "gait_sym": uniq(gait + sym),
        "gait_turn": uniq(gait + turns + enbloc),
        "kinematic_dip": kinematic_dip,
        "gei_summary_only": uniq(gei_summary),
        "skeleton_dual": uniq(kinematic_dip + dual_non_pca),
        "kinematic_gei_base": uniq(kinematic_dip + gei_summary),
        "imcdf_base": uniq(kinematic_dip + gei_summary + dual_non_pca),
        "age_only": ["age"],
        "sex_only": ["sex"],
        "age_sex": ["age", "sex"],
        "qc_only": [c for c in QC_COLS if c in df.columns],
        "imcdf_plus_age_sex_base": uniq(kinematic_dip + gei_summary + dual_non_pca + ["age", "sex"]),
    }


def compute_fold_gei_pca(
    train_uids: list[str],
    eval_uids: list[str],
    pv_df: pd.DataFrame,
    gei_embs: np.ndarray,
    n_pca: int,
    include_dual_pca: bool = True,
    view_filter: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fits PCA strictly on videos belonging to train_uids, then transforms train_uids & eval_uids."""
    assert set(train_uids).isdisjoint(set(eval_uids)), "Leakage detected: train/eval uid overlap!"
    tr_mask = pv_df["study_uid"].isin(train_uids).values
    if view_filter is not None:
        tr_mask = tr_mask & (pv_df["view_tag"].values == view_filter)
    tr_embs = gei_embs[tr_mask]
    k = min(n_pca, tr_embs.shape[0] - 1, tr_embs.shape[1])
    pca = PCA(n_components=k, random_state=42)
    pca.fit(np.nan_to_num(tr_embs))

    # Transform only needed videos
    all_needed = set(train_uids) | set(eval_uids)
    need_mask = pv_df["study_uid"].isin(all_needed).values
    if view_filter is not None:
        need_mask = need_mask & (pv_df["view_tag"].values == view_filter)
    sub_pv = pv_df.loc[need_mask, ["study_uid", "view_tag"]].reset_index(drop=True)
    scores = pca.transform(np.nan_to_num(gei_embs[need_mask]))

    col_names = [f"gei_pca_{j}" for j in range(k)]
    if include_dual_pca:
        for j in (0, 1):
            if j < k:
                col_names.extend([f"gei_pca_{j}_v1", f"gei_pca_{j}_v2", f"gei_pca_{j}_absdiff"])

    # Fast lookup by study_uid
    uid_to_rows: dict[str, list[int]] = {}
    for idx, uid in enumerate(sub_pv["study_uid"].values):
        uid_to_rows.setdefault(uid, []).append(idx)
    views_arr = sub_pv["view_tag"].values

    def agg(uids: list[str]) -> np.ndarray:
        out = np.full((len(uids), len(col_names)), np.nan, dtype=np.float64)
        for i, uid in enumerate(uids):
            rows = uid_to_rows.get(uid)
            if not rows:
                continue
            s = scores[rows]
            out[i, :k] = s.mean(axis=0)
            if include_dual_pca:
                v1_rows = [r for r in rows if views_arr[r] == "v1"]
                v2_rows = [r for r in rows if views_arr[r] == "v2"]
                pos = k
                for j in (0, 1):
                    if j < k:
                        v1_m = scores[v1_rows, j].mean() if v1_rows else np.nan
                        v2_m = scores[v2_rows, j].mean() if v2_rows else np.nan
                        ad = abs(v1_m - v2_m) if (np.isfinite(v1_m) and np.isfinite(v2_m)) else np.nan
                        out[i, pos:pos + 3] = [v1_m, v2_m, ad]
                        pos += 3
        return out

    return agg(train_uids), agg(eval_uids), col_names


def residualize_fold(
    X_tr: np.ndarray, X_ev: np.ndarray, C_tr: np.ndarray, C_ev: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fits median imputer + OLS covariate residualization strictly on training fold."""
    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(X_tr)
    Xev = imp.transform(X_ev)
    # Design matrix with intercept
    Ztr = np.column_stack([np.ones(len(C_tr)), C_tr])
    Zev = np.column_stack([np.ones(len(C_ev)), C_ev])
    beta, _, _, _ = np.linalg.lstsq(Ztr, Xtr, rcond=None)
    return Xtr - Ztr @ beta, Xev - Zev @ beta


def make_estimator(model_type: str, params: dict, inner: bool = False):
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=100 if inner else 300,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    if model_type == "logreg":
        return LogisticRegression(
            C=params["C"],
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )
    if model_type == "svm":
        return SVC(
            C=params["C"],
            kernel="rbf",
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        )
    raise ValueError(model_type)


def get_param_grid(model_type: str, use_gei_pca: bool) -> list[dict]:
    if model_type == "rf":
        pca_opts = [8, 16] if use_gei_pca else [0]
        grid = []
        for n_pca in pca_opts:
            for md in [3, 5, None]:
                for msl in [1, 2]:
                    grid.append({"n_pca": n_pca, "max_depth": md, "min_samples_leaf": msl, "max_features": "sqrt"})
        return grid
    if model_type == "logreg":
        pca_opts = [8, 16] if use_gei_pca else [0]
        return [{"n_pca": np_, "C": c} for np_ in pca_opts for c in [0.01, 0.1, 1.0, 10.0]]
    if model_type == "svm":
        pca_opts = [8, 16] if use_gei_pca else [0]
        return [{"n_pca": np_, "C": c} for np_ in pca_opts for c in [0.1, 1.0, 10.0]]
    raise ValueError(model_type)


def fit_predict_fold_pair(
    X_base_tr: np.ndarray,
    X_base_ev: np.ndarray,
    y_tr: np.ndarray,
    tr_uids: list[str],
    ev_uids: list[str],
    pv_df: pd.DataFrame,
    gei_embs: np.ndarray,
    model_type: str,
    params: dict,
    use_gei_pca: bool,
    include_dual_pca: bool,
    resid_cov_tr: np.ndarray | None = None,
    resid_cov_ev: np.ndarray | None = None,
    view_filter: str | None = None,
) -> np.ndarray:
    """Fits preprocessing (GEI PCA, imputer, residualization, scaler) + model on train, predicts prob on eval."""
    if use_gei_pca and params["n_pca"] > 0:
        pca_tr, pca_ev, _ = compute_fold_gei_pca(
            tr_uids, ev_uids, pv_df, gei_embs,
            n_pca=params["n_pca"],
            include_dual_pca=include_dual_pca,
            view_filter=view_filter,
        )
        Xtr = np.hstack([X_base_tr, pca_tr]) if X_base_tr.shape[1] > 0 else pca_tr
        Xev = np.hstack([X_base_ev, pca_ev]) if X_base_ev.shape[1] > 0 else pca_ev
    else:
        Xtr, Xev = X_base_tr.copy(), X_base_ev.copy()

    if resid_cov_tr is not None:
        Xtr, Xev = residualize_fold(Xtr, Xev, resid_cov_tr, resid_cov_ev)
    else:
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(Xtr)
        Xev = imp.transform(Xev)

    if model_type in ("logreg", "svm"):
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xev = sc.transform(Xev)

    clf = make_estimator(model_type, params)
    clf.fit(Xtr, y_tr)
    return clf.predict_proba(Xev)[:, 1]


def choose_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    tau = float(thresholds[best_idx])
    if not np.isfinite(tau):
        tau = 0.5
    return float(np.clip(tau, 0.01, 0.99))


def fit_platt_calibrator(y_true: np.ndarray, y_prob: np.ndarray) -> LogisticRegression:
    eps = 1e-6
    p = np.clip(y_prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, max_iter=1000)
    cal.fit(logit, y_true)
    return cal


def apply_platt(cal: LogisticRegression, y_prob: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p = np.clip(y_prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return cal.predict_proba(logit)[:, 1]


def prepare_fold_matrices(
    X_base_tr: np.ndarray,
    X_base_ev: np.ndarray,
    tr_uids: list[str],
    ev_uids: list[str],
    pv_df: pd.DataFrame,
    gei_embs: np.ndarray,
    model_type: str,
    n_pca: int,
    use_gei_pca: bool,
    include_dual_pca: bool,
    resid_cov_tr: np.ndarray | None = None,
    resid_cov_ev: np.ndarray | None = None,
    view_filter: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if use_gei_pca and n_pca > 0:
        pca_tr, pca_ev, _ = compute_fold_gei_pca(
            tr_uids, ev_uids, pv_df, gei_embs,
            n_pca=n_pca,
            include_dual_pca=include_dual_pca,
            view_filter=view_filter,
        )
        Xtr = np.hstack([X_base_tr, pca_tr]) if X_base_tr.shape[1] > 0 else pca_tr
        Xev = np.hstack([X_base_ev, pca_ev]) if X_base_ev.shape[1] > 0 else pca_ev
    else:
        Xtr, Xev = X_base_tr.copy(), X_base_ev.copy()

    if resid_cov_tr is not None:
        Xtr, Xev = residualize_fold(Xtr, Xev, resid_cov_tr, resid_cov_ev)
    else:
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(Xtr)
        Xev = imp.transform(Xev)

    if model_type in ("logreg", "svm"):
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xev = sc.transform(Xev)
    return Xtr, Xev


def run_one_outer_fold(
    fold_idx: int,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    uids: list[str],
    X_base: np.ndarray,
    y: np.ndarray,
    pv_df: pd.DataFrame,
    gei_embs: np.ndarray,
    model_type: str,
    use_gei_pca: bool,
    include_dual_pca: bool,
    resid_cov: np.ndarray | None = None,
    view_filter: str | None = None,
    inner_splits: int = 5,
    inner_seed: int = 42,
) -> list[dict]:
    tr_uids = [uids[i] for i in tr_idx]
    te_uids = [uids[i] for i in te_idx]
    assert set(tr_uids).isdisjoint(set(te_uids))

    y_tr = y[tr_idx]
    X_tr = X_base[tr_idx]
    X_te = X_base[te_idx]
    C_tr = resid_cov[tr_idx] if resid_cov is not None else None
    C_te = resid_cov[te_idx] if resid_cov is not None else None

    grid = get_param_grid(model_type, use_gei_pca)
    min_class = int(min((y_tr == 0).sum(), (y_tr == 1).sum()))
    n_in = min(inner_splits, min_class)
    skf = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=inner_seed + fold_idx)
    inner_folds = list(skf.split(X_tr, y_tr))

    # Cache preprocessed inner-fold matrices per (inner_fold_i, n_pca) -> bit-identical, ~6x faster
    unique_npca = sorted(set(p["n_pca"] for p in grid))
    inner_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for ifi, (itr, iva) in enumerate(inner_folds):
        itr_uids = [tr_uids[i] for i in itr]
        iva_uids = [tr_uids[i] for i in iva]
        for npca in unique_npca:
            inner_cache[(ifi, npca)] = prepare_fold_matrices(
                X_tr[itr], X_tr[iva], itr_uids, iva_uids, pv_df, gei_embs,
                model_type, npca, use_gei_pca, include_dual_pca,
                C_tr[itr] if C_tr is not None else None,
                C_tr[iva] if C_tr is not None else None,
                view_filter=view_filter,
            )

    best_auc = -1.0
    best_params = grid[0]
    best_inner_oof = None

    for params in grid:
        inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
        npca = params["n_pca"]
        for ifi, (itr, iva) in enumerate(inner_folds):
            Xitr, Xiva = inner_cache[(ifi, npca)]
            clf = make_estimator(model_type, params, inner=True)
            clf.fit(Xitr, y_tr[itr])
            inner_oof[iva] = clf.predict_proba(Xiva)[:, 1]
        auc = roc_auc_score(y_tr, inner_oof)
        if auc > best_auc:
            best_auc = auc
            best_params = params
            best_inner_oof = inner_oof

    cal = fit_platt_calibrator(y_tr, best_inner_oof)
    inner_cal = apply_platt(cal, best_inner_oof)
    tau_raw = choose_youden_threshold(y_tr, best_inner_oof)
    tau_cal = choose_youden_threshold(y_tr, inner_cal)

    Xtr_full, Xte_full = prepare_fold_matrices(
        X_tr, X_te, tr_uids, te_uids, pv_df, gei_embs,
        model_type, best_params["n_pca"], use_gei_pca, include_dual_pca,
        C_tr, C_te, view_filter=view_filter,
    )
    clf_full = make_estimator(model_type, best_params)
    clf_full.fit(Xtr_full, y_tr)
    p_te_raw = clf_full.predict_proba(Xte_full)[:, 1]
    p_te_cal = apply_platt(cal, p_te_raw)

    rows = []
    for k_i, orig_i in enumerate(te_idx):
        rows.append({
            "study_uid": uids[orig_i],
            "y_true": int(y[orig_i]),
            "y_prob_raw": float(p_te_raw[k_i]),
            "y_prob_cal": float(p_te_cal[k_i]),
            "threshold_raw": float(tau_raw),
            "threshold_cal": float(tau_cal),
            "y_pred_raw": int(p_te_raw[k_i] >= tau_raw),
            "y_pred_cal": int(p_te_cal[k_i] >= tau_cal),
            "outer_fold": int(fold_idx),
            "inner_cv_auroc": float(best_auc),
            "selected_params": json.dumps(best_params, sort_keys=True),
        })
    return rows


def run_nested_cv(
    name: str,
    df: pd.DataFrame,
    y_col: str,
    base_cols: list[str],
    pv_df: pd.DataFrame,
    gei_embs: np.ndarray,
    model_type: str = "rf",
    use_gei_pca: bool = False,
    include_dual_pca: bool = False,
    resid_cols: list[str] | None = None,
    view_filter: str | None = None,
    cv_mode: str = "loso",
    n_repeats: int = 10,
    n_jobs: int = 8,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    sub = df.reset_index(drop=True)
    uids = sub["study_uid"].tolist()
    y = sub[y_col].astype(int).values
    X_base = sub[base_cols].to_numpy(dtype=np.float64) if base_cols else np.zeros((len(sub), 0))
    resid_cov = sub[resid_cols].to_numpy(dtype=np.float64) if resid_cols else None

    if cv_mode == "loso":
        oof_path = OOF_DIR / f"{name}.csv"
        if oof_path.exists():
            oof = pd.read_csv(oof_path)
            if len(oof) == len(sub) and oof["study_uid"].nunique() == len(sub):
                metrics = evaluate_oof(oof, name)
                metrics["wall_sec"] = 0.0
                metrics["n_base_features"] = len(base_cols)
                metrics["use_gei_pca"] = use_gei_pca
                metrics["include_dual_pca"] = include_dual_pca
                print(
                    f"[{name:34s}] (cached) n={metrics['n']:3d} | AUROC={metrics['auroc']:.4f} "
                    f"[{metrics['auroc_ci_lo']:.4f}, {metrics['auroc_ci_hi']:.4f}] | "
                    f"Sens={metrics['sens']:.3f} Spec={metrics['spec']:.3f} | "
                    f"Brier(raw/cal)={metrics['brier_raw']:.4f}/{metrics['brier_cal']:.4f}",
                    flush=True,
                )
                return oof, metrics
        splits = list(LeaveOneOut().split(X_base))
        results = Parallel(n_jobs=n_jobs)(
            delayed(run_one_outer_fold)(
                fi, tr, te, uids, X_base, y, pv_df, gei_embs,
                model_type, use_gei_pca, include_dual_pca, resid_cov, view_filter,
            )
            for fi, (tr, te) in enumerate(splits)
        )
        all_rows = [r for batch in results for r in batch]
        oof = pd.DataFrame(all_rows).sort_values("study_uid").reset_index(drop=True)
        # Strict OOF verification
        assert len(oof) == len(sub), f"{name}: row count mismatch"
        assert oof["study_uid"].nunique() == len(sub), f"{name}: duplicate study_uid"
        assert oof["y_prob_raw"].notna().all(), f"{name}: NaN in y_prob_raw"
        assert oof["y_prob_cal"].notna().all(), f"{name}: NaN in y_prob_cal"
        oof.to_csv(OOF_DIR / f"{name}.csv", index=False)
        metrics = evaluate_oof(oof, name)
        metrics["wall_sec"] = round(time.time() - t0, 2)
        metrics["n_base_features"] = len(base_cols)
        metrics["use_gei_pca"] = use_gei_pca
        metrics["include_dual_pca"] = include_dual_pca
        print(
            f"[{name:34s}] n={metrics['n']:3d} | AUROC={metrics['auroc']:.4f} "
            f"[{metrics['auroc_ci_lo']:.4f}, {metrics['auroc_ci_hi']:.4f}] | "
            f"Sens={metrics['sens']:.3f} Spec={metrics['spec']:.3f} | "
            f"Brier(raw/cal)={metrics['brier_raw']:.4f}/{metrics['brier_cal']:.4f} | {metrics['wall_sec']:.1f}s",
            flush=True,
        )
        return oof, metrics

    elif cv_mode == "rep5fold":
        rep_all_path = OOF_DIR / f"{name}_all_repeats.csv"
        mean_path = OOF_DIR / f"{name}.csv"
        if rep_all_path.exists() and mean_path.exists():
            full_rep = pd.read_csv(rep_all_path)
            mean_oof = pd.read_csv(mean_path)
            repeat_aucs, repeat_briers_cal, repeat_sens, repeat_spec = [], [], [], []
            for rep, rep_df in full_rep.groupby("repeat"):
                repeat_aucs.append(float(roc_auc_score(rep_df["y_true"], rep_df["y_prob_raw"])))
                repeat_briers_cal.append(float(brier_score_loss(rep_df["y_true"], rep_df["y_prob_cal"])))
                tn, fp, fn, tp = confusion_matrix(rep_df["y_true"], rep_df["y_pred_raw"], labels=[0, 1]).ravel()
                repeat_sens.append(float(tp / max(tp + fn, 1)))
                repeat_spec.append(float(tn / max(tn + fp, 1)))
            metrics = evaluate_oof(mean_oof, name)
            metrics["n_repeats"] = int(full_rep["repeat"].nunique())
            metrics["repeat_auroc_mean"] = float(np.mean(repeat_aucs))
            metrics["repeat_auroc_sd"] = float(np.std(repeat_aucs, ddof=1))
            metrics["repeat_auroc_min"] = float(np.min(repeat_aucs))
            metrics["repeat_auroc_max"] = float(np.max(repeat_aucs))
            metrics["repeat_sens_mean"] = float(np.mean(repeat_sens))
            metrics["repeat_spec_mean"] = float(np.mean(repeat_spec))
            metrics["repeat_brier_cal_mean"] = float(np.mean(repeat_briers_cal))
            metrics["wall_sec"] = 0.0
            print(f"[{name:34s}] (cached 10x5) mean_rep AUROC={metrics['repeat_auroc_mean']:.4f} +/- {metrics['repeat_auroc_sd']:.4f} | mean-OOF AUROC={metrics['auroc']:.4f}", flush=True)
            return mean_oof, metrics
        repeat_aucs = []
        repeat_briers_cal = []
        repeat_sens = []
        repeat_spec = []
        per_repeat_oofs = []
        for rep in range(n_repeats):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1000 + rep * 37)
            splits = list(skf.split(X_base, y))
            results = Parallel(n_jobs=n_jobs)(
                delayed(run_one_outer_fold)(
                    fi, tr, te, uids, X_base, y, pv_df, gei_embs,
                    model_type, use_gei_pca, include_dual_pca, resid_cov, view_filter,
                    inner_seed=500 + rep * 17,
                )
                for fi, (tr, te) in enumerate(splits)
            )
            rep_rows = [r | {"repeat": rep} for batch in results for r in batch]
            rep_df = pd.DataFrame(rep_rows).sort_values("study_uid").reset_index(drop=True)
            assert len(rep_df) == len(sub) and rep_df["study_uid"].nunique() == len(sub)
            per_repeat_oofs.append(rep_df)
            repeat_aucs.append(float(roc_auc_score(rep_df["y_true"], rep_df["y_prob_raw"])))
            repeat_briers_cal.append(float(brier_score_loss(rep_df["y_true"], rep_df["y_prob_cal"])))
            tn, fp, fn, tp = confusion_matrix(rep_df["y_true"], rep_df["y_pred_raw"], labels=[0, 1]).ravel()
            repeat_sens.append(float(tp / max(tp + fn, 1)))
            repeat_spec.append(float(tn / max(tn + fp, 1)))

        full_rep = pd.concat(per_repeat_oofs, ignore_index=True)
        full_rep.to_csv(OOF_DIR / f"{name}_all_repeats.csv", index=False)

        # Subject-level mean OOF across repeats (one row per subject)
        mean_oof = full_rep.groupby("study_uid", as_index=False).agg(
            y_true=("y_true", "first"),
            y_prob_raw=("y_prob_raw", "mean"),
            y_prob_cal=("y_prob_cal", "mean"),
            threshold_raw=("threshold_raw", "mean"),
            threshold_cal=("threshold_cal", "mean"),
        ).sort_values("study_uid").reset_index(drop=True)
        mean_oof["y_pred_raw"] = (mean_oof["y_prob_raw"] >= mean_oof["threshold_raw"]).astype(int)
        mean_oof["y_pred_cal"] = (mean_oof["y_prob_cal"] >= mean_oof["threshold_cal"]).astype(int)
        mean_oof.to_csv(OOF_DIR / f"{name}.csv", index=False)

        metrics = evaluate_oof(mean_oof, name)
        metrics["n_repeats"] = n_repeats
        metrics["repeat_auroc_mean"] = float(np.mean(repeat_aucs))
        metrics["repeat_auroc_sd"] = float(np.std(repeat_aucs, ddof=1))
        metrics["repeat_auroc_min"] = float(np.min(repeat_aucs))
        metrics["repeat_auroc_max"] = float(np.max(repeat_aucs))
        metrics["repeat_sens_mean"] = float(np.mean(repeat_sens))
        metrics["repeat_spec_mean"] = float(np.mean(repeat_spec))
        metrics["repeat_brier_cal_mean"] = float(np.mean(repeat_briers_cal))
        metrics["wall_sec"] = round(time.time() - t0, 2)
        print(
            f"[{name:34s}] 10x5-fold | mean_rep AUROC={metrics['repeat_auroc_mean']:.4f} +/- {metrics['repeat_auroc_sd']:.4f} "
            f"(range {metrics['repeat_auroc_min']:.4f}-{metrics['repeat_auroc_max']:.4f}) | "
            f"mean-OOF AUROC={metrics['auroc']:.4f} [{metrics['auroc_ci_lo']:.4f}, {metrics['auroc_ci_hi']:.4f}] | {metrics['wall_sec']:.1f}s",
            flush=True,
        )
        return mean_oof, metrics
    raise ValueError(cv_mode)


def stratified_bootstrap_auroc(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        aucs[b] = roc_auc_score(y[idx], p[idx])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def paired_bootstrap_delta_auroc(
    oof_a: pd.DataFrame, oof_b: pd.DataFrame, label_a: str, label_b: str, n_boot: int = 2000, seed: int = 42
) -> dict:
    """Computes paired Delta AUROC = AUROC(A) - AUROC(B) on identical study_uid subjects."""
    m = oof_a[["study_uid", "y_true", "y_prob_raw"]].merge(
        oof_b[["study_uid", "y_prob_raw"]], on="study_uid", suffixes=("_a", "_b")
    )
    y = m["y_true"].values
    pa = m["y_prob_raw_a"].values
    pb = m["y_prob_raw_b"].values
    auc_a = float(roc_auc_score(y, pa))
    auc_b = float(roc_auc_score(y, pb))
    delta = auc_a - auc_b

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        deltas[b] = roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx])

    ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    # Two-sided paired bootstrap p-value
    p_val = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
    p_val = min(p_val, 1.0)
    return {
        "model_a": label_a,
        "model_b": label_b,
        "n": int(len(m)),
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "delta_auroc": delta,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_boot_2sided": p_val,
    }


def evaluate_oof(oof: pd.DataFrame, name: str) -> dict:
    y = oof["y_true"].values
    p_raw = oof["y_prob_raw"].values
    p_cal = oof["y_prob_cal"].values
    pred = oof["y_pred_raw"].values
    pred_cal = oof["y_pred_cal"].values

    auroc = float(roc_auc_score(y, p_raw))
    auroc_cal = float(roc_auc_score(y, p_cal))
    ci_lo, ci_hi = stratified_bootstrap_auroc(y, p_raw, n_boot=2000, seed=42)
    cal_ci_lo, cal_ci_hi = stratified_bootstrap_auroc(y, p_cal, n_boot=2000, seed=42)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tn_c, fp_c, fn_c, tp_c = confusion_matrix(y, pred_cal, labels=[0, 1]).ravel()

    # Calibration slope & intercept on calibrated probabilities
    eps = 1e-6
    logit_cal = np.log(np.clip(p_cal, eps, 1 - eps) / (1 - np.clip(p_cal, eps, 1 - eps))).reshape(-1, 1)
    lr_slope = LogisticRegression(C=1e6, max_iter=1000).fit(logit_cal, y)
    cal_slope = float(lr_slope.coef_[0, 0])
    cal_intercept = float(lr_slope.intercept_[0])

    return {
        "model": name,
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "auroc": auroc,
        "auroc_ci_lo": ci_lo,
        "auroc_ci_hi": ci_hi,
        "auroc_cal": auroc_cal,
        "auroc_cal_ci_lo": cal_ci_lo,
        "auroc_cal_ci_hi": cal_ci_hi,
        "sens": float(tp / max(tp + fn, 1)),
        "spec": float(tn / max(tn + fp, 1)),
        "acc": float(accuracy_score(y, pred)),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "sens_cal": float(tp_c / max(tp_c + fn_c, 1)),
        "spec_cal": float(tn_c / max(tn_c + fp_c, 1)),
        "brier_raw": float(brier_score_loss(y, p_raw)),
        "brier_cal": float(brier_score_loss(y, p_cal)),
        "cal_slope": cal_slope,
        "cal_intercept": cal_intercept,
        "median_inner_threshold_raw": float(oof["threshold_raw"].median()),
    }


def build_age_matched_subset(df: pd.DataFrame, max_caliper: float | None = None) -> tuple[pd.DataFrame, dict]:
    pats = df[df["y_dip"] == 1].reset_index(drop=True)
    ctrls = df[df["y_dip"] == 0].reset_index(drop=True)
    cost = np.abs(ctrls["age"].values[:, None] - pats["age"].values[None, :])
    row_ind, col_ind = linear_sum_assignment(cost)

    pairs = []
    for r, c in zip(row_ind, col_ind):
        diff = float(cost[r, c])
        if max_caliper is None or diff <= max_caliper:
            pairs.append((ctrls.loc[r, "study_uid"], pats.loc[c, "study_uid"], diff))

    matched_uids = [u for p in pairs for u in (p[0], p[1])]
    sub = df[df["study_uid"].isin(matched_uids)].copy().reset_index(drop=True)
    p_sub = sub[sub["y_dip"] == 1]
    c_sub = sub[sub["y_dip"] == 0]

    def smd(a, b):
        s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
        return float((np.mean(a) - np.mean(b)) / s) if s > 0 else 0.0

    bal = {
        "n_pairs": len(pairs),
        "n_total": int(len(sub)),
        "caliper": max_caliper,
        "mean_abs_age_diff": float(np.mean([p[2] for p in pairs])),
        "max_abs_age_diff": float(np.max([p[2] for p in pairs])),
        "patient_age_mean": float(p_sub["age"].mean()),
        "patient_age_sd": float(p_sub["age"].std(ddof=1)),
        "control_age_mean": float(c_sub["age"].mean()),
        "control_age_sd": float(c_sub["age"].std(ddof=1)),
        "smd_age": smd(p_sub["age"].values, c_sub["age"].values),
        "smd_sex": smd(p_sub["sex"].values, c_sub["sex"].values),
        "smd_visibility": smd(p_sub["mean_key_visibility"].values, c_sub["mean_key_visibility"].values),
    }
    return sub, bal


def build_single_view_df(locked_df: pd.DataFrame, pv_df: pd.DataFrame, view_tag: str) -> pd.DataFrame:
    sub_pv = pv_df[pv_df["view_tag"] == view_tag].copy()
    num_cols = [
        c for c in sub_pv.columns
        if c not in ("study_uid", "video_uid", "video_idx", "group", "view_tag")
        and pd.api.types.is_numeric_dtype(sub_pv[c])
    ]
    rows = []
    for uid, g in sub_pv.groupby("study_uid", sort=True):
        rec = {"study_uid": uid}
        for c in num_cols:
            rec[c] = float(g[c].mean())
        if "turn_score" in g.columns:
            rec["turn_score_best"] = float(g["turn_score"].max())
        if "turn_strong" in g.columns:
            rec["turn_strong_any"] = float((g["turn_strong"] > 0).any())
        rows.append(rec)
    vdf = pd.DataFrame(rows)
    return vdf.merge(locked_df[["study_uid", "group", "y_dip", "age", "sex"]], on="study_uid", how="inner")


def main():
    os.chdir(ROOT)
    t_start = time.time()

    locked_df = pd.read_csv(OUT / "cohort_locked_111.csv")
    pv_df = pd.read_csv(OUT / "features_per_video_111.csv")
    gei_embs = np.load(OUT / "gei_video_embeddings_222x432.npy")
    assert len(locked_df) == 111
    assert len(pv_df) == 222 and gei_embs.shape == (222, 432)

    colsets = build_feature_sets(locked_df)
    all_metrics: dict[str, dict] = {}
    oofs: dict[str, pd.DataFrame] = {}

    print("=== 1. PRIMARY & CLASSIFIER MODELS (N=111, FULLY NESTED LEAK-FREE) ===")
    for name, mtype in [
        ("imcdf_rf_loso", "rf"),
        ("imcdf_logreg_loso", "logreg"),
        ("imcdf_svm_loso", "svm"),
    ]:
        oof, met = run_nested_cv(
            name, locked_df, "y_dip", colsets["imcdf_base"], pv_df, gei_embs,
            model_type=mtype, use_gei_pca=True, include_dual_pca=True, cv_mode="loso",
        )
        oofs[name] = oof
        all_metrics[name] = met

    oof_rep, met_rep = run_nested_cv(
        "imcdf_rf_rep5fold", locked_df, "y_dip", colsets["imcdf_base"], pv_df, gei_embs,
        model_type="rf", use_gei_pca=True, include_dual_pca=True, cv_mode="rep5fold", n_repeats=10,
    )
    oofs["imcdf_rf_rep5fold"] = oof_rep
    all_metrics["imcdf_rf_rep5fold"] = met_rep

    print("\n=== 2. CONFOUNDING ANALYSES (N=111 & AGE-MATCHED) ===")
    conf_specs = [
        ("age_only_logreg_loso", colsets["age_only"], "logreg", False, False, None),
        ("age_only_rf_loso", colsets["age_only"], "rf", False, False, None),
        ("sex_only_logreg_loso", colsets["sex_only"], "logreg", False, False, None),
        ("age_sex_logreg_loso", colsets["age_sex"], "logreg", False, False, None),
        ("age_sex_rf_loso", colsets["age_sex"], "rf", False, False, None),
        ("qc_only_rf_loso", colsets["qc_only"], "rf", False, False, None),
        ("imcdf_plus_age_sex_rf_loso", colsets["imcdf_plus_age_sex_base"], "rf", True, True, None),
        ("imcdf_resid_age_sex_rf_loso", colsets["imcdf_base"], "rf", True, True, ["age", "sex"]),
        ("imcdf_resid_age_only_rf_loso", colsets["imcdf_base"], "rf", True, True, ["age"]),
    ]
    for name, cols, mtype, use_pca, dual_pca, rcols in conf_specs:
        oof, met = run_nested_cv(
            name, locked_df, "y_dip", cols, pv_df, gei_embs,
            model_type=mtype, use_gei_pca=use_pca, include_dual_pca=dual_pca,
            resid_cols=rcols, cv_mode="loso",
        )
        oofs[name] = oof
        all_metrics[name] = met

    match60_df, match60_bal = build_age_matched_subset(locked_df, max_caliper=None)
    match_cal5_df, match_cal5_bal = build_age_matched_subset(locked_df, max_caliper=5.0)
    print(f"Age-matched 1:1 (n={match60_bal['n_total']}): pat={match60_bal['patient_age_mean']:.2f}+/-{match60_bal['patient_age_sd']:.2f}, ctrl={match60_bal['control_age_mean']:.2f}+/-{match60_bal['control_age_sd']:.2f}, mean|dAge|={match60_bal['mean_abs_age_diff']:.2f}, SMD_age={match60_bal['smd_age']:.3f}")
    print(f"Age-matched cal<=5y (n={match_cal5_bal['n_total']}): pat={match_cal5_bal['patient_age_mean']:.2f}+/-{match_cal5_bal['patient_age_sd']:.2f}, ctrl={match_cal5_bal['control_age_mean']:.2f}+/-{match_cal5_bal['control_age_sd']:.2f}, mean|dAge|={match_cal5_bal['mean_abs_age_diff']:.2f}, SMD_age={match_cal5_bal['smd_age']:.3f}")

    for prefix, mdf in [("matched60", match60_df), ("matched_cal5", match_cal5_df)]:
        oof_m, met_m = run_nested_cv(
            f"{prefix}_imcdf_rf_loso", mdf, "y_dip", colsets["imcdf_base"], pv_df, gei_embs,
            model_type="rf", use_gei_pca=True, include_dual_pca=True, cv_mode="loso",
        )
        oofs[f"{prefix}_imcdf_rf_loso"] = oof_m
        all_metrics[f"{prefix}_imcdf_rf_loso"] = met_m

        oof_ma, met_ma = run_nested_cv(
            f"{prefix}_age_only_logreg_loso", mdf, "y_dip", colsets["age_only"], pv_df, gei_embs,
            model_type="logreg", use_gei_pca=False, include_dual_pca=False, cv_mode="loso",
        )
        oofs[f"{prefix}_age_only_logreg_loso"] = oof_ma
        all_metrics[f"{prefix}_age_only_logreg_loso"] = met_ma

    print("\n=== 3. FEATURE ABLATIONS (N=111, IDENTICAL NESTED LOSO RF) ===")
    ab_specs = [
        ("ablation_gait_only_rf_loso", colsets["gait_only"], False, False),
        ("ablation_gait_sym_rf_loso", colsets["gait_sym"], False, False),
        ("ablation_gait_turn_rf_loso", colsets["gait_turn"], False, False),
        ("ablation_kinematic_dip_rf_loso", colsets["kinematic_dip"], False, False),
        ("ablation_skeleton_dual_rf_loso", colsets["skeleton_dual"], False, False),
        ("ablation_gei_only_rf_loso", colsets["gei_summary_only"], True, True),
        ("ablation_kinematic_gei_rf_loso", colsets["kinematic_gei_base"], True, False),
    ]
    for name, cols, use_pca, dual_pca in ab_specs:
        oof, met = run_nested_cv(
            name, locked_df, "y_dip", cols, pv_df, gei_embs,
            model_type="rf", use_gei_pca=use_pca, include_dual_pca=dual_pca, cv_mode="loso",
        )
        oofs[name] = oof
        all_metrics[name] = met

    print("\n=== 4. SINGLE-VIEW VS DUAL-VIEW ABLATION (N=105 DUAL-VIEW COHORT) ===")
    dual_uids = set(locked_df[locked_df["has_dual_view"] == 1]["study_uid"])
    v1_df = build_single_view_df(locked_df, pv_df, "v1")
    v2_df = build_single_view_df(locked_df, pv_df, "v2")
    v1_105 = v1_df[v1_df["study_uid"].isin(dual_uids)].sort_values("study_uid").reset_index(drop=True)
    v2_105 = v2_df[v2_df["study_uid"].isin(dual_uids)].sort_values("study_uid").reset_index(drop=True)
    dual_105 = locked_df[locked_df["study_uid"].isin(dual_uids)].sort_values("study_uid").reset_index(drop=True)
    assert len(v1_105) == len(v2_105) == len(dual_105) == 105

    sv_cols = [c for c in colsets["kinematic_gei_base"] if c in v1_105.columns]
    for name, df_use, cols, dual_pca, vf in [
        ("view1_only_105_rf_loso", v1_105, sv_cols, False, "v1"),
        ("view2_only_105_rf_loso", v2_105, sv_cols, False, "v2"),
        ("dual_meanpool_105_rf_loso", dual_105, colsets["kinematic_gei_base"], False, None),
        ("dual_full_imcdf_105_rf_loso", dual_105, colsets["imcdf_base"], True, None),
    ]:
        oof, met = run_nested_cv(
            name, df_use, "y_dip", cols, pv_df, gei_embs,
            model_type="rf", use_gei_pca=True, include_dual_pca=dual_pca,
            view_filter=vf, cv_mode="loso",
        )
        oofs[name] = oof
        all_metrics[name] = met

    print("\n=== 5. EXPLORATORY DIEPSS GAIT BINARY (0-1 vs 2-4, PATIENTS N=60) ===")
    diepss_df = locked_df[(locked_df["y_dip"] == 1) & (locked_df["DIEPSS_gait"].notna())].copy().reset_index(drop=True)
    diepss_df["y_diepss_bin"] = (diepss_df["DIEPSS_gait"] >= 2).astype(int)
    assert len(diepss_df) == 60
    print(f"DIEPSS binary cohort: n={len(diepss_df)} (0-1: {(diepss_df.y_diepss_bin==0).sum()}, 2-4: {(diepss_df.y_diepss_bin==1).sum()})")
    for name, cols, mtype, use_pca, dual_pca in [
        ("diepss_imcdf_rf_loso", colsets["imcdf_base"], "rf", True, True),
        ("diepss_kinematic_dip_rf_loso", colsets["kinematic_dip"], "rf", False, False),
        ("diepss_gait_only_rf_loso", colsets["gait_only"], "rf", False, False),
        ("diepss_age_sex_logreg_loso", colsets["age_sex"], "logreg", False, False),
    ]:
        oof, met = run_nested_cv(
            name, diepss_df, "y_diepss_bin", cols, pv_df, gei_embs,
            model_type=mtype, use_gei_pca=use_pca, include_dual_pca=dual_pca, cv_mode="loso",
        )
        oofs[name] = oof
        all_metrics[name] = met

    print("\n=== 6. PAIRED BOOTSTRAP COMPARISONS (DELTA AUROC & 95% CI) ===")
    pairs_to_test = [
        ("imcdf_rf_loso", "age_only_logreg_loso"),
        ("imcdf_rf_loso", "age_sex_logreg_loso"),
        ("imcdf_plus_age_sex_rf_loso", "age_sex_logreg_loso"),
        ("imcdf_plus_age_sex_rf_loso", "imcdf_rf_loso"),
        ("imcdf_rf_loso", "qc_only_rf_loso"),
        ("imcdf_resid_age_sex_rf_loso", "imcdf_rf_loso"),
        ("ablation_gait_turn_rf_loso", "ablation_gait_only_rf_loso"),
        ("ablation_gait_sym_rf_loso", "ablation_gait_only_rf_loso"),
        ("ablation_kinematic_dip_rf_loso", "ablation_gait_only_rf_loso"),
        ("ablation_kinematic_gei_rf_loso", "ablation_kinematic_dip_rf_loso"),
        ("imcdf_rf_loso", "ablation_kinematic_gei_rf_loso"),
        ("imcdf_rf_loso", "ablation_gait_only_rf_loso"),
        ("imcdf_rf_loso", "ablation_skeleton_dual_rf_loso"),
        ("imcdf_rf_loso", "ablation_gei_only_rf_loso"),
        ("ablation_gei_only_rf_loso", "ablation_skeleton_dual_rf_loso"),
        ("dual_full_imcdf_105_rf_loso", "view1_only_105_rf_loso"),
        ("dual_full_imcdf_105_rf_loso", "view2_only_105_rf_loso"),
        ("dual_meanpool_105_rf_loso", "view1_only_105_rf_loso"),
        ("dual_meanpool_105_rf_loso", "view2_only_105_rf_loso"),
        ("dual_full_imcdf_105_rf_loso", "dual_meanpool_105_rf_loso"),
        ("matched60_imcdf_rf_loso", "matched60_age_only_logreg_loso"),
        ("matched_cal5_imcdf_rf_loso", "matched_cal5_age_only_logreg_loso"),
    ]
    paired_results = []
    for a, b in pairs_to_test:
        pr = paired_bootstrap_delta_auroc(oofs[a], oofs[b], a, b, n_boot=2000, seed=42)
        paired_results.append(pr)
        print(
            f"  {a:32s} - {b:32s}: dAUROC={pr['delta_auroc']:+.4f} "
            f"[{pr['ci_lo']:+.4f}, {pr['ci_hi']:+.4f}], p={pr['p_boot_2sided']:.4g}"
        )

    print("\n=== 7. EXPLORATORY CORRELATIONS: PRIMARY IMCDF OOF SCORE VS CLINICAL / GASS (PATIENTS) ===")
    gass_df = pd.read_csv(OUT / "gass_decoded_audit.csv")
    pat_oof = oofs["imcdf_rf_loso"].merge(
        locked_df[["study_uid", "age", "DIEPSS_total", "DIEPSS_global", "DIEPSS_gait", "cpz_eq_total"]],
        on="study_uid", how="inner"
    ).merge(
        gass_df[["study_uid", "GASS_total_raw", "GASS_motor_raw", "GASS_total_decoded_0to3", "GASS_total_decoded_official2122", "GASS_motor_decoded", "GASS_distress_count"]],
        on="study_uid", how="left"
    )
    pat_only_oof = pat_oof[pat_oof["y_true"] == 1].copy()
    clin_corrs = []
    for col in [
        "age", "DIEPSS_total", "DIEPSS_global", "DIEPSS_gait", "cpz_eq_total",
        "GASS_motor_raw", "GASS_motor_decoded", "GASS_total_raw",
        "GASS_total_decoded_0to3", "GASS_total_decoded_official2122", "GASS_distress_count",
    ]:
        sub_c = pat_only_oof[["y_prob_raw", col]].dropna()
        rho, p = spearmanr(sub_c["y_prob_raw"], sub_c[col])
        clin_corrs.append({"variable": col, "n": int(len(sub_c)), "spearman_rho": float(rho), "p_value": float(p)})
        print(f"  IMCDF OOF prob vs {col:32s} (n={len(sub_c):2d}): rho={rho:+.4f}, p={p:.4g}")

    print("\n=== 8. OOF-CONSISTENT FEATURE IMPORTANCE (MEAN ACROSS 111 LOSO FOLDS) ===")
    base_cols = colsets["imcdf_base"]
    n_pca_fi = 16
    imp_accum: dict[str, list[float]] = {}
    uids_111 = locked_df["study_uid"].tolist()
    y_111 = locked_df["y_dip"].values
    X_base_111 = locked_df[base_cols].to_numpy(dtype=np.float64)
    for fi, (tr, te) in enumerate(LeaveOneOut().split(X_base_111)):
        tr_u = [uids_111[i] for i in tr]
        te_u = [uids_111[i] for i in te]
        pca_tr, _, pca_names = compute_fold_gei_pca(tr_u, te_u, pv_df, gei_embs, n_pca=n_pca_fi, include_dual_pca=True)
        Xtr = np.hstack([X_base_111[tr], pca_tr])
        Xtr = SimpleImputer(strategy="median").fit_transform(Xtr)
        rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=8)
        rf.fit(Xtr, y_111[tr])
        fnames = base_cols + pca_names
        for fn, val in zip(fnames, rf.feature_importances_):
            imp_accum.setdefault(fn, []).append(float(val))
    fi_df = pd.DataFrame([
        {"feature": fn, "mean_importance": float(np.mean(vs)), "sd_importance": float(np.std(vs, ddof=1))}
        for fn, vs in imp_accum.items()
    ]).sort_values("mean_importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(OUT / "feature_importance_loso_mean.csv", index=False)
    print("Top 15 features (mean across 111 LOSO folds):")
    print(fi_df.head(15).to_string(index=False))

    master = {
        "metrics": all_metrics,
        "paired_comparisons": paired_results,
        "age_matching_balance": {
            "matched60": match60_bal,
            "matched_cal5": match_cal5_bal,
        },
        "exploratory_clinical_correlations_with_oof": clin_corrs,
        "total_wall_sec": round(time.time() - t_start, 2),
    }
    (OUT / "metrics_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False))
    print(f"\nALL DONE in {master['total_wall_sec']:.1f}s! Saved to {OUT}")


if __name__ == "__main__":
    main()
