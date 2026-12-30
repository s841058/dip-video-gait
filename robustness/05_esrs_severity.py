#!/usr/bin/env python3
"""05_esrs_severity.py

Extra Analysis: ESRS Severity Grade (from private older enrollment list list_3.xlsx).
  - Privately links list_3.xlsx -> clinical.xlsx via normalized chart number (MRN) -> study_uid,
    verifying exact demographic alignment (age) with cohort_locked_111.csv without ever printing PII.
  - Decodes the two 'EPS嚴重度' columns (two complementary binary regroupings of the same
    3-level ESRS grade: Mild=1, Moderate=2, Severe=3; reports exact concordance and runs
    sensitivity analysis on the second column).
  - Saves de-identified ESRS table ONLY under <DIP_GAIT_ROOT>/data/multimodal_private/esrs_severity_deid.csv.
  - Tests association of ESRS grade with:
      (1) Normative deviation scores (normative_kinematic_dip_no_qc, normative_gait_only_no_qc)
      (2) Parsimonious-7 L2-LR OOF probability & IMCDF RF OOF probability
      (3) All 15 spatiotemporal parameters
    using Spearman rho, Kruskal-Wallis H, and Benjamini-Hochberg FDR.
  - Evaluates DIEPSS vs ESRS agreement (Spearman rho, quadratic & linear weighted kappa,
    Kruskal-Wallis across ESRS grades).

Outputs study_uid only; zero PII.
"""
from __future__ import annotations

import json
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
LEAK = ROOT / "results" / "leakfree_2026-12"
OUT = ROOT / "results" / "robustness_2026-12"
TAB = OUT / "tables"
PRIV = ROOT / "data" / "multimodal_private"
TAB.mkdir(parents=True, exist_ok=True)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    fin = np.isfinite(p)
    if not fin.any():
        return q
    pf = p[fin]
    m = len(pf)
    order = np.argsort(pf)
    ranked = pf[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    qf = np.empty_like(pf)
    qf[order] = ranked
    q[fin] = qf
    return q


def norm_mrn(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    if "." in s:
        s = s.split(".")[0]
    digits = "".join(ch for ch in s if ch.isdigit()).lstrip("0")
    return digits or None


def parse_sid(v) -> int | None:
    if v is None:
        return None
    try:
        return int(round(float(v)))
    except Exception:
        digits = "".join(ch for ch in str(v) if ch.isdigit())
        return int(digits) if digits else None


def parse_grade(val: str | None) -> float:
    """Parses 3-level ESRS severity grade (1=輕度, 2=中度, 3=重度) from raw Chinese label."""
    if val is None:
        return np.nan
    s = str(val).strip()
    if not s:
        return np.nan
    if "(輕度)" in s or s == "輕度":
        return 1.0
    if "(中度)" in s or s == "中度":
        return 2.0
    if "(重度)" in s or s == "重度":
        return 3.0
    return np.nan


def main():
    t0 = time.time()
    os.chdir(ROOT)

    df_lock = pd.read_csv(LEAK / "cohort_locked_111.csv")
    dip_lock = df_lock[df_lock["y_dip"] == 1].copy().sort_values("study_uid").reset_index(drop=True)
    locked_dip_uids = set(dip_lock["study_uid"])
    dip_ages = dict(zip(dip_lock["study_uid"], dip_lock["age"]))

    # 1. Build private MRN -> study_uid lookup from clinical.xlsx (col 1 = sid, col 4 = MRN)
    wb_c = openpyxl.load_workbook(ROOT / "data" / "clinical.xlsx", read_only=True, data_only=True)
    rc = list(wb_c["實驗組"].iter_rows(values_only=True))
    wb_c.close()

    mrn_to_uid = {}
    for r in range(2, len(rc)):
        sid = parse_sid(rc[r][1])
        m = norm_mrn(rc[r][4])
        if sid is not None and m:
            mrn_to_uid[m] = f"P_{sid:03d}"

    # 2. Read list_3.xlsx privately (col 1 = sid, col 3 = MRN, col 8 = age, col 20 & 21 = EPS嚴重度)
    wb_3 = openpyxl.load_workbook(PRIV / "lists" / "list_3.xlsx", read_only=True, data_only=True)
    r3 = list(wb_3["實驗組"].iter_rows(values_only=True))
    wb_3.close()

    rec = []
    n_same_id, n_diff_id = 0, 0
    for r in range(2, len(r3)):
        m3 = norm_mrn(r3[r][3])
        sid3 = parse_sid(r3[r][1])
        uid = mrn_to_uid.get(m3) if m3 else None
        if uid is None and sid3 is not None:
            # fallback only if MRN missing
            cand = f"P_{sid3:03d}"
            if cand in locked_dip_uids:
                uid = cand
        if uid not in locked_dip_uids:
            continue
        if sid3 is not None:
            if f"P_{sid3:03d}" == uid:
                n_same_id += 1
            else:
                n_diff_id += 1

        v20 = str(r3[r][20]).strip() if r3[r][20] is not None else None
        v21 = str(r3[r][21]).strip() if r3[r][21] is not None else None
        g20 = parse_grade(v20)
        g21 = parse_grade(v21)
        age_l3 = float(r3[r][8]) if r3[r][8] is not None and str(r3[r][8]).strip() != "" else np.nan
        rec.append({
            "study_uid": uid,
            "esrs_col1_raw": v20,
            "esrs_col2_raw": v21,
            "esrs_grade_col1": g20,
            "esrs_grade_col2": g21,
            "esrs_concordant": bool(g20 == g21) if (np.isfinite(g20) and np.isfinite(g21)) else False,
            "esrs_bin_modsev": 0 if g20 == 1 else (1 if g20 in (2, 3) else np.nan),
            "esrs_bin_severe": 1 if g21 == 3 else (0 if g21 in (1, 2) else np.nan),
            "esrs_grade_3level": g20 if np.isfinite(g20) else g21,
            "age_list3_check": age_l3,
        })

    esrs_df = pd.DataFrame(rec).drop_duplicates(subset=["study_uid"]).sort_values("study_uid").reset_index(drop=True)
    chk = dip_lock[["study_uid", "age"]].merge(esrs_df[["study_uid", "age_list3_check"]], on="study_uid", how="inner")
    age_diff_max = float(np.nanmax(np.abs(chk["age"] - chk["age_list3_check"])))
    age_exact = int(np.sum(np.abs(chk["age"] - chk["age_list3_check"]) < 0.01))
    print(f"ESRS MRN-matched locked DIP: n={len(esrs_df)}/81 (same_sid={n_same_id}, diff_sid={n_diff_id}), "
          f"non-null grade={int(esrs_df['esrs_grade_3level'].notna().sum())}, "
          f"exact_age_match={age_exact}/{len(chk)}, max |age diff|={age_diff_max:.2f}")

    # Save de-identified ESRS table ONLY under data/multimodal_private/
    save_cols = [
        "study_uid", "esrs_col1_raw", "esrs_col2_raw",
        "esrs_grade_col1", "esrs_grade_col2", "esrs_concordant",
        "esrs_grade_3level", "esrs_bin_modsev", "esrs_bin_severe",
    ]
    priv_out = PRIV / "esrs_severity_deid.csv"
    esrs_df[save_cols].to_csv(priv_out, index=False)
    os.chmod(priv_out, 0o600)

    # Merge with locked DIP features, normative scores, OOF probabilities, and DIEPSS
    norm_kin = pd.read_csv(LEAK / "oof" / "normative_kinematic_dip_no_qc.csv")[["study_uid", "norm_rms_z"]].rename(
        columns={"norm_rms_z": "norm_dev_kinematic"}
    )
    norm_gait = pd.read_csv(LEAK / "oof" / "normative_gait_only_no_qc.csv")[["study_uid", "norm_rms_z"]].rename(
        columns={"norm_rms_z": "norm_dev_gait"}
    )
    oof_rf = pd.read_csv(LEAK / "oof" / "imcdf_rf_loso.csv")[["study_uid", "y_prob_raw"]].rename(
        columns={"y_prob_raw": "prob_imcdf_rf"}
    )
    oof_p7 = pd.read_csv(OUT / "oof" / "parsimonious7_logreg_loso.csv")[["study_uid", "y_prob_raw"]].rename(
        columns={"y_prob_raw": "prob_parsimonious7_lr"}
    )
    spatio = pd.read_csv(LEAK / "medication" / "per_subject_spatiotemporal_111.csv").drop(columns=["group", "y_dip"])

    m = (
        dip_lock[["study_uid", "age", "sex", "DIEPSS_gait", "DIEPSS_bradykinesia", "DIEPSS_rigidity",
                  "DIEPSS_tremor", "DIEPSS_total", "DIEPSS_global"]]
        .merge(esrs_df[save_cols], on="study_uid", how="inner")
        .merge(norm_kin, on="study_uid", how="left")
        .merge(norm_gait, on="study_uid", how="left")
        .merge(oof_rf, on="study_uid", how="left")
        .merge(oof_p7, on="study_uid", how="left")
        .merge(spatio, on="study_uid", how="left")
    )
    m_valid = m[m["esrs_grade_3level"].notna()].copy()
    print("ESRS 3-level counts (col1):", m_valid["esrs_grade_col1"].value_counts().sort_index().to_dict())
    print("ESRS 3-level counts (col2):", m_valid["esrs_grade_col2"].value_counts().sort_index().to_dict())
    print("Concordant:", int(m_valid["esrs_concordant"].sum()), "/", len(m_valid))

    PRIMARY_TARGETS = [
        ("norm_dev_kinematic", "Normative deviation (kinematic)"),
        ("norm_dev_gait", "Normative deviation (gait-only)"),
        ("prob_parsimonious7_lr", "Parsimonious-7 L2-LR score"),
        ("prob_imcdf_rf", "IMCDF RF score"),
    ]
    SPATIO_15 = [
        "arm_swing_rom", "arm_swing_asym", "step_width_norm", "trunk_var",
        "enbloc_duration_s", "enbloc_path_efficiency", "cadence_spm",
        "step_time_asym", "ankle_vert_rom", "knee_asym", "hip_sway_norm",
        "path_smoothness", "enbloc_steps_proxy", "enbloc_peak_yaw_rate", "enbloc_trunk_yaw_coupling",
    ]

    def test_assoc(df_sub: pd.DataFrame, grade_col: str, col_list: list[tuple[str, str]]) -> pd.DataFrame:
        rows_out = []
        for col, label in col_list:
            sub = df_sub[[grade_col, col]].dropna()
            g = sub[grade_col].values
            x = sub[col].values
            rho, p_sp = spearmanr(g, x)
            groups = [x[g == lvl] for lvl in (1.0, 2.0, 3.0) if np.sum(g == lvl) > 0]
            h_stat, p_kw = kruskal(*groups) if len(groups) >= 2 else (np.nan, np.nan)
            rows_out.append({
                "variable": col,
                "label": label,
                "n": int(len(sub)),
                "mild_med": float(np.median(x[g == 1.0])) if np.any(g == 1.0) else np.nan,
                "mod_med": float(np.median(x[g == 2.0])) if np.any(g == 2.0) else np.nan,
                "sev_med": float(np.median(x[g == 3.0])) if np.any(g == 3.0) else np.nan,
                "spearman_rho": float(rho),
                "spearman_p": float(p_sp),
                "kw_H": float(h_stat),
                "kw_p": float(p_kw),
            })
        out = pd.DataFrame(rows_out)
        out["spearman_q_fdr"] = bh_fdr(out["spearman_p"].values)
        out["kw_q_fdr"] = bh_fdr(out["kw_p"].values)
        return out

    assoc_models = test_assoc(m_valid, "esrs_grade_col1", PRIMARY_TARGETS)
    assoc_spatio = test_assoc(m_valid, "esrs_grade_col1", [(c, c) for c in SPATIO_15])
    assoc_models_sens = test_assoc(m_valid, "esrs_grade_col2", PRIMARY_TARGETS)

    assoc_models.to_csv(TAB / "05_esrs_model_associations.csv", index=False)
    assoc_spatio.to_csv(TAB / "05_esrs_spatiotemporal_associations.csv", index=False)

    # DIEPSS vs ESRS agreement
    diepss_cols = ["DIEPSS_gait", "DIEPSS_bradykinesia", "DIEPSS_rigidity", "DIEPSS_tremor", "DIEPSS_total", "DIEPSS_global"]
    d_agree = []
    for dc in diepss_cols:
        sub = m_valid[["esrs_grade_col1", dc]].dropna()
        rho, p_sp = spearmanr(sub["esrs_grade_col1"], sub[dc])
        groups = [sub.loc[sub["esrs_grade_col1"] == lvl, dc].values for lvl in (1.0, 2.0, 3.0)]
        h_stat, p_kw = kruskal(*groups)
        d_agree.append({
            "diepss_var": dc,
            "n": int(len(sub)),
            "mild_med": float(np.median(groups[0])),
            "mod_med": float(np.median(groups[1])),
            "sev_med": float(np.median(groups[2])),
            "spearman_rho": float(rho),
            "spearman_p": float(p_sp),
            "kw_H": float(h_stat),
            "kw_p": float(p_kw),
        })
    d_agree_df = pd.DataFrame(d_agree)
    d_agree_df["spearman_q_fdr"] = bh_fdr(d_agree_df["spearman_p"].values)
    d_agree_df.to_csv(TAB / "05_esrs_vs_diepss_agreement.csv", index=False)

    # Weighted kappa between ESRS 3-level (1=mild, 2=mod, 3=sev) and DIEPSS 3-tier global / gait
    kappa_res = {}
    for dc in ["DIEPSS_global", "DIEPSS_gait"]:
        sub = m_valid[["esrs_grade_col1", dc]].dropna()
        esrs_3 = sub["esrs_grade_col1"].astype(int).values
        d_3 = np.where(sub[dc].values <= 1, 1, np.where(sub[dc].values == 2, 2, 3))
        ct = pd.crosstab(pd.Series(esrs_3, name="ESRS"), pd.Series(d_3, name=f"{dc}_3tier"))
        kappa_res[dc] = {
            "n": int(len(sub)),
            "kappa_linear": float(cohen_kappa_score(esrs_3, d_3, weights="linear")),
            "kappa_quadratic": float(cohen_kappa_score(esrs_3, d_3, weights="quadratic")),
            "exact_agreement": float(np.mean(esrs_3 == d_3)),
            "crosstab": ct.to_dict(),
        }

    sub_age = m_valid[["esrs_grade_col1", "age", "sex"]].dropna()
    r_age, p_age = spearmanr(sub_age["esrs_grade_col1"], sub_age["age"])

    summary = {
        "n_locked_dip": 81,
        "n_esrs_matched": int(len(m_valid)),
        "n_same_sid": n_same_id,
        "n_diff_sid": n_diff_id,
        "exact_age_match": age_exact,
        "max_age_discrepancy_check": age_diff_max,
        "n_concordant_two_cols": int(m_valid["esrs_concordant"].sum()),
        "n_discordant_two_cols": int((~m_valid["esrs_concordant"]).sum()),
        "grade_counts_col1": {int(k): int(v) for k, v in m_valid["esrs_grade_col1"].value_counts().sort_index().items()},
        "grade_counts_col2": {int(k): int(v) for k, v in m_valid["esrs_grade_col2"].value_counts().sort_index().items()},
        "esrs_vs_age": {"rho": float(r_age), "p": float(p_age)},
        "model_associations_col1": assoc_models.to_dict(orient="records"),
        "model_associations_col2_sensitivity": assoc_models_sens.to_dict(orient="records"),
        "spatiotemporal_associations": assoc_spatio.to_dict(orient="records"),
        "diepss_associations": d_agree_df.to_dict(orient="records"),
        "diepss_kappa": kappa_res,
    }
    (TAB / "05_esrs_severity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float)
    )

    print("\n=== ESRS vs Model / Normative Scores ===")
    print(assoc_models[["variable", "n", "mild_med", "mod_med", "sev_med", "spearman_rho", "spearman_p", "spearman_q_fdr", "kw_p"]].round(4).to_string(index=False))
    print("\n=== ESRS vs Spatiotemporal (top by |rho|) ===")
    print(assoc_spatio.reindex(assoc_spatio["spearman_rho"].abs().sort_values(ascending=False).index)[["variable", "n", "spearman_rho", "spearman_p", "spearman_q_fdr", "kw_p"]].head(8).round(4).to_string(index=False))
    print("\n=== ESRS vs DIEPSS ===")
    print(d_agree_df[["diepss_var", "n", "mild_med", "mod_med", "sev_med", "spearman_rho", "spearman_p", "spearman_q_fdr"]].round(4).to_string(index=False))
    print("Weighted kappas:", {k: {kk: round(vv, 3) for kk, vv in v.items() if kk != "crosstab"} for k, v in kappa_res.items()})
    print(f"DONE ESRS Analysis in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
