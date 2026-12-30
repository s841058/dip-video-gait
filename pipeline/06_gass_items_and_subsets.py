#!/usr/bin/env python3
"""06: exploratory decoded GASS item correlations + QC / resolution subset sensitivity.
Outputs study_uid only; no names, chart numbers or video keys are written."""
from __future__ import annotations
import os
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1])); OUT = ROOT / "results" / "leakfree_2026-12"; OOF = OUT / "oof"
spec = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
p02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p02)

def decode(v):
    if pd.isna(v): return np.nan, np.nan
    iv = int(round(float(v)))
    if iv in (25, 35, 45): return float(iv // 10 - 1), 1.0
    if iv in (1, 2, 3, 4): return float(iv - 1), 0.0
    if iv == 5: return np.nan, 1.0
    raise ValueError(iv)

df = pd.read_csv(OUT / "cohort_locked_111.csv")
pv = pd.read_csv(OUT / "features_per_video_111.csv")
gei = np.load(OUT / "gei_video_embeddings_222x432.npy")
cols = p02.build_feature_sets(df)
res = {}

# ---------- GASS items (exploratory) ----------
pai = pd.read_csv(ROOT / "data/processed/patients_all_indicators.csv")
pai["study_uid"] = [f"P_{int(s):03d}" for s in pai["subject_id"]]
items = [c for c in pai.columns if c.startswith("GASS_") and c not in ("GASS_total", "GASS_motor")]
dec = pd.DataFrame({"study_uid": pai["study_uid"]})
for c in items:
    fd = pai[c].map(decode)
    dec[c + "__freq"] = [a for a, b in fd]
    dec[c + "__distress"] = [b for a, b in fd]
gass = pd.read_csv(OUT / "gass_decoded_audit.csv")
pat = df[df.y_dip == 1][["study_uid", "DIEPSS_gait", "DIEPSS_total"]]
scores = {
    "imcdf": pd.read_csv(OOF / "imcdf_rf_loso.csv")[["study_uid", "y_prob_raw"]],
    "skeleton_dual": pd.read_csv(OOF / "ablation_skeleton_dual_rf_loso.csv")[["study_uid", "y_prob_raw"]],
    "norm_rms_z": pd.read_csv(OOF / "normative_kinematic_dip_no_qc.csv")[["study_uid", "norm_rms_z"]].rename(columns={"norm_rms_z": "y_prob_raw"}),
}
rows = []
for sname, s in scores.items():
    m = pat.merge(s.rename(columns={"y_prob_raw": "score"}), on="study_uid").merge(dec, on="study_uid", how="left")
    m = m.merge(gass[["study_uid", "GASS_motor_decoded", "GASS_total_decoded_0to3"]], on="study_uid", how="left")
    for c in items + ["GASS_motor_decoded", "GASS_total_decoded_0to3"]:
        col = c + "__freq" if c in items else c
        sub = m[["score", col]].dropna()
        if len(sub) < 10 or sub[col].nunique() < 2:
            rows.append(dict(score=sname, item=c, n=len(sub), rho=np.nan, p=np.nan)); continue
        r, p = spearmanr(sub["score"], sub[col])
        rows.append(dict(score=sname, item=c, n=int(len(sub)), rho=float(r), p=float(p)))
gi = pd.DataFrame(rows)
# BH within each score across items
def bh(p):
    p = np.asarray(p, float); ok = np.isfinite(p); q = np.full(len(p), np.nan)
    pp = p[ok]; n = len(pp); o = np.argsort(pp); qq = np.empty(n); prev = 1
    for k in range(n - 1, -1, -1):
        i = o[k]; prev = min(prev, pp[i] * n / (k + 1)); qq[i] = prev
    q[ok] = qq; return q
gi["q_bh"] = np.nan
for s in gi.score.unique():
    msk = gi.score == s
    gi.loc[msk, "q_bh"] = bh(gi.loc[msk, "p"].values)
gi.to_csv(OUT / "gass_item_correlations_exploratory.csv", index=False)
pd.set_option("display.width", 200)
print(gi.pivot(index="item", columns="score", values="rho").round(3).to_string())
print(gi[gi.score == "norm_rms_z"][["item", "n", "rho", "p", "q_bh"]].round(4).to_string(index=False))

# ---------- subset sensitivities ----------
meta = pd.read_csv(OUT / "video_metadata_222_deid.csv")
# subject resolution: patient subjects with any non-1024x576 video
nonstd = set(meta.loc[meta.resolution != "1024x576", "study_uid"])
print("subjects with non-1024x576 video:", len(nonstd), sorted(nonstd))
subsets = {
    "mildqc": (df.mean_key_visibility >= 0.60) & (df.min_detection_rate >= 0.70),
    "res1024": ~df.study_uid.isin(nonstd),
}
summ = {}
for nm, mask in subsets.items():
    d = df[mask].reset_index(drop=True)
    info = dict(n=int(len(d)), n_pat=int((d.y_dip == 1).sum()), n_ctrl=int((d.y_dip == 0).sum()))
    for arm, c, pca, dual in [
        ("imcdf", cols["imcdf_base"], True, True),
        ("skeleton_dual", cols["skeleton_dual"], False, False),
        ("age_only", ["age"], False, False),
    ]:
        mt = "logreg" if arm == "age_only" else "rf"
        _, met = p02.run_nested_cv(f"{nm}_{arm}_loso", d, "y_dip", c, pv, gei, model_type=mt, use_gei_pca=pca, include_dual_pca=dual, cv_mode="loso")
        info[arm] = {k: met[k] for k in ["auroc", "auroc_ci_lo", "auroc_ci_hi", "sens", "spec", "brier_cal"]}
    summ[nm] = info
    print(nm, json.dumps(info))
res["subsets"] = summ
res["nonstd_resolution_subjects"] = sorted(nonstd)
(OUT / "gass_items_and_subsets_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print("DONE")
