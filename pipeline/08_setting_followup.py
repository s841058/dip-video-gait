#!/usr/bin/env python3
"""08: follow-up on recording setting. Nested LOSO, study_uid only."""
from __future__ import annotations
import os
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1])); OUT = ROOT / "results" / "leakfree_2026-12"; OOF = OUT / "oof"
spec = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
p02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p02)
df = pd.read_csv(OUT / "cohort_locked_111.csv")
pv = pd.read_csv(OUT / "features_per_video_111.csv")
gei = np.load(OUT / "gei_video_embeddings_216x432.npy")
cols = p02.build_feature_sets(df)
st = pd.read_csv(OUT / "recording_setting_subject_level_deid.csv")
d = df.merge(st.drop(columns=["y_dip"]), on="study_uid", how="left")
res = {}
APP = ["brightness_mean", "contrast_sd", "background_border_luma"]
specs = [
    ("imcdf_resid_appearance_rf_loso", cols["imcdf_base"], True, True, APP),
    ("skeleton_dual_resid_appearance_rf_loso", cols["skeleton_dual"], False, False, APP),
    ("gei_only_resid_appearance_rf_loso", cols["gei_summary_only"], True, True, APP),
    ("imcdf_resid_duration_rf_loso", cols["imcdf_base"], True, True, ["mean_n_frames"]),
    ("skeleton_dual_resid_duration_rf_loso", cols["skeleton_dual"], False, False, ["mean_n_frames"]),
    ("imcdf_resid_age_sex_appearance_rf_loso", cols["imcdf_base"], True, True, ["age", "sex"] + APP),
    ("skeleton_dual_resid_age_sex_appearance_rf_loso", cols["skeleton_dual"], False, False, ["age", "sex"] + APP),
    ("appearance_plus_age_rf_loso", APP + ["age"], False, False, None),
]
for nm, c, pca, dual, resid in specs:
    _, met = p02.run_nested_cv(nm, d, "y_dip", c, pv, gei, model_type="rf", use_gei_pca=pca, include_dual_pca=dual, resid_cols=resid, cv_mode="loso")
    res[nm] = met

# age association of setting variables; age-adjusted group effect
adj = []
for c in APP + ["duration_s", "mean_n_frames", "torso_med"]:
    s = d[[c, "age", "sex", "y_dip"]].dropna()
    ra, pa = spearmanr(s[c], s["age"])
    fit = sm.OLS(s[c].astype(float), sm.add_constant(s[["y_dip", "age", "sex"]].astype(float))).fit()
    # partial: residualize c and group on age+sex
    adj.append(dict(variable=c, rho_age=float(ra), p_age=float(pa), adj_beta_dip=float(fit.params["y_dip"]), adj_p=float(fit.pvalues["y_dip"])))
res["setting_age_adjusted"] = adj
print(pd.DataFrame(adj).round(4).to_string(index=False))

# duration vs cadence overall and within group
for g in [None, 1, 0]:
    s = d if g is None else d[d.y_dip == g]
    r, p = spearmanr(s.duration_s, s.cadence_spm, nan_policy="omit")
    print("duration vs cadence", g, round(r, 3), round(p, 4), len(s))
    res[f"duration_vs_cadence_{g}"] = dict(rho=float(r), p=float(p), n=int(len(s)))
(OUT / "setting_followup_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
print("DONE")
