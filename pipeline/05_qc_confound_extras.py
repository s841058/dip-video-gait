#!/usr/bin/env python3
"""05_qc_confound_extras.py

QC / recording-setting confounding checks, all subject-level nested LOSO using the
helpers of 02_run_leakfree_pipeline.py (same grids, inner-fold tuning, inner thresholds).
Outputs use study_uid only.
"""
from __future__ import annotations
import os
import importlib.util, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, chi2_contingency, fisher_exact
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "results" / "leakfree_2026-12"
OOF = OUT / "oof"
spec = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
p02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p02)

t0 = time.time()
df = pd.read_csv(OUT / "cohort_locked_111.csv")
pv = pd.read_csv(OUT / "features_per_video_111.csv")
gei = np.load(OUT / "gei_video_embeddings_216x432.npy")
cols = p02.build_feature_sets(df)
res: dict = {}

def run(name, d, y, c, pca=False, dual=False, resid=None):
    oof, met = p02.run_nested_cv(name, d, y, c, pv, gei, model_type="rf", use_gei_pca=pca,
                                 include_dual_pca=dual, resid_cols=resid, cv_mode="loso")
    res[name] = met
    return oof

# ---- A. Which QC variable drives QC-only discrimination? ----
for nm, c in [
    ("qc_frames_only_rf_loso", ["mean_n_frames"]),
    ("qc_tracking_only_rf_loso", ["mean_key_visibility", "mean_detection_rate", "min_detection_rate"]),
    ("qc_no_frames_rf_loso", ["mean_key_visibility", "mean_detection_rate", "min_detection_rate", "n_videos"]),
]:
    run(nm, df, "y_dip", c)

# ---- B. Remove QC variable (mean_key_visibility) from skeleton arms ----
strip = lambda xs: [c for c in xs if c != "mean_key_visibility"]
run("skeleton_dual_noqc_rf_loso", df, "y_dip", strip(cols["skeleton_dual"]))
run("kinematic_dip_noqc_rf_loso", df, "y_dip", strip(cols["kinematic_dip"]))
run("imcdf_noqc_rf_loso", df, "y_dip", strip(cols["imcdf_base"]), True, True)

# ---- C. QC covariates added / residualized ----
QC = ["mean_key_visibility", "mean_detection_rate", "min_detection_rate", "mean_n_frames", "n_videos"]
QC_TRACK = ["mean_key_visibility", "mean_detection_rate", "min_detection_rate"]
df2 = df.copy()
run("imcdf_plus_qc_rf_loso", df2, "y_dip", list(dict.fromkeys(cols["imcdf_base"] + QC)), True, True)
run("imcdf_resid_qc_rf_loso", df2, "y_dip", cols["imcdf_base"], True, True, QC)
run("imcdf_resid_qctrack_rf_loso", df2, "y_dip", cols["imcdf_base"], True, True, QC_TRACK)
run("skeleton_dual_resid_qc_rf_loso", df2, "y_dip", cols["skeleton_dual"], False, False, QC)
run("imcdf_resid_age_sex_qc_rf_loso", df2, "y_dip", cols["imcdf_base"], True, True, ["age", "sex"] + QC)
run("skeleton_dual_resid_age_sex_qc_rf_loso", df2, "y_dip", cols["skeleton_dual"], False, False, ["age", "sex"] + QC)

# ---- D. Recording-setting metadata from ffprobe (resolution, fps, duration, creation year, codec) ----
pq = pd.DataFrame(json.loads((ROOT / "data/pose_full/pose_qc.json").read_text()))
pq = pq[pq["ok"]].copy()
pq["study_uid"] = [f"{'P' if g == 'patient' else 'C'}_{int(s):03d}" for g, s in zip(pq["group"], pq["subject_id"])]
pq = pq[pq["study_uid"].isin(set(df["study_uid"]))].reset_index(drop=True)
pq = pq.iloc[json.loads((OUT / "dedup_kept_indices.json").read_text())["kept_indices_in_222"]].reset_index(drop=True)

def probe(v):
    try:
        out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,r_frame_rate,codec_name:format=duration:format_tags=creation_time", "-of", "json", v], timeout=20)
        d = json.loads(out); st = (d.get("streams") or [{}])[0]; fm = d.get("format") or {}
        n, dn = (st.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
        ct = (fm.get("tags") or {}).get("creation_time", "")
        return dict(width=int(st.get("width", 0)), height=int(st.get("height", 0)), fps=round(float(n) / max(float(dn), 1), 2),
                    duration_s=round(float(fm.get("duration", 0)), 2), codec=st.get("codec_name", "unknown"),
                    creation_month=(ct[:7] if len(ct) >= 7 else "unknown"))
    except Exception as e:
        return dict(width=0, height=0, fps=0.0, duration_s=0.0, codec="err", creation_month="err")

def frame_stats(v):
    """Sample ~12 frames across the video; return brightness stats and background (border) luminance."""
    try:
        pr = probe(v)
        w, h = pr["width"], pr["height"]
        if w == 0:
            return {}
        sw = 160; sh = int(round(h * sw / w))
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", v, "-vf", f"fps=1,scale={sw}:{sh},format=gray", "-frames:v", "12", "-f", "rawvideo", "-"], timeout=120)
        n = len(raw) // (sw * sh)
        if n == 0:
            return {}
        fr = np.frombuffer(raw[: n * sw * sh], dtype=np.uint8).reshape(n, sh, sw).astype(np.float32)
        b = max(4, sw // 12)
        border = np.concatenate([fr[:, :, :b].reshape(n, -1), fr[:, :, -b:].reshape(n, -1), fr[:, :b, :].reshape(n, -1)], axis=1)
        return dict(brightness_mean=float(fr.mean()), brightness_sd=float(fr.std()), contrast_sd=float(fr.std(axis=(1, 2)).mean()),
                    background_border_luma=float(np.median(border)), n_sampled=int(n))
    except Exception:
        return {}

with ThreadPoolExecutor(max_workers=4) as ex:
    metas = list(ex.map(probe, pq["video"].tolist()))
    fstats = list(ex.map(frame_stats, pq["video"].tolist()))
meta = pd.DataFrame(metas)
for k in ["brightness_mean", "brightness_sd", "contrast_sd", "background_border_luma", "n_sampled"]:
    meta[k] = [f.get(k, np.nan) for f in fstats]
meta["study_uid"] = pq["study_uid"].values
meta["group"] = np.where(meta["study_uid"].str.startswith("P"), "patient", "control")
meta["resolution"] = meta["width"].astype(str) + "x" + meta["height"].astype(str)
meta["orientation"] = np.where(meta["height"] > meta["width"], "portrait", "landscape")
meta.to_csv(OUT / "video_metadata_brightness_deid.csv", index=False)

# subject-level aggregation
agg = meta.groupby("study_uid").agg(
    brightness_mean=("brightness_mean", "mean"), contrast_sd=("contrast_sd", "mean"),
    background_border_luma=("background_border_luma", "mean"), duration_s=("duration_s", "mean"),
    fps_meta=("fps", "mean"), n_res=("resolution", "nunique"),
    portrait_any=("orientation", lambda s: int((s == "portrait").any())),
    res_mode=("resolution", lambda s: s.mode().iloc[0]),
    month_mode=("creation_month", lambda s: s.mode().iloc[0]),
    codec_mode=("codec", lambda s: s.mode().iloc[0]),
).reset_index()
df3 = df.merge(agg, on="study_uid", how="left")

def smd(a, b):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(a) - np.mean(b)) / s) if s > 0 else 0.0

setting_rows = []
for c in ["brightness_mean", "contrast_sd", "background_border_luma", "duration_s", "fps_meta", "mean_n_frames", "torso_med", "gei_mean"]:
    p = df3.loc[df3.y_dip == 1, c].astype(float).values; k = df3.loc[df3.y_dip == 0, c].astype(float).values
    pp = p[np.isfinite(p)]; kk = k[np.isfinite(k)]
    _, pv_ = mannwhitneyu(pp, kk) if len(pp) and len(kk) else (np.nan, np.nan)
    # single-variable discrimination (direction-free reporting: AUROC as is)
    sub = df3[[c, "y_dip"]].dropna()
    auc = roc_auc_score(sub.y_dip, sub[c]) if sub[c].nunique() > 1 else np.nan
    setting_rows.append(dict(variable=c, n_pat=len(pp), n_ctrl=len(kk), pat_median=float(np.median(pp)), ctrl_median=float(np.median(kk)),
                             smd=smd(pp, kk), mwu_p=float(pv_), auroc_single=float(auc)))
setting = pd.DataFrame(setting_rows)
setting.to_csv(OUT / "recording_setting_by_group.csv", index=False)
print(setting.round(3).to_string(index=False))

cat_rows = []
for c in ["res_mode", "portrait_any", "month_mode", "codec_mode"]:
    ct = pd.crosstab(df3[c], df3["y_dip"])
    try:
        if ct.shape == (2, 2):
            p_ = fisher_exact(ct.values)[1]
        else:
            p_ = chi2_contingency(ct.values)[1]
    except Exception:
        p_ = np.nan
    cat_rows.append(dict(variable=c, table={str(i): {("patient" if j == 1 else "control"): int(v) for j, v in row.items()} for i, row in ct.iterrows()}, p=float(p_)))
    print(c, "p=", p_); print(ct.to_string())
res["categorical_setting"] = cat_rows

# video-level metadata counts
res["video_level_counts"] = {
    "resolution": {f"{a}|{b}": int(v) for (a, b), v in meta.groupby(["group", "resolution"]).size().items()},
    "fps": {f"{a}|{b}": int(v) for (a, b), v in meta.groupby(["group", "fps"]).size().items()},
    "creation_month": {f"{a}|{b}": int(v) for (a, b), v in meta.groupby(["group", "creation_month"]).size().items()},
    "codec": {f"{a}|{b}": int(v) for (a, b), v in meta.groupby(["group", "codec"]).size().items()},
    "n_videos": int(len(meta)),
}
print(json.dumps(res["video_level_counts"], indent=0))

# ---- E. Setting-only model and residualization on setting variables ----
SET = [c for c in ["brightness_mean", "contrast_sd", "background_border_luma", "duration_s", "mean_n_frames"] if df3[c].notna().any()]
run("setting_only_rf_loso", df3, "y_dip", SET)
run("imcdf_resid_setting_rf_loso", df3, "y_dip", cols["imcdf_base"], True, True, ["age", "sex"] + QC + [c for c in SET if c != "mean_n_frames"])
run("skeleton_dual_resid_setting_rf_loso", df3, "y_dip", cols["skeleton_dual"], False, False, ["age", "sex"] + QC + [c for c in SET if c != "mean_n_frames"])

# correlation of model scores with setting variables within group
sc = pd.read_csv(OOF / "imcdf_rf_loso.csv")[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "imcdf"})
sk = pd.read_csv(OOF / "skeleton_dual_noqc_rf_loso.csv")[["study_uid", "y_prob_raw"]].rename(columns={"y_prob_raw": "skel_noqc"})
mm = df3.merge(sc, on="study_uid").merge(sk, on="study_uid")
corr_rows = []
for c in SET + ["background_border_luma"]:
    for g, lab in [(1, "patient"), (0, "control")]:
        s = mm[(mm.y_dip == g)][[c, "imcdf", "skel_noqc"]].dropna()
        if s[c].nunique() < 2:
            continue
        r1, p1 = spearmanr(s[c], s["imcdf"]); r2, p2 = spearmanr(s[c], s["skel_noqc"])
        corr_rows.append(dict(variable=c, group=lab, n=len(s), rho_imcdf=float(r1), p_imcdf=float(p1), rho_skel_noqc=float(r2), p_skel_noqc=float(p2)))
pd.DataFrame(corr_rows).to_csv(OUT / "setting_vs_score_within_group.csv", index=False)

# subject-level setting table (de-identified)
df3[["study_uid", "y_dip", "brightness_mean", "contrast_sd", "background_border_luma", "duration_s", "fps_meta", "res_mode", "portrait_any", "month_mode", "codec_mode"]].to_csv(OUT / "recording_setting_subject_level_deid.csv", index=False)

res["setting_table"] = setting.to_dict(orient="records")
res["wall_sec"] = round(time.time() - t0, 1)
(OUT / "qc_confound_extras_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
print("DONE", res["wall_sec"])
