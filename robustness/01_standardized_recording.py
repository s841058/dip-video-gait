#!/usr/bin/env python3
"""01_standardized_recording.py

Analysis 1: Standardized Recording & Fixed-Stride Normalization.
Re-derives pose features from MediaPipe pose_full sequences after:
  (a) Resampling to a common effective frame rate (12.5 Hz);
  (b) Converting to aspect-ratio-corrected isotropic, hip-centered, torso-normalized coordinates;
  (c) Cropping each video to a fixed number of complete strides (primary N=4 strides = 8 steps;
      sensitivity N=6 strides = 12 steps) AND a fixed-duration middle window (5.5 s = 69 frames);
  (d) Computing per-stride normalized kinematic features (strictly excluding frame count, duration,
      step count, and visibility/QC metrics).

Evaluates with subject-level nested LOSO (matching 02_run_leakfree_pipeline.py) both raw and
with inside-fold residualization of age/sex and QC/recording-setting covariates.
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
from scipy.signal import butter, filtfilt, find_peaks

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

# Import leak-free nested CV module
spec = importlib.util.spec_from_file_location("p02", str(Path(__file__).resolve().parents[1] / "pipeline" / "02_run_leakfree_pipeline.py"))
p02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02)

# MediaPipe landmark indices
L_SHO, R_SHO = 11, 12
L_ELB, R_ELB = 13, 14
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24
L_KNE, R_KNE = 25, 26
L_ANK, R_ANK = 27, 28

FS_COMMON = 12.5  # Hz


def make_uid(group: str, sid: int) -> str:
    return f"{'P' if group == 'patient' else 'C'}_{int(sid):03d}"


def resample_pose(arr: np.ndarray, fps_eff: float, fs_target: float = FS_COMMON) -> np.ndarray:
    """Linearly resamples (T, 33, 4) pose array from fps_eff to fs_target."""
    T = arr.shape[0]
    if T < 4 or fps_eff <= 0:
        return arr.copy()
    dur = (T - 1) / fps_eff
    n_new = max(4, int(round(dur * fs_target)) + 1)
    t_old = np.linspace(0.0, dur, T)
    t_new = np.linspace(0.0, dur, n_new)
    out = np.empty((n_new, arr.shape[1], arr.shape[2]), dtype=np.float64)
    for j in range(arr.shape[1]):
        for c in range(arr.shape[2]):
            col = arr[:, j, c].astype(np.float64)
            finite = np.isfinite(col)
            if finite.sum() >= 2:
                out[:, j, c] = np.interp(t_new, t_old[finite], col[finite])
            elif finite.sum() == 1:
                out[:, j, c] = col[finite][0]
            else:
                out[:, j, c] = np.nan
    return out


def to_isotropic_torso_coords(arr: np.ndarray, width: float, height: float) -> tuple[np.ndarray, float]:
    """Converts normalized image (x, y) into isotropic, mid-hip-centered, torso-length-normalized coords."""
    aspect = float(width) / max(float(height), 1.0)
    xy = arr[:, :, :2].astype(np.float64).copy()
    xy[:, :, 0] *= aspect  # now x and y share identical spatial scale

    mid_sho = 0.5 * (xy[:, L_SHO] + xy[:, R_SHO])
    mid_hip = 0.5 * (xy[:, L_HIP] + xy[:, R_HIP])
    torso_t = np.linalg.norm(mid_sho - mid_hip, axis=1)
    valid = np.isfinite(torso_t) & (torso_t > 1e-3)
    torso_med = float(np.median(torso_t[valid])) if valid.any() else 1.0
    # Smooth per-frame torso to prevent noisy scaling while removing camera-distance drift
    torso_s = np.where(valid, torso_t, torso_med)
    if len(torso_s) >= 7:
        k = np.ones(5) / 5.0
        torso_s = np.convolve(np.pad(torso_s, 2, mode="edge"), k, mode="valid")
    torso_s = np.clip(torso_s, 0.5 * torso_med, 2.0 * torso_med)

    # Center at mid-hip and divide by smoothed torso length
    # Also keep uncentered hip trajectory divided by torso_med for hip sway & smoothness
    xy_rel = (xy - mid_hip[:, None, :]) / torso_s[:, None, None]
    xy_iso = xy / torso_med
    return xy_rel, xy_iso, torso_med


def _safe_filt(x: np.ndarray, fs: float, cutoff: float = 3.0, order: int = 2) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 12 or fs <= 0:
        return np.nan_to_num(x, nan=0.0)
    m = np.nanmean(x) if np.any(np.isfinite(x)) else 0.0
    xf = np.nan_to_num(x, nan=m)
    try:
        b, a = butter(order, min(cutoff, fs / 2.2) / (fs / 2.0), btype="low")
        return filtfilt(b, a, xf)
    except Exception:
        return xf


def detect_step_events(xy_iso: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detects left, right, and merged chronological step peaks from torso-normalized ankle y."""
    ly = _safe_filt(xy_iso[:, L_ANK, 1], fs)
    ry = _safe_filt(xy_iso[:, R_ANK, 1], fs)
    dist = max(1, int(round(0.25 * fs)))
    # In torso-normalized units, ankle excursion is ~0.5-2.0 TL; use proportional prominence
    prom_l = max(0.01, 0.05 * np.nanstd(ly))
    prom_r = max(0.01, 0.05 * np.nanstd(ry))
    pl, _ = find_peaks(-ly, distance=dist, prominence=prom_l)
    pr, _ = find_peaks(-ry, distance=dist, prominence=prom_r)
    # Fallback with lower prominence if too few peaks
    if len(pl) + len(pr) < 9:
        pl, _ = find_peaks(-ly, distance=dist, prominence=0.005)
        pr, _ = find_peaks(-ry, distance=dist, prominence=0.005)
    merged = np.sort(np.concatenate([pl, pr]))
    return pl, pr, merged


def _rom(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    fin = y[np.isfinite(y)]
    if len(fin) < 4:
        return np.nan
    return float(np.percentile(fin, 90) - np.percentile(fin, 10))


def _smoothness(sig: np.ndarray) -> float:
    sig = np.asarray(sig, dtype=np.float64)
    sig = sig[np.isfinite(sig)]
    if len(sig) < 5:
        return np.nan
    d2 = np.diff(sig, n=2)
    return float(-np.log(np.mean(d2 ** 2) + 1e-12))


def compute_window_features(
    xy_rel: np.ndarray,
    xy_iso: np.ndarray,
    fs: float,
    start: int,
    end: int,
    step_peaks: np.ndarray | None = None,
    pl: np.ndarray | None = None,
    pr: np.ndarray | None = None,
    per_stride_boundaries: list[tuple[int, int]] | None = None,
) -> dict[str, float]:
    """Computes strictly kinematic, resolution- and duration-invariant gait features on [start:end]."""
    xr = xy_rel[start:end]
    xi = xy_iso[start:end]
    T = len(xr)
    if T < 8:
        return {}

    dur = (T - 1) / fs

    # Cadence & stride timing
    if step_peaks is not None and len(step_peaks) >= 3:
        sp_in = step_peaks[(step_peaks >= start) & (step_peaks <= end)]
        n_intervals = max(len(sp_in) - 1, 1)
        span_s = max((sp_in[-1] - sp_in[0]) / fs, 1e-3) if len(sp_in) >= 2 else dur
        cadence = (n_intervals / span_s) * 60.0
        step_dts = np.diff(sp_in) / fs
        stride_time_mean = float(2.0 * np.mean(step_dts)) if len(step_dts) else np.nan
        stride_time_cv = float(np.std(step_dts) / (np.mean(step_dts) + 1e-6)) if len(step_dts) >= 2 else np.nan
    else:
        pl_w, pr_w, sp_w = detect_step_events(xi, fs)
        n_steps = len(pl_w) + len(pr_w)
        cadence = (n_steps / dur) * 60.0 if dur > 0 else np.nan
        step_dts = np.diff(sp_w) / fs if len(sp_w) >= 2 else np.array([])
        stride_time_mean = float(2.0 * np.mean(step_dts)) if len(step_dts) else np.nan
        stride_time_cv = float(np.std(step_dts) / (np.mean(step_dts) + 1e-6)) if len(step_dts) >= 2 else np.nan
        pl, pr = pl_w + start, pr_w + start

    # Step time asymmetry
    pl_in = pl[(pl >= start) & (pl <= end)] if pl is not None else np.array([])
    pr_in = pr[(pr >= start) & (pr <= end)] if pr is not None else np.array([])
    il = np.diff(pl_in) / fs if len(pl_in) >= 2 else np.array([])
    ir = np.diff(pr_in) / fs if len(pr_in) >= 2 else np.array([])
    ml = float(np.mean(il)) if len(il) else np.nan
    mr = float(np.mean(ir)) if len(ir) else np.nan
    step_time_asym = abs(ml - mr) / (0.5 * (ml + mr)) if (np.isfinite(ml) and np.isfinite(mr) and (ml + mr) > 0) else np.nan

    # Helper to compute per-stride averaged or whole-window kinematics
    def stride_agg(fn):
        if per_stride_boundaries and len(per_stride_boundaries) >= 2:
            vals = [fn(xy_rel[a:b], xy_iso[a:b]) for a, b in per_stride_boundaries if (b - a) >= 4]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else fn(xr, xi)
        return fn(xr, xi)

    arm_l = stride_agg(lambda r, i: _rom(r[:, L_WRI, 0] - r[:, L_SHO, 0]))
    arm_r = stride_agg(lambda r, i: _rom(r[:, R_WRI, 0] - r[:, R_SHO, 0]))
    arm_rom = float(np.nanmean([arm_l, arm_r])) if (np.isfinite(arm_l) or np.isfinite(arm_r)) else np.nan
    arm_asym = abs(arm_l - arm_r) / (0.5 * (arm_l + arm_r)) if (np.isfinite(arm_l) and np.isfinite(arm_r) and (arm_l + arm_r) > 0) else np.nan

    # Vertical arm swing (sagittal-friendly)
    arm_vy_l = stride_agg(lambda r, i: _rom(r[:, L_WRI, 1] - r[:, L_SHO, 1]))
    arm_vy_r = stride_agg(lambda r, i: _rom(r[:, R_WRI, 1] - r[:, R_SHO, 1]))
    arm_vy_rom = float(np.nanmean([arm_vy_l, arm_vy_r])) if (np.isfinite(arm_vy_l) or np.isfinite(arm_vy_r)) else np.nan

    # Elbow flexion / excursion
    elb_l = stride_agg(lambda r, i: _rom(r[:, L_ELB, 0] - r[:, L_SHO, 0]))
    elb_r = stride_agg(lambda r, i: _rom(r[:, R_ELB, 0] - r[:, R_SHO, 0]))
    elb_rom = float(np.nanmean([elb_l, elb_r])) if (np.isfinite(elb_l) or np.isfinite(elb_r)) else np.nan

    step_width = stride_agg(lambda r, i: float(np.nanmean(np.abs(r[:, L_ANK, 0] - r[:, R_ANK, 0]))))
    step_width_sd = stride_agg(lambda r, i: float(np.nanstd(np.abs(r[:, L_ANK, 0] - r[:, R_ANK, 0]))))
    hip_sway = stride_agg(lambda r, i: _rom(0.5 * (i[:, L_HIP, 0] + i[:, R_HIP, 0])))
    hip_vert = stride_agg(lambda r, i: _rom(0.5 * (i[:, L_HIP, 1] + i[:, R_HIP, 1])))

    knee_l = stride_agg(lambda r, i: _rom(r[:, L_KNE, 1]))
    knee_r = stride_agg(lambda r, i: _rom(r[:, R_KNE, 1]))
    knee_rom = float(np.nanmean([knee_l, knee_r])) if (np.isfinite(knee_l) or np.isfinite(knee_r)) else np.nan
    knee_asym = abs(knee_l - knee_r) / (0.5 * (knee_l + knee_r) + 1e-6) if (np.isfinite(knee_l) and np.isfinite(knee_r)) else np.nan

    ank_l = stride_agg(lambda r, i: _rom(r[:, L_ANK, 1]))
    ank_r = stride_agg(lambda r, i: _rom(r[:, R_ANK, 1]))
    ank_vert_rom = float(np.nanmean([ank_l, ank_r])) if (np.isfinite(ank_l) or np.isfinite(ank_r)) else np.nan
    ank_asym = abs(ank_l - ank_r) / (0.5 * (ank_l + ank_r) + 1e-6) if (np.isfinite(ank_l) and np.isfinite(ank_r)) else np.nan

    # Trunk lean variability & shoulder tilt variability
    trunk_var = stride_agg(lambda r, i: float(np.nanstd(0.5 * (r[:, L_SHO, 0] + r[:, R_SHO, 0]))))
    sho_tilt_var = stride_agg(lambda r, i: float(np.nanstd(r[:, L_SHO, 1] - r[:, R_SHO, 1])))
    hip_tilt_var = stride_agg(lambda r, i: float(np.nanstd(r[:, L_HIP, 1] - r[:, R_HIP, 1])))

    # Shoulder width ratio (yaw/postural rotation proxy)
    sho_width_cv = stride_agg(
        lambda r, i: float(np.nanstd(np.abs(r[:, L_SHO, 0] - r[:, R_SHO, 0])) / (np.nanmean(np.abs(r[:, L_SHO, 0] - r[:, R_SHO, 0])) + 1e-6))
    )

    # Path smoothness on hip trajectory (normalized per frame rate & torso)
    hip_x = 0.5 * (xi[:, L_HIP, 0] + xi[:, R_HIP, 0])
    hip_y = 0.5 * (xi[:, L_HIP, 1] + xi[:, R_HIP, 1])
    path_smoothness = float(np.nanmean([_smoothness(hip_x), _smoothness(hip_y)]))

    # Left-right correlation (coordination)
    def safe_corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 6 or np.std(a[m]) < 1e-8 or np.std(b[m]) < 1e-8:
            return np.nan
        return float(np.corrcoef(a[m], b[m])[0, 1])

    arm_lr_corr = safe_corr(xr[:, L_WRI, 0] - xr[:, L_SHO, 0], xr[:, R_WRI, 0] - xr[:, R_SHO, 0])
    ank_lr_corr = safe_corr(xr[:, L_ANK, 1], xr[:, R_ANK, 1])

    return {
        "std_cadence_spm": cadence,
        "std_stride_time_mean": stride_time_mean,
        "std_stride_time_cv": stride_time_cv,
        "std_step_time_asym": step_time_asym,
        "std_arm_swing_rom": arm_rom,
        "std_arm_swing_asym": arm_asym,
        "std_arm_swing_vy_rom": arm_vy_rom,
        "std_elb_rom": elb_rom,
        "std_step_width_norm": step_width,
        "std_step_width_sd": step_width_sd,
        "std_hip_sway_norm": hip_sway,
        "std_hip_vert_rom": hip_vert,
        "std_knee_rom": knee_rom,
        "std_knee_asym": knee_asym,
        "std_ankle_vert_rom": ank_vert_rom,
        "std_ankle_asym": ank_asym,
        "std_trunk_var": trunk_var,
        "std_sho_tilt_var": sho_tilt_var,
        "std_hip_tilt_var": hip_tilt_var,
        "std_sho_width_cv": sho_width_cv,
        "std_path_smoothness": path_smoothness,
        "std_arm_lr_corr": arm_lr_corr,
        "std_ank_lr_corr": ank_lr_corr,
    }


def aggregate_subject_features(pv_std: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Subject-level aggregation: mean across views + absdiff for dual-view subjects (no QC/frame features)."""
    rows = []
    for uid, g in pv_std.groupby("study_uid"):
        r = {"study_uid": uid}
        for c in feat_cols:
            r[c] = float(g[c].mean())
        v1 = g[g["view_tag"] == "v1"]
        v2 = g[g["view_tag"] == "v2"]
        for c in ["std_cadence_spm", "std_arm_swing_rom", "std_arm_swing_asym", "std_step_width_norm", "std_trunk_var", "std_hip_sway_norm"]:
            if len(v1) and len(v2):
                m1, m2 = float(v1[c].mean()), float(v2[c].mean())
                r[f"{c}_absdiff"] = abs(m1 - m2) if (np.isfinite(m1) and np.isfinite(m2)) else np.nan
            else:
                r[f"{c}_absdiff"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    os.chdir(ROOT)

    df_lock = pd.read_csv(LEAK / "cohort_locked_111.csv")
    pv_orig = pd.read_csv(LEAK / "features_per_video_111.csv")
    gei = np.load(LEAK / "gei_video_embeddings_216x432.npy")
    st_df = pd.read_csv(LEAK / "recording_setting_subject_level_deid.csv")

    d_meta = df_lock.merge(st_df.drop(columns=["y_dip"]), on="study_uid", how="left")
    locked_uids = set(df_lock["study_uid"])

    pq = pd.DataFrame(json.loads((ROOT / "data/pose_full/pose_qc.json").read_text()))
    pq = pq[pq["ok"]].copy()
    pq["study_uid"] = [make_uid(g, s) for g, s in zip(pq["group"], pq["subject_id"])]
    pq = pq[pq["study_uid"].isin(locked_uids)].reset_index(drop=True)
    pq = pq.iloc[json.loads((LEAK / "dedup_kept_indices.json").read_text())["kept_indices_in_222"]].reset_index(drop=True)
    pq["view_tag"] = [tag_view(vk) for vk in pq["video_key"]]

    # Extract standardized features for:
    # (1) N=4 complete strides (8 steps = 9 peaks)
    # (2) N=6 complete strides (12 steps = 13 peaks)
    # (3) Fixed 5.5 s middle window (69 frames at 12.5 Hz)
    rows_s4, rows_s6, rows_f55 = [], [], []
    step_counts = []

    for _, row in pq.iterrows():
        npy = Path(row["npy"])
        if not npy.exists():
            continue
        arr = np.load(npy)
        fps = float(row.get("fps") or 25.0)
        stride = int(row.get("stride") or 2)
        fps_eff = fps / max(stride, 1)
        w = float(row.get("width") or 1024)
        h = float(row.get("height") or 576)

        arr_rs = resample_pose(arr, fps_eff, FS_COMMON)
        xy_rel, xy_iso, _ = to_isotropic_torso_coords(arr_rs, w, h)
        pl, pr, merged = detect_step_events(xy_iso, FS_COMMON)
        n_complete_strides = max(0, (len(merged) - 1) // 2)
        step_counts.append({
            "study_uid": row["study_uid"],
            "view_tag": row["view_tag"],
            "orig_frames": int(arr.shape[0]),
            "resampled_frames": int(arr_rs.shape[0]),
            "dur_s": round((arr_rs.shape[0] - 1) / FS_COMMON, 3),
            "n_peaks": int(len(merged)),
            "n_complete_strides": int(n_complete_strides),
        })

        # N=4 strides (first 9 peaks -> 4 strides = 8 steps)
        if len(merged) >= 9:
            s_idx, e_idx = int(merged[0]), int(merged[8]) + 1
            bounds = [(int(merged[2 * k]), int(merged[2 * k + 2]) + 1) for k in range(4)]
            f4 = compute_window_features(xy_rel, xy_iso, FS_COMMON, s_idx, e_idx, merged[:9], pl, pr, bounds)
            f4["study_uid"] = row["study_uid"]
            f4["view_tag"] = row["view_tag"]
            rows_s4.append(f4)

        # N=6 strides (first 13 peaks -> 6 strides = 12 steps)
        if len(merged) >= 13:
            s_idx, e_idx = int(merged[0]), int(merged[12]) + 1
            bounds = [(int(merged[2 * k]), int(merged[2 * k + 2]) + 1) for k in range(6)]
            f6 = compute_window_features(xy_rel, xy_iso, FS_COMMON, s_idx, e_idx, merged[:13], pl, pr, bounds)
            f6["study_uid"] = row["study_uid"]
            f6["view_tag"] = row["view_tag"]
            rows_s6.append(f6)

        # Fixed 5.5 s middle window (69 frames at 12.5 Hz)
        T_rs = arr_rs.shape[0]
        win_len = int(round(5.5 * FS_COMMON))  # 69 frames
        if T_rs >= win_len:
            mid = T_rs // 2
            s_idx = mid - win_len // 2
            e_idx = s_idx + win_len
        else:
            s_idx, e_idx = 0, T_rs
        f55 = compute_window_features(xy_rel, xy_iso, FS_COMMON, s_idx, e_idx)
        f55["study_uid"] = row["study_uid"]
        f55["view_tag"] = row["view_tag"]
        rows_f55.append(f55)

    sc_df = pd.DataFrame(step_counts)
    sc_df.to_csv(TAB / "01_stride_availability_deid.csv", index=False)

    df_s4_pv = pd.DataFrame(rows_s4)
    df_s6_pv = pd.DataFrame(rows_s6)
    df_f55_pv = pd.DataFrame(rows_f55)

    feat_cols = [c for c in df_s4_pv.columns if c.startswith("std_")]
    print(f"Extracted standardized features: s4={len(df_s4_pv)} vids ({df_s4_pv['study_uid'].nunique()} subj), "
          f"s6={len(df_s6_pv)} vids ({df_s6_pv['study_uid'].nunique()} subj), "
          f"f55={len(df_f55_pv)} vids ({df_f55_pv['study_uid'].nunique()} subj)")

    # Build subject-level tables merged with metadata/covariates
    subj_s4 = aggregate_subject_features(df_s4_pv, feat_cols)
    subj_s6 = aggregate_subject_features(df_s6_pv, feat_cols)
    subj_f55 = aggregate_subject_features(df_f55_pv, feat_cols)

    all_std_cols = [c for c in subj_s4.columns if c != "study_uid"]

    # Covariate sets for inside-fold residualization (matching 07/08)
    COV_AGE_SEX = ["age", "sex"]
    COV_QC_SET = [
        "age", "sex",
        "mean_key_visibility", "mean_detection_rate", "min_detection_rate", "mean_n_frames", "n_videos",
        "brightness_mean", "contrast_sd", "background_border_luma",
    ]

    # Point p02's OOF_DIR to our robustness oof dir
    p02.OOF_DIR = OOF

    results = {
        "stride_availability": {
            "total_videos": int(len(sc_df)),
            "total_subjects": int(sc_df["study_uid"].nunique()),
            "min_complete_strides_video": int(sc_df["n_complete_strides"].min()),
            "median_complete_strides_video": float(sc_df["n_complete_strides"].median()),
            "n4_videos_included": int(len(df_s4_pv)),
            "n4_subjects_included": int(subj_s4["study_uid"].nunique()),
            "n4_subjects_excluded": sorted(list(locked_uids - set(subj_s4["study_uid"]))),
            "n6_videos_included": int(len(df_s6_pv)),
            "n6_subjects_included": int(subj_s6["study_uid"].nunique()),
            "n6_subjects_excluded": sorted(list(locked_uids - set(subj_s6["study_uid"]))),
            "f55_videos_included": int(len(df_f55_pv)),
            "f55_subjects_included": int(subj_f55["study_uid"].nunique()),
            "f55_videos_shorter_than_5_5s": int((sc_df["resampled_frames"] < 69).sum()),
        },
        "models": {},
    }

    def run_suite(tag: str, subj_df: pd.DataFrame, include_gei: bool = False):
        m_df = d_meta[["study_uid", "group", "y_dip"] + COV_QC_SET].merge(subj_df, on="study_uid", how="inner")
        m_df = m_df.sort_values("study_uid").reset_index(drop=True)
        n_pat = int((m_df["y_dip"] == 1).sum())
        n_ctrl = int((m_df["y_dip"] == 0).sum())
        print(f"--- Suite {tag}: n={len(m_df)} (DIP={n_pat}, Ctrl={n_ctrl}) ---")

        specs = [
            (f"{tag}_skeleton_rf_loso", "rf", False, False, None),
            (f"{tag}_skeleton_logreg_loso", "logreg", False, False, None),
            (f"{tag}_skeleton_resid_agesex_rf_loso", "rf", False, False, COV_AGE_SEX),
            (f"{tag}_skeleton_resid_agesex_logreg_loso", "logreg", False, False, COV_AGE_SEX),
            (f"{tag}_skeleton_resid_qcset_rf_loso", "rf", False, False, COV_QC_SET),
            (f"{tag}_skeleton_resid_qcset_logreg_loso", "logreg", False, False, COV_QC_SET),
        ]
        if include_gei:
            specs.extend([
                (f"{tag}_fusion_gei_rf_loso", "rf", True, True, None),
                (f"{tag}_fusion_gei_resid_qcset_rf_loso", "rf", True, True, COV_QC_SET),
            ])

        for nm, mtype, use_pca, dual_pca, resid in specs:
            _, met = p02.run_nested_cv(
                nm, m_df, "y_dip", all_std_cols, pv_orig, gei,
                model_type=mtype, use_gei_pca=use_pca, include_dual_pca=dual_pca,
                resid_cols=resid, cv_mode="loso",
            )
            met["n_total"] = int(len(m_df))
            met["n_dip"] = n_pat
            met["n_ctrl"] = n_ctrl
            results["models"][nm] = met
            print(f"  {nm}: AUROC={met['auroc']:.3f} [{met['auroc_ci_lo']:.3f}, {met['auroc_ci_hi']:.3f}] "
                  f"Sens={met['sens']:.3f} Spec={met['spec']:.3f} Brier={met['brier_cal']:.3f}")

    run_suite("std_stride4", subj_s4, include_gei=True)
    run_suite("std_fixed55s", subj_f55, include_gei=False)
    run_suite("std_stride6", subj_s6, include_gei=False)

    # Save subject-level standardized feature table (N=4) for downstream checks
    subj_s4.to_csv(TAB / "01_std_stride4_subject_features_deid.csv", index=False)
    (TAB / "01_standardized_recording_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=float)
    )

    # Flat summary CSV
    flat = []
    for nm, met in results["models"].items():
        flat.append({
            "model": nm,
            "n_total": met["n_total"],
            "n_dip": met["n_dip"],
            "n_ctrl": met["n_ctrl"],
            "auroc": met["auroc"],
            "ci_lo": met["auroc_ci_lo"],
            "ci_hi": met["auroc_ci_hi"],
            "sensitivity": met["sens"],
            "specificity": met["spec"],
            "balanced_acc": met.get("bal_acc", met.get("balanced_accuracy", float("nan"))),
            "brier": met["brier_cal"],
        })
    pd.DataFrame(flat).to_csv(TAB / "01_standardized_recording_summary.csv", index=False)
    print(f"DONE Analysis 1 in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
