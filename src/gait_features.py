#!/usr/bin/env python3
"""Derive interpretable gait features from MediaPipe pose sequences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt

# MediaPipe indices
L_SHO, R_SHO = 11, 12
L_ELB, R_ELB = 13, 14
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24
L_KNE, R_KNE = 25, 26
L_ANK, R_ANK = 27, 28
L_HEL, R_HEL = 29, 30
NOSE = 0


def _safe_filt(x, fs, cutoff=3.0, order=2):
    x = np.asarray(x, dtype=float)
    if len(x) < 12 or fs <= 0:
        return x
    try:
        b, a = butter(order, min(cutoff, fs / 2.2) / (fs / 2.0), btype="low")
        return filtfilt(b, a, np.nan_to_num(x, nan=np.nanmean(x) if np.isfinite(np.nanmean(x)) else 0.0))
    except Exception:
        return np.nan_to_num(x, nan=0.0)


def _nanmean(a):
    a = np.asarray(a, dtype=float)
    return float(np.nanmean(a)) if np.isfinite(np.nanmean(a)) else np.nan


def _rom(y):
    y = np.asarray(y, dtype=float)
    if np.sum(np.isfinite(y)) < 5:
        return np.nan
    return float(np.nanpercentile(y, 90) - np.nanpercentile(y, 10))


def _cadence_from_ankles(ly, ry, fs):
    """Cadence proxy (steps/min) from vertical ankle oscillation peaks."""
    if fs <= 0 or len(ly) < 10:
        return np.nan, np.nan, np.nan
    ly_f = _safe_filt(ly, fs)
    ry_f = _safe_filt(ry, fs)
    # peaks in -y if y increases downward (image coords) -> foot swing extrema
    # use both ankles; min distance ~0.25s
    dist = max(1, int(0.25 * fs))
    peaks_l, _ = find_peaks(-ly_f, distance=dist, prominence=0.002)
    peaks_r, _ = find_peaks(-ry_f, distance=dist, prominence=0.002)
    n_steps = len(peaks_l) + len(peaks_r)
    dur = len(ly) / fs
    cadence = (n_steps / dur) * 60.0 if dur > 0 else np.nan
    # step time asymmetry
    def intervals(peaks):
        if len(peaks) < 2:
            return np.array([])
        return np.diff(peaks) / fs
    il, ir = intervals(peaks_l), intervals(peaks_r)
    mean_l = float(np.mean(il)) if len(il) else np.nan
    mean_r = float(np.mean(ir)) if len(ir) else np.nan
    if np.isfinite(mean_l) and np.isfinite(mean_r) and (mean_l + mean_r) > 0:
        asym = abs(mean_l - mean_r) / (0.5 * (mean_l + mean_r))
    else:
        asym = np.nan
    return cadence, asym, float(n_steps)


def _arm_swing(lw_x, rw_x, ls_x, rs_x):
    # wrist excursion relative to ipsilateral shoulder
    l = _rom(lw_x - ls_x)
    r = _rom(rw_x - rs_x)
    if np.isfinite(l) and np.isfinite(r) and (l + r) > 0:
        asym = abs(l - r) / (0.5 * (l + r))
    else:
        asym = np.nan
    return _nanmean([l, r]), asym, l, r


def _smoothness(sig):
    sig = np.asarray(sig, dtype=float)
    sig = sig[np.isfinite(sig)]
    if len(sig) < 5:
        return np.nan
    d2 = np.diff(sig, n=2)
    return float(-np.log(np.mean(d2 ** 2) + 1e-12))


def features_from_pose(arr: np.ndarray, fps: float) -> dict:
    """arr: (T, 33, 4) x,y,z,vis"""
    T = arr.shape[0]
    fs = fps / 1.0  # already accounted for stride externally via effective fps
    vis = arr[:, :, 3]
    xy = arr[:, :, :2]

    def traj(idx, coord):
        return arr[:, idx, coord]

    # torso scale for normalization
    mid_sho = 0.5 * (xy[:, L_SHO] + xy[:, R_SHO])
    mid_hip = 0.5 * (xy[:, L_HIP] + xy[:, R_HIP])
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    torso_med = float(np.nanmedian(torso[np.isfinite(torso)])) if np.any(np.isfinite(torso)) else 1.0
    torso_med = torso_med if torso_med > 1e-3 else 1.0

    cadence, step_asym, n_steps = _cadence_from_ankles(traj(L_ANK, 1), traj(R_ANK, 1), fs)
    arm_mean, arm_asym, arm_l, arm_r = _arm_swing(traj(L_WRI, 0), traj(R_WRI, 0), traj(L_SHO, 0), traj(R_SHO, 0))

    # step width proxy: ankle x distance / torso
    step_width = _nanmean(np.abs(traj(L_ANK, 0) - traj(R_ANK, 0)) / torso_med)
    # hip sway
    hip_sway = _rom(0.5 * (traj(L_HIP, 0) + traj(R_HIP, 0))) / torso_med
    # knee ROM
    knee_l = _rom(traj(L_KNE, 1)) / torso_med
    knee_r = _rom(traj(R_KNE, 1)) / torso_med
    knee_asym = abs(knee_l - knee_r) / (0.5 * (knee_l + knee_r) + 1e-6) if np.isfinite(knee_l) and np.isfinite(knee_r) else np.nan
    # ankle vertical ROM
    ank_rom = _nanmean([_rom(traj(L_ANK, 1)), _rom(traj(R_ANK, 1))]) / torso_med
    # trunk lean variability (shoulder-hip angle in image)
    lean = mid_sho[:, 0] - mid_hip[:, 0]
    trunk_var = float(np.nanstd(lean / torso_med)) if np.any(np.isfinite(lean)) else np.nan
    # smoothness of mid-hip path
    mid_hip_y = 0.5 * (traj(L_HIP, 1) + traj(R_HIP, 1))
    smooth = _smoothness(mid_hip_y)
    # mean visibility of key joints
    key = [L_ANK, R_ANK, L_WRI, R_WRI, L_HIP, R_HIP, L_SHO, R_SHO]
    mean_vis = float(np.nanmean(vis[:, key]))

    return {
        "n_frames": T,
        "fps_eff": fs,
        "cadence_spm": cadence,
        "step_time_asym": step_asym,
        "n_steps_proxy": n_steps,
        "arm_swing_rom": arm_mean / torso_med if np.isfinite(arm_mean) else np.nan,
        "arm_swing_asym": arm_asym,
        "arm_swing_l": arm_l / torso_med if np.isfinite(arm_l) else np.nan,
        "arm_swing_r": arm_r / torso_med if np.isfinite(arm_r) else np.nan,
        "step_width_norm": step_width,
        "hip_sway_norm": hip_sway,
        "knee_rom_l": knee_l,
        "knee_rom_r": knee_r,
        "knee_asym": knee_asym,
        "ankle_vert_rom": ank_rom,
        "trunk_var": trunk_var,
        "path_smoothness": smooth,
        "mean_key_visibility": mean_vis,
        "torso_med": torso_med,
    }


FEATURE_COLS = [
    "cadence_spm", "step_time_asym", "arm_swing_rom", "arm_swing_asym",
    "step_width_norm", "hip_sway_norm", "knee_rom_l", "knee_rom_r", "knee_asym",
    "ankle_vert_rom", "trunk_var", "path_smoothness", "mean_key_visibility",
]


def aggregate_subject(rows: list[dict]) -> dict:
    """Mean features across videos for a subject."""
    df = pd.DataFrame(rows)
    out = {c: float(df[c].mean(skipna=True)) for c in FEATURE_COLS if c in df}
    out["n_videos"] = len(df)
    out["n_frames_total"] = int(df["n_frames"].sum()) if "n_frames" in df else 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", type=Path, default=Path("data/pose"))
    ap.add_argument("--qc", type=Path, default=Path("data/pose/pose_qc.json"))
    ap.add_argument("--out", type=Path, default=Path("data/features/gait_features.csv"))
    args = ap.parse_args()

    qcs = json.loads(args.qc.read_text())
    video_rows = []
    for q in qcs:
        if not q.get("ok"):
            continue
        npy = Path(q["npy"])
        if not npy.exists():
            continue
        arr = np.load(npy)
        # effective fps after stride
        fps = float(q.get("fps") or 30.0)
        stride = int(q.get("stride") or 1)
        fps_eff = fps / max(stride, 1)
        feats = features_from_pose(arr, fps_eff)
        feats.update({
            "group": q["group"],
            "subject_id": q["subject_id"],
            "video_key": q["video_key"],
            "pose_id": q.get("pose_id"),
            "detection_rate": q.get("detection_rate"),
        })
        video_rows.append(feats)

    vdf = pd.DataFrame(video_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vdf.to_csv(args.out.with_name("gait_features_per_video.csv"), index=False)

    subj_rows = []
    for (group, sid), g in vdf.groupby(["group", "subject_id"]):
        agg = aggregate_subject(g.to_dict("records"))
        agg["group"] = group
        agg["subject_id"] = int(sid)
        agg["video_key"] = g["video_key"].iloc[0]
        subj_rows.append(agg)
    sdf = pd.DataFrame(subj_rows)
    sdf.to_csv(args.out, index=False)
    print(f"videos={len(vdf)} subjects={len(sdf)} -> {args.out}")


if __name__ == "__main__":
    main()
