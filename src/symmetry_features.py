#!/usr/bin/env python3
"""V5 laterality / symmetry features from MediaPipe pose (patient vs HC cue).

Per video (OK poses in pose_qc.json):
  sym_* = 1 - |L-R|/(L+R+eps)   (1 = perfectly symmetric)
  lat_* = (L-R)/(L+R+eps)       (signed laterality)
  sym_composite / lat_composite_abs summaries

Never OnePose. Reuses gait_features helpers where possible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from gait_features import (
    L_ANK,
    L_HIP,
    L_KNE,
    L_SHO,
    L_WRI,
    R_ANK,
    R_HIP,
    R_KNE,
    R_SHO,
    R_WRI,
    _rom,
    _safe_filt,
)

EPS = 1e-8
VIS_MIN = 0.3

SYM_FEATURE_COLS = [
    "sym_arm_swing",
    "lat_arm_swing",
    "sym_knee_rom",
    "lat_knee_rom",
    "sym_ankle_vert",
    "lat_ankle_vert",
    "sym_step_time",
    "lat_step_time",
    "sym_composite",
    "lat_composite_abs",
]


def _sym_lat(l: float, r: float) -> tuple[float, float]:
    if not (np.isfinite(l) and np.isfinite(r)):
        return float("nan"), float("nan")
    denom = abs(l) + abs(r) + EPS
    sym = 1.0 - abs(l - r) / denom
    lat = (l - r) / denom
    return float(sym), float(lat)


def _bilateral_ok(vis: np.ndarray, li: int, ri: int, thr: float = VIS_MIN) -> bool:
    """Require reasonable mean visibility on both sides."""
    if vis.ndim != 2:
        return False
    ml = float(np.nanmean(vis[:, li]))
    mr = float(np.nanmean(vis[:, ri]))
    return ml >= thr and mr >= thr


def _step_intervals(ly: np.ndarray, ry: np.ndarray, fs: float) -> tuple[float, float]:
    """Mean step intervals (s) for L and R ankles from vertical peaks."""
    if fs <= 0 or len(ly) < 10:
        return float("nan"), float("nan")
    ly_f = _safe_filt(ly, fs)
    ry_f = _safe_filt(ry, fs)
    dist = max(1, int(0.25 * fs))
    pl, _ = find_peaks(-ly_f, distance=dist, prominence=0.002)
    pr, _ = find_peaks(-ry_f, distance=dist, prominence=0.002)

    def mean_iv(peaks):
        if len(peaks) < 2:
            return float("nan")
        return float(np.mean(np.diff(peaks) / fs))

    return mean_iv(pl), mean_iv(pr)


def symmetry_from_pose(arr: np.ndarray, fs: float) -> dict:
    """arr: (T, 33, 4) x,y,z,vis — return sym/lat features for one video."""
    T = arr.shape[0]
    out = {c: float("nan") for c in SYM_FEATURE_COLS}
    out["n_frames"] = int(T)
    out["fps_eff"] = float(fs)
    if T < 12 or arr.shape[1] < 33:
        return out

    vis = arr[:, :, 3]
    xy = arr[:, :, :2]

    def traj(idx, coord):
        return arr[:, idx, coord]

    mid_sho = 0.5 * (xy[:, L_SHO] + xy[:, R_SHO])
    mid_hip = 0.5 * (xy[:, L_HIP] + xy[:, R_HIP])
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    torso_med = float(np.nanmedian(torso[np.isfinite(torso)])) if np.any(np.isfinite(torso)) else 1.0
    torso_med = torso_med if torso_med > 1e-3 else 1.0

    # Arm swing ROM (wrist x relative to ipsilateral shoulder), normalized
    if _bilateral_ok(vis, L_WRI, R_WRI) and _bilateral_ok(vis, L_SHO, R_SHO):
        arm_l = _rom(traj(L_WRI, 0) - traj(L_SHO, 0)) / torso_med
        arm_r = _rom(traj(R_WRI, 0) - traj(R_SHO, 0)) / torso_med
        out["sym_arm_swing"], out["lat_arm_swing"] = _sym_lat(arm_l, arm_r)
    else:
        arm_l = arm_r = float("nan")

    # Knee vertical ROM
    if _bilateral_ok(vis, L_KNE, R_KNE):
        knee_l = _rom(traj(L_KNE, 1)) / torso_med
        knee_r = _rom(traj(R_KNE, 1)) / torso_med
        out["sym_knee_rom"], out["lat_knee_rom"] = _sym_lat(knee_l, knee_r)
    else:
        knee_l = knee_r = float("nan")

    # Ankle vertical ROM
    if _bilateral_ok(vis, L_ANK, R_ANK):
        ank_l = _rom(traj(L_ANK, 1)) / torso_med
        ank_r = _rom(traj(R_ANK, 1)) / torso_med
        out["sym_ankle_vert"], out["lat_ankle_vert"] = _sym_lat(ank_l, ank_r)
        mean_l, mean_r = _step_intervals(traj(L_ANK, 1), traj(R_ANK, 1), fs)
        out["sym_step_time"], out["lat_step_time"] = _sym_lat(mean_l, mean_r)
    else:
        ank_l = ank_r = float("nan")

    sym_vals = [out[k] for k in (
        "sym_arm_swing", "sym_knee_rom", "sym_ankle_vert", "sym_step_time"
    )]
    lat_vals = [out[k] for k in (
        "lat_arm_swing", "lat_knee_rom", "lat_ankle_vert", "lat_step_time"
    )]
    out["sym_composite"] = float(np.nanmean(sym_vals)) if np.any(np.isfinite(sym_vals)) else float("nan")
    abs_lat = [abs(v) for v in lat_vals if np.isfinite(v)]
    out["lat_composite_abs"] = float(np.mean(abs_lat)) if abs_lat else float("nan")
    out["arm_rom_l"] = float(arm_l) if np.isfinite(arm_l) else float("nan")
    out["arm_rom_r"] = float(arm_r) if np.isfinite(arm_r) else float("nan")
    return out


def aggregate_subject(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {}
    for c in SYM_FEATURE_COLS:
        if c in df.columns:
            out[c] = float(df[c].mean(skipna=True))
    out["n_sym_videos"] = int(len(df))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc", type=Path, default=Path("data/pose_full/pose_qc.json"))
    ap.add_argument("--out", type=Path, default=Path("data/features/symmetry_features.csv"))
    args = ap.parse_args()

    qcs = json.loads(args.qc.read_text())
    video_rows = []
    n_ok = n_skip = 0
    for q in qcs:
        if not q.get("ok"):
            n_skip += 1
            continue
        npy = Path(q["npy"])
        if not npy.exists():
            n_skip += 1
            continue
        arr = np.load(npy)
        fps = float(q.get("fps") or 30.0)
        stride = int(q.get("stride") or 1)
        fs = fps / max(stride, 1)
        feats = symmetry_from_pose(arr, fs)
        feats.update({
            "group": q["group"],
            "subject_id": int(q["subject_id"]),
            "video_key": q["video_key"],
            "pose_id": q.get("pose_id"),
            "detection_rate": q.get("detection_rate"),
            "mean_visibility": q.get("mean_visibility"),
        })
        video_rows.append(feats)
        n_ok += 1

    vdf = pd.DataFrame(video_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    per_video = args.out.with_name("symmetry_features_per_video.csv")
    vdf.to_csv(per_video, index=False)

    subj_rows = []
    for (group, sid), g in vdf.groupby(["group", "subject_id"]):
        agg = aggregate_subject(g.to_dict("records"))
        agg["group"] = group
        agg["subject_id"] = int(sid)
        agg["video_key"] = g["video_key"].iloc[0]
        subj_rows.append(agg)
    sdf = pd.DataFrame(subj_rows)
    sdf.to_csv(args.out, index=False)

    miss = {c: float(vdf[c].isna().mean()) for c in SYM_FEATURE_COLS if c in vdf.columns}
    print(f"symmetry videos={len(vdf)} subjects={len(sdf)} ok={n_ok} skip={n_skip}")
    print(f"missingness (video): {miss}")
    print(f"wrote {per_video} and {args.out}")


if __name__ == "__main__":
    main()
