#!/usr/bin/env python3
"""Interpretable gait features from OpenPose BODY_25-compatible sequences (ViTPose).

Uses same feature definitions as MediaPipe path; joint indices are BODY_25.
Not a MediaPipe→BODY_25 topology proxy — keypoints come from ViTPose COCO+feet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gait_features import (
    FEATURE_COLS,
    _arm_swing,
    _cadence_from_ankles,
    _nanmean,
    _rom,
    _smoothness,
    aggregate_subject,
)

# OpenPose BODY_25
NOSE, NECK = 0, 1
R_SHO, R_ELB, R_WRI = 2, 3, 4
L_SHO, L_ELB, L_WRI = 5, 6, 7
MID_HIP = 8
R_HIP, R_KNE, R_ANK = 9, 10, 11
L_HIP, L_KNE, L_ANK = 12, 13, 14


def features_from_body25(arr: np.ndarray, fps: float) -> dict:
    """arr: (T, 25, 3) x,y,score in normalized coords."""
    T = arr.shape[0]
    fs = fps
    sc = arr[:, :, 2]
    xy = arr[:, :, :2]

    def traj(idx, coord):
        return arr[:, idx, coord]

    mid_sho = 0.5 * (xy[:, L_SHO] + xy[:, R_SHO])
    mid_hip = xy[:, MID_HIP]
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    torso_med = float(np.nanmedian(torso[np.isfinite(torso)])) if np.any(np.isfinite(torso)) else 1.0
    torso_med = torso_med if torso_med > 1e-3 else 1.0

    cadence, step_asym, n_steps = _cadence_from_ankles(traj(L_ANK, 1), traj(R_ANK, 1), fs)
    arm_mean, arm_asym, arm_l, arm_r = _arm_swing(
        traj(L_WRI, 0), traj(R_WRI, 0), traj(L_SHO, 0), traj(R_SHO, 0)
    )
    step_width = _nanmean(np.abs(traj(L_ANK, 0) - traj(R_ANK, 0)) / torso_med)
    hip_sway = _rom(mid_hip[:, 0]) / torso_med
    knee_l = _rom(traj(L_KNE, 1)) / torso_med
    knee_r = _rom(traj(R_KNE, 1)) / torso_med
    knee_asym = (
        abs(knee_l - knee_r) / (0.5 * (knee_l + knee_r) + 1e-6)
        if np.isfinite(knee_l) and np.isfinite(knee_r) else np.nan
    )
    ank_rom = _nanmean([_rom(traj(L_ANK, 1)), _rom(traj(R_ANK, 1))]) / torso_med
    lean = mid_sho[:, 0] - mid_hip[:, 0]
    trunk_var = float(np.nanstd(lean / torso_med)) if np.any(np.isfinite(lean)) else np.nan
    smooth = _smoothness(mid_hip[:, 1])
    key = [L_ANK, R_ANK, L_WRI, R_WRI, L_HIP, R_HIP, L_SHO, R_SHO]
    mean_vis = float(np.nanmean(sc[:, key]))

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc", type=Path, default=Path("data/pose_openpose/pose_qc.json"))
    ap.add_argument("--clinical", type=Path, default=Path("data/features/features_with_clinical_full.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/features/features_openpose_body25.csv"))
    args = ap.parse_args()

    qcs = json.loads(args.qc.read_text())
    clin = pd.read_csv(args.clinical)
    video_rows = []
    for q in qcs:
        if not q.get("ok"):
            continue
        npy = Path(q["npy"])
        if not npy.exists():
            continue
        arr = np.load(npy)
        fps = float(q.get("fps") or 30.0)
        stride = int(q.get("stride") or 1)
        fps_eff = fps / max(stride, 1)
        feats = features_from_body25(arr, fps_eff)
        feats.update({
            "group": q["group"],
            "subject_id": int(q["subject_id"]),
            "video_key": q.get("video_key"),
            "pose_id": q.get("pose_id"),
            "detection_rate": q.get("detection_rate"),
            "pose_backend": "openpose_body25_vitpose",
        })
        video_rows.append(feats)

    vdf = pd.DataFrame(video_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vdf.to_csv(args.out.with_name("gait_features_openpose_per_video.csv"), index=False)

    subj_rows = []
    for (group, sid), g in vdf.groupby(["group", "subject_id"]):
        agg = aggregate_subject(g.to_dict("records"))
        agg["group"] = group
        agg["subject_id"] = int(sid)
        agg["video_key"] = g["video_key"].iloc[0]
        agg["pose_backend"] = "openpose_body25_vitpose"
        subj_rows.append(agg)
    sdf = pd.DataFrame(subj_rows)

    # merge clinical columns from MediaPipe clinical table
    keep = [c for c in clin.columns if c not in FEATURE_COLS and c not in (
        "n_videos", "n_frames_total", "video_key", "pose_backend"
    )]
    # drop gait feature cols from clin if present to avoid suffix collision
    clin_slim = clin[[c for c in clin.columns if c not in FEATURE_COLS or c in ("group", "subject_id")]].copy()
    # actually clin has both features and clinical — take clinical-only
    from gait_features import FEATURE_COLS as FC
    clin_cols = [c for c in clin.columns if c not in FC and c not in (
        "n_videos", "n_frames_total", "n_frames", "fps_eff", "torso_med",
        "arm_swing_l", "arm_swing_r", "knee_rom_l", "knee_rom_r", "n_steps_proxy",
    )]
    # ensure group, subject_id included
    for c in ("group", "subject_id"):
        if c not in clin_cols:
            clin_cols.insert(0, c)
    merged = sdf.merge(clin[clin_cols].drop_duplicates(["group", "subject_id"]),
                       on=["group", "subject_id"], how="inner", suffixes=("", "_clin"))
    merged.to_csv(args.out, index=False)
    print(f"videos={len(vdf)} subjects={len(sdf)} merged={len(merged)} -> {args.out}")


if __name__ == "__main__":
    main()
