#!/usr/bin/env python3
"""V5 enhanced en-bloc turn features from pose_turns windows + turn meta.

Reads data/pose_turns/*_turn.npy and turn_features_per_video.csv (t0/t1/fs).
Additive to V4 turn_*; uses enbloc_ prefix.

Never OnePose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from turn_detect import L_ANK, L_HIP, L_SHO, R_ANK, R_HIP, R_SHO, fill_nan_1d, smooth

EPS = 1e-8

ENBLOC_FEATURE_COLS = [
    "enbloc_steps_proxy",
    "enbloc_path_efficiency",
    "enbloc_curvature_p90",
    "enbloc_yaw_range",
    "enbloc_peak_yaw_rate",
    "enbloc_trunk_yaw_coupling",
    "enbloc_duration_s",
]


def _path_metrics(mh: np.ndarray) -> tuple[float, float, float]:
    """Return path_length, net_displacement, curvature_p90 for mid-hip (T,2)."""
    if len(mh) < 3:
        return float("nan"), float("nan"), float("nan")
    d = np.diff(mh, axis=0)
    seglen = np.linalg.norm(d, axis=1)
    path_len = float(np.sum(seglen))
    net = float(np.linalg.norm(mh[-1] - mh[0]))
    if len(d) > 2:
        v1, v2 = d[:-1], d[1:]
        cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + EPS
        curv = cross / denom
        curv_p90 = float(np.percentile(curv, 90))
    else:
        curv_p90 = float("nan")
    return path_len, net, curv_p90


def enbloc_from_window(arr: np.ndarray, fs: float) -> dict:
    """Compute en-bloc proxies on a turn window array (T,33,4)."""
    out = {c: float("nan") for c in ENBLOC_FEATURE_COLS}
    T = int(arr.shape[0])
    if T < 8 or fs <= 0:
        out["enbloc_duration_s"] = float(T / max(fs, 1e-6)) if fs > 0 else float("nan")
        return out

    dur = T / fs
    out["enbloc_duration_s"] = float(dur)

    # Mid-hip path
    mh = 0.5 * (arr[:, L_HIP, :2] + arr[:, R_HIP, :2])
    for c in range(2):
        mh[:, c] = fill_nan_1d(mh[:, c])
    k = max(3, int(0.25 * fs))
    mh[:, 0] = smooth(mh[:, 0], k)
    mh[:, 1] = smooth(mh[:, 1], k)

    path_len, net, curv_p90 = _path_metrics(mh)
    out["enbloc_curvature_p90"] = curv_p90
    if np.isfinite(path_len) and path_len > EPS:
        out["enbloc_path_efficiency"] = float(net / (path_len + EPS))
    else:
        out["enbloc_path_efficiency"] = float("nan")

    # Steps proxy: ankle vertical peaks in window
    ly = fill_nan_1d(arr[:, L_ANK, 1])
    ry = fill_nan_1d(arr[:, R_ANK, 1])
    dist = max(1, int(0.25 * fs))
    pl, _ = find_peaks(-smooth(ly, min(5, max(3, T // 8))), distance=dist, prominence=0.002)
    pr, _ = find_peaks(-smooth(ry, min(5, max(3, T // 8))), distance=dist, prominence=0.002)
    out["enbloc_steps_proxy"] = float(len(pl) + len(pr))

    # Path heading yaw range / peak rate (speed-gated lightly)
    vel = np.diff(mh, axis=0)
    if len(vel) >= 2:
        spd = np.linalg.norm(vel, axis=1)
        spd_thr = max(float(np.percentile(spd, 25)) * 0.4, 1e-5)
        yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
        for i in range(len(yaw)):
            if spd[i] < spd_thr:
                yaw[i] = yaw[i - 1] if i else yaw[i]
        yaw = smooth(yaw, k)
        out["enbloc_yaw_range"] = float(np.ptp(yaw))
        yaw_rate = np.diff(yaw) * fs
        out["enbloc_peak_yaw_rate"] = float(np.percentile(np.abs(yaw_rate), 95)) if len(yaw_rate) else float("nan")
    else:
        out["enbloc_yaw_range"] = float("nan")
        out["enbloc_peak_yaw_rate"] = float("nan")

    # Trunk yaw coupling: pelvis vs shoulder line yaw
    pel = np.arctan2(arr[:, L_HIP, 1] - arr[:, R_HIP, 1], arr[:, L_HIP, 0] - arr[:, R_HIP, 0])
    sho = np.arctan2(arr[:, L_SHO, 1] - arr[:, R_SHO, 1], arr[:, L_SHO, 0] - arr[:, R_SHO, 0])
    pel = smooth(np.unwrap(fill_nan_1d(pel)), k)
    sho = smooth(np.unwrap(fill_nan_1d(sho)), k)
    pel_r = float(np.ptp(pel))
    sho_r = float(np.ptp(sho))
    # Prefer abs corr when variance sufficient; else range ratio
    if np.std(pel) > 1e-4 and np.std(sho) > 1e-4 and len(pel) >= 8:
        corr = float(np.corrcoef(pel, sho)[0, 1])
        if np.isfinite(corr):
            out["enbloc_trunk_yaw_coupling"] = abs(corr)
        else:
            out["enbloc_trunk_yaw_coupling"] = float("nan")
    elif (pel_r + sho_r) > EPS:
        # range ratio closer to 1 → more coupled en-bloc; map to [0,1]-ish via min/max
        out["enbloc_trunk_yaw_coupling"] = float(min(pel_r, sho_r) / (max(pel_r, sho_r) + EPS))
    else:
        out["enbloc_trunk_yaw_coupling"] = float("nan")

    return out


def aggregate_subject(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {}
    for c in ENBLOC_FEATURE_COLS:
        if c in df.columns:
            out[c] = float(df[c].mean(skipna=True))
    out["n_enbloc_videos"] = int(len(df))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turn-per-video", type=Path, default=Path("data/features/turn_features_per_video.csv"))
    ap.add_argument("--turn-dir", type=Path, default=Path("data/pose_turns"))
    ap.add_argument("--out", type=Path, default=Path("data/features/enbloc_features.csv"))
    args = ap.parse_args()

    tpv = pd.read_csv(args.turn_per_video)
    video_rows = []
    n_miss_npy = 0
    for _, row in tpv.iterrows():
        turn_npy = row.get("turn_npy")
        if pd.isna(turn_npy) or not Path(str(turn_npy)).exists():
            # fallback by pose_id
            pose_id = row.get("pose_id")
            cand = args.turn_dir / f"{pose_id}_turn.npy"
            if cand.exists():
                turn_npy = cand
            else:
                n_miss_npy += 1
                continue
        arr = np.load(str(turn_npy))
        fs = float(row.get("fps_eff") or 15.0)
        if not np.isfinite(fs) or fs <= 0:
            # recover from duration / n_frames
            nfr = float(row.get("turn_n_frames") or arr.shape[0])
            dur = float(row.get("turn_duration_s") or np.nan)
            fs = (nfr / dur) if (np.isfinite(dur) and dur > 0) else 15.0
        feats = enbloc_from_window(arr, fs)
        # Prefer duration from existing turn row if present
        if np.isfinite(row.get("turn_duration_s", np.nan)):
            feats["enbloc_duration_s"] = float(row["turn_duration_s"])
        feats.update({
            "group": row["group"],
            "subject_id": int(row["subject_id"]),
            "video_key": row["video_key"],
            "pose_id": row.get("pose_id"),
            "fps_eff": fs,
            "turn_npy": str(turn_npy),
        })
        video_rows.append(feats)

    vdf = pd.DataFrame(video_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    per_video = args.out.with_name("enbloc_features_per_video.csv")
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

    miss = {c: float(vdf[c].isna().mean()) for c in ENBLOC_FEATURE_COLS if c in vdf.columns}
    print(f"enbloc videos={len(vdf)} subjects={len(sdf)} miss_npy={n_miss_npy}")
    print(f"missingness (video): {miss}")
    print(f"wrote {per_video} and {args.out}")


if __name__ == "__main__":
    main()
