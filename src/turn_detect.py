#!/usr/bin/env python3
"""Detect direction-change / turn windows from MediaPipe pose sequences.

Method (documented for RESULTS_V4):
  1. Mid-hip path after visibility-aware 1-D interpolation + short box smooth.
  2. Primary walk axis = argmax of path range (usually image-x).
  3. Turn / direction-change cues (combined):
     a) Out-and-back return_frac on primary axis (travel to far point, then return).
     b) Sustained primary-axis velocity sign reversal (>=0.4 s each side).
     c) Speed-gated path heading yaw: unwrap(atan2(vy,vx)), ignore low-speed frames,
        sliding-window net |Δyaw| (~1.2 s).
     d) Pelvis / shoulder line yaw range (secondary; noisy on 2D).
     e) Discrete path curvature (top-decile).
  4. Every video contributes its *best* direction-change window even if weak;
     "strong_turn" flag uses return_frac / flips / peak net yaw thresholds.
  5. Turn-window kinematics: duration, peak yaw rate, curvature, step-time asym,
     arm-swing ROM/asym during the window.

Never uses OnePose. MediaPipe (T,33,4) only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

# MediaPipe
L_SHO, R_SHO = 11, 12
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24
L_ANK, R_ANK = 27, 28


def fill_nan_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    n = np.isnan(x)
    if n.all():
        return np.zeros_like(x)
    if (~n).sum() == 1:
        x[n] = x[~n][0]
        return x
    x[n] = np.interp(np.where(n)[0], np.where(~n)[0], x[~n])
    return x


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < k or k < 2:
        return x
    w = np.ones(k) / k
    return np.convolve(x, w, mode="same")


def _rom(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 5:
        return float("nan")
    return float(np.percentile(y, 90) - np.percentile(y, 10))


def detect_turn_window(arr: np.ndarray, fs: float) -> dict:
    """Return turn window indices + cues for one (T,33,4) pose array."""
    T = int(arr.shape[0])
    if T < 16:
        return {
            "t0": 0, "t1": T, "T": T, "strong_turn": False,
            "peak_yaw": 0.0, "peak_yaw_rate": 0.0, "return_frac": 0.0,
            "travel": 0.0, "n_flips": 0, "pel_yaw_range": 0.0,
            "sho_yaw_range": 0.0, "peak_curv": 0.0, "primary_axis": 0,
            "turn_score": 0.0, "method_note": "too_short",
        }

    mh = 0.5 * (arr[:, L_HIP, :2] + arr[:, R_HIP, :2])
    for c in range(2):
        mh[:, c] = fill_nan_1d(mh[:, c])
    k = max(5, int(0.35 * fs))
    mh[:, 0] = smooth(mh[:, 0], k)
    mh[:, 1] = smooth(mh[:, 1], k)

    pel = np.arctan2(arr[:, L_HIP, 1] - arr[:, R_HIP, 1], arr[:, L_HIP, 0] - arr[:, R_HIP, 0])
    sho = np.arctan2(arr[:, L_SHO, 1] - arr[:, R_SHO, 1], arr[:, L_SHO, 0] - arr[:, R_SHO, 0])
    pel = smooth(np.unwrap(fill_nan_1d(pel)), k)
    sho = smooth(np.unwrap(fill_nan_1d(sho)), k)

    vel = np.diff(mh, axis=0)
    spd = np.linalg.norm(vel, axis=1)
    spd_thr = max(float(np.percentile(spd, 30)) * 0.5, 1e-4)

    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    for i in range(len(yaw)):
        if spd[i] < spd_thr:
            yaw[i] = yaw[i - 1] if i else yaw[i]
    yaw = smooth(yaw, k)
    dyaw = np.diff(yaw)
    win = max(10, int(1.2 * fs))
    signed_cum = np.convolve(dyaw, np.ones(win), mode="same") if len(dyaw) else np.array([0.0])
    peak_yaw = float(np.max(np.abs(signed_cum))) if len(signed_cum) else 0.0
    # yaw rate (rad/s)
    yaw_rate = dyaw * fs if len(dyaw) else np.array([0.0])
    peak_yaw_rate = float(np.percentile(np.abs(yaw_rate), 95)) if len(yaw_rate) else 0.0

    ptp = np.ptp(mh, axis=0)
    primary = int(0 if ptp[0] >= ptp[1] else 1)
    v_pri = smooth(vel[:, primary], max(7, int(0.5 * fs)))
    pos = mh[:, primary]
    i_far = int(np.argmax(np.abs(pos - pos[0])))
    travel = float(abs(pos[i_far] - pos[0]))
    ret = float(abs(pos[-1] - pos[i_far]))
    return_frac = ret / (travel + 1e-8)

    # sustained velocity sign flips
    sgn = np.sign(v_pri).astype(float)
    sgn[sgn == 0] = np.nan
    for i in range(1, len(sgn)):
        if np.isnan(sgn[i]):
            sgn[i] = sgn[i - 1]
    if np.isnan(sgn[0]):
        sgn[0] = 1.0
    flips: list[int] = []
    min_seg = max(4, int(0.4 * fs))
    i = 0
    while i < len(sgn) - 1:
        j = i + 1
        while j < len(sgn) and sgn[j] == sgn[i]:
            j += 1
        if j - i >= min_seg and j < len(sgn):
            k2 = j
            while k2 < len(sgn) and sgn[k2] == sgn[j]:
                k2 += 1
            if k2 - j >= min_seg:
                flips.append(int(j))
        i = j if j > i else i + 1

    if len(vel) > 2:
        v1, v2 = vel[:-1], vel[1:]
        cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8
        curv = cross / denom
        peak_curv = float(np.percentile(curv, 90))
    else:
        peak_curv = 0.0

    pel_range = float(np.ptp(pel))
    sho_range = float(np.ptp(sho))

    # Composite score (for ranking best window / subject coverage)
    turn_score = (
        1.5 * min(return_frac, 1.5)
        + 0.4 * min(peak_yaw, 3.0)
        + 0.8 * min(len(flips), 3)
        + 0.3 * min(peak_curv * 5.0, 2.0)
        + 0.2 * min(travel * 2.0, 2.0)
    )
    strong = bool(
        (return_frac > 0.35 and travel > 0.12)
        or (len(flips) >= 1 and return_frac > 0.25 and travel > 0.15)
        or (peak_yaw > 0.9 and return_frac > 0.2)
    )

    # Window center: prefer flip / far-point / peak yaw
    if flips:
        c = flips[len(flips) // 2]
    elif return_frac > 0.25:
        c = i_far
    else:
        c = int(np.argmax(np.abs(signed_cum))) if len(signed_cum) else T // 2
    # map velocity index -> frame (approx +1)
    c = min(max(c + 1, 0), T - 1)
    half = max(win, int(1.5 * fs))
    t0 = max(0, c - half)
    t1 = min(T, c + half)
    # ensure minimum window
    if t1 - t0 < max(12, int(0.8 * fs)):
        t0 = max(0, c - max(6, int(0.4 * fs)))
        t1 = min(T, c + max(6, int(0.4 * fs)))

    return {
        "t0": int(t0), "t1": int(t1), "T": T, "strong_turn": strong,
        "peak_yaw": peak_yaw, "peak_yaw_rate": peak_yaw_rate,
        "return_frac": float(return_frac), "travel": travel,
        "n_flips": int(len(flips)), "pel_yaw_range": pel_range,
        "sho_yaw_range": sho_range, "peak_curv": peak_curv,
        "primary_axis": primary, "turn_score": float(turn_score),
        "method_note": "path_return+vel_flip+speed_gated_yaw+curvature",
    }


def turn_window_features(arr: np.ndarray, fs: float, t0: int, t1: int, cues: dict) -> dict:
    """Kinematic features on the turn window (+ global cues)."""
    seg = arr[t0:t1]
    Ts = max(len(seg), 1)
    dur = Ts / max(fs, 1e-6)

    def traj(idx, coord):
        return fill_nan_1d(seg[:, idx, coord])

    mid_sho = 0.5 * (np.stack([traj(L_SHO, 0), traj(L_SHO, 1)], 1)
                     + np.stack([traj(R_SHO, 0), traj(R_SHO, 1)], 1))
    mid_hip = 0.5 * (np.stack([traj(L_HIP, 0), traj(L_HIP, 1)], 1)
                     + np.stack([traj(R_HIP, 0), traj(R_HIP, 1)], 1))
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    torso_med = float(np.median(torso[torso > 1e-6])) if np.any(torso > 1e-6) else 1.0

    # cadence / step asym in window
    ly, ry = traj(L_ANK, 1), traj(R_ANK, 1)
    dist = max(1, int(0.25 * fs))
    pl, _ = find_peaks(-smooth(ly, 5), distance=dist, prominence=0.002)
    pr, _ = find_peaks(-smooth(ry, 5), distance=dist, prominence=0.002)
    n_steps = len(pl) + len(pr)
    cadence = (n_steps / dur) * 60.0 if dur > 0 else float("nan")
    il = np.diff(pl) / fs if len(pl) > 1 else np.array([])
    ir = np.diff(pr) / fs if len(pr) > 1 else np.array([])
    ml = float(np.mean(il)) if len(il) else float("nan")
    mr = float(np.mean(ir)) if len(ir) else float("nan")
    if np.isfinite(ml) and np.isfinite(mr) and (ml + mr) > 0:
        step_asym = abs(ml - mr) / (0.5 * (ml + mr))
    else:
        step_asym = float("nan")

    arm_l = _rom(traj(L_WRI, 0) - traj(L_SHO, 0)) / torso_med
    arm_r = _rom(traj(R_WRI, 0) - traj(R_SHO, 0)) / torso_med
    arm_mean = float(np.nanmean([arm_l, arm_r]))
    if np.isfinite(arm_l) and np.isfinite(arm_r) and (arm_l + arm_r) > 0:
        arm_asym = abs(arm_l - arm_r) / (0.5 * (arm_l + arm_r))
    else:
        arm_asym = float("nan")

    step_width = float(np.nanmean(np.abs(traj(L_ANK, 0) - traj(R_ANK, 0)) / torso_med))
    lean = mid_sho[:, 0] - mid_hip[:, 0]
    trunk_var = float(np.nanstd(lean / torso_med)) if len(lean) else float("nan")

    return {
        "turn_duration_s": float(dur),
        "turn_peak_yaw": float(cues.get("peak_yaw", np.nan)),
        "turn_peak_yaw_rate": float(cues.get("peak_yaw_rate", np.nan)),
        "turn_return_frac": float(cues.get("return_frac", np.nan)),
        "turn_travel": float(cues.get("travel", np.nan)),
        "turn_n_flips": float(cues.get("n_flips", np.nan)),
        "turn_peak_curv": float(cues.get("peak_curv", np.nan)),
        "turn_pel_yaw_range": float(cues.get("pel_yaw_range", np.nan)),
        "turn_sho_yaw_range": float(cues.get("sho_yaw_range", np.nan)),
        "turn_score": float(cues.get("turn_score", np.nan)),
        "turn_strong": float(1.0 if cues.get("strong_turn") else 0.0),
        "turn_cadence_spm": float(cadence),
        "turn_step_asym": float(step_asym),
        "turn_arm_swing_rom": float(arm_mean),
        "turn_arm_swing_asym": float(arm_asym),
        "turn_step_width_norm": float(step_width),
        "turn_trunk_var": float(trunk_var),
        "turn_n_frames": int(Ts),
    }


TURN_FEATURE_COLS = [
    "turn_duration_s", "turn_peak_yaw", "turn_peak_yaw_rate", "turn_return_frac",
    "turn_travel", "turn_n_flips", "turn_peak_curv", "turn_pel_yaw_range",
    "turn_sho_yaw_range", "turn_score", "turn_strong", "turn_cadence_spm",
    "turn_step_asym", "turn_arm_swing_rom", "turn_arm_swing_asym",
    "turn_step_width_norm", "turn_trunk_var",
]


def aggregate_subject_turns(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {}
    for c in TURN_FEATURE_COLS:
        if c in df.columns:
            out[c] = float(df[c].mean(skipna=True))
    # best-video extras
    if "turn_score" in df.columns and len(df):
        i = int(df["turn_score"].fillna(-1).idxmax())
        out["turn_score_best"] = float(df.loc[i, "turn_score"])
        out["turn_strong_any"] = float(df["turn_strong"].max()) if "turn_strong" in df else 0.0
        out["n_turn_videos"] = int(len(df))
        out["n_strong_turn_videos"] = int((df["turn_strong"] >= 0.5).sum()) if "turn_strong" in df else 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", type=Path, default=Path("data/pose_full"))
    ap.add_argument("--qc", type=Path, default=Path("data/pose_full/pose_qc.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/pose_turns"))
    ap.add_argument("--features-out", type=Path, default=Path("data/features/turn_features.csv"))
    args = ap.parse_args()

    qcs = json.loads(args.qc.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    video_feat_rows = []

    for q in qcs:
        if not q.get("ok"):
            continue
        npy = Path(q["npy"])
        if not npy.exists():
            continue
        arr = np.load(npy)
        fps = float(q.get("fps") or 30.0)
        stride = int(q.get("stride") or 1)
        fs = fps / max(stride, 1)
        cues = detect_turn_window(arr, fs)
        t0, t1 = cues["t0"], cues["t1"]
        window = arr[t0:t1].astype(np.float32)
        out_name = f"{q['pose_id']}_turn.npy"
        out_path = args.out_dir / out_name
        np.save(out_path, window)

        feats = turn_window_features(arr, fs, t0, t1, cues)
        feats.update({
            "group": q["group"],
            "subject_id": int(q["subject_id"]),
            "video_key": q["video_key"],
            "pose_id": q["pose_id"],
            "fps_eff": fs,
            "turn_npy": str(out_path),
            "t0": t0, "t1": t1,
        })
        video_feat_rows.append(feats)
        meta.append({
            "pose_id": q["pose_id"],
            "group": q["group"],
            "subject_id": int(q["subject_id"]),
            "video_key": q["video_key"],
            "t0": t0, "t1": t1, "T": cues["T"],
            "strong_turn": cues["strong_turn"],
            "turn_score": cues["turn_score"],
            "return_frac": cues["return_frac"],
            "peak_yaw": cues["peak_yaw"],
            "n_flips": cues["n_flips"],
            "turn_npy": str(out_path),
            "method": cues["method_note"],
        })

    vdf = pd.DataFrame(video_feat_rows)
    args.features_out.parent.mkdir(parents=True, exist_ok=True)
    vdf.to_csv(args.features_out.with_name("turn_features_per_video.csv"), index=False)

    subj_rows = []
    for (group, sid), g in vdf.groupby(["group", "subject_id"]):
        agg = aggregate_subject_turns(g.to_dict("records"))
        agg["group"] = group
        agg["subject_id"] = int(sid)
        agg["video_key"] = g["video_key"].iloc[0]
        subj_rows.append(agg)
    sdf = pd.DataFrame(subj_rows)
    sdf.to_csv(args.features_out, index=False)

    # QC coverage
    n_subj = len(sdf)
    n_strong = int((sdf["turn_strong_any"] >= 0.5).sum()) if n_subj and "turn_strong_any" in sdf else 0
    # graded coverage by return_frac on best video
    best_ret = []
    for (group, sid), g in vdf.groupby(["group", "subject_id"]):
        best_ret.append(float(g["turn_return_frac"].max()))
    best_ret = np.asarray(best_ret) if best_ret else np.array([])
    qc = {
        "n_videos": int(len(vdf)),
        "n_subjects": int(n_subj),
        "n_subjects_strong_turn": n_strong,
        "frac_subjects_strong_turn": float(n_strong / max(n_subj, 1)),
        "frac_subjects_return_frac_ge_0.25": float((best_ret >= 0.25).mean()) if len(best_ret) else 0.0,
        "frac_subjects_return_frac_ge_0.35": float((best_ret >= 0.35).mean()) if len(best_ret) else 0.0,
        "frac_subjects_return_frac_ge_0.50": float((best_ret >= 0.50).mean()) if len(best_ret) else 0.0,
        "method": (
            "Direction-change windows from MediaPipe mid-hip path: out-and-back "
            "return_frac on primary axis, sustained velocity sign reversal, "
            "speed-gated path heading yaw, discrete curvature; pelvis/shoulder "
            "yaw as secondary. Best window exported per video under data/pose_turns/."
        ),
        "note": (
            "Many corridor walks show out-and-back or camera-pass geometry; "
            "strong_turn uses return_frac/flips/yaw thresholds. Weak windows "
            "still exported for honest coverage."
        ),
    }
    (args.out_dir / "turn_qc.json").write_text(json.dumps(qc, indent=2))
    (args.out_dir / "turn_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(qc, indent=2))
    print(f"wrote {args.features_out} subjects={len(sdf)} windows={len(vdf)}")


if __name__ == "__main__":
    main()
