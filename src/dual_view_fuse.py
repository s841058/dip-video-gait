#!/usr/bin/env python3
"""Dual-view (v1/v2 or *_1/*_2) weak fusion helpers for V4.

Camera calibration is unknown → no metric 3D reconstruction.
Strategies:
  A) View-concat: concatenate per-view feature vectors (subject-level).
  B) Max-pool / mean-pool embeddings across views.
  C) Late-score fusion: average predicted probabilities from per-view models
     (implemented in train_v4 via view-split LOSO when both views exist).

View tagging heuristics on pose_id / filename:
  - contains _v1 / ends with _1 / -1  → view A
  - contains _v2 / ends with _2 / -2  → view B
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd


def tag_view(pose_id: str) -> str:
    s = str(pose_id).lower()
    if re.search(r"_v1(\.|$)|_1(\.|$)|-1(\.|$)", s):
        # careful: sid10_..._1 vs v1
        if "_v1" in s or s.endswith("_v1") or re.search(r"[_-]1(\.|$)", s):
            if "_v2" in s:
                return "v2"
            return "v1"
    if "_v2" in s or re.search(r"[_-]2(\.|$)", s):
        return "v2"
    if "_v1" in s:
        return "v1"
    # fallback: last digit token
    m = re.search(r"([12])(?:\.npy)?$", s)
    if m:
        return f"v{m.group(1)}"
    return "unk"


def pair_views(per_video: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Build subject-level dual-view concat + pool features when both views exist.

    Output columns:
      - {col}_v1, {col}_v2 for concat
      - {col}_mean, {col}_max for pool
      - has_dual_view (0/1)
    """
    df = per_video.copy()
    df["view"] = df["pose_id"].map(tag_view)
    rows = []
    for (group, sid), g in df.groupby(["group", "subject_id"]):
        rec = {
            "group": group,
            "subject_id": int(sid),
            "video_key": g["video_key"].iloc[0],
            "has_dual_view": 0.0,
            "n_views_tagged": float(g["view"].isin(["v1", "v2"]).sum()),
        }
        v1 = g[g["view"] == "v1"]
        v2 = g[g["view"] == "v2"]
        if len(v1) and len(v2):
            rec["has_dual_view"] = 1.0
            a = v1[feature_cols].mean(numeric_only=True)
            b = v2[feature_cols].mean(numeric_only=True)
            for c in feature_cols:
                va = float(a.get(c, np.nan))
                vb = float(b.get(c, np.nan))
                rec[f"{c}_v1"] = va
                rec[f"{c}_v2"] = vb
                rec[f"{c}_mean"] = float(np.nanmean([va, vb]))
                rec[f"{c}_max"] = float(np.nanmax([va, vb])) if np.isfinite(va) or np.isfinite(vb) else np.nan
                rec[f"{c}_absdiff"] = float(abs(va - vb)) if np.isfinite(va) and np.isfinite(vb) else np.nan
        else:
            # single-view: fill mean from available
            m = g[feature_cols].mean(numeric_only=True)
            for c in feature_cols:
                val = float(m.get(c, np.nan))
                rec[f"{c}_v1"] = val
                rec[f"{c}_v2"] = np.nan
                rec[f"{c}_mean"] = val
                rec[f"{c}_max"] = val
                rec[f"{c}_absdiff"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def late_fuse_probs(prob_a: np.ndarray, prob_b: np.ndarray, mask_both: np.ndarray) -> np.ndarray:
    """Average probs where both views exist; else use available."""
    out = np.asarray(prob_a, float).copy()
    pb = np.asarray(prob_b, float)
    both = np.asarray(mask_both, bool)
    out[both] = 0.5 * (out[both] + pb[both])
    # where only b exists
    only_b = (~np.isfinite(out)) & np.isfinite(pb)
    out[only_b] = pb[only_b]
    return out


DUAL_VIEW_ASSUMPTIONS = (
    "Camera calibration unknown; no metric triangulation. Dual-view uses "
    "filename tags (v1/v2 or _1/_2) as approximate 45°/90° (or repeat) passes. "
    "Fusion = feature concat / mean-max pool / late probability average."
)
