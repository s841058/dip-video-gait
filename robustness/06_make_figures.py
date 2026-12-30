#!/usr/bin/env python3
"""06_make_figures.py

Generates 5 publication-quality figures (300 DPI PNG + vector PDF) for ROBUSTNESS_RESULTS.md
from saved JSON/CSV summaries in results/robustness_2026-12/tables/.
"""
from __future__ import annotations

import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
LEAK = ROOT / "results" / "leakfree_2026-12"
OUT = ROOT / "results" / "robustness_2026-12"
TAB = OUT / "tables"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, stem: str):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_r1():
    s1 = json.loads((TAB / "01_standardized_recording_summary.json").read_text())["models"]
    s4 = json.loads((TAB / "04_parsimonious_and_stats_summary.json").read_text())["parsimonious_models"]
    ms = json.loads((LEAK / "metrics_summary.json").read_text())
    rs = json.loads((LEAK / "recording_setting_summary.json").read_text())

    # Reference benchmarks from leakfree_2026-12
    imcdf_raw = ms["metrics"]["imcdf_rf_loso"]
    imcdf_qcset = rs["imcdf_resid_age_sex_qc_setting_rf_loso"]

    items = [
        ("Original IMCDF RF (Full Video)", imcdf_raw["auroc"], imcdf_raw["auroc_ci_lo"], imcdf_raw["auroc_ci_hi"], "#1f4e79"),
        ("Original IMCDF RF (Resid Age+Sex+QC+Set)", imcdf_qcset["auroc"], imcdf_qcset["auroc_ci_lo"], imcdf_qcset["auroc_ci_hi"], "#5b9bd5"),
        ("Std 5.5s Mid-Window Skel RF", s1["std_fixed55s_skeleton_rf_loso"]["auroc"], s1["std_fixed55s_skeleton_rf_loso"]["auroc_ci_lo"], s1["std_fixed55s_skeleton_rf_loso"]["auroc_ci_hi"], "#2e7d32"),
        ("Std 5.5s Mid-Window Skel RF (Resid All)", s1["std_fixed55s_skeleton_resid_qcset_rf_loso"]["auroc"], s1["std_fixed55s_skeleton_resid_qcset_rf_loso"]["auroc_ci_lo"], s1["std_fixed55s_skeleton_resid_qcset_rf_loso"]["auroc_ci_hi"], "#66bb6a"),
        ("Std 6-Stride Skel RF", s1["std_stride6_skeleton_rf_loso"]["auroc"], s1["std_stride6_skeleton_rf_loso"]["auroc_ci_lo"], s1["std_stride6_skeleton_rf_loso"]["auroc_ci_hi"], "#00838f"),
        ("Std 6-Stride Skel RF (Resid All)", s1["std_stride6_skeleton_resid_qcset_rf_loso"]["auroc"], s1["std_stride6_skeleton_resid_qcset_rf_loso"]["auroc_ci_lo"], s1["std_stride6_skeleton_resid_qcset_rf_loso"]["auroc_ci_hi"], "#4dd0e1"),
        ("Std 4-Stride Skel RF", s1["std_stride4_skeleton_rf_loso"]["auroc"], s1["std_stride4_skeleton_rf_loso"]["auroc_ci_lo"], s1["std_stride4_skeleton_rf_loso"]["auroc_ci_hi"], "#00695c"),
        ("Std 4-Stride Skel RF (Resid All)", s1["std_stride4_skeleton_resid_qcset_rf_loso"]["auroc"], s1["std_stride4_skeleton_resid_qcset_rf_loso"]["auroc_ci_lo"], s1["std_stride4_skeleton_resid_qcset_rf_loso"]["auroc_ci_hi"], "#4db6ac"),
        ("Parsimonious-7 L2-LR (Unadjusted)", s4["parsimonious7_logreg_loso"]["auroc"], s4["parsimonious7_logreg_loso"]["auroc_ci_lo"], s4["parsimonious7_logreg_loso"]["auroc_ci_hi"], "#c62828"),
        ("Parsimonious-7 L2-LR (Resid Age+Sex)", s4["parsimonious7_resid_agesex_logreg_loso"]["auroc"], s4["parsimonious7_resid_agesex_logreg_loso"]["auroc_ci_lo"], s4["parsimonious7_resid_agesex_logreg_loso"]["auroc_ci_hi"], "#ef5350"),
        ("Parsimonious-7 L2-LR (Resid All)", s4["parsimonious7_resid_qcset_logreg_loso"]["auroc"], s4["parsimonious7_resid_qcset_logreg_loso"]["auroc_ci_lo"], s4["parsimonious7_resid_qcset_logreg_loso"]["auroc_ci_hi"], "#e57373"),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    y_pos = np.arange(len(items))[::-1]
    for y, (lbl, auc, lo, hi, col) in zip(y_pos, items):
        ax.errorbar(auc, y, xerr=[[auc - lo], [hi - auc]], fmt="o", color=col, ecolor=col, capsize=3, markersize=6, lw=1.6)
        ax.text(hi + 0.012, y, f"{auc:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=8.2)
    ax.axvline(0.5, color="#888888", ls="--", lw=0.9, label="Chance (0.50)")
    ax.axvline(imcdf_qcset["auroc"], color="#5b9bd5", ls=":", lw=1.0, label=f"Full-video Resid Benchmark ({imcdf_qcset['auroc']:.3f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in items])
    ax.set_xlim(0.45, 1.18)
    ax.set_xlabel("Subject-Level Nested LOSO AUROC (95% Bootstrap CI)")
    ax.set_title("Standardized Recording & Parsimonious Interpretable Models vs. Leak-Free Benchmarks")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, "fig_r1_standardized_and_parsimonious")


def make_fig_r2():
    iv = pd.read_csv(TAB / "02_interview_reliability_105.csv")
    tr = pd.read_csv(TAB / "02_test_retest_splithalf_subject_111.csv")
    ba = pd.read_csv(TAB / "02_interview_pairs_deid.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: ICC(2,1) for Inter-view and Split-half on shared 10 walking params
    walk = tr["feature"].tolist()
    iv_sub = iv.set_index("feature").loc[walk].reset_index()
    y = np.arange(len(walk))[::-1]
    ax = axes[0]
    ax.axvspan(0.50, 0.75, color="#fff8e1", alpha=0.7, label="Moderate (0.50-0.75)")
    ax.axvspan(0.75, 0.90, color="#e8f5e9", alpha=0.7, label="Good (0.75-0.90)")
    ax.axvline(0.0, color="#666666", lw=0.8)
    ax.axvline(0.50, color="#f57c00", ls="--", lw=0.9)
    ax.errorbar(iv_sub["icc21"], y + 0.16, xerr=[iv_sub["icc21"] - iv_sub["icc21_lo"], iv_sub["icc21_hi"] - iv_sub["icc21"]],
                fmt="s", color="#1565c0", capsize=2.5, markersize=5, label="Inter-view v1 vs v2 (n=105)")
    ax.errorbar(tr["icc21"], y - 0.16, xerr=[tr["icc21"] - tr["icc21_lo"], tr["icc21_hi"] - tr["icc21"]],
                fmt="o", color="#c62828", capsize=2.5, markersize=5, label="Within-video split-half (n=111)")
    ax.set_yticks(y)
    ax.set_yticklabels(walk)
    ax.set_xlim(-0.35, 0.92)
    ax.set_xlabel("ICC(2,1) Absolute Agreement (95% CI)")
    ax.set_title("(A) Measurement Reliability (Koo & Li Thresholds)")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Bland-Altman for arm_swing_rom (v1 vs v2)
    ax2 = axes[1]
    v1 = ba["arm_swing_rom_v1"].values
    v2 = ba["arm_swing_rom_v2"].values
    m = np.isfinite(v1) & np.isfinite(v2)
    avg = 0.5 * (v1[m] + v2[m])
    diff = v1[m] - v2[m]
    bias = diff.mean()
    sd = diff.std(ddof=1)
    ax2.scatter(avg, diff, alpha=0.65, s=22, color="#1565c0", edgecolors="none")
    ax2.axhline(bias, color="#c62828", lw=1.4, label=f"Bias = {bias:+.3f}")
    ax2.axhline(bias + 1.96 * sd, color="#c62828", ls="--", lw=1.0, label=f"+1.96 SD = {bias + 1.96*sd:+.3f}")
    ax2.axhline(bias - 1.96 * sd, color="#c62828", ls="--", lw=1.0, label=f"-1.96 SD = {bias - 1.96*sd:+.3f}")
    ax2.axhline(0, color="#666666", lw=0.7, ls=":")
    ax2.set_xlabel("Mean Arm Swing ROM (v1 & v2, torso-norm)")
    ax2.set_ylabel("Difference (v1 - v2)")
    ax2.set_title("(B) Inter-View Bland-Altman: Arm Swing ROM (n=105)")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig_r2_measurement_reliability")


def make_fig_r3():
    s3 = json.loads((TAB / "03_openpose_robustness_summary.json").read_text())
    agr = pd.read_csv(TAB / "03_openpose_vs_mediapipe_agreement_111.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Model AUROC comparison
    ax = axes[0]
    tags = [
        ("Walk-5 LR\n(Raw)", "mp_walk5_logreg_loso", "op_walk5_logreg_loso", "walk5_logreg_raw"),
        ("Walk-5 LR\n(Resid Age+Sex)", "mp_walk5_resid_agesex_logreg_loso", "op_walk5_resid_agesex_logreg_loso", "walk5_logreg_resid_agesex"),
        ("Walk-5 LR\n(Resid All)", "mp_walk5_resid_qcset_logreg_loso", "op_walk5_resid_qcset_logreg_loso", "walk5_logreg_resid_qcset"),
        ("Walk-10 LR\n(Raw)", "mp_walk10_logreg_loso", "op_walk10_logreg_loso", "walk10_logreg_raw"),
        ("Walk-10 RF\n(Raw)", "mp_walk10_rf_loso", "op_walk10_rf_loso", "walk10_rf_raw"),
    ]
    x = np.arange(len(tags))
    w = 0.34
    mp_vals = [s3["models"][t[1]]["auroc"] for t in tags]
    mp_err = [[s3["models"][t[1]]["auroc"] - s3["models"][t[1]]["auroc_ci_lo"] for t in tags],
              [s3["models"][t[1]]["auroc_ci_hi"] - s3["models"][t[1]]["auroc"] for t in tags]]
    op_vals = [s3["models"][t[2]]["auroc"] for t in tags]
    op_err = [[s3["models"][t[2]]["auroc"] - s3["models"][t[2]]["auroc_ci_lo"] for t in tags],
              [s3["models"][t[2]]["auroc_ci_hi"] - s3["models"][t[2]]["auroc"] for t in tags]]

    ax.bar(x - w/2, mp_vals, width=w, yerr=mp_err, capsize=3, color="#1f4e79", label="MediaPipe (med vis=0.76)")
    ax.bar(x + w/2, op_vals, width=w, yerr=op_err, capsize=3, color="#d84315", label="OpenPose Body25 (med vis=0.39)")
    for i, t in enumerate(tags):
        p = s3["paired_comparisons"][t[3]]["p_delong"]
        y_top = max(mp_vals[i] + mp_err[1][i], op_vals[i] + op_err[1][i]) + 0.025
        ax.text(x[i], y_top, f"p={p:.3f}", ha="center", fontsize=7.8)
    ax.axhline(0.5, color="#888888", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tags], fontsize=8.0)
    ax.set_ylim(0.35, 1.07)
    ax.set_ylabel("Nested LOSO AUROC (95% CI)")
    ax.set_title("(A) Pose Backend Classification Robustness (n=111)")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: ICC(2,1) and Spearman rho between backends
    ax2 = axes[1]
    y = np.arange(len(agr))[::-1]
    ax2.barh(y + 0.17, agr["icc21"], height=0.32, color="#1565c0", label="ICC(2,1)")
    ax2.barh(y - 0.17, agr["spearman_rho"], height=0.32, color="#ef6c00", label="Spearman rho")
    ax2.axvline(0, color="#555555", lw=0.8)
    ax2.axvline(0.50, color="#2e7d32", ls="--", lw=0.9, label="Moderate threshold (0.50)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(agr["feature"])
    ax2.set_xlim(-0.15, 0.58)
    ax2.set_xlabel("Agreement Metric")
    ax2.set_title("(B) MediaPipe vs. OpenPose Parameter Agreement")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig_r3_openpose_vs_mediapipe")


def make_fig_r4():
    s4 = json.loads((TAB / "04_parsimonious_and_stats_summary.json").read_text())
    npz = np.load(TAB / "04_permutation_nulls.npz")
    lc = pd.read_csv(TAB / "04_learning_curve.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # Panel A: Permutation null distributions
    ax = axes[0]
    ax.hist(npz["null_p7"], bins=28, alpha=0.55, color="#c62828", density=True, label="Parsimonious-7 LR null (1000 perms)")
    ax.hist(npz["null_rf"], bins=20, alpha=0.45, color="#1f4e79", density=True, label="Skeleton-Dual RF null (200 perms)")
    ax.axvline(float(npz["obs_p7"]), color="#c62828", lw=2.0, ls="-", label=f"Obs P7 LR = {float(npz['obs_p7']):.3f} (p=0.001)")
    ax.axvline(float(npz["obs_rf"]), color="#1f4e79", lw=2.0, ls="--", label=f"Obs RF = {float(npz['obs_rf']):.3f} (p=0.005)")
    ax.set_xlabel("Permuted / Observed AUROC")
    ax.set_ylabel("Density")
    ax.set_title("(A) Permutation Tests")
    ax.legend(loc="upper center", fontsize=7.3, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Learning curve
    ax2 = axes[1]
    ax2.plot(lc["n_train"], lc["rf_mean"], "o-", color="#1f4e79", lw=1.8, label="Skeleton-Dual RF")
    ax2.fill_between(lc["n_train"], lc["rf_mean"] - lc["rf_sd"], np.minimum(1.0, lc["rf_mean"] + lc["rf_sd"]), color="#1f4e79", alpha=0.18)
    ax2.plot(lc["n_train"], lc["p7_mean"], "s-", color="#c62828", lw=1.8, label="Parsimonious-7 L2-LR")
    ax2.fill_between(lc["n_train"], lc["p7_mean"] - lc["p7_sd"], np.minimum(1.0, lc["p7_mean"] + lc["p7_sd"]), color="#c62828", alpha=0.18)
    ax2.set_xlabel("Training Sample Size (n_train)")
    ax2.set_ylabel("Held-Out AUROC (Mean +/- SD)")
    ax2.set_ylim(0.78, 1.01)
    ax2.set_title("(B) Learning Curve (50 Stratified Repeats)")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax2.grid(alpha=0.25)

    # Panel C: Negative controls vs Primary models
    ax3 = axes[2]
    nc = s4["negative_controls"]
    bars = [
        ("Noise-7\nL2-LR", nc["synthetic_noise7_logreg_loso"]["auroc"], nc["synthetic_noise7_logreg_loso"]["auroc_ci_lo"], nc["synthetic_noise7_logreg_loso"]["auroc_ci_hi"], "#757575"),
        ("Noise-7\nRF", nc["synthetic_noise7_rf_loso"]["auroc"], nc["synthetic_noise7_rf_loso"]["auroc_ci_lo"], nc["synthetic_noise7_rf_loso"]["auroc_ci_hi"], "#9e9e9e"),
        ("Signed Arm\nBias LR", nc["signed_arm_bias"]["logreg_loso"]["auroc"], nc["signed_arm_bias"]["logreg_loso"]["auroc_ci_lo"], nc["signed_arm_bias"]["logreg_loso"]["auroc_ci_hi"], "#ffb300"),
        ("Parsimonious-7\nL2-LR", s4["parsimonious_models"]["parsimonious7_logreg_loso"]["auroc"], s4["parsimonious_models"]["parsimonious7_logreg_loso"]["auroc_ci_lo"], s4["parsimonious_models"]["parsimonious7_logreg_loso"]["auroc_ci_hi"], "#c62828"),
    ]
    xb = np.arange(len(bars))
    ax3.bar(xb, [b[1] for b in bars], yerr=[[b[1] - b[2] for b in bars], [b[3] - b[1] for b in bars]],
            capsize=3, color=[b[4] for b in bars], width=0.58)
    ax3.axhline(0.5, color="#444444", ls="--", lw=0.9)
    ax3.set_xticks(xb)
    ax3.set_xticklabels([b[0] for b in bars], fontsize=8.0)
    ax3.set_ylim(0.20, 1.05)
    ax3.set_ylabel("Nested LOSO AUROC (95% CI)")
    ax3.set_title("(C) Negative Controls vs. Parsimonious Model")
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig_r4_statistical_reinforcement")


def make_fig_r5():
    # Read private de-identified ESRS table ONLY for plotting group-level distributions (zero UIDs plotted)
    esrs = pd.read_csv(ROOT / "data/multimodal_private/esrs_severity_deid.csv")
    dip = pd.read_csv(LEAK / "cohort_locked_111.csv")
    spatio = pd.read_csv(LEAK / "medication/per_subject_spatiotemporal_111.csv").drop(columns=["group", "y_dip"])
    ng = pd.read_csv(LEAK / "oof/normative_gait_only_no_qc.csv")[["study_uid", "norm_rms_z"]]

    m = dip[["study_uid", "DIEPSS_gait", "DIEPSS_global"]].merge(esrs, on="study_uid").merge(spatio, on="study_uid").merge(ng, on="study_uid")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    labels = ["Mild\n(n=29)", "Moderate\n(n=37)", "Severe\n(n=15)"]
    cols = ["#66bb6a", "#ffa726", "#e53935"]

    # Panel A: trunk_var by ESRS
    ax = axes[0]
    data_tv = [m.loc[m["esrs_grade_col1"] == g, "trunk_var"].dropna().values for g in (1, 2, 3)]
    bp = ax.boxplot(data_tv, patch_artist=True, widths=0.5, showfliers=False)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for i, vals in enumerate(data_tv, start=1):
        jx = np.random.default_rng(42 + i).normal(i, 0.06, size=len(vals))
        ax.scatter(jx, vals, s=16, alpha=0.65, color="#333333")
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(labels)
    ax.set_ylabel("Trunk Posture Variability (trunk_var)")
    ax.set_title("(A) Trunk Var vs. ESRS (rho=0.367, q=0.011)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: norm_rms_z (gait-only) by ESRS
    ax2 = axes[1]
    data_ng = [m.loc[m["esrs_grade_col1"] == g, "norm_rms_z"].dropna().values for g in (1, 2, 3)]
    bp2 = ax2.boxplot(data_ng, patch_artist=True, widths=0.5, showfliers=False)
    for patch, c in zip(bp2["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for i, vals in enumerate(data_ng, start=1):
        jx = np.random.default_rng(99 + i).normal(i, 0.06, size=len(vals))
        ax2.scatter(jx, vals, s=16, alpha=0.65, color="#333333")
    ax2.set_xticks([1, 2, 3]); ax2.set_xticklabels(labels)
    ax2.set_ylabel("Gait-Only Normative Deviation (RMS z)")
    ax2.set_title("(B) Normative Dev vs. ESRS (rho=0.275, q=0.034)")
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: ESRS vs DIEPSS_global 3-tier confusion matrix (n=60)
    ax3 = axes[2]
    sub = m[["esrs_grade_col1", "DIEPSS_global"]].dropna()
    e3 = sub["esrs_grade_col1"].astype(int).values
    d3 = np.where(sub["DIEPSS_global"].values <= 1, 1, np.where(sub["DIEPSS_global"].values == 2, 2, 3))
    mat = np.zeros((3, 3), dtype=int)
    for a, b in zip(e3, d3):
        mat[a - 1, b - 1] += 1
    im = ax3.imshow(mat, cmap="Blues", aspect="auto")
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, str(mat[i, j]), ha="center", va="center",
                     color="white" if mat[i, j] > mat.max() * 0.55 else "black", fontsize=11, fontweight="bold")
    ax3.set_xticks([0, 1, 2]); ax3.set_xticklabels(["0-1\n(Mild)", "2\n(Mod)", "3-4\n(Sev)"])
    ax3.set_yticks([0, 1, 2]); ax3.set_yticklabels(["Mild", "Mod", "Sev"])
    ax3.set_xlabel("DIEPSS Global (3-tier)")
    ax3.set_ylabel("ESRS Grade")
    ax3.set_title("(C) ESRS vs. DIEPSS Global (n=60, kw=0.545)")

    fig.tight_layout()
    save_fig(fig, "fig_r5_esrs_severity")


def main():
    make_fig_r1()
    make_fig_r2()
    make_fig_r3()
    make_fig_r4()
    make_fig_r5()
    print("Generated all 5 robustness figures (PNG + PDF) in", FIG)


if __name__ == "__main__":
    main()
