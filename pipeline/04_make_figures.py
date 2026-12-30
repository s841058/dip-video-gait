#!/usr/bin/env python3
"""04_make_figures.py

Generates publication-ready figures strictly from saved OOF CSVs and audit CSVs.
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "results/leakfree_2026-12"
OOF_DIR = OUT / "oof"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1(metrics: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: ROC curves from saved OOF CSVs
    ax = axes[0]
    curves = [
        ("imcdf_rf_loso", "IMCDF Fused (RF)", "#1f4e79", "-", 2.2),
        ("ablation_skeleton_dual_rf_loso", "Skeleton+Dual (No GEI)", "#2e8b57", "--", 2.0),
        ("imcdf_resid_age_sex_rf_loso", "IMCDF Age+Sex Resid.", "#d95f02", "-.", 1.8),
        ("ablation_gei_only_rf_loso", "GEI Silhouette Only", "#7570b3", ":", 1.8),
        ("age_only_logreg_loso", "Age-Only Baseline", "#666666", "--", 1.5),
    ]
    for key, label, col, ls, lw in curves:
        oof = pd.read_csv(OOF_DIR / f"{key}.csv")
        fpr, tpr, _ = roc_curve(oof["y_true"], oof["y_prob_raw"])
        m = metrics[key]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=lw,
                label=f"{label} ({m['auroc']:.3f} [{m['auroc_ci_lo']:.2f}-{m['auroc_ci_hi']:.2f}])")
    ax.plot([0, 1], [0, 1], color="#cccccc", ls=":", lw=1.0)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. Leak-Free Nested LOSO ROC (N=111)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel B: Calibration curve (calibrated OOF probabilities)
    ax = axes[1]
    cal_models = [
        ("imcdf_rf_loso", "IMCDF Fused", "#1f4e79", "o"),
        ("ablation_skeleton_dual_rf_loso", "Skeleton+Dual", "#2e8b57", "s"),
        ("age_only_logreg_loso", "Age-Only", "#666666", "^"),
    ]
    bins = np.linspace(0, 1, 6)
    for key, label, col, mk in cal_models:
        oof = pd.read_csv(OOF_DIR / f"{key}.csv")
        y, p = oof["y_true"].values, oof["y_prob_cal"].values
        xs, ys = [], []
        for i in range(5):
            mask = (p >= bins[i]) & (p <= bins[i + 1] if i == 4 else p < bins[i + 1])
            if mask.sum() > 0:
                xs.append(p[mask].mean())
                ys.append(y[mask].mean())
        m = metrics[key]
        ax.plot(xs, ys, color=col, marker=mk, lw=1.8, markersize=6,
                label=f"{label} (Brier={m['brier_cal']:.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1.0, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability (Calibrated)")
    ax.set_ylabel("Observed DIP Proportion")
    ax.set_title("B. Calibration Plot (OOF, Platt-Calibrated)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel C: Decision Curve Analysis
    ax = axes[2]
    dca = pd.read_csv(OUT / "decision_curve_oof.csv")
    dca_styles = [
        ("imcdf_rf_loso", "IMCDF Fused", "#1f4e79", "-", 2.2),
        ("ablation_skeleton_dual_rf_loso", "Skeleton+Dual (No GEI)", "#2e8b57", "--", 1.9),
        ("imcdf_resid_age_sex_rf_loso", "IMCDF Age+Sex Resid.", "#d95f02", "-.", 1.6),
        ("age_only_logreg_loso", "Age-Only Baseline", "#666666", ":", 1.6),
    ]
    for key, label, col, ls, lw in dca_styles:
        sub = dca[dca["model"] == key]
        ax.plot(sub["threshold"], sub["net_benefit"], color=col, ls=ls, lw=lw, label=label)
    sub0 = dca[dca["model"] == "imcdf_rf_loso"]
    ax.plot(sub0["threshold"], sub0["net_benefit_all"], color="#bbbbbb", ls="--", lw=1.3, label="Treat All")
    ax.axhline(0.0, color="#333333", ls="-", lw=1.0, label="Treat None")
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("C. Decision Curve Analysis (OOF)")
    ax.set_ylim(-0.08, 0.78)
    ax.set_xlim(0.05, 0.90)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_roc_calibration_dca.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2(metrics: dict, lit: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))

    # Panel A: Confounding stress tests
    ax = axes[0]
    conf_items = [
        ("IMCDF + Age + Sex (n=111)", metrics["imcdf_plus_age_sex_rf_loso"], "#1f4e79"),
        ("IMCDF Primary LOSO (n=111)", metrics["imcdf_rf_loso"], "#1f4e79"),
        ("IMCDF 10x5 Nested CV (mean OOF)", metrics["imcdf_rf_rep5fold"], "#1f4e79"),
        ("IMCDF Age-Resid. (n=111)", metrics["imcdf_resid_age_only_rf_loso"], "#2b8cbe"),
        ("IMCDF Age+Sex Resid. (n=111)", metrics["imcdf_resid_age_sex_rf_loso"], "#2b8cbe"),
        ("Age-Matched 1:1 (n=60)", metrics["matched60_imcdf_rf_loso"], "#2e8b57"),
        ("Age-Matched Cal<=5y (n=34)", metrics["matched_cal5_imcdf_rf_loso"], "#2e8b57"),
        ("High-QC Subset IMCDF", lit["qc_and_setting"]["high_qc_imcdf"], "#2e8b57"),
        ("Age-Only Baseline (n=111)", metrics["age_only_logreg_loso"], "#d95f02"),
        ("Age+Sex Baseline (n=111)", metrics["age_sex_logreg_loso"], "#d95f02"),
        ("QC-Only w/ Frames (n=111)", metrics["qc_only_rf_loso"], "#e7298a"),
        ("Pure QC w/o Frames (n=111)", lit["qc_and_setting"]["pure_qc_no_frames"], "#e7298a"),
        ("Matched Cal<=5y Age-Only (n=34)", metrics["matched_cal5_age_only_logreg_loso"], "#999999"),
    ]
    y_pos = np.arange(len(conf_items))[::-1]
    for yi, (lbl, m, col) in zip(y_pos, conf_items):
        ax.errorbar(
            m["auroc"], yi,
            xerr=[[m["auroc"] - m["auroc_ci_lo"]], [m["auroc_ci_hi"] - m["auroc"]]],
            fmt="o", color=col, capsize=3.5, lw=1.8, markersize=6
        )
        ax.text(min(m["auroc_ci_hi"] + 0.012, 1.015), yi, f"{m['auroc']:.3f}", va="center", fontsize=8.3, color="#222222")
    ax.axvline(0.5, color="#cccccc", ls=":", lw=1.0)
    ax.axvline(metrics["imcdf_rf_loso"]["auroc"], color="#1f4e79", ls="--", lw=0.9, alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in conf_items])
    ax.set_xlim(0.20, 1.09)
    ax.set_xlabel("Subject-Level Out-of-Fold AUROC (95% Bootstrap CI)")
    ax.set_title("A. Confounding & Sensitivity Stress Tests")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Feature & View Ablations
    ax = axes[1]
    ab_items = [
        ("Gait Anchor Only (11 feat)", metrics["ablation_gait_only_rf_loso"], "#7570b3"),
        ("Gait + Symmetry", metrics["ablation_gait_sym_rf_loso"], "#7570b3"),
        ("Gait + Turn + En-Bloc", metrics["ablation_gait_turn_rf_loso"], "#2b8cbe"),
        ("Kinematic DIP (Gait+Sym+Turn)", metrics["ablation_kinematic_dip_rf_loso"], "#2b8cbe"),
        ("GEI Silhouette PCA Only", metrics["ablation_gei_only_rf_loso"], "#d95f02"),
        ("Kinematic DIP + GEI PCA", metrics["ablation_kinematic_gei_rf_loso"], "#2b8cbe"),
        ("Skeleton + Dual-View (No GEI)", metrics["ablation_skeleton_dual_rf_loso"], "#2e8b57"),
        ("Fused IMCDF (All, n=111)", metrics["imcdf_rf_loso"], "#1f4e79"),
        ("Single View 1 Only (n=105)", metrics["view1_only_105_rf_loso"], "#66a61e"),
        ("Single View 2 Only (n=105)", metrics["view2_only_105_rf_loso"], "#66a61e"),
        ("Dual Mean-Pool (n=105)", metrics["dual_meanpool_105_rf_loso"], "#1b9e77"),
        ("Dual Full IMCDF (n=105)", metrics["dual_full_imcdf_105_rf_loso"], "#1f4e79"),
    ]
    y_pos2 = np.arange(len(ab_items))[::-1]
    for yi, (lbl, m, col) in zip(y_pos2, ab_items):
        ax.errorbar(
            m["auroc"], yi,
            xerr=[[m["auroc"] - m["auroc_ci_lo"]], [m["auroc_ci_hi"] - m["auroc"]]],
            fmt="s", color=col, capsize=3.5, lw=1.8, markersize=6
        )
        ax.text(min(m["auroc_ci_hi"] + 0.008, 1.005), yi, f"{m['auroc']:.3f}", va="center", fontsize=8.3, color="#222222")
    ax.axhline(3.5, color="#aaaaaa", ls="--", lw=1.0)
    ax.set_yticks(y_pos2)
    ax.set_yticklabels([x[0] for x in ab_items])
    ax.set_xlim(0.74, 1.05)
    ax.set_xlabel("Subject-Level Out-of-Fold AUROC (95% Bootstrap CI)")
    ax.set_title("B. Feature-Family & Single- vs Dual-View Ablations")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_confounding_and_ablations.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    # Panel A: Top 15 OOF-consistent feature importances
    ax = axes[0]
    fi = pd.read_csv(OUT / "feature_importance_loso_mean.csv").head(15).iloc[::-1]
    def fam_color(f):
        if "gei" in f:
            return "#d95f02"
        if f.endswith("_v1") or f.endswith("_v2") or f.endswith("_absdiff"):
            return "#1f4e79"
        if "turn" in f or "enbloc" in f:
            return "#2e8b57"
        if "sym" in f or "lat_" in f:
            return "#7570b3"
        return "#4c72b0"
    cols = [fam_color(f) for f in fi["feature"]]
    ax.barh(fi["feature"], fi["mean_importance"], xerr=fi["sd_importance"], color=cols, alpha=0.88, capsize=2.5)
    ax.set_xlabel("Mean Gini Importance Across 111 Outer LOSO Folds (+/- SD)")
    ax.set_title("A. Top 15 Features in Primary IMCDF RF")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Age/sex-adjusted spatiotemporal standardized effects
    ax = axes[1]
    st = pd.read_csv(OUT / "spatiotemporal_parameters_111.csv").copy()
    st["t_stat"] = st["adj_beta_dip"] / st["adj_se"]
    st = st.sort_values("t_stat")
    bar_cols = ["#2e8b57" if not img else "#1f4e79" for img in st["image_plane_estimate"]]
    lbls = [f"{r['label']} {'[2D]' if r['image_plane_estimate'] else '[Temp]'}" for _, r in st.iterrows()]
    ax.barh(lbls, st["t_stat"], color=bar_cols, alpha=0.88)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.axvline(1.96, color="#999999", ls="--", lw=0.9)
    ax.axvline(-1.96, color="#999999", ls="--", lw=0.9)
    ax.set_xlabel("Age+Sex-Adjusted OLS t-Statistic (DIP vs Control)")
    ax.set_title("B. Interpretable Spatiotemporal Parameters (N=111)")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_feature_importance_and_spatiotemporal.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig4(lit: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Normative RMS z-score deviation (controls-only fit)
    ax = axes[0]
    norm = pd.read_csv(OOF_DIR / "normative_kinematic_dip_no_qc.csv")
    c_vals = norm[norm["y_true"] == 0]["norm_rms_z"].values
    p_vals = norm[norm["y_true"] == 1]["norm_rms_z"].values
    bp = ax.boxplot([c_vals, p_vals], tick_labels=["Healthy Controls\n(n=30)", "DIP Patients\n(n=81)"], patch_artist=True, widths=0.5)
    bp["boxes"][0].set_facecolor("#a6cee3")
    bp["boxes"][1].set_facecolor("#fb9a99")
    rng = np.random.default_rng(42)
    ax.scatter(1 + rng.normal(0, 0.06, len(c_vals)), c_vals, color="#1f78b4", alpha=0.6, s=20)
    ax.scatter(2 + rng.normal(0, 0.06, len(p_vals)), p_vals, color="#e31a1c", alpha=0.5, s=20)
    nm = lit["normative"]["kinematic_dip_no_qc"]["norm_rms_z"]
    ax.set_ylabel("Age/Sex-Conditioned Normative RMS z-Score")
    ax.set_title(f"A. Controls-Only Normative Deviation\nAUROC={nm['auroc']:.3f} [{nm['ci_lo']:.2f}-{nm['ci_hi']:.2f}]")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exploratory DIEPSS_gait 5-level ordinal predictions vs actual
    ax = axes[1]
    ord5 = pd.read_csv(OOF_DIR / "diepss_ordinal_5_level_0to4.csv")
    rng = np.random.default_rng(7)
    ax.scatter(ord5["y_true"] + rng.normal(0, 0.08, len(ord5)), ord5["kinematic_rf_pred"], color="#1f4e79", alpha=0.7, s=30, label="Kinematic RF-Reg")
    ax.plot([0, 4], [0, 4], color="#999999", ls="--", lw=1.0)
    om = lit["ordinal_diepss"]["5_level_0to4"]["kinematic_dip_rf_reg"]
    ax.set_xlabel("Clinician DIEPSS Gait Score (0-4)")
    ax.set_ylabel("Nested LOSO Predicted Score")
    ax.set_title(f"B. Exploratory DIEPSS Gait (n=60)\nQWK={om['qwk']:+.3f}, MAE={om['mae_cont']:.2f}, rho={om['spearman_rho']:+.2f}")
    ax.set_xlim(-0.4, 4.4)
    ax.set_ylim(-0.2, 4.2)
    ax.grid(alpha=0.25)

    # Panel C: GASS Raw vs Decoded Motor vs DIEPSS_total (n=60 analyzable patients)
    ax = axes[2]
    gass = pd.read_csv(OUT / "gass_decoded_audit.csv")
    g81 = gass[gass["in_111"]].dropna(subset=["GASS_motor_decoded", "DIEPSS_total"])
    rho_dec, p_dec = spearmanr(g81["GASS_motor_decoded"], g81["DIEPSS_total"])
    rho_raw, p_raw = spearmanr(g81["GASS_motor_raw"], g81["DIEPSS_total"])
    ax.scatter(g81["DIEPSS_total"], g81["GASS_motor_decoded"], color="#2e8b57", alpha=0.75, s=32,
               label=f"Decoded 0-18 (rho={rho_dec:.2f}, p={p_dec:.3f})")
    ax.set_xlabel("DIEPSS Total Score")
    ax.set_ylabel("Decoded GASS Motor Subscale (0-18)")
    ax.set_title(f"C. Exploratory Decoded GASS Motor (n={len(g81)})\n(Raw un-decoded rho={rho_raw:.2f}, max=172)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_normative_diepss_gass.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    master = json.loads((OUT / "metrics_summary.json").read_text())
    lit = json.loads((OUT / "literature_analyses_summary.json").read_text())
    make_fig1(master["metrics"])
    make_fig2(master["metrics"], lit)
    make_fig3()
    make_fig4(lit)
    make_requested()
    print("Generated all 4 figures in", FIG_DIR)



def save_both(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_requested():
    M = dict(json.loads((OUT / "metrics_summary.json").read_text())["metrics"])
    for fn in ["qc_confound_extras_summary.json", "recording_setting_summary.json", "setting_followup_summary.json"]:
        fp = OUT / fn
        if fp.exists():
            for k, v in json.loads(fp.read_text()).items():
                if isinstance(v, dict) and "auroc_ci_lo" in v:
                    M[k] = v

    # Separate ROC figure: main models and baselines
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    curves = [
        ("imcdf_rf_loso", "Fused RF", "#1f4e79", "-"),
        ("imcdf_logreg_loso", "Fused logistic regression", "#4c9f70", "-"),
        ("imcdf_svm_loso", "Fused SVM", "#7b3294", "-"),
        ("imcdf_rf_rep5fold", "Fused RF, repeated 5-fold", "#00a6a6", "-."),
        ("imcdf_resid_age_sex_qc_setting_rf_loso", "Fused RF, residualized (age, sex, QC, setting)", "#d95f02", "--"),
        ("age_only_logreg_loso", "Age only (logistic)", "#555555", "--"),
        ("sex_only_logreg_loso", "Sex only (logistic)", "#e6ab02", ":"),
        ("age_sex_logreg_loso", "Age + sex (logistic)", "#a6761d", "--"),
        ("qc_only_rf_loso", "QC only (RF)", "#e7298a", "--"),
        ("setting_brightness_duration_only_rf_loso", "Brightness, background, duration (RF)", "#b2182b", ":"),
    ]
    for key, label, col, ls in curves:
        o = pd.read_csv(OOF_DIR / f"{key}.csv")
        fpr, tpr, _ = roc_curve(o.y_true, o.y_prob_raw)
        m = M[key]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2.1 if key == "imcdf_rf_loso" else 1.5,
                label=f"{label}: {m['auroc']:.3f} [{m['auroc_ci_lo']:.3f}, {m['auroc_ci_hi']:.3f}]")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
    ax.set(xlabel="1 - Specificity", ylabel="Sensitivity", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01),
           title="Subject-level out-of-fold ROC (N=111)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.10), frameon=False, fontsize=8.3,
              title="AUROC [95% bootstrap CI]", title_fontsize=8.5)
    ax.grid(alpha=.2)
    save_both(fig, "fig_roc_main_vs_baselines")

    # Calibration
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    cal = [
        ("imcdf_rf_loso", "Fused RF", "#1f4e79", "o"),
        ("imcdf_logreg_loso", "Fused logistic regression", "#4c9f70", "D"),
        ("imcdf_svm_loso", "Fused SVM", "#7b3294", "v"),
        ("ablation_skeleton_dual_rf_loso", "Skeleton only, dual-view", "#2e8b57", "s"),
        ("age_only_logreg_loso", "Age only", "#555555", "^"),
        ("qc_only_rf_loso", "QC only", "#e7298a", "P"),
        ("imcdf_resid_age_sex_qc_setting_rf_loso", "Fused RF, fully residualized", "#d95f02", "X"),
    ]
    bins = np.linspace(0, 1, 6)
    for key, label, col, mk in cal:
        o = pd.read_csv(OOF_DIR / f"{key}.csv")
        xs, ys = [], []
        for i in range(5):
            mask = (o.y_prob_cal >= bins[i]) & ((o.y_prob_cal <= bins[i+1]) if i == 4 else (o.y_prob_cal < bins[i+1]))
            if mask.any():
                xs.append(o.loc[mask, "y_prob_cal"].mean())
                ys.append(o.loc[mask, "y_true"].mean())
        if key != "ablation_skeleton_dual_rf_loso":
            axes[0].plot(xs, ys, color=col, marker=mk, lw=1.4, ms=5, alpha=.9,
                         label=f"{label} (Brier {M[key]['brier_cal']:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#888888", ls="--", lw=1, label="Ideal")
    axes[0].set(xlabel="Mean predicted probability (Platt-calibrated)", ylabel="Observed proportion with DIP",
                xlim=(-.02, 1.02), ylim=(-.02, 1.02), title="A. Out-of-fold calibration")
    axes[0].legend(loc="upper left", fontsize=7.6)
    axes[0].grid(alpha=.2)
    o = pd.read_csv(OOF_DIR / "imcdf_rf_loso.csv")
    axes[1].hist([o.loc[o.y_true == 0, "y_prob_cal"], o.loc[o.y_true == 1, "y_prob_cal"]],
                 bins=np.linspace(0, 1, 11), label=["Controls", "DIP"], color=["#66a61e", "#1f4e79"])
    m = M["imcdf_rf_loso"]
    axes[1].set(xlabel="Calibrated probability, fused RF", ylabel="Participants",
                title=f"B. Fused RF: slope {m['cal_slope']:.2f}, intercept {m['cal_intercept']:.2f}")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=.2)
    save_both(fig, "fig_calibration")

    # Decision curves, saved values
    dca = pd.read_csv(OUT / "decision_curve_oof.csv")
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for key, label, col, ls in [
        ("imcdf_rf_loso", "Fused RF", "#1f4e79", "-"),
        ("ablation_skeleton_dual_rf_loso", "Skeleton only, dual-view", "#2e8b57", "--"),
        ("imcdf_resid_age_sex_rf_loso", "Fused RF, age + sex residualized", "#d95f02", "-."),
        ("age_only_logreg_loso", "Age only", "#555555", ":"),
    ]:
        s = dca[dca.model == key]
        ax.plot(s.threshold, s.net_benefit, color=col, ls=ls, lw=1.9, label=label)
    s = dca[dca.model == "imcdf_rf_loso"]
    ax.plot(s.threshold, s.net_benefit_all, color="#999999", ls="--", label="Classify all as DIP")
    ax.plot(s.threshold, s.net_benefit_none, color="black", lw=1, label="Classify none as DIP")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(.05, .90), ylim=(-.1, .8),
           title="Decision curve analysis (N=111, DIP prevalence 73%)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=.2)
    save_both(fig, "fig_decision_curve")

    # Ablation bars with 95% bootstrap CIs
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panels = [
        ("A. Feature ablation (N=111)", [
            ("ablation_skeleton_dual_rf_loso", "Skeleton only\n(dual-view)", "#2e8b57"),
            ("ablation_gei_only_rf_loso", "GEI only", "#d95f02"),
            ("imcdf_rf_loso", "Fused\n(IMCDF)", "#1f4e79"),
        ]),
        ("B. View ablation (N=105)", [
            ("view1_only_105_rf_loso", "View 1", "#66a61e"),
            ("view2_only_105_rf_loso", "View 2", "#a6c96a"),
            ("dual_meanpool_105_rf_loso", "Dual-view\n(mean)", "#4f81bd"),
            ("dual_full_imcdf_105_rf_loso", "Dual-view\n(full fusion)", "#1f4e79"),
        ]),
    ]
    for ax, (title, items) in zip(axes, panels):
        vals = np.array([M[k]["auroc"] for k, _, _ in items])
        lo = np.array([M[k]["auroc_ci_lo"] for k, _, _ in items])
        hi = np.array([M[k]["auroc_ci_hi"] for k, _, _ in items])
        x = np.arange(len(items))
        ax.bar(x, vals, color=[c for _, _, c in items], width=.62, alpha=.9)
        ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="none", ecolor="black", capsize=5, lw=1.4)
        for i in range(len(items)):
            ax.text(i, .04, f"{vals[i]:.3f}", ha="center", va="bottom", color="black", fontsize=10,
                    fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.5))
            ax.text(i, .16, f"[{lo[i]:.3f},\n{hi[i]:.3f}]", ha="center", va="bottom", color="black", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.5))
        ax.axhline(.5, color="#666666", ls=":", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab, _ in items])
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Out-of-fold AUROC (95% bootstrap CI)")
    save_both(fig, "fig_ablation_bars")

    # Confounding: include combined adjustment results
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    items = [
        ("imcdf_rf_loso", "Fused RF, unadjusted"),
        ("imcdf_resid_age_sex_rf_loso", "Fused: age + sex residualized"),
        ("imcdf_resid_qc_rf_loso", "Fused: QC residualized"),
        ("imcdf_resid_appearance_rf_loso", "Fused: brightness/background residualized"),
        ("imcdf_resid_duration_rf_loso", "Fused: frame count residualized"),
        ("imcdf_resid_age_sex_appearance_rf_loso", "Fused: age + sex + appearance residualized"),
        ("imcdf_resid_age_sex_qc_rf_loso", "Fused: age + sex + QC residualized"),
        ("imcdf_resid_age_sex_qc_setting_rf_loso", "Fused: age + sex + QC + appearance residualized"),
        ("ablation_skeleton_dual_rf_loso", "Skeleton only, unadjusted"),
        ("skeleton_dual_resid_age_sex_qc_setting_rf_loso", "Skeleton: age + sex + QC + appearance residualized"),
        ("age_only_logreg_loso", "Baseline: age only"),
        ("qc_only_rf_loso", "Baseline: QC only"),
        ("brightness_background_only_rf_loso", "Baseline: brightness/background only"),
        ("setting_brightness_duration_only_rf_loso", "Baseline: brightness/background + duration"),
    ]
    items = [(k, l) for k, l in items if k in M]
    for i, (k, l) in enumerate(items):
        m = M[k]
        col = "#777777" if l.startswith("Baseline") else ("#2e8b57" if l.startswith("Skeleton") else "#1f4e79")
        ax.errorbar(m["auroc"], i, xerr=[[m["auroc"]-m["auroc_ci_lo"]], [m["auroc_ci_hi"]-m["auroc"]]],
                    fmt="o", color=col, capsize=3)
        ax.text(1.015, i, f"{m['auroc']:.3f} [{m['auroc_ci_lo']:.3f}, {m['auroc_ci_hi']:.3f}]",
                va="center", fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([l for _, l in items])
    ax.invert_yaxis()
    ax.axvline(.5, color="#bbbbbb", ls=":")
    ax.set_xlim(.45, 1.01)
    ax.set_xlabel("Out-of-fold AUROC (95% bootstrap CI)")
    ax.set_title("Age, video quality, and recording-setting sensitivity analyses")
    ax.grid(axis="x", alpha=.2)
    save_both(fig, "fig_confounding_adjusted")


if __name__ == "__main__":
    main()
