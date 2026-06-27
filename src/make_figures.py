"""
Figure generation for the Beam Halo Classification paper.

Regenerates the validation, transmission, beam-profile, confusion-matrix,
and feature-importance figures used in the paper, saving them to
`figures/`. Run after `simulation.py` and before/with `ml_classification.py`.

Usage:
    python src/make_figures.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance

from simulation import (
    compute_momentum, highland_rms_angle, MATERIALS, APERTURES,
    Z_DOWNSTREAM, Z_COLLIMATOR, DATA_DIR,
)
from ml_classification import (
    load_data, prepare_features, train_and_evaluate, FEATURE_COLS,
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

STATE_COLORS = {
    "nominal": "#2ca02c",
    "halo_growth": "#ff7f0e",
    "partial_interception": "#d62728",
}
MAT_COLORS = {"Al": "#1f77b4", "Cu": "#e377c2"}
LINE_STYLES = {3.0: "-", 5.0: "--", 8.0: ":"}
MARKERS = {3.0: "o", 5.0: "s", 8.0: "^"}


def plot_validation_panels(df, save_path):
    """Three-panel figure: scattering-angle validation, transmission vs
    thickness, and beam-state separation (Figures in Section 7.2-7.3)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Beam Halo Simulation — Validation Plots", fontsize=14, fontweight="bold")

    # Panel 1: simulated vs Highland-predicted scattering angle
    ax = axes[0]
    for mat, grp in df.groupby("material"):
        ax.scatter(grp["theta_highland_mrad"], grp["theta_rms_mrad"],
                   c=MAT_COLORS[mat], label=mat, alpha=0.8, s=60)
    lim = max(df["theta_highland_mrad"].max(), df["theta_rms_mrad"].max()) * 1.1
    ax.plot([0, lim], [0, lim], "k--", alpha=0.4, label="Perfect agreement")
    ax.set_xlabel("Highland Predicted θ₀ (mrad)")
    ax.set_ylabel("Simulated RMS θ (mrad)")
    ax.set_title("Scattering Angle:\nSimulation vs Highland Formula")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: transmission vs foil thickness
    ax = axes[1]
    for mat in MATERIALS:
        for ap in APERTURES:
            sub = df[(df["material"] == mat) & (df["aperture"] == ap)]
            sub = sub.groupby("thickness")["transmission"].mean().reset_index()
            ax.plot(sub["thickness"], sub["transmission"], color=MAT_COLORS[mat],
                    linestyle=LINE_STYLES[ap], marker=MARKERS[ap], label=f"{mat} r={ap}mm")
    ax.set_xlabel("Foil Thickness (mm)")
    ax.set_ylabel("Transmission Fraction")
    ax.set_title("Beam Transmission\nvs Foil Thickness")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: beam state separation
    ax = axes[2]
    for state, grp in df.groupby("beam_state"):
        ax.scatter(grp["aperture_fraction"], grp["transmission"], c=STATE_COLORS[state],
                   label=state.replace("_", " "), alpha=0.8, s=70,
                   edgecolors="white", linewidths=0.5)
    ax.axhline(0.95, color="gray", linestyle=":", alpha=0.5)
    ax.axhline(0.40, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(0.02, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(0.45, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Aperture Hit Fraction")
    ax.set_ylabel("Transmission Fraction")
    ax.set_title("Beam State Classification\n(dashed lines = label boundaries)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_beam_profiles(save_path):
    """Transverse beam profile at the downstream detector for the three
    representative conditions used in Section 7.2.3."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Transverse Beam Profile at Downstream Detector", fontsize=13, fontweight="bold")

    rng = np.random.default_rng(seed=99)
    cases = [
        ("Nominal\n(Al, 0.5mm, 500MeV, r=8mm)", "Al", 0.5, 500, 0.0, 0.0, 8.0),
        ("Halo Growth\n(Al, 2.0mm, 500MeV, r=8mm)", "Al", 2.0, 500, 0.0, 0.0, 8.0),
        ("Partial Interception\n(Cu, 2.0mm, 200MeV, r=3mm)", "Cu", 2.0, 200, 0.0, 0.0, 3.0),
    ]

    for ax, (title, mat, thick, energy, ox, oy, ap) in zip(axes, cases):
        p = compute_momentum(energy)
        th0 = highland_rms_angle(p, mat, thick)
        n = 1000

        x0 = rng.normal(ox, 0.5, n)
        y0 = rng.normal(oy, 0.5, n)
        ax0 = rng.normal(0, 1e-4, n)
        ay0 = rng.normal(0, 1e-4, n)
        dax = rng.normal(0, th0, n)
        day = rng.normal(0, th0, n)
        ax_p = ax0 + dax
        ay_p = ay0 + day

        x_d = x0 + ax_p * Z_DOWNSTREAM
        y_d = y0 + ay_p * Z_DOWNSTREAM
        r_c = np.sqrt((x0 + ax_p * Z_COLLIMATOR) ** 2 + (y0 + ay_p * Z_COLLIMATOR) ** 2)
        passed = r_c <= ap

        ax.scatter(x_d[passed], y_d[passed], s=3, alpha=0.4, color="#2ca02c", label="transmitted")
        ax.scatter(x_d[~passed], y_d[~passed], s=3, alpha=0.2, color="#d62728", label="intercepted")
        circ = plt.Circle((0, 0), ap, color="gray", fill=False, linestyle="--", linewidth=1.5)
        ax.add_patch(circ)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.grid(True, alpha=0.2)

        trans_frac = passed.sum() / n
        ax.text(0.97, 0.97, f"T={trans_frac:.3f}", transform=ax.transAxes, fontsize=9,
                va="top", ha="right", color="black",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        ax.legend(fontsize=7, markerscale=3, loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_confusion_matrices(results, y_test, class_names, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Confusion Matrices — Beam State Classification", fontsize=14, fontweight="bold")

    short_names = ["halo\ngrowth", "nominal", "partial\ninterception"]

    for ax, (name, (model, y_pred, acc)) in zip(axes.flat, results.items()):
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=short_names)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nAccuracy: {acc:.3f}", fontsize=11)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_feature_importance(results, save_path):
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336",
              "#00BCD4", "#795548", "#E91E63", "#607D8B", "#8BC34A",
              "#FF5722", "#9E9E9E", "#3F51B5"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle("Feature Importance — Detector-Level Observables", fontsize=13, fontweight="bold")

    for ax, name in zip(axes, ("Random Forest", "Gradient Boosting")):
        model = results[name][0]
        importances = model.feature_importances_
        indices = np.argsort(importances)
        sorted_feats = [FEATURE_COLS[i] for i in indices]
        sorted_imp = importances[indices]

        bars = ax.barh(sorted_feats, sorted_imp,
                        color=[colors[i % len(colors)] for i in indices], edgecolor="white")
        ax.set_xlabel("Feature Importance", fontsize=10)
        ax.set_title(name, fontsize=11)
        ax.set_xlim(0, max(importances) * 1.35)
        ax.grid(True, axis="x", alpha=0.3)
        for bar, imp in zip(bars, sorted_imp):
            ax.text(imp + max(importances) * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{imp:.4f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_cv_comparison(results, cv_scores, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    model_names = list(cv_scores.keys())
    means = [cv_scores[n].mean() for n in model_names]
    stds = [cv_scores[n].std() for n in model_names]
    test_accs = [results[n][2] for n in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, means, width, label="CV Accuracy (mean ± std)",
                    color="#1f77b4", alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + width / 2, test_accs, width, label="Test Set Accuracy",
                    color="#ff7f0e", alpha=0.85, edgecolor="white")
    ax.errorbar(x - width / 2, means, yerr=stds, fmt="none", color="black", capsize=5, linewidth=1.2)

    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Model Comparison — Cross-Validation vs Test Accuracy", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.4)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, mean, std in zip(bars1, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + std + 0.015,
                 f"{mean:.3f}", ha="center", va="bottom", fontsize=9)
    for bar, acc in zip(bars2, test_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.015,
                 f"{acc:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = load_data()
    plot_validation_panels(df, os.path.join(FIGURES_DIR, "diagnostic_plots.png"))
    plot_beam_profiles(os.path.join(FIGURES_DIR, "beam_profiles.png"))

    X_scaled, y_enc, class_names, scaler, le = prepare_features(df)
    results, cv_scores, X_test, y_test = train_and_evaluate(X_scaled, y_enc, class_names, verbose=False)

    plot_confusion_matrices(results, y_test, class_names, os.path.join(FIGURES_DIR, "confusion_matrices.png"))
    plot_feature_importance(results, os.path.join(FIGURES_DIR, "feature_importance.png"))
    plot_cv_comparison(results, cv_scores, os.path.join(FIGURES_DIR, "cv_comparison.png"))


if __name__ == "__main__":
    main()
