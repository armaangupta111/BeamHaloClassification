"""
Beam Halo ML Classification — ColliderX
=========================================
Trains and evaluates four supervised classifiers (Random Forest, Gradient
Boosting, SVM, k-NN) to classify simulated beam conditions into one of
three states — nominal, halo_growth, partial_interception — using only
detector-level observables (Section 6 of the paper).

This module is a clean, script form of `notebooks/02_ml_classification.ipynb`.
Requires `data/beam_halo_dataset.csv`, produced by `src/simulation.py`.

Usage:
    python src/ml_classification.py
"""

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.inspection import permutation_importance

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "beam_halo_dataset.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "ml_results_summary.txt")

# ── Detector-observable feature set (Section 6.2) ──────────────────────
# Deliberately excludes raw simulation parameters (material, thickness,
# energy, offset, aperture radius) — a real beamline monitor would only
# have access to detector signals, not the underlying accelerator settings.
FEATURE_COLS = [
    "transmission",
    "loss_fraction",
    "aperture_fraction",
    "theta_rms_mrad",
    "x_rms",
    "y_rms",
    "pre_rms_r",
    "post_rms_r",
    "down_rms_r",
    "coll_rms_r",
    "halo_fraction",
    "asymmetry_x",
    "asymmetry_y",
]
TARGET_COL = "beam_state"

RANDOM_STATE = 42


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def prepare_features(df):
    """Build the standardized feature matrix and encoded labels."""
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = le.classes_

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_enc, class_names, scaler, le


def build_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM": SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE),
        "k-NN": KNeighborsClassifier(n_neighbors=7),
    }


def train_and_evaluate(X_scaled, y_enc, class_names, verbose=True):
    """
    Train/test split (80/20 stratified), fit all four models, evaluate on
    the held-out test set, and run 5-fold stratified cross-validation.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.20, random_state=RANDOM_STATE, stratify=y_enc
    )

    models = build_models()
    results = {}
    cv_scores = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    if verbose:
        print(f'{"Model":<22} {"Test Acc":>9} {"CV Mean":>9} {"CV Std":>8}')
        print("-" * 52)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cv = cross_val_score(model, X_scaled, y_enc, cv=skf, scoring="accuracy")

        results[name] = (model, y_pred, acc)
        cv_scores[name] = cv

        if verbose:
            print(f"{name:<22} {acc:>8.3f}  {cv.mean():>8.3f}  {cv.std():>7.3f}")

    return results, cv_scores, X_test, y_test


def print_classification_reports(results, y_test, class_names):
    for name, (model, y_pred, acc) in results.items():
        print("=" * 55)
        print(f"{name}  —  Test Accuracy: {acc:.4f}")
        print("=" * 55)
        print(classification_report(y_test, y_pred, target_names=class_names, digits=3))


def feature_importance_report(results, feature_cols=FEATURE_COLS):
    """Built-in (MDI) feature importance for the tree-based models."""
    report = {}
    for name in ("Random Forest", "Gradient Boosting"):
        model = results[name][0]
        importances = model.feature_importances_
        order = np.argsort(importances)[::-1]
        report[name] = [(feature_cols[i], float(importances[i])) for i in order]
    return report


def permutation_importance_report(results, X_test, y_test, feature_cols=FEATURE_COLS, n_repeats=30):
    """Permutation importance on the held-out test set."""
    report = {}
    for name in ("Random Forest", "Gradient Boosting"):
        model = results[name][0]
        perm = permutation_importance(
            model, X_test, y_test, n_repeats=n_repeats, random_state=RANDOM_STATE
        )
        order = np.argsort(perm.importances_mean)[::-1]
        report[name] = [
            (feature_cols[i], float(perm.importances_mean[i]), float(perm.importances_std[i]))
            for i in order
        ]
    return report


def write_summary(df, results, cv_scores, y_test, class_names, path=SUMMARY_PATH):
    lines = []
    lines.append("BEAM STATE CLASSIFICATION — ML RESULTS SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Dataset: {len(df)} conditions, {len(FEATURE_COLS)} features")
    lines.append("Train/test split: 80/20, stratified")
    lines.append("Cross-validation: 5-fold stratified")
    lines.append("")
    lines.append("Class distribution:")
    for cls, cnt in df["beam_state"].value_counts().items():
        lines.append(f"  {cls:25s}: {cnt} ({100 * cnt / len(df):.1f}%)")
    lines.append("")
    lines.append(f'{"Model":<22} {"Test Acc":>9} {"CV Mean":>9} {"CV Std":>8}')
    lines.append("-" * 52)
    for name in results:
        acc = results[name][2]
        cv = cv_scores[name]
        lines.append(f"{name:<22} {acc:>9.4f} {cv.mean():>9.4f} {cv.std():>8.4f}")
    lines.append("")

    for name, (model, y_pred, acc) in results.items():
        lines.append(f"{name} — per-class report:")
        lines.append(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    summary_text = "\n".join(lines)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(summary_text)
    return summary_text


def main():
    df = load_data()
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df["beam_state"].value_counts().to_string())
    print()

    X_scaled, y_enc, class_names, scaler, le = prepare_features(df)
    results, cv_scores, X_test, y_test = train_and_evaluate(X_scaled, y_enc, class_names)

    print()
    print_classification_reports(results, y_test, class_names)

    print("Feature importance (MDI):")
    for name, ranked in feature_importance_report(results).items():
        print(f"  {name}:")
        for feat, score in ranked:
            print(f"    {feat:20s} {score:.4f}")

    summary_text = write_summary(df, results, cv_scores, y_test, class_names)
    print(f"\nSummary saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
