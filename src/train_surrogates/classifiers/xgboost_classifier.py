"""
Train and evaluate baseline XGBoost classifiers for BWB stress feasibility.

Classification definition
-------------------------
feasible = 1  -> Max Hotspot Stress <= 335 MPa
infeasible = 0 -> Max Hotspot Stress > 335 MPa

The dangerous error is therefore:

    FALSE FEASIBLE = predicted feasible, actually infeasible
                   = false positive (FP)

Workflow
--------
1. Load train / val / test datasets created by the preprocessing script.
2. Use ONLY the original 24 raw features.
3. Cross-validate the retained strong-regularization configuration on TRAIN.
4. Fit that configuration on the full TRAIN set.
6. Tune the classification threshold using VALIDATION only.
7. Evaluate TEST exactly once.
8. Save:
       - CV results
       - validation threshold results
       - test metrics
       - plots
       - trained XGBoost model
       - selected threshold
       - feature importance
"""

from __future__ import annotations

import sys
from pathlib import Path
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

STRESS_COLUMN = "Max Hotspot Stress"
STRESS_LIMIT = 335.0
RANDOM_STATE = 42
SCALE_POS_WEIGHT = 3837 / 5671

FEATURE_COLUMNS = [
    "C2/C1",
    "C3/C1",
    "C4/C1",
    "B1/C1",
    "B2/C1",
    "B3/C1",
    "X3/C1",
    "S1",
    "S3",
    "C1",
    "Altitude",
    "KCAS",
    "AOA",
    "Skin Thickness",
    "Front Spar Chord %",
    "Rear Spar Chord %",
    "Spar Thickness",
    "# of Ribs",
    "Rib Thickness",
    "Wingbox Cutout",
    "# of Fuselage Ribs",
    "# of Fuselage Spars",
    "Fuselage Struct Thickness",
    "Fuselage Struct Width",
]


# ---------------------------------------------------------------------
# Candidate XGBoost configurations
# ---------------------------------------------------------------------

# These intentionally explore:
# - tree depth
# - learning rate
# - child regularization
# - row subsampling
# - column subsampling
# - L1/L2 regularization
#
# n_estimators is deliberately high because early stopping determines how
# many boosting rounds are actually useful.

MODEL_CONFIGS: dict[str, dict[str, Any]] = {

    "baseline": {
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },

    "shallow_regularized": {
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 3,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
        "gamma": 0.0,
    },

    "medium_regularized": {
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_child_weight": 3,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
        "gamma": 0.0,
    },

    "deep_regularized": {
        "max_depth": 8,
        "learning_rate": 0.03,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 3.0,
        "gamma": 0.05,
    },

    "very_shallow": {
        "max_depth": 2,
        "learning_rate": 0.05,
        "min_child_weight": 2,
        "subsample": 0.9,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },

    "slow_learning": {
        "max_depth": 5,
        "learning_rate": 0.02,
        "min_child_weight": 3,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
        "gamma": 0.0,
    },

    "strong_regularization": {
        "max_depth": 8,
        "learning_rate": 0.04,
        "min_child_weight": 7,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "gamma": 0.1,
        # Feasible is class 1. This training-split ratio reduces its gradient
        # weight relative to the safety-critical infeasible class.
        "scale_pos_weight": SCALE_POS_WEIGHT,
    },

    "high_column_sampling": {
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_child_weight": 3,
        "subsample": 0.85,
        "colsample_bytree": 0.65,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
        "gamma": 0.0,
    },
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def load_split(
    path: Path,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:

    df = pd.read_csv(path)

    missing = set(
        FEATURE_COLUMNS + [STRESS_COLUMN]
    ) - set(df.columns)

    if missing:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing)}"
        )

    X = df[FEATURE_COLUMNS].copy()

    if feature_builder is not None:
        X = feature_builder(X)

    if X.columns.duplicated().any():
        duplicates = X.columns[X.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate model feature columns: {duplicates}")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{path} produced non-finite model features")

    stress = df[STRESS_COLUMN].to_numpy(dtype=float)

    # Positive class = feasible
    y = (stress <= STRESS_LIMIT).astype(np.int32)

    return X, y, stress


def make_classifier(
    params: dict[str, Any],
    random_state: int,
) -> xgb.XGBClassifier:

    return xgb.XGBClassifier(
        objective="binary:logistic",

        # Large upper bound; early stopping determines useful tree count.
        n_estimators=3000,

        tree_method="hist",

        eval_metric="aucpr",

        early_stopping_rounds=75,

        random_state=random_state,

        n_jobs=-1,

        verbosity=0,

        **params,
    )


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def classification_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:

    y_pred = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    # Fraction of genuinely infeasible designs incorrectly accepted.
    false_feasible_rate = fp / (fp + tn) if (fp + tn) else 0.0

    # Of all designs accepted as feasible, what fraction are actually unsafe?
    unsafe_acceptance_fraction = (
        fp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "threshold": float(threshold),

        "accuracy": accuracy_score(y_true, y_pred),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),

        "feasible_precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "feasible_recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "feasible_f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "infeasible_specificity": specificity,

        "false_feasible_rate": false_feasible_rate,

        "unsafe_acceptance_fraction": unsafe_acceptance_fraction,

        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# ---------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------

def evaluate_thresholds(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> pd.DataFrame:

    thresholds = np.linspace(0.01, 0.99, 199)

    rows = []

    for threshold in thresholds:
        rows.append(
            classification_metrics(
                y_true,
                probability,
                threshold,
            )
        )

    return pd.DataFrame(rows)


def select_threshold(
    y_true: np.ndarray,
    probability: np.ndarray,
    max_false_feasible_rate: float,
) -> tuple[float, pd.DataFrame]:
    """
    Select the threshold that maximizes feasible recall while keeping
    dangerous false-feasible predictions below the specified rate.
    """

    table = evaluate_thresholds(
        y_true,
        probability,
    )

    acceptable = table[
        table["false_feasible_rate"]
        <= max_false_feasible_rate
    ].copy()

    if acceptable.empty:
        # If nothing satisfies the desired safety requirement,
        # choose the lowest-FPR solution.
        selected = (
            table
            .sort_values(
                [
                    "false_feasible_rate",
                    "feasible_recall",
                ],
                ascending=[True, False],
            )
            .iloc[0]
        )

    else:
        # Among sufficiently safe classifiers:
        # 1. maximize feasible recall
        # 2. maximize precision
        # 3. minimize false feasible rate
        selected = (
            acceptable
            .sort_values(
                [
                    "feasible_recall",
                    "feasible_precision",
                    "false_feasible_rate",
                ],
                ascending=[False, False, True],
            )
            .iloc[0]
        )

    return float(selected["threshold"]), table


# ---------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------

def cross_validate_configuration(
    name: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    stress: np.ndarray,
    n_splits: int,
    max_false_feasible_rate: float,
    random_state: int,
) -> tuple[dict[str, float], list[int]]:

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    fold_results = []
    best_iterations = []
    fold_safety_tails = []

    for fold, (train_idx, fold_val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):

        X_train = X.iloc[train_idx]
        y_train = y[train_idx]

        X_fold_val = X.iloc[fold_val_idx]
        y_fold_val = y[fold_val_idx]

        model = make_classifier(
            params,
            random_state=random_state + fold,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[
                (X_fold_val, y_fold_val)
            ],
            verbose=False,
        )

        probability = model.predict_proba(
            X_fold_val
        )[:, 1]

        threshold, _ = select_threshold(
            y_fold_val,
            probability,
            max_false_feasible_rate,
        )

        metrics = classification_metrics(
            y_fold_val,
            probability,
            threshold,
        )

        metrics["roc_auc"] = roc_auc_score(
            y_fold_val,
            probability,
        )

        metrics["average_precision"] = (
            average_precision_score(
                y_fold_val,
                probability,
            )
        )

        metrics["fold"] = fold

        fold_results.append(metrics)

        fold_safety_tails.append(
            safety_tail_summary(
                stress[fold_val_idx],
                probability,
                threshold,
            )
        )

        best_iterations.append(
            int(model.best_iteration + 1)
        )

    fold_df = pd.DataFrame(fold_results)

    result = {
        "model": name,

        "cv_recall_mean":
            fold_df["feasible_recall"].mean(),

        "cv_recall_std":
            fold_df["feasible_recall"].std(),

        "cv_false_feasible_rate_mean":
            fold_df["false_feasible_rate"].mean(),

        "cv_false_feasible_rate_std":
            fold_df["false_feasible_rate"].std(),

        "cv_precision_mean":
            fold_df["feasible_precision"].mean(),

        "cv_precision_std":
            fold_df["feasible_precision"].std(),

        "cv_average_precision_mean":
            fold_df["average_precision"].mean(),

        "cv_average_precision_std":
            fold_df["average_precision"].std(),

        "cv_roc_auc_mean":
            fold_df["roc_auc"].mean(),

        "cv_roc_auc_std":
            fold_df["roc_auc"].std(),

        "median_best_iteration":
            int(np.median(best_iterations)),

        "cv_false_feasible_above_500_mpa_total": int(
            sum(
                tail["false_feasible_above_500_mpa"]
                for tail in fold_safety_tails
            )
        ),

        "cv_false_feasible_above_1000_mpa_total": int(
            sum(
                tail["false_feasible_above_1000_mpa"]
                for tail in fold_safety_tails
            )
        ),

        "cv_maximum_false_feasible_stress_mpa": float(
            max(
                tail["maximum_false_feasible_stress_mpa"]
                for tail in fold_safety_tails
            )
        ),
    }

    print(
        f"{name:25s} | "
        f"recall={result['cv_recall_mean']:.4f} | "
        f"false-feasible={result['cv_false_feasible_rate_mean']:.4f} | "
        f"AP={result['cv_average_precision_mean']:.4f} | "
        f"AUC={result['cv_roc_auc_mean']:.4f}"
    )

    return result, best_iterations


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------

def plot_cv_recall(
    results: pd.DataFrame,
    output_dir: Path,
    model_family: str = "XGBoost",
) -> None:

    ordered = results.sort_values(
        "cv_recall_mean",
        ascending=False,
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        ordered["model"],
        ordered["cv_recall_mean"],
        yerr=ordered["cv_recall_std"],
        capsize=4,
    )

    ax.set_ylabel(
        "Feasible Recall at Safety-Constrained Threshold"
    )
    ax.set_xlabel("Hyperparameter Configuration")

    ax.set_title(
        f"{model_family} Hyperparameter Comparison\n"
        "Higher recall is better after controlling false-feasible rate"
    )

    ax.tick_params(
        axis="x",
        rotation=40,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "01_cv_feasible_recall.png",
        dpi=200,
    )

    plt.close(fig)


def plot_cv_average_precision(
    results: pd.DataFrame,
    output_dir: Path,
) -> None:

    ordered = results.sort_values(
        "cv_average_precision_mean",
        ascending=False,
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        ordered["model"],
        ordered["cv_average_precision_mean"],
        yerr=ordered["cv_average_precision_std"],
        capsize=4,
    )

    ax.set_ylabel("Average Precision")
    ax.set_xlabel("Hyperparameter Configuration")

    ax.set_title(
        "Cross-Validated Probability Ranking Performance"
    )

    ax.tick_params(
        axis="x",
        rotation=40,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "02_cv_average_precision.png",
        dpi=200,
    )

    plt.close(fig)


def plot_safety_tradeoff(
    results: pd.DataFrame,
    output_dir: Path,
) -> None:

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        results["cv_false_feasible_rate_mean"],
        results["cv_recall_mean"],
        s=90,
    )

    for _, row in results.iterrows():
        ax.annotate(
            row["model"],
            (
                row["cv_false_feasible_rate_mean"],
                row["cv_recall_mean"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel(
        "Mean False-Feasible Rate\n"
        "(lower is safer)"
    )

    ax.set_ylabel(
        "Mean Feasible Recall\n"
        "(higher preserves more valid designs)"
    )

    ax.set_title(
        "Safety vs Search-Space Retention"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "03_cv_safety_tradeoff.png",
        dpi=200,
    )

    plt.close(fig)


def plot_threshold_tradeoff(
    table: pd.DataFrame,
    chosen_threshold: float,
    max_false_feasible_rate: float,
    output_dir: Path,
    threshold_axis_label: str = (
        "Probability Threshold for Declaring Feasible"
    ),
) -> None:

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        table["threshold"],
        table["feasible_recall"],
        label="Feasible recall",
    )

    ax.plot(
        table["threshold"],
        table["false_feasible_rate"],
        label="False-feasible rate",
    )

    ax.plot(
        table["threshold"],
        table["unsafe_acceptance_fraction"],
        label="Unsafe fraction among accepted designs",
    )

    ax.axvline(
        chosen_threshold,
        linestyle="--",
        label=f"Selected threshold = {chosen_threshold:.3f}",
    )

    ax.axhline(
        max_false_feasible_rate,
        linestyle=":",
        label=(
            "Maximum allowed false-feasible rate "
            f"= {max_false_feasible_rate:.1%}"
        ),
    )

    ax.set_xlabel(threshold_axis_label)

    ax.set_ylabel("Metric")

    ax.set_title(
        "Validation Threshold Trade-off"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "04_validation_threshold_tradeoff.png",
        dpi=200,
    )

    plt.close(fig)


def plot_roc(
    y_true: np.ndarray,
    probability: np.ndarray,
    output_dir: Path,
) -> None:

    fpr, tpr, _ = roc_curve(
        y_true,
        probability,
    )

    auc = roc_auc_score(
        y_true,
        probability,
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot(
        fpr,
        tpr,
        label=f"ROC AUC = {auc:.4f}",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Test ROC Curve"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "05_test_roc.png",
        dpi=200,
    )

    plt.close(fig)


def plot_precision_recall(
    y_true: np.ndarray,
    probability: np.ndarray,
    output_dir: Path,
) -> None:

    precision, recall, _ = precision_recall_curve(
        y_true,
        probability,
    )

    ap = average_precision_score(
        y_true,
        probability,
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot(
        recall,
        precision,
        label=f"Average Precision = {ap:.4f}",
    )

    ax.set_xlabel("Feasible Recall")
    ax.set_ylabel("Feasible Precision")

    ax.set_title(
        "Test Precision-Recall Curve"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "06_test_precision_recall.png",
        dpi=200,
    )

    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> None:

    pred = (
        probability >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(cm)

    fig.colorbar(
        image,
        ax=ax,
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        [
            "Pred. Infeasible",
            "Pred. Feasible",
        ]
    )

    ax.set_yticklabels(
        [
            "Actual Infeasible",
            "Actual Feasible",
        ]
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    ax.set_title(
        f"Test Confusion Matrix\n"
        f"threshold = {threshold:.3f}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "07_test_confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)

def plot_misclassification_distance(
    stress: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    output_dir: Path,
    filename: str = "10_misclassification_distance.png",
) -> None:

    actual_feasible = stress <= STRESS_LIMIT
    predicted_feasible = probability >= threshold

    false_feasible = (~actual_feasible) & predicted_feasible
    false_infeasible = actual_feasible & (~predicted_feasible)

    ff_distance = np.abs(
        stress[false_feasible] - STRESS_LIMIT
    )

    fi_distance = np.abs(
        stress[false_infeasible] - STRESS_LIMIT
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    if len(ff_distance):
        ax.hist(
            ff_distance,
            bins=25,
            alpha=0.65,
            label="False feasible",
        )

    if len(fi_distance):
        ax.hist(
            fi_distance,
            bins=25,
            alpha=0.50,
            label="False infeasible",
        )

    ax.set_xlabel(
        "Distance from 335 MPa Boundary [MPa]"
    )

    ax.set_ylabel(
        "Number of Misclassified Designs"
    )

    ax.set_title(
        "How Far From the Structural Boundary Do Errors Occur?"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=250,
    )

    plt.close(fig)

def plot_feature_importance(
    model: xgb.XGBClassifier,
    output_dir: Path,
    title: str = "Baseline Stress Classifier Feature Importance",
) -> pd.DataFrame:

    booster = model.get_booster()

    importance = booster.get_score(
        importance_type="gain"
    )

    rows = []

    feature_names = booster.feature_names or FEATURE_COLUMNS

    for feature in feature_names:
        rows.append(
            {
                "feature": feature,
                "gain": float(
                    importance.get(feature, 0.0)
                ),
            }
        )

    importance_df = (
        pd.DataFrame(rows)
        .sort_values(
            "gain",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance_df.to_csv(
        output_dir / "feature_importance_gain.csv",
        index=False,
    )

    top = importance_df.head(20).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.barh(
        top["feature"],
        top["gain"],
    )

    ax.set_xlabel(
        "XGBoost Gain Importance"
    )

    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(
        output_dir / "08_feature_importance_gain.png",
        dpi=200,
    )

    plt.close(fig)

    return importance_df

def plot_stress_vs_probability(
    stress: np.ndarray,
    probability: np.ndarray,    
    threshold: float,
    output_dir: Path,
    filename: str = "09_test_stress_vs_probability.png",
    score_label: str = "Predicted P(Feasible)",
) -> None:

    actual_feasible = stress <= STRESS_LIMIT
    predicted_feasible = probability >= threshold

    true_feasible = actual_feasible & predicted_feasible
    true_infeasible = (~actual_feasible) & (~predicted_feasible)

    false_feasible = (~actual_feasible) & predicted_feasible
    false_infeasible = actual_feasible & (~predicted_feasible)

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.scatter(
        stress[true_feasible],
        probability[true_feasible],
        s=25,
        alpha=0.45,
        label="True feasible",
    )

    ax.scatter(
        stress[true_infeasible],
        probability[true_infeasible],
        s=25,
        alpha=0.45,
        label="True infeasible",
    )

    ax.scatter(
        stress[false_feasible],
        probability[false_feasible],
        s=75,
        marker="X",
        label="FALSE FEASIBLE",
    )

    ax.scatter(
        stress[false_infeasible],
        probability[false_infeasible],
        s=60,
        marker="x",
        label="False infeasible",
    )

    # Actual physics boundary
    ax.axvline(
        STRESS_LIMIT,
        linestyle="--",
        label=f"Stress limit = {STRESS_LIMIT:.0f} MPa",
    )

    # Classification threshold
    ax.axhline(
        threshold,
        linestyle="--",
        label=f"Probability threshold = {threshold:.3f}",
    )

    ax.set_xlabel("Actual Max Hotspot Stress [MPa]")
    ax.set_ylabel(score_label)

    ax.set_title(
        "Stress Feasibility Classification Errors\n"
        "Errors far from 335 MPa are more concerning"
    )

    ax.set_ylim(-0.02, 1.02)

    ax.legend(
        loc="best",
        fontsize=9,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=250,
    )

    plt.close(fig)
def save_misclassified_designs(
    X: pd.DataFrame,
    stress: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> pd.DataFrame:

    actual_feasible = stress <= STRESS_LIMIT
    predicted_feasible = probability >= threshold

    error_type = np.full(
        len(stress),
        "correct",
        dtype=object,
    )

    error_type[
        (~actual_feasible) & predicted_feasible
    ] = "false_feasible"

    error_type[
        actual_feasible & (~predicted_feasible)
    ] = "false_infeasible"

    result = X.copy()

    result["actual_stress_mpa"] = stress

    result["distance_from_335_mpa"] = np.abs(
        stress - STRESS_LIMIT
    )

    result["actual_feasible"] = (
        actual_feasible.astype(int)
    )

    result["predicted_probability_feasible"] = (
        probability
    )

    result["predicted_feasible"] = (
        predicted_feasible.astype(int)
    )

    result["classification"] = error_type

    errors = result[
        result["classification"] != "correct"
    ].copy()

    # Put the most disturbing errors first
    errors = errors.sort_values(
        "distance_from_335_mpa",
        ascending=False,
    )

    errors.to_csv(
        output_dir / "misclassified_test_designs.csv",
        index=False,
    )

    return errors

def boundary_error_summary(
    stress: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    boundary_width: float = 100.0,
) -> dict[str, float]:

    actual_feasible = stress <= STRESS_LIMIT
    predicted_feasible = probability >= threshold

    incorrect = actual_feasible != predicted_feasible

    distance = np.abs(
        stress - STRESS_LIMIT
    )

    errors_near = incorrect & (
        distance <= boundary_width
    )

    errors_far = incorrect & (
        distance > boundary_width
    )

    false_feasible = (
        (~actual_feasible)
        & predicted_feasible
    )

    false_feasible_far = (
        false_feasible
        & (distance > boundary_width)
    )

    n_errors = incorrect.sum()
    n_false_feasible = false_feasible.sum()

    return {
        "total_errors":
            int(n_errors),

        "errors_within_boundary_band":
            int(errors_near.sum()),

        "errors_outside_boundary_band":
            int(errors_far.sum()),

        "fraction_errors_near_boundary":
            float(
                errors_near.sum() / n_errors
            )
            if n_errors else 0.0,

        "false_feasible_total":
            int(n_false_feasible),

        "false_feasible_far_from_boundary":
            int(false_feasible_far.sum()),

        "fraction_false_feasible_far":
            float(
                false_feasible_far.sum()
                / n_false_feasible
            )
            if n_false_feasible else 0.0,
    }


def safety_tail_summary(
    stress: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Summarize severe unsafe acceptances beyond useful stress cutoffs."""
    actual_infeasible = stress > STRESS_LIMIT
    false_feasible = actual_infeasible & (probability >= threshold)
    infeasible_count = int(actual_infeasible.sum())
    false_feasible_count = int(false_feasible.sum())

    result: dict[str, float] = {
        "false_feasible_above_500_mpa": int(
            (false_feasible & (stress > 500.0)).sum()
        ),
        "false_feasible_above_1000_mpa": int(
            (false_feasible & (stress > 1000.0)).sum()
        ),
        "maximum_false_feasible_stress_mpa": float(
            stress[false_feasible].max()
        ) if false_feasible_count else 0.0,
    }

    for cutoff in (500, 1000):
        count = result[f"false_feasible_above_{cutoff}_mpa"]
        result[f"rate_above_{cutoff}_mpa_among_infeasible"] = float(
            count / infeasible_count
        ) if infeasible_count else 0.0
        result[f"fraction_above_{cutoff}_mpa_among_false_feasible"] = float(
            count / false_feasible_count
        ) if false_feasible_count else 0.0

    return result

# ---------------------------------------------------------------------
# Main training workflow
# ---------------------------------------------------------------------

def run_training(
    processed_dir: Path,
    output_dir: Path,
    n_splits: int,
    max_false_feasible_rate: float,
    *,
    model_configs: dict[str, dict[str, Any]] | None = None,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    summary_filename: str = "baseline_classifier_summary.json",
    model_filename: str = "xgb_stress_feasibility_baseline.json",
    feature_importance_title: str = (
        "Baseline Stress Classifier Feature Importance"
    ),
    summary_metadata: dict[str, Any] | None = None,
    ranking_columns: list[str] | None = None,
    ranking_ascending: list[bool] | None = None,
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------

    X_train, y_train, stress_train = load_split(
        processed_dir / "train.csv",
        feature_builder=feature_builder,
    )

    X_val, y_val, stress_val = load_split(
        processed_dir / "val.csv",
        feature_builder=feature_builder,
    )

    X_test, y_test, stress_test = load_split(
        processed_dir / "test.csv",
        feature_builder=feature_builder,
    )

    active_model_configs = model_configs or MODEL_CONFIGS

    print("\nDataset sizes")
    print("-" * 50)

    print(f"Train:      {len(X_train):6d}")
    print(f"Validation: {len(X_val):6d}")
    print(f"Test:       {len(X_test):6d}")

    print("\nClass balance")
    print("-" * 50)

    for name, y in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:
        print(
            f"{name:12s}: "
            f"{y.mean():.2%} feasible | "
            f"{1-y.mean():.2%} infeasible"
        )

    # -------------------------------------------------------------
    # Hyperparameter comparison using TRAIN only
    # -------------------------------------------------------------

    print("\nCross-validating hyperparameter configurations")
    print("-" * 100)

    cv_results = []

    config_iterations: dict[str, list[int]] = {}

    for name, params in active_model_configs.items():

        result, best_iterations = (
            cross_validate_configuration(
                name=name,
                params=params,
                X=X_train,
                y=y_train,
                stress=stress_train,
                n_splits=n_splits,
                max_false_feasible_rate=(
                    max_false_feasible_rate
                ),
                random_state=RANDOM_STATE,
            )
        )

        cv_results.append(result)

        config_iterations[name] = best_iterations

    results_df = pd.DataFrame(
        cv_results
    )

    # Main ranking:
    # 1. maximize safety-constrained recall
    # 2. maximize average precision
    # 3. minimize dangerous false-feasible rate

    ranking_columns = ranking_columns or [
        "cv_recall_mean",
        "cv_average_precision_mean",
        "cv_false_feasible_rate_mean",
    ]
    ranking_ascending = ranking_ascending or [False, False, True]
    if len(ranking_columns) != len(ranking_ascending):
        raise ValueError(
            "ranking_columns and ranking_ascending must have equal lengths"
        )
    results_df = results_df.sort_values(
        ranking_columns,
        ascending=ranking_ascending,
    ).reset_index(drop=True)

    results_df.to_csv(
        output_dir /
        "cv_hyperparameter_comparison.csv",
        index=False,
    )

    print("\nHyperparameter ranking")
    print("-" * 100)

    print(
        results_df[
            [
                "model",
                "cv_recall_mean",
                "cv_false_feasible_rate_mean",
                "cv_precision_mean",
                "cv_average_precision_mean",
                "cv_roc_auc_mean",
                "median_best_iteration",
            ]
        ].to_string(index=False)
    )

    best_name = results_df.iloc[0]["model"]

    best_params = active_model_configs[
        best_name
    ]

    print(
        f"\nSelected configuration: "
        f"{best_name}"
    )

    print(
        json.dumps(
            best_params,
            indent=2,
        )
    )

    # -------------------------------------------------------------
    # Hyperparameter comparison plots
    # -------------------------------------------------------------

    plot_cv_recall(
        results_df,
        output_dir,
    )

    plot_cv_average_precision(
        results_df,
        output_dir,
    )

    plot_safety_tradeoff(
        results_df,
        output_dir,
    )

    # -------------------------------------------------------------
    # Fit best model using TRAIN.
    #
    # Validation is used for early stopping.
    # -------------------------------------------------------------

    final_model = make_classifier(
        best_params,
        random_state=RANDOM_STATE,
    )

    final_model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_val, y_val)
        ],
        verbose=False,
    )

    print(
        f"\nBest boosting iteration: "
        f"{final_model.best_iteration + 1}"
    )

    # -------------------------------------------------------------
    # Tune decision threshold using VALIDATION
    # -------------------------------------------------------------

    val_probability = (
        final_model.predict_proba(
            X_val
        )[:, 1]
    )

    threshold, threshold_table = (
        select_threshold(
            y_val,
            val_probability,
            max_false_feasible_rate,
        )
    )

    threshold_table.to_csv(
        output_dir /
        "validation_threshold_sweep.csv",
        index=False,
    )

    val_metrics = classification_metrics(
        y_val,
        val_probability,
        threshold,
    )

    val_metrics[
        "roc_auc"
    ] = roc_auc_score(
        y_val,
        val_probability,
    )

    val_metrics[
        "average_precision"
    ] = average_precision_score(
        y_val,
        val_probability,
    )

    print(
        f"\nSelected probability threshold: "
        f"{threshold:.4f}"
    )

    print("\nValidation metrics")
    print("-" * 60)

    for key, value in val_metrics.items():
        print(
            f"{key:35s}: {value}"
        )

    plot_threshold_tradeoff(
        threshold_table,
        threshold,
        max_false_feasible_rate,
        output_dir,
    )

    # -------------------------------------------------------------
    # FINAL TEST EVALUATION
    #
    # Do not modify model or threshold after this point based on test.
    # -------------------------------------------------------------

    test_probability = (
        final_model.predict_proba(
            X_test
        )[:, 1]
    )

    test_metrics = classification_metrics(
        y_test,
        test_probability,
        threshold,
    )

    test_metrics[
        "roc_auc"
    ] = roc_auc_score(
        y_test,
        test_probability,
    )

    test_metrics[
        "average_precision"
    ] = average_precision_score(
        y_test,
        test_probability,
    )

    boundary_summary = boundary_error_summary(
        stress_test,
        test_probability,
        threshold,
        boundary_width=100.0,
    )

    test_safety_tail = safety_tail_summary(
        stress_test,
        test_probability,
        threshold,
    )

    print("\nFINAL TEST METRICS")
    print("=" * 60)

    for key, value in test_metrics.items():
        print(
            f"{key:35s}: {value}"
        )

    # -------------------------------------------------------------
    # Save predictions
    # -------------------------------------------------------------

    predictions = X_test.copy()

    predictions[
        "actual_feasible"
    ] = y_test

    predictions[
        "predicted_feasible_probability"
    ] = test_probability

    predictions[
        "predicted_feasible"
    ] = (
        test_probability >= threshold
    ).astype(int)

    predictions.to_csv(
        output_dir /
        "test_predictions.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Save metrics / configuration
    # -------------------------------------------------------------

    summary = {
        "positive_class":
            "feasible (stress <= 335 MPa)",

        "stress_limit_mpa":
            STRESS_LIMIT,

        "best_configuration":
            best_name,

        "hyperparameters":
            best_params,

        "best_iteration":
            int(
                final_model.best_iteration + 1
            ),

        "selected_probability_threshold":
            float(threshold),

        "maximum_allowed_false_feasible_rate":
            max_false_feasible_rate,

        "number_of_raw_features": len(FEATURE_COLUMNS),

        "number_of_model_features": len(X_train.columns),

        "model_feature_columns": X_train.columns.tolist(),

        "validation_metrics":
            val_metrics,

        "test_metrics":
            test_metrics,

        "test_boundary_errors":
            boundary_summary,

        "test_safety_tail":
            test_safety_tail,
    }

    if summary_metadata:
        summary.update(summary_metadata)

    (
        output_dir /
        summary_filename
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    # -------------------------------------------------------------
    # Save model
    # -------------------------------------------------------------

    final_model.save_model(
        output_dir /
        model_filename
    )

    # -------------------------------------------------------------
    # Test plots
    # -------------------------------------------------------------

    plot_roc(
        y_test,
        test_probability,
        output_dir,
    )

    plot_precision_recall(
        y_test,
        test_probability,
        output_dir,
    )

    plot_confusion_matrix(
        y_test,
        test_probability,
        threshold,
        output_dir,
    )

    plot_stress_vs_probability(
    stress_test,
    test_probability,
    threshold,
    output_dir,
)

    plot_feature_importance(
        final_model,
        output_dir,
        title=feature_importance_title,
    )

    plot_misclassification_distance(
        stress_test,
        test_probability,
        threshold,
        output_dir,
    )

    errors = save_misclassified_designs(
        X_test,
        stress_test,
        test_probability,
        threshold,
        output_dir,
    )

    print("\nMost severe classification errors")
    print("-" * 80)

    print(
        errors[
            [
                "actual_stress_mpa",
                "distance_from_335_mpa",
                "predicted_probability_feasible",
                "classification",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )
    print("\nBoundary error analysis")
    print("-" * 60)

    for key, value in boundary_summary.items():
        print(f"{key:40s}: {value}")

    print("\nSevere false-feasible analysis")
    print("-" * 60)

    for key, value in test_safety_tail.items():
        print(f"{key:50s}: {value}")

    print(
        f"\nAll results written to: "
        f"{output_dir.resolve()}"
    )


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/xgb_stress_baseline"
        ),
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-false-feasible-rate",
        type=float,
        default=0.05,
        help=(
            "Maximum fraction of actually infeasible "
            "designs allowed to be predicted feasible. "
            "Default = 0.05."
        ),
    )

    args = parser.parse_args()

    run_training(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        n_splits=args.cv_folds,
        max_false_feasible_rate=(
            args.max_false_feasible_rate
        ),
        model_configs={
            "strong_regularization": MODEL_CONFIGS["strong_regularization"]
        },
    )
