"""Select and evaluate stress-consistency loss for the raw multi-task NN."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_processing.data_processing import FEATURE_COLUMNS
from src.train_surrogates.classifiers.xgboost_classifier import (
    plot_cv_average_precision,
    plot_cv_recall,
    plot_safety_tradeoff,
)
from src.train_surrogates.nn.train_raw_feature_multitask import (
    STRESS_COLUMN,
    STRESS_LIMIT,
    TrainingConfig,
    cross_validate,
    disable_plot_grids,
    load_frame,
    run_training,
    summarize_cv,
)

CONSISTENCY_CONFIGS = {
    "v1_no_consistency": 0.0,
    "v2_weak_consistency": 0.25,
    "v2_medium_consistency": 1.0,
    "v2_strong_consistency": 3.0,
}


def stress_derived_probability(
    predicted_stress: np.ndarray,
    temperature_log: float,
) -> np.ndarray:
    logit = (
        np.log1p(STRESS_LIMIT) - np.log1p(np.maximum(predicted_stress, 0.0))
    ) / temperature_log
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))


def save_consistency_diagnostics(
    output_dir: Path,
    threshold: float,
    temperature_log: float,
) -> dict[str, float]:
    predictions_path = output_dir / "test_predictions.csv"
    predictions = pd.read_csv(predictions_path)
    classifier_probability = predictions["predicted_feasible_probability"].to_numpy()
    predicted_stress = predictions["predicted_stress"].to_numpy()
    stress_probability = stress_derived_probability(
        predicted_stress, temperature_log
    )
    disagreement = np.abs(classifier_probability - stress_probability)
    accepted = classifier_probability >= threshold

    predictions["stress_derived_feasible_probability"] = stress_probability
    predictions["absolute_consistency_disagreement"] = disagreement
    predictions.to_csv(predictions_path, index=False)

    diagnostics = {
        "mean_absolute_probability_disagreement": float(disagreement.mean()),
        "p95_absolute_probability_disagreement": float(
            np.quantile(disagreement, 0.95)
        ),
        "predicted_stress_above_335_but_accepted": int(
            ((predicted_stress > STRESS_LIMIT) & accepted).sum()
        ),
        "predicted_stress_above_500_but_accepted": int(
            ((predicted_stress > 500.0) & accepted).sum()
        ),
        "predicted_stress_above_1000_but_accepted": int(
            ((predicted_stress > 1000.0) & accepted).sum()
        ),
    }

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(predicted_stress, classifier_probability, s=24, alpha=0.4)
    ax.axvline(STRESS_LIMIT, linestyle="--", label="335 MPa stress boundary")
    ax.axhline(threshold, linestyle="--", label="Selected classifier threshold")
    ax.set_xscale("log")
    ax.set_xlabel("Predicted Max Hotspot Stress [MPa]")
    ax.set_ylabel("Classifier P(Feasible)")
    ax.set_title("Predicted Stress vs Feasibility Probability")
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_dir / "12_predicted_stress_vs_probability.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(stress_probability, classifier_probability, s=24, alpha=0.4)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect agreement")
    ax.set_xlabel("Stress-Derived P(Feasible)")
    ax.set_ylabel("Classifier P(Feasible)")
    ax.set_title("Stress and Classifier Probability Agreement")
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_dir / "13_consistency_probability_agreement.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(disagreement, bins=30)
    ax.set_xlabel("Absolute Probability Disagreement")
    ax.set_ylabel("Test Designs")
    ax.set_title("Stress–Feasibility Consistency Distribution")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_dir / "14_consistency_disagreement.png", dpi=200)
    plt.close(fig)
    return diagnostics


def save_three_model_comparison(
    output_dir: Path,
    consistency_summary: dict,
) -> None:
    sources = [
        (
            "xgboost_strong_regularization",
            Path("results/xgb_stress_baseline/baseline_classifier_summary.json"),
        ),
        (
            "raw_coupled_multitask_nn_v1",
            Path(
                "results/raw_feature_multitask_nn/"
                "raw_feature_multitask_nn_summary.json"
            ),
        ),
    ]
    summaries = []
    for name, path in sources:
        if path.exists():
            summaries.append((name, json.loads(path.read_text())))
    summaries.append((consistency_summary["model"], consistency_summary))

    rows = []
    for name, summary in summaries:
        metric = summary["test_metrics"]
        tail = summary["test_safety_tail"]
        rows.append({
            "model": name,
            "feasible_recall": metric["feasible_recall"],
            "false_feasible_rate": metric["false_feasible_rate"],
            "average_precision": metric["average_precision"],
            "roc_auc": metric["roc_auc"],
            "false_feasible_total": metric["fp"],
            "false_feasible_above_500_mpa": tail[
                "false_feasible_above_500_mpa"
            ],
            "false_feasible_above_1000_mpa": tail[
                "false_feasible_above_1000_mpa"
            ],
            "maximum_false_feasible_stress_mpa": tail[
                "maximum_false_feasible_stress_mpa"
            ],
        })
    pd.DataFrame(rows).to_csv(
        output_dir / "xgboost_v1_v2_test_comparison.csv", index=False
    )


def run_consistency_experiment(
    processed_dir: Path,
    output_dir: Path,
    n_splits: int,
    max_false_feasible_rate: float,
    base_config: TrainingConfig,
) -> dict:
    disable_plot_grids()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_frame = load_frame(processed_dir / "train.csv")

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    fold_tables = []
    for name, weight in CONSISTENCY_CONFIGS.items():
        print(f"\n{name}: lambda_consistency={weight}")
        config = replace(base_config, lambda_consistency=weight)
        folds = cross_validate(
            train_frame,
            config,
            n_splits,
            max_false_feasible_rate,
            device,
        )
        folds.insert(0, "configuration", name)
        fold_tables.append(folds)
        row = summarize_cv(folds).iloc[0].to_dict()
        row["model"] = name
        row["lambda_consistency"] = weight
        rows.append(row)

    all_folds = pd.concat(fold_tables, ignore_index=True)
    all_folds.to_csv(output_dir / "cv_fold_results.csv", index=False)
    comparison = pd.DataFrame(rows).sort_values(
        [
            "cv_false_feasible_above_1000_mpa_total",
            "cv_false_feasible_above_500_mpa_total",
            "cv_recall_mean",
            "cv_average_precision_mean",
        ],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)
    comparison.to_csv(output_dir / "cv_consistency_comparison.csv", index=False)
    plot_cv_recall(comparison, output_dir, model_family="Consistency NN")
    plot_cv_average_precision(comparison, output_dir)
    plot_safety_tradeoff(comparison, output_dir)

    selected_name = str(comparison.iloc[0]["model"])
    selected_weight = float(comparison.iloc[0]["lambda_consistency"])
    selected_config = replace(
        base_config, lambda_consistency=selected_weight
    )
    print(
        f"\nSelected {selected_name} with "
        f"lambda_consistency={selected_weight}"
    )
    summary = run_training(
        processed_dir=processed_dir,
        output_dir=output_dir,
        n_splits=n_splits,
        max_false_feasible_rate=max_false_feasible_rate,
        config=selected_config,
        skip_cv=True,
        model_name=selected_name,
        summary_filename="raw_feature_multitask_consistency_summary.json",
        checkpoint_filename="raw_feature_multitask_consistency.pt",
    )
    diagnostics = save_consistency_diagnostics(
        output_dir,
        summary["selected_probability_threshold"],
        selected_config.consistency_temperature_log,
    )
    summary["consistency_selection"] = {
        "ranking": [
            "minimum CV false feasible above 1000 MPa",
            "minimum CV false feasible above 500 MPa",
            "maximum CV feasible recall",
            "maximum CV average precision",
        ],
        "selected_configuration": selected_name,
        "candidate_weights": CONSISTENCY_CONFIGS,
    }
    summary["test_consistency_diagnostics"] = diagnostics
    (output_dir / "raw_feature_multitask_consistency_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    save_three_model_comparison(output_dir, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/raw_feature_multitask_nn_consistency"),
    )
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-false-feasible-rate", type=float, default=0.05)
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    run_consistency_experiment(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        n_splits=args.cv_folds,
        max_false_feasible_rate=args.max_false_feasible_rate,
        base_config=TrainingConfig(
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
        ),
    )
