"""Train and evaluate the raw-feature coupled multi-task neural surrogate.

The stress classifier uses the same split, positive-class convention, 5% false-
feasible constraint, threshold sweep, and classification metrics as the retained
XGBoost classifier. The test split is evaluated only after fitting and validation
threshold selection are complete.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_processing.data_processing import FEATURE_COLUMNS
from src.train_surrogates.nn.raw_feature_multitask import (
    BWBMultiHeadNN,
    DEFAULT_MONOTONIC_FEATURES,
    MultiTaskLoss,
    counterfactual_monotonicity_loss,
    monotonic_violation_rates,
)
from src.train_surrogates.classifiers.xgboost_classifier import (
    STRESS_COLUMN,
    STRESS_LIMIT,
    boundary_error_summary,
    classification_metrics,
    plot_confusion_matrix,
    plot_cv_average_precision,
    plot_cv_recall,
    plot_misclassification_distance,
    plot_precision_recall,
    plot_roc,
    plot_safety_tradeoff,
    plot_stress_vs_probability,
    plot_threshold_tradeoff,
    safety_tail_summary,
    save_misclassified_designs,
    select_threshold,
)

TARGET_COLUMNS = {
    "mass": "Aircraft Empty Weight",
    "payload": "Payload Volume",
    "fuel": "Fuel Volume",
    "stress": STRESS_COLUMN,
}
RANDOM_STATE = 42


@dataclass(frozen=True)
class TrainingConfig:
    hidden_dim: int = 256
    latent_dim: int = 128
    dropout: float = 0.1
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 250
    patience: int = 30
    minimum_delta: float = 1e-4
    lambda_mass: float = 1.0
    lambda_payload: float = 1.0
    lambda_fuel: float = 1.0
    lambda_stress: float = 2.0
    lambda_feasible: float = 3.0
    lambda_consistency: float = 0.0
    consistency_temperature_log: float = 0.15
    lambda_vae: float = 0.0
    lambda_monotonic: float = 0.0
    monotonic_perturb_fraction: float = 0.05


class TargetScaler:
    """Scale regression targets; stress is transformed with log1p first."""

    def __init__(self) -> None:
        self.scalers = {
            name: StandardScaler() for name in TARGET_COLUMNS
        }

    @staticmethod
    def _transform_before_scaling(name: str, values: np.ndarray) -> np.ndarray:
        return np.log1p(values) if name == "stress" else values

    def fit(self, frame: pd.DataFrame) -> "TargetScaler":
        for name, column in TARGET_COLUMNS.items():
            values = frame[column].to_numpy(dtype=np.float64).reshape(-1, 1)
            self.scalers[name].fit(
                self._transform_before_scaling(name, values)
            )
        return self

    def transform(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        transformed = {}
        for name, column in TARGET_COLUMNS.items():
            values = frame[column].to_numpy(dtype=np.float64).reshape(-1, 1)
            transformed[name] = self.scalers[name].transform(
                self._transform_before_scaling(name, values)
            ).ravel().astype(np.float32)
        return transformed

    def inverse(self, name: str, values: np.ndarray) -> np.ndarray:
        result = self.scalers[name].inverse_transform(
            np.asarray(values).reshape(-1, 1)
        ).ravel()
        return np.expm1(result) if name == "stress" else result

    def state(self) -> dict[str, dict[str, list[float]]]:
        return {
            name: {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            }
            for name, scaler in self.scalers.items()
        }

    def scaled_stress_boundary(self, stress_limit: float) -> float:
        scaler = self.scalers["stress"]
        return float(
            (np.log1p(stress_limit) - scaler.mean_[0]) / scaler.scale_[0]
        )

    def scaled_log_temperature(self, temperature_log: float) -> float:
        return float(temperature_log / self.scalers["stress"].scale_[0])


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + list(TARGET_COLUMNS.values()))
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    values = frame[list(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite model values")
    return frame


def prepare_feature_frame(
    frame: pd.DataFrame,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach raw or engineered model features while preserving targets."""
    features = (
        frame[FEATURE_COLUMNS].copy()
        if feature_builder is None
        else feature_builder(frame[FEATURE_COLUMNS])
    )
    if features.columns.duplicated().any():
        raise ValueError("Feature builder returned duplicate columns")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Feature builder returned non-finite values")
    result = frame.copy()
    for column in features.columns:
        result[column] = features[column].to_numpy()
    return result, features.columns.tolist()


def make_dataset(
    frame: pd.DataFrame,
    feature_scaler: StandardScaler,
    target_scaler: TargetScaler,
    feature_columns: list[str],
) -> TensorDataset:
    features = feature_scaler.transform(frame[feature_columns]).astype(np.float32)
    targets = target_scaler.transform(frame)
    feasible = frame[STRESS_COLUMN].le(STRESS_LIMIT).to_numpy(np.float32)
    return TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(targets["mass"]),
        torch.from_numpy(targets["payload"]),
        torch.from_numpy(targets["fuel"]),
        torch.from_numpy(targets["stress"]),
        torch.from_numpy(feasible),
        torch.from_numpy(features),
    )


def unpack_batch(
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    values = [item.to(device) for item in batch]
    features = values[0]
    targets = dict(zip(
        ("mass", "payload", "fuel", "stress", "feasible", "features"),
        values[1:],
    ))
    return features, targets


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: MultiTaskLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    examples = 0
    with torch.no_grad():
        for batch in loader:
            features, targets = unpack_batch(batch, device)
            losses = criterion(model(features), targets)
            batch_size = len(features)
            examples += batch_size
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + value.item() * batch_size
    return {name: value / examples for name, value in totals.items()}


def train_model(
    fit_frame: pd.DataFrame,
    stop_frame: pd.DataFrame,
    config: TrainingConfig,
    seed: int,
    device: torch.device,
    feature_columns: list[str] = FEATURE_COLUMNS,
    model_class: type[BWBMultiHeadNN] = BWBMultiHeadNN,
) -> tuple[BWBMultiHeadNN, StandardScaler, TargetScaler, pd.DataFrame, int]:
    set_random_seed(seed)
    feature_scaler = StandardScaler().fit(fit_frame[feature_columns])
    scaled_feature_min = torch.tensor(
        feature_scaler.transform(fit_frame[feature_columns].min().to_frame().T)[0],
        dtype=torch.float32,
        device=device,
    )
    scaled_feature_max = torch.tensor(
        feature_scaler.transform(fit_frame[feature_columns].max().to_frame().T)[0],
        dtype=torch.float32,
        device=device,
    )
    target_scaler = TargetScaler().fit(fit_frame)
    fit_dataset = make_dataset(
        fit_frame, feature_scaler, target_scaler, feature_columns
    )
    stop_dataset = make_dataset(
        stop_frame, feature_scaler, target_scaler, feature_columns
    )

    generator = torch.Generator().manual_seed(seed)
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    stop_loader = DataLoader(
        stop_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    model = model_class(
        n_inputs=len(feature_columns),
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        dropout=config.dropout,
    ).to(device)
    criterion = MultiTaskLoss(
        lambda_mass=config.lambda_mass,
        lambda_payload=config.lambda_payload,
        lambda_fuel=config.lambda_fuel,
        lambda_stress=config.lambda_stress,
        lambda_feasible=config.lambda_feasible,
        lambda_consistency=config.lambda_consistency,
        stress_boundary_scaled=target_scaler.scaled_stress_boundary(
            STRESS_LIMIT
        ),
        consistency_temperature_scaled=target_scaler.scaled_log_temperature(
            config.consistency_temperature_log
        ),
        lambda_vae=config.lambda_vae,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_total = 0.0
        examples = 0
        for batch in fit_loader:
            features, targets = unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            losses = criterion(model(features), targets)
            if config.lambda_monotonic > 0.0:
                monotonic_features = tuple(
                    type(spec)(
                        spec.name,
                        spec.direction,
                        config.monotonic_perturb_fraction,
                    )
                    for spec in DEFAULT_MONOTONIC_FEATURES
                )
                mono_loss, _ = counterfactual_monotonicity_loss(
                    model,
                    features,
                    feature_columns,
                    scaled_feature_min,
                    scaled_feature_max,
                    monotonic_features,
                )
                losses["monotonicity"] = mono_loss
                losses["total_with_monotonicity"] = (
                    losses["total"] + config.lambda_monotonic * mono_loss
                )
                objective = losses["total_with_monotonicity"]
            else:
                objective = losses["total"]
            objective.backward()
            optimizer.step()
            train_total += objective.item() * len(features)
            examples += len(features)

        stop_losses = evaluate_loss(model, stop_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "training_total_loss": train_total / examples,
            **{f"validation_{key}_loss": value for key, value in stop_losses.items()},
        })
        if stop_losses["total"] < best_loss - config.minimum_delta:
            best_loss = stop_losses["total"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")
    model.load_state_dict(best_state)
    return model, feature_scaler, target_scaler, pd.DataFrame(history), best_epoch


def predict(
    model: BWBMultiHeadNN,
    frame: pd.DataFrame,
    feature_scaler: StandardScaler,
    target_scaler: TargetScaler,
    device: torch.device,
    batch_size: int,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> dict[str, np.ndarray]:
    features = feature_scaler.transform(frame[feature_columns]).astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(features)),
        batch_size=batch_size,
        shuffle=False,
    )
    collected = {name: [] for name in (*TARGET_COLUMNS, "feasible_probability")}
    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            outputs = model(batch.to(device))
            for name in TARGET_COLUMNS:
                collected[name].append(outputs[name].cpu().numpy())
            collected["feasible_probability"].append(
                torch.sigmoid(outputs["feasible_logit"]).cpu().numpy()
            )
    scaled = {name: np.concatenate(parts) for name, parts in collected.items()}
    for name in TARGET_COLUMNS:
        scaled[name] = target_scaler.inverse(name, scaled[name])
    return scaled


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "median_absolute_error": float(np.median(np.abs(error))),
        "p95_absolute_error": float(np.quantile(np.abs(error), 0.95)),
        "r2": float(1.0 - np.square(error).sum() / np.square(actual - actual.mean()).sum()),
    }


def classification_metric_bundle(
    labels: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    metrics = classification_metrics(labels, probability, threshold)
    metrics["roc_auc"] = float(roc_auc_score(labels, probability))
    metrics["average_precision"] = float(
        average_precision_score(labels, probability)
    )
    return metrics


def cross_validate(
    train_frame: pd.DataFrame,
    config: TrainingConfig,
    n_splits: int,
    max_false_feasible_rate: float,
    device: torch.device,
    feature_columns: list[str] = FEATURE_COLUMNS,
    model_class: type[BWBMultiHeadNN] = BWBMultiHeadNN,
) -> pd.DataFrame:
    labels = train_frame[STRESS_COLUMN].le(STRESS_LIMIT).to_numpy(np.int32)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    fold_rows = []
    for fold, (fit_index, stop_index) in enumerate(
        splitter.split(train_frame, labels), start=1
    ):
        model, x_scaler, y_scaler, _, best_epoch = train_model(
            train_frame.iloc[fit_index],
            train_frame.iloc[stop_index],
            config,
            RANDOM_STATE + fold,
            device,
            feature_columns,
            model_class,
        )
        outputs = predict(
            model,
            train_frame.iloc[stop_index],
            x_scaler,
            y_scaler,
            device,
            config.batch_size,
            feature_columns,
        )
        probability = outputs["feasible_probability"]
        fold_labels = labels[stop_index]
        threshold, _ = select_threshold(
            fold_labels, probability, max_false_feasible_rate
        )
        metrics = classification_metric_bundle(
            fold_labels, probability, threshold
        )
        tail = safety_tail_summary(
            train_frame.iloc[stop_index][STRESS_COLUMN].to_numpy(float),
            probability,
            threshold,
        )
        fold_rows.append({
            "fold": fold,
            "best_epoch": best_epoch,
            "selected_probability_threshold": threshold,
            **metrics,
            **tail,
        })
        print(
            f"fold {fold}/{n_splits} | epoch={best_epoch} | "
            f"recall={metrics['feasible_recall']:.4f} | "
            f"FFR={metrics['false_feasible_rate']:.4f} | "
            f"AP={metrics['average_precision']:.4f}"
        )
    return pd.DataFrame(fold_rows)


def summarize_cv(folds: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "model": "raw_coupled_multitask_nn",
        "cv_recall_mean": folds["feasible_recall"].mean(),
        "cv_recall_std": folds["feasible_recall"].std(),
        "cv_false_feasible_rate_mean": folds["false_feasible_rate"].mean(),
        "cv_false_feasible_rate_std": folds["false_feasible_rate"].std(),
        "cv_precision_mean": folds["feasible_precision"].mean(),
        "cv_precision_std": folds["feasible_precision"].std(),
        "cv_average_precision_mean": folds["average_precision"].mean(),
        "cv_average_precision_std": folds["average_precision"].std(),
        "cv_roc_auc_mean": folds["roc_auc"].mean(),
        "cv_roc_auc_std": folds["roc_auc"].std(),
        "median_best_iteration": int(folds["best_epoch"].median()),
        "cv_false_feasible_above_500_mpa_total": int(
            folds["false_feasible_above_500_mpa"].sum()
        ),
        "cv_false_feasible_above_1000_mpa_total": int(
            folds["false_feasible_above_1000_mpa"].sum()
        ),
        "cv_maximum_false_feasible_stress_mpa": float(
            folds["maximum_false_feasible_stress_mpa"].max()
        ),
    }])


class _ProbabilityEstimator(ClassifierMixin, BaseEstimator):
    """Minimal sklearn-compatible wrapper for permutation importance."""

    def __init__(
        self,
        model: BWBMultiHeadNN,
        feature_scaler: StandardScaler,
        target_scaler: TargetScaler,
        device: torch.device,
        batch_size: int,
        feature_columns: list[str],
    ) -> None:
        self.model = model
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.device = device
        self.batch_size = batch_size
        self.feature_columns = feature_columns
        self.classes_ = np.array([0, 1])

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "_ProbabilityEstimator":
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        frame = pd.DataFrame(features, columns=self.feature_columns)
        probability = predict(
            self.model,
            frame,
            self.feature_scaler,
            self.target_scaler,
            self.device,
            self.batch_size,
            self.feature_columns,
        )["feasible_probability"]
        return np.column_stack([1.0 - probability, probability])

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(int)


def save_permutation_importance(
    model: BWBMultiHeadNN,
    test_frame: pd.DataFrame,
    feature_scaler: StandardScaler,
    target_scaler: TargetScaler,
    config: TrainingConfig,
    device: torch.device,
    output_dir: Path,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> None:
    labels = test_frame[STRESS_COLUMN].le(STRESS_LIMIT).to_numpy(np.int32)
    estimator = _ProbabilityEstimator(
        model,
        feature_scaler,
        target_scaler,
        device,
        config.batch_size,
        feature_columns,
    )
    importance = permutation_importance(
        estimator,
        test_frame[feature_columns],
        labels,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    table = pd.DataFrame({
        "feature": feature_columns,
        "average_precision_decrease_mean": importance.importances_mean,
        "average_precision_decrease_std": importance.importances_std,
    }).sort_values("average_precision_decrease_mean", ascending=False)
    table.to_csv(output_dir / "feature_importance_permutation.csv", index=False)

    top = table.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(
        top["feature"],
        top["average_precision_decrease_mean"],
        xerr=top["average_precision_decrease_std"],
        capsize=3,
    )
    ax.set_xlabel("Decrease in Test Average Precision After Permutation")
    ax.set_title("Multi-Task NN Permutation Importance")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_dir / "08_feature_importance_permutation.png", dpi=200)
    plt.close(fig)


def plot_training_history(history: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(history["epoch"], history["training_total_loss"], label="Training")
    ax.plot(
        history["epoch"], history["validation_total_loss"], label="Validation"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Multi-Task Loss")
    ax.set_title("Multi-Task NN Training History")
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_dir / "11_training_history.png", dpi=200)
    plt.close(fig)


def save_xgboost_comparison(
    nn_summary: dict[str, Any],
    output_dir: Path,
    xgboost_summary_path: Path = Path(
        "results/xgb_stress_baseline/baseline_classifier_summary.json"
    ),
) -> None:
    """Write a compact, like-for-like comparison when XGBoost results exist."""
    if not xgboost_summary_path.exists():
        return
    xgboost_summary = json.loads(xgboost_summary_path.read_text())
    rows = []
    for name, summary in (
        ("xgboost_strong_regularization", xgboost_summary),
        ("raw_coupled_multitask_nn", nn_summary),
    ):
        metrics = summary["test_metrics"]
        tail = summary["test_safety_tail"]
        rows.append({
            "model": name,
            "selected_probability_threshold": summary[
                "selected_probability_threshold"
            ],
            "feasible_recall": metrics["feasible_recall"],
            "false_feasible_rate": metrics["false_feasible_rate"],
            "feasible_precision": metrics["feasible_precision"],
            "average_precision": metrics["average_precision"],
            "roc_auc": metrics["roc_auc"],
            "false_feasible_total": metrics["fp"],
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
        output_dir / "xgboost_test_comparison.csv", index=False
    )


def disable_plot_grids() -> None:
    plt.rcParams.update({
        "axes.grid": False,
        "axes.grid.axis": "both",
        "axes.grid.which": "major",
    })


def run_training(
    processed_dir: Path,
    output_dir: Path,
    n_splits: int,
    max_false_feasible_rate: float,
    config: TrainingConfig,
    skip_cv: bool = False,
    model_name: str = "raw_coupled_multitask_nn",
    summary_filename: str = "raw_feature_multitask_nn_summary.json",
    checkpoint_filename: str = "raw_feature_multitask_nn.pt",
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    model_class: type[BWBMultiHeadNN] = BWBMultiHeadNN,
) -> dict[str, Any]:
    disable_plot_grids()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_frame, feature_columns = prepare_feature_frame(
        load_frame(processed_dir / "train.csv"), feature_builder
    )
    validation_frame, validation_columns = prepare_feature_frame(
        load_frame(processed_dir / "val.csv"), feature_builder
    )
    test_frame, test_columns = prepare_feature_frame(
        load_frame(processed_dir / "test.csv"), feature_builder
    )
    if validation_columns != feature_columns or test_columns != feature_columns:
        raise ValueError("Feature builder returned inconsistent split columns")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"device: {device}")
    print(
        f"rows: train={len(train_frame)}, validation={len(validation_frame)}, "
        f"test={len(test_frame)}"
    )

    cv_summary = None
    if not skip_cv:
        folds = cross_validate(
            train_frame,
            config,
            n_splits,
            max_false_feasible_rate,
            device,
            feature_columns,
            model_class,
        )
        folds.to_csv(output_dir / "cv_fold_results.csv", index=False)
        cv_summary = summarize_cv(folds)
        cv_summary.to_csv(output_dir / "cv_hyperparameter_comparison.csv", index=False)
        plot_cv_recall(cv_summary, output_dir, model_family="Neural Network")
        plot_cv_average_precision(cv_summary, output_dir)
        plot_safety_tradeoff(cv_summary, output_dir)

    model, feature_scaler, target_scaler, history, best_epoch = train_model(
        train_frame,
        validation_frame,
        config,
        RANDOM_STATE,
        device,
        feature_columns,
        model_class,
    )
    history.to_csv(output_dir / "training_history.csv", index=False)
    plot_training_history(history, output_dir)

    validation_output = predict(
        model,
        validation_frame,
        feature_scaler,
        target_scaler,
        device,
        config.batch_size,
        feature_columns,
    )
    validation_labels = validation_frame[STRESS_COLUMN].le(
        STRESS_LIMIT
    ).to_numpy(np.int32)
    threshold, threshold_table = select_threshold(
        validation_labels,
        validation_output["feasible_probability"],
        max_false_feasible_rate,
    )
    threshold_table.to_csv(output_dir / "validation_threshold_sweep.csv", index=False)
    validation_metrics = classification_metric_bundle(
        validation_labels,
        validation_output["feasible_probability"],
        threshold,
    )
    plot_threshold_tradeoff(
        threshold_table,
        threshold,
        max_false_feasible_rate,
        output_dir,
    )

    test_output = predict(
        model,
        test_frame,
        feature_scaler,
        target_scaler,
        device,
        config.batch_size,
        feature_columns,
    )
    test_stress = test_frame[STRESS_COLUMN].to_numpy(float)
    test_labels = test_stress <= STRESS_LIMIT
    test_probability = test_output["feasible_probability"]
    test_metrics = classification_metric_bundle(
        test_labels.astype(np.int32), test_probability, threshold
    )
    boundary_summary = boundary_error_summary(
        test_stress, test_probability, threshold, boundary_width=100.0
    )
    safety_summary = safety_tail_summary(
        test_stress, test_probability, threshold
    )
    regression_results = {
        name: regression_metrics(
            test_frame[column].to_numpy(float), test_output[name]
        )
        for name, column in TARGET_COLUMNS.items()
    }

    # Report the realized counterfactual prior on the held-out test set. The
    # bounds are recomputed with the same scaler used by the fitted model.
    test_features_scaled = feature_scaler.transform(
        test_frame[feature_columns]
    ).astype(np.float32)
    train_feature_min = train_frame[feature_columns].min().to_frame().T
    train_feature_max = train_frame[feature_columns].max().to_frame().T
    scaled_feature_min = torch.tensor(
        feature_scaler.transform(train_feature_min)[0],
        dtype=torch.float32,
        device=device,
    )
    scaled_feature_max = torch.tensor(
        feature_scaler.transform(train_feature_max)[0],
        dtype=torch.float32,
        device=device,
    )
    monotonic_specs = tuple(
        type(spec)(spec.name, spec.direction, config.monotonic_perturb_fraction)
        for spec in DEFAULT_MONOTONIC_FEATURES
    )
    monotonic_diagnostics = monotonic_violation_rates(
        model,
        torch.from_numpy(test_features_scaled).to(device),
        feature_columns,
        scaled_feature_min,
        scaled_feature_max,
        monotonic_specs,
    )

    predictions = test_frame[feature_columns].copy()
    for name, column in TARGET_COLUMNS.items():
        predictions[f"actual_{name}"] = test_frame[column].to_numpy(float)
        predictions[f"predicted_{name}"] = test_output[name]
    predictions["actual_feasible"] = test_labels.astype(int)
    predictions["predicted_feasible_probability"] = test_probability
    predictions["predicted_feasible"] = (test_probability >= threshold).astype(int)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    checkpoint = {
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "feature_columns": feature_columns,
        "feature_scaler_mean": feature_scaler.mean_,
        "feature_scaler_scale": feature_scaler.scale_,
        "target_scalers": target_scaler.state(),
        "training_config": asdict(config),
        "selected_probability_threshold": threshold,
        "stress_limit_mpa": STRESS_LIMIT,
    }
    torch.save(checkpoint, output_dir / checkpoint_filename)

    summary: dict[str, Any] = {
        "model": model_name,
        "positive_class": "feasible (stress <= 335 MPa)",
        "stress_limit_mpa": STRESS_LIMIT,
        "architecture": {
            "raw_input_features": len(FEATURE_COLUMNS),
            "model_input_features": len(feature_columns),
            "shared_trunk": [config.hidden_dim, config.hidden_dim, config.latent_dim],
            "stress_latent": [128, 64],
            "feasibility_inputs": ["stress_latent", "predicted_scaled_log_stress"],
            "consistency_loss_enabled": config.lambda_consistency > 0.0,
            "consistency_loss": "MSE(P_classifier, P_stress)"
            if config.lambda_consistency > 0.0
            else None,
            "monotonicity_loss_enabled": config.lambda_monotonic > 0.0,
            "monotonicity_loss": (
                "soft counterfactual stress-direction penalty"
                if config.lambda_monotonic > 0.0 else None
            ),
            "monotonic_features": [spec.name for spec in monotonic_specs],
        },
        "training_config": asdict(config),
        "target_processing": {
            "mass": "standardized",
            "payload": "standardized",
            "fuel": "standardized",
            "stress": "standardized log1p(stress_mpa)",
        },
        "best_epoch": best_epoch,
        "selected_probability_threshold": threshold,
        "maximum_allowed_false_feasible_rate": max_false_feasible_rate,
        "model_feature_columns": feature_columns,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_boundary_errors": boundary_summary,
        "test_safety_tail": safety_summary,
        "test_regression_metrics": regression_results,
        "test_monotonicity_violation_rates": monotonic_diagnostics,
    }
    if cv_summary is not None:
        summary["cross_validation"] = cv_summary.iloc[0].to_dict()
    (output_dir / summary_filename).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    save_xgboost_comparison(summary, output_dir)

    plot_roc(test_labels, test_probability, output_dir)
    plot_precision_recall(test_labels, test_probability, output_dir)
    plot_confusion_matrix(test_labels, test_probability, threshold, output_dir)
    plot_stress_vs_probability(
        test_stress, test_probability, threshold, output_dir
    )
    plot_misclassification_distance(
        test_stress, test_probability, threshold, output_dir
    )
    save_misclassified_designs(
        test_frame[feature_columns],
        test_stress,
        test_probability,
        threshold,
        output_dir,
    )
    save_permutation_importance(
        model,
        test_frame,
        feature_scaler,
        target_scaler,
        config,
        device,
        output_dir,
        feature_columns,
    )

    print("\nFINAL TEST CLASSIFICATION METRICS")
    print(json.dumps(test_metrics, indent=2))
    print("\nTEST SAFETY TAIL")
    print(json.dumps(safety_summary, indent=2))
    print(f"\nresults: {output_dir.resolve()}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/raw_feature_multitask_nn"),
    )
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-false-feasible-rate", type=float, default=0.05)
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    run_training(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        n_splits=args.cv_folds,
        max_false_feasible_rate=args.max_false_feasible_rate,
        config=TrainingConfig(
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
        ),
        skip_cv=args.skip_cv,
    )
