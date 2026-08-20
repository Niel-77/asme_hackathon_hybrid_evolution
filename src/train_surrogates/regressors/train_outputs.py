"""Train mass and volume surrogate regressors with cross-validation."""

from __future__ import annotations

import sys
from pathlib import Path
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data_processing.data_processing import STRESS_FEASIBLE, _strata
from src.train_surrogates.common import (
    MODEL_DIR, N_FOLDS, RESULTS_DIR, SEED, inverse_target, load_split,
    prepare_output_dirs, regression_metrics, regressor, save_json,
    target_transform,
)

TARGETS = ["Aircraft Empty Weight", "Payload Volume", "Fuel Volume"]


def train_target(target: str, x_train: pd.DataFrame, y_train: pd.Series, stress_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series) -> None:
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    strata = _strata(stress_train)
    oof = np.full(len(x_train), np.nan)
    fold_metrics = []
    best_iterations = []

    for fold, (fit_idx, valid_idx) in enumerate(folds.split(x_train, strata), start=1):
        model = regressor()
        model.set_params(early_stopping_rounds=50)
        model.fit(
            x_train.iloc[fit_idx], target_transform(y_train.iloc[fit_idx], target),
            eval_set=[(x_train.iloc[valid_idx], target_transform(y_train.iloc[valid_idx], target))],
            verbose=False,
        )
        predictions = inverse_target(model.predict(x_train.iloc[valid_idx]), target)
        oof[valid_idx] = predictions
        fold_metrics.append({"fold": fold, **regression_metrics(y_train.iloc[valid_idx].to_numpy(), predictions)})
        best_iterations.append(model.best_iteration + 1)

    n_estimators = max(1, int(round(np.median(best_iterations))))
    final_model = regressor(n_estimators=n_estimators)
    final_model.fit(x_train, target_transform(y_train, target), verbose=False)
    test_predictions = inverse_target(final_model.predict(x_test), target)
    model_path = MODEL_DIR / f"{target.replace(' ', '_')}_regressor.json"
    final_model.save_model(model_path)

    oof_metrics = regression_metrics(y_train.to_numpy(), oof)
    test_metrics = regression_metrics(y_test.to_numpy(), test_predictions)
    result = {
        "target": target,
        "transform": "log1p" if target in {"Aircraft Empty Weight", "Fuel Volume"} else "identity",
        "best_iterations": best_iterations,
        "selected_n_estimators": n_estimators,
        "fold_metrics": fold_metrics,
        "oof_metrics": oof_metrics,
        "test_metrics": test_metrics,
    }
    save_json(RESULTS_DIR / "metrics" / f"{target.replace(' ', '_')}.json", result)
    pd.DataFrame({"actual": y_train, "predicted": oof, "partition": "oof"}).to_csv(
        RESULTS_DIR / "predictions" / f"{target.replace(' ', '_')}_oof.csv", index=False
    )
    pd.DataFrame({"actual": y_test, "predicted": test_predictions, "partition": "test"}).to_csv(
        RESULTS_DIR / "predictions" / f"{target.replace(' ', '_')}_test.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_test, test_predictions, s=8, alpha=0.35)
    limits = [min(y_test.min(), test_predictions.min()), max(y_test.max(), test_predictions.max())]
    axes[0].plot(limits, limits, "k--")
    axes[0].set(xlabel="Actual", ylabel="Predicted", title=f"{target}: test parity")
    axes[1].scatter(y_test, y_test - test_predictions, s=8, alpha=0.35)
    axes[1].axhline(0, color="k", linestyle="--")
    axes[1].set(xlabel="Actual", ylabel="Residual", title="Test residuals")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "plots" / f"{target.replace(' ', '_')}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    prepare_output_dirs()
    x_train, y_train = load_split("train_val")
    x_test, y_test = load_split("test")
    for target in TARGETS:
        train_target(target, x_train, y_train[target], y_train["Max Hotspot Stress"], x_test, y_test[target])
    save_json(RESULTS_DIR / "model_metadata" / "outputs.json", {
        "targets": TARGETS,
        "stress_feasible_mpa": STRESS_FEASIBLE,
        "cv_folds": N_FOLDS,
        "seed": SEED,
    })


if __name__ == "__main__":
    main()
