"""Train the stress regression surrogate."""

from __future__ import annotations

import sys
from pathlib import Path
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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


def main() -> None:
    prepare_output_dirs()
    x_train, y_train = load_split("train_val")
    x_test, y_test = load_split("test")
    stress_train = y_train["Max Hotspot Stress"]
    stress_test = y_test["Max Hotspot Stress"]
    strata = _strata(stress_train)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    reg_oof = np.full(len(x_train), np.nan)
    reg_best, reg_fold_metrics = [], []

    for fold, (fit_idx, valid_idx) in enumerate(folds.split(x_train, strata), start=1):
        reg = regressor()
        reg.set_params(early_stopping_rounds=50)
        reg.fit(x_train.iloc[fit_idx], target_transform(stress_train.iloc[fit_idx], "Max Hotspot Stress"),
                eval_set=[(x_train.iloc[valid_idx], target_transform(stress_train.iloc[valid_idx], "Max Hotspot Stress"))], verbose=False)
        reg_oof[valid_idx] = inverse_target(reg.predict(x_train.iloc[valid_idx]), "Max Hotspot Stress")
        reg_best.append(reg.best_iteration + 1)
        reg_fold_metrics.append({"fold": fold, **regression_metrics(stress_train.iloc[valid_idx].to_numpy(), reg_oof[valid_idx])})

    reg_n = max(1, int(round(np.median(reg_best))))
    final_reg = regressor(reg_n)
    final_reg.fit(x_train, target_transform(stress_train, "Max Hotspot Stress"), verbose=False)
    final_reg.save_model(MODEL_DIR / "Max_Hotspot_Stress_regressor.json")

    test_reg = inverse_target(final_reg.predict(x_test), "Max Hotspot Stress")
    result = {
        "stress_feasible_mpa": STRESS_FEASIBLE,
        "regression": {"selected_n_estimators": reg_n, "best_iterations": reg_best,
                        "fold_metrics": reg_fold_metrics, "oof_metrics": regression_metrics(stress_train.to_numpy(), reg_oof),
                        "test_metrics": regression_metrics(stress_test.to_numpy(), test_reg)},
    }
    save_json(RESULTS_DIR / "metrics" / "Max_Hotspot_Stress.json", result)
    pd.DataFrame({"actual": stress_train, "predicted": reg_oof, "partition": "oof"}).to_csv(RESULTS_DIR / "predictions" / "Max_Hotspot_Stress_regressor_oof.csv", index=False)
    pd.DataFrame({"actual": stress_test, "predicted": test_reg, "partition": "test"}).to_csv(RESULTS_DIR / "predictions" / "Max_Hotspot_Stress_regressor_test.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    actual_stress = stress_test.to_numpy()
    axes[0].scatter(actual_stress, test_reg, s=10, alpha=0.25,
                    color="steelblue", label="Test designs")
    axes[0].axvline(STRESS_FEASIBLE, color="r", linestyle="--")
    axes[0].axhline(STRESS_FEASIBLE, color="r", linestyle="--")
    axes[0].set(xlabel="Actual stress (MPa)", ylabel="Predicted stress (MPa)",
                title="Stress regression test predictions")
    axes[0].legend()
    axes[1].scatter(actual_stress, actual_stress - test_reg, s=10, alpha=0.25)
    axes[1].axhline(0.0, color="k", linestyle="--")
    axes[1].set(
        xlabel="Actual stress (MPa)",
        ylabel="Residual (MPa)",
        title="Stress regression residuals",
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "plots" / "Max_Hotspot_Stress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
