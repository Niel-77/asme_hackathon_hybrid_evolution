"""Train the retained structural surrogate stack as a package module."""

from pathlib import Path

from src.train_surrogates.classifiers.xgboost_classifier import (
    MODEL_CONFIGS,
    run_training,
)
from src.train_surrogates.regressors.train_outputs import main as train_outputs
from src.train_surrogates.train_stress import main as train_stress


def main() -> None:
    train_outputs()
    train_stress()
    run_training(
        processed_dir=Path("data/processed"),
        output_dir=Path("results/xgb_stress_baseline"),
        n_splits=5,
        max_false_feasible_rate=0.05,
        model_configs={
            "strong_regularization": MODEL_CONFIGS["strong_regularization"]
        },
    )


if __name__ == "__main__":
    main()
