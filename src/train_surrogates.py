"""Compatibility entry point for the surrogate-training package."""

from pathlib import Path
import sys

# When this file is executed directly, Python puts ``src/`` rather than the
# repository root on ``sys.path``. Add the root so the package imports work
# from the documented command.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train_surrogates.regressors.train_outputs import main as train_outputs
from src.train_surrogates.train_stress import main as train_stress
from src.train_surrogates.classifiers.xgboost_classifier import (
    MODEL_CONFIGS,
    run_training,
)


if __name__ == "__main__":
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
