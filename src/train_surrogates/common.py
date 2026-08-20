"""Shared data, transforms, model, metric, and output helpers."""

from __future__ import annotations

import sys
from pathlib import Path
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.data_processing.data_processing import (
    FEATURE_COLUMNS,
    STRESS_FEASIBLE,
)

RESULTS_DIR = Path("data/training_results")
MODEL_DIR = Path("models/surrogates")
SEED = 42
N_FOLDS = 5


def load_split(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load features and targets from a processed split."""
    frame = pd.read_csv(Path("data/processed") / f"{name}.csv")
    targets = [c for c in frame.columns if c not in FEATURE_COLUMNS]
    return frame[FEATURE_COLUMNS], frame[targets]


def target_transform(values: pd.Series, name: str) -> np.ndarray:
    return np.log1p(values.to_numpy()) if name in {"Aircraft Empty Weight", "Fuel Volume", "Max Hotspot Stress"} else values.to_numpy()


def inverse_target(values: np.ndarray, name: str) -> np.ndarray:
    return np.expm1(values) if name in {"Aircraft Empty Weight", "Fuel Volume", "Max Hotspot Stress"} else values


def regressor(n_estimators: int = 1000) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=-1,
    )


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = np.abs(actual - predicted)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "median_absolute_error": float(np.median(errors)),
        "p95_absolute_error": float(np.quantile(errors, 0.95)),
        "r2": float(r2_score(actual, predicted)),
    }


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare_output_dirs() -> None:
    for subdir in ("metrics", "plots", "predictions", "model_metadata"):
        (RESULTS_DIR / subdir).mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
