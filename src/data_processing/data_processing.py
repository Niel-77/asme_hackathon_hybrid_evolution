"""Clean the BWB dataset and create reproducible modeling splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

STRESS_COLUMN = "Max Hotspot Stress"
STRESS_FEASIBLE = 335.0
STRESS_MAX_LIMIT = 10_000.0
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "C2/C1", "C3/C1", "C4/C1", "B1/C1", "B2/C1", "B3/C1", "X3/C1",
    "S1", "S3", "C1", "Altitude", "KCAS", "AOA", "Skin Thickness",
    "Front Spar Chord %", "Rear Spar Chord %", "Spar Thickness", "# of Ribs",
    "Rib Thickness", "Wingbox Cutout", "# of Fuselage Ribs",
    "# of Fuselage Spars", "Fuselage Struct Thickness", "Fuselage Struct Width",
]
TARGET_COLUMNS = [
    "Aircraft Empty Weight", "Payload Volume", "Fuel Volume", STRESS_COLUMN,
]


def _validate_and_clean(filepath: Path) -> tuple[pd.DataFrame, int, int]:
    df = pd.read_csv(filepath)
    required = FEATURE_COLUMNS + TARGET_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    values = df[required]
    if values.isna().any().any():
        raise ValueError("Required columns contain missing values")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Required columns contain non-finite values")

    initial_rows = len(df)
    df = df[df[STRESS_COLUMN] < STRESS_MAX_LIMIT].copy()
    if df.empty:
        raise ValueError("Artifact filtering removed every row")
    artifact_rows = initial_rows - len(df)

    # Remove only rows that are identical across every source column.  We do
    # not collapse feature-identical rows with slightly different responses:
    # those may represent valid numerical variation in the forward model.
    rows_after_artifact_filter = len(df)
    df = df.drop_duplicates(keep="first").copy()
    duplicate_rows = rows_after_artifact_filter - len(df)
    df.insert(0, "_source_row_id", df.index.astype(int))
    return df.reset_index(drop=True), artifact_rows, duplicate_rows


def _strata(stress: pd.Series) -> pd.Series:
    """Preserve both feasibility and stress-tail coverage in each split."""
    quantile_bins = pd.qcut(stress, q=10, duplicates="drop").astype(str)
    feasible = stress.le(STRESS_FEASIBLE).map({True: "feasible", False: "infeasible"})
    return feasible + "|" + quantile_bins


def process_dataset(
    filepath: str | Path = "data/bwb_structures_dataset.csv",
    output_dir: str | Path = "data/processed",
    test_size: float = 0.10,
    validation_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> dict[str, int]:
    """Create outer test, validation, train, and train-validation datasets."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size and validation_size must be between 0 and 1")

    df, artifact_rows, duplicate_rows = _validate_and_clean(Path(filepath))
    model_columns = FEATURE_COLUMNS + TARGET_COLUMNS
    strata = _strata(df[STRESS_COLUMN])

    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=strata
    )
    train_val_strata = _strata(train_val[STRESS_COLUMN])
    validation_fraction = validation_size / (1.0 - test_size)
    train, validation = train_test_split(
        train_val,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=train_val_strata,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "train": train,
        "val": validation,
        "test": test,
        "train_val": train_val,
        "full_train": df,
    }.items():
        frame[model_columns].to_csv(output / f"{name}.csv", index=False)

    manifest = pd.concat(
        [
            train[["_source_row_id"]].assign(split="train"),
            validation[["_source_row_id"]].assign(split="val"),
            test[["_source_row_id"]].assign(split="test"),
        ],
        ignore_index=True,
    )
    manifest.to_csv(output / "split_manifest.csv", index=False)
    metadata = {
        "source": str(filepath),
        "rows_source": int(len(df) + artifact_rows + duplicate_rows),
        "rows_after_artifact_filter": int(len(df) + duplicate_rows),
        "rows_clean": int(len(df)),
        "artifact_rows_removed": int(artifact_rows),
        "exact_duplicate_rows_removed": int(duplicate_rows),
        "stress_feasible_mpa": STRESS_FEASIBLE,
        "stress_max_limit_mpa": STRESS_MAX_LIMIT,
        "test_size": test_size,
        "validation_size_of_full_dataset": validation_size,
        "random_state": random_state,
        "columns": model_columns,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {
        "source_rows": len(df) + artifact_rows + duplicate_rows,
        "clean_rows": len(df),
        "artifact_rows": artifact_rows,
        "exact_duplicate_rows": duplicate_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", nargs="?", default="data/bwb_structures_dataset.csv")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    print(process_dataset(args.data_path, args.output_dir))
