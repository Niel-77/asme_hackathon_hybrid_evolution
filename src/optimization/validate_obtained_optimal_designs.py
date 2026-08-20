"""Preflight and output validation for the inverse-design submission."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data_processing.data_processing import FEATURE_COLUMNS
from src.optimization.differentiable_surrogate_optimizer import (
    BOUNDS_MAX,
    BOUNDS_MIN,
    DESIGN_FEATURES,
)


ROOT = Path(__file__).resolve().parents[2]
DISCRETE_COLUMNS = {
    "# of Ribs": set(range(3, 15)),
    "# of Fuselage Ribs": {3, 5, 7, 9, 11},
    "# of Fuselage Spars": set(range(3, 13)),
}


def validate_artifacts(root: Path = ROOT) -> dict[str, object]:
    """Check that all files required by the hybrid pipeline exist."""
    required = [
        root / "data/processed/train_val.csv",
        root / "data/processed/test.csv",
        root / "models/ld_surrogate/reg_full.json",
        root / "models/surrogates/Aircraft_Empty_Weight_regressor.json",
        root / "models/surrogates/Payload_Volume_regressor.json",
        root / "models/surrogates/Fuel_Volume_regressor.json",
        root / "results/xgb_stress_baseline/xgb_stress_feasibility_baseline.json",
        root / "results/xgb_stress_baseline/baseline_classifier_summary.json",
        root / "results/gp_stress_classifier/gp_stress_feasibility_svgp.pt",
        root / "results/gp_stress_classifier/gp_classifier_summary.json",
        root / "results/raw_feature_multitask_nn_consistency/raw_feature_multitask_consistency.pt",
    ]
    missing = [str(path.relative_to(root)) for path in required if not path.exists()]
    return {
        "valid": not missing,
        "missing_files": missing,
        "checked_files": len(required),
    }


def validate_output(
    output_path: str | Path = ROOT / "output_summary.csv",
) -> dict[str, object]:
    """Validate output schema, bounds, discrete choices, and safety votes."""
    path = Path(output_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return {"valid": False, "errors": [f"Missing output file: {path}"]}

    frame = pd.read_csv(path)
    errors: list[str] = []
    missing = [column for column in DESIGN_FEATURES if column not in frame.columns]
    if missing:
        errors.append(f"Missing design columns: {missing}")
    if len(frame) != 3:
        errors.append(f"Expected three mission rows, found {len(frame)}")
    if not missing:
        values = frame[DESIGN_FEATURES].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            errors.append("Design variables contain non-finite values")
        lower = values.min(axis=0)
        upper = values.max(axis=0)
        if np.any(lower < BOUNDS_MIN - 1e-10) or np.any(upper > BOUNDS_MAX + 1e-10):
            errors.append("One or more design variables are outside declared bounds")
        for column, allowed in DISCRETE_COLUMNS.items():
            if column in frame:
                observed = set(frame[column].round().astype(int))
                if not observed.issubset(allowed):
                    errors.append(f"Invalid discrete values in {column}: {observed - allowed}")
    if "majority_feasible" in frame and not frame["majority_feasible"].astype(bool).all():
        errors.append("At least one selected design fails the majority ensemble")
    if "stress_mpa" in frame and (frame["stress_mpa"] > 335.0).any():
        errors.append("At least one selected design exceeds the 335 MPa stress limit")
    return {
        "valid": not errors,
        "errors": errors,
        "rows": len(frame),
        "columns": list(frame.columns),
    }


def run_preflight(
    root: Path = ROOT,
    output_path: str | Path = ROOT / "output_summary.csv",
    report_path: str | Path = ROOT / "results/hybrid_optimizer/validation_report.json",
) -> dict[str, object]:
    artifacts = validate_artifacts(root)
    output = validate_output(output_path)
    report = {"valid": artifacts["valid"] and output["valid"], "artifacts": artifacts, "output": output}
    report_file = Path(report_path)
    if not report_file.is_absolute():
        report_file = root / report_file
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    if not report["valid"]:
        raise ValueError(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(run_preflight(), indent=2))
