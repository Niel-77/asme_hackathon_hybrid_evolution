"""Plot dataset-level mission trade-offs under the three reference cases.

The structural outputs are evaluated with the retained train+validation
multitask surrogate after replacing each row's flight-condition columns with a
fixed mission profile.  L/D is evaluated with the shipped differentiable
aerodynamic surrogate at the same fixed condition.  This makes the three
curves comparable: every point on a mission curve is a different aircraft
design evaluated at one common mission.

Run from the repository root:

    python eda/plot_mission_tradeoffs.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.ld_surrogate.differentiable_ld import DifferentiableLDSurrogate
from src.optimization.differentiable_surrogate_optimizer import FEATURES
from src.optimization.problem import Mission
from src.optimization.differentiable_surrogate_optimizer import (
    DifferentiableStructuralSurrogate,
)


CASES = {
    "Dash": Mission(15.0, 120.0, 1.0, 6.0, 0.75, 0.45),
    "Endurance": Mission(15.0, 45.0, 8.0, 10.0, 0.80, 0.45),
    "Capacity": Mission(5.0, 220.0, 4.5, 15.0, 1.00, 0.65),
}

DESIGN_FEATURES = FEATURES[:10] + FEATURES[13:]
GEOM_KEYS = (
    "B1/C1", "B2/C1", "B3/C1", "C2/C1", "C3/C1", "C4/C1",
    "S1", "S3", "X3/C1", "C1",
)


def _evaluate_designs(
    frame: pd.DataFrame,
    mission: Mission,
    structural: DifferentiableStructuralSurrogate,
    ld_model: DifferentiableLDSurrogate,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Evaluate all dataset geometries at one fixed mission profile."""
    geometry = frame[DESIGN_FEATURES].to_numpy(dtype=np.float32)
    mission_values = np.asarray(
        [mission.altitude_kft, mission.kcas, mission.aoa_deg],
        dtype=np.float32,
    )
    rows: list[pd.DataFrame] = []

    for start in range(0, len(geometry), batch_size):
        stop = min(start + batch_size, len(geometry))
        design_batch = torch.as_tensor(geometry[start:stop], dtype=torch.float32)
        flight = design_batch.new_tensor(np.repeat(mission_values[None, :], stop - start, axis=0))
        structural_input = torch.cat(
            [design_batch[:, :10], flight, design_batch[:, 10:]],
            dim=1,
        )

        # The L/D surrogate uses a canonical geometry order distinct from the
        # structural dataset order, so construct that input explicitly.
        geometry_mapping = {
            name: structural_input[:, index]
            for index, name in enumerate(
                [*FEATURES[:10], "Altitude", "KCAS", "AOA"]
            )
        }
        ld_input = torch.stack(
            [
                geometry_mapping[name]
                for name in GEOM_KEYS
            ]
            + [flight[:, 0], flight[:, 1], flight[:, 2]],
            dim=1,
        )

        with torch.no_grad():
            prediction = structural(structural_input)
            aero = ld_model(ld_input)

        rows.append(
            pd.DataFrame(
                {
                    "mass_kg": prediction["mass"].cpu().numpy(),
                    "mass_kg_actual": frame.iloc[start:stop][
                        "Aircraft Empty Weight"
                    ].to_numpy(dtype=float),
                    "payload_m3": (prediction["payload"] / 1e9).cpu().numpy(),
                    "fuel_m3": (prediction["fuel"] / 1e9).cpu().numpy(),
                    "stress_mpa": prediction["stress"].cpu().numpy(),
                    "ld": aero["ld"].cpu().numpy(),
                }
            )
        )

    result = pd.concat(rows, ignore_index=True)
    result["mission"] = mission_name(mission)
    return result


def mission_name(mission: Mission) -> str:
    for name, candidate in CASES.items():
        if mission == candidate:
            return name
    return "Mission"


def _binned_medians(frame: pd.DataFrame, x_column: str, bins: int = 35) -> pd.DataFrame:
    """Reduce dense point clouds to a stable line without hiding the data range."""
    values = frame[[x_column, "mass_kg"]].copy()
    values["bin"] = pd.qcut(values[x_column], q=min(bins, values[x_column].nunique()), duplicates="drop")
    return (
        values.groupby("bin", observed=True)
        .agg(x=(x_column, "median"), mass_kg=("mass_kg", "median"))
        .dropna()
        .sort_values("x")
    )


def _plot_tradeoff(
    predictions: dict[str, pd.DataFrame],
    x_column: str,
    x_label: str,
    path: Path,
    targets: dict[str, float] | None = None,
    mass_label: str = "Predicted structural mass (kg)",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"Dash": "#1f77b4", "Endurance": "#2ca02c", "Capacity": "#d62728"}

    for name, frame in predictions.items():
        ax.scatter(
            frame[x_column],
            frame["mass_kg"],
            color=colors[name],
            alpha=0.08,
            s=7,
            linewidths=0,
        )
        curve = _binned_medians(frame, x_column)
        ax.plot(
            curve["x"],
            curve["mass_kg"],
            color=colors[name],
            linewidth=2.4,
            marker="o",
            markersize=3.5,
            label=name,
        )
        if targets and name in targets:
            ax.axvline(targets[name], color=colors[name], linestyle="--", alpha=0.35)

    ax.set_xlabel(x_label)
    ax.set_ylabel(mass_label)
    ax.set_title(f"Dataset design trade-off: mass vs {x_label}")
    ax.legend(title="Mission profile")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_ld_mass(
    predictions: dict[str, pd.DataFrame],
    path: Path,
    targets: dict[str, float],
    mass_label: str = "Predicted structural mass (kg)",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"Dash": "#1f77b4", "Endurance": "#2ca02c", "Capacity": "#d62728"}
    for name, frame in predictions.items():
        ax.scatter(
            frame["mass_kg"],
            frame["ld"],
            color=colors[name],
            alpha=0.08,
            s=7,
            linewidths=0,
        )
        values = frame[["mass_kg", "ld"]].copy()
        values["bin"] = pd.qcut(
            values["mass_kg"],
            q=min(35, values["mass_kg"].nunique()),
            duplicates="drop",
        )
        curve = (
            values.groupby("bin", observed=True)
            .agg(mass_kg=("mass_kg", "median"), ld=("ld", "median"))
            .dropna()
            .sort_values("mass_kg")
        )
        ax.plot(
            curve["mass_kg"],
            curve["ld"],
            color=colors[name],
            linewidth=2.4,
            marker="o",
            markersize=3.5,
            label=name,
        )
        ax.axhline(targets[name], color=colors[name], linestyle="--", alpha=0.35)
    ax.set_xlabel(mass_label)
    ax.set_ylabel("Predicted L/D")
    ax.set_title("Dataset design trade-off: L/D vs mass")
    ax.legend(title="Mission profile")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/full_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("eda/plots"))
    parser.add_argument("--predictions", type=Path, default=Path("eda/mission_tradeoff_predictions.csv"))
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    structural = DifferentiableStructuralSurrogate(
        Path("results/raw_feature_multitask_nn_consistency/raw_feature_multitask_consistency.pt")
    )
    ld_model = DifferentiableLDSurrogate()
    predictions: dict[str, pd.DataFrame] = {}
    for name, mission in CASES.items():
        predictions[name] = _evaluate_designs(frame, mission, structural, ld_model)
        predictions[name]["mission"] = name

    combined = pd.concat(
        [value.assign(source_row=np.arange(len(value))) for value in predictions.values()],
        ignore_index=True,
    )
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.predictions, index=False)
    args.output.mkdir(parents=True, exist_ok=True)

    _plot_tradeoff(
        predictions,
        "payload_m3",
        "payload volume (m³)",
        args.output / "dataset_mass_vs_payload_tradeoff.png",
        {name: mission.target_payload_m3 for name, mission in CASES.items()},
    )
    _plot_tradeoff(
        predictions,
        "fuel_m3",
        "fuel volume (m³)",
        args.output / "dataset_mass_vs_fuel_tradeoff.png",
        {name: mission.target_fuel_m3 for name, mission in CASES.items()},
    )
    _plot_ld_mass(
        predictions,
        args.output / "dataset_ld_vs_mass_tradeoff.png",
        {name: mission.target_ld for name, mission in CASES.items()},
    )

    # Repeat the trade-off plots using the measured database mass. This keeps
    # mass invariant across missions and isolates the effect of mission-
    # dependent payload/fuel/L/D predictions.
    observed_mass_predictions = {
        name: value.assign(mass_kg=value["mass_kg_actual"])
        for name, value in predictions.items()
    }
    _plot_tradeoff(
        observed_mass_predictions,
        "payload_m3",
        "payload volume (m³)",
        args.output / "dataset_observed_mass_vs_payload_tradeoff.png",
        {name: mission.target_payload_m3 for name, mission in CASES.items()},
        mass_label="Database empty mass (kg)",
    )
    _plot_tradeoff(
        observed_mass_predictions,
        "fuel_m3",
        "fuel volume (m³)",
        args.output / "dataset_observed_mass_vs_fuel_tradeoff.png",
        {name: mission.target_fuel_m3 for name, mission in CASES.items()},
        mass_label="Database empty mass (kg)",
    )
    _plot_ld_mass(
        observed_mass_predictions,
        args.output / "dataset_observed_ld_vs_mass_tradeoff.png",
        {name: mission.target_ld for name, mission in CASES.items()},
        mass_label="Database empty mass (kg)",
    )
    print(f"Saved predictions: {args.predictions}")
    print(f"Saved plots: {args.output / 'dataset_mass_vs_payload_tradeoff.png'}")
    print(f"Saved plots: {args.output / 'dataset_mass_vs_fuel_tradeoff.png'}")
    print(f"Saved plots: {args.output / 'dataset_ld_vs_mass_tradeoff.png'}")
    print(f"Saved observed-mass plots: {args.output / 'dataset_observed_mass_vs_payload_tradeoff.png'}")
    print(f"Saved observed-mass plots: {args.output / 'dataset_observed_mass_vs_fuel_tradeoff.png'}")
    print(f"Saved observed-mass plots: {args.output / 'dataset_observed_ld_vs_mass_tradeoff.png'}")


if __name__ == "__main__":
    main()
