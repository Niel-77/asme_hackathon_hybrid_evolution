"""Shared NSGA-II Pareto problem definition and trade-space plotting.

``ParetoSurrogateProblem`` is the mixed-variable, two-objective NSGA-II
problem (normalized mass vs. differentiable target-gap loss) used by the
hybrid pipeline's global search stage (``run_hybrid.py``). The plotting
utilities here (``_candidate``, ``save_pareto``, ``_plot``) turn that same
search's final population into the mass/L/D/payload/fuel Pareto trade-space
figures -- there is only ever one NSGA-II run per mission; this module does
not launch a second, separately configured search.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.core.problem import Problem

from src.optimization.differentiable_surrogate_optimizer import (
    BOUNDS_MAX,
    BOUNDS_MIN,
    DESIGN_FEATURES,
    DISCRETE_INDICES,
)
from src.optimization.problem import (
    HybridSurrogateProblem,
    Mission,
    design_frame,
    official_loss,
    target_gap_loss,
    snap_discrete,
)


class ParetoSurrogateProblem(Problem):
    """Two-objective problem with hard safety and relaxed volume constraints."""

    def __init__(self, mission: Mission):
        # Reuse the exact normalized mixed-variable definitions from the global
        # search, exposing mass and target-gap adherence as the Pareto axes.
        base = HybridSurrogateProblem(mission)
        super().__init__(
            vars=base.vars,
            n_obj=2,
            n_ieq_constr=4,
            elementwise=True,
        )
        self.mission = mission
        self.structural = base.structural
        self.ld_model = base.ld_model
        self.majority_gate = base.majority_gate
        self.device = base.device
        self.structural_device = base.structural_device
        self.ld_model_device = base.ld_model_device

    @staticmethod
    def array_from_dict(values: dict[str, float]) -> np.ndarray:
        design = np.empty(len(DESIGN_FEATURES), dtype=float)
        for index, (lower, upper) in enumerate(zip(BOUNDS_MIN, BOUNDS_MAX)):
            value = float(values[f"x{index}"])
            design[index] = value if index in DISCRETE_INDICES else lower + value * (upper - lower)
        return snap_discrete(design)

    def _evaluate(self, values, out, *args, **kwargs):
        design = self.array_from_dict(values)
        import torch

        with torch.no_grad():
            _, metrics = official_loss(
                torch.as_tensor(design, dtype=torch.float32),
                self.mission,
                self.structural,
                self.ld_model,
            )
            gap_loss_tensor, _ = target_gap_loss(
                torch.as_tensor(design, dtype=torch.float32),
                self.mission,
                self.structural,
                self.ld_model,
            )
            
        screen = self.majority_gate.screen(design_frame(design, self.mission))
        
        # NSGA-II minimizes every objective. 
        # We consolidate the problem into a 2D Pareto front: Structural Mass vs Target Adherence.
        out["F"] = [
            metrics["mass_kg"] / 50.0,
            gap_loss_tensor.item(),
        ]
        
        # Use an 80% nominal boundary to keep the evolutionary search supplied
        # with enough feasible designs for a useful trade study.
        out["G"] = [
            0.0 if screen["majority_feasible"] else 1.0,
            19.5 - metrics["mass_kg"],
            (self.mission.target_payload_m3 * 0.80) - metrics["payload_m3"],
            (self.mission.target_fuel_m3 * 0.80) - metrics["fuel_m3"],
        ]
        out["metrics"] = metrics
        out["majority_screen"] = screen


def _candidate(individual, problem: ParetoSurrogateProblem) -> dict[str, object]:
    import torch

    design = problem.array_from_dict(dict(individual.X))
    with torch.no_grad():
        _, metrics = official_loss(
            torch.as_tensor(design, dtype=torch.float32),
            problem.mission,
            problem.structural,
            problem.ld_model,
        )
    screen = problem.majority_gate.screen(design_frame(design, problem.mission))
    metrics["probability"] = screen["average_probability"]
    constraints = np.asarray(individual.G, dtype=float).ravel()
    return {
        "design": design,
        "metrics": metrics,
        "majority_screen": screen,
        "constraints": constraints.tolist(),
        "feasible": bool(np.all(constraints <= 0.0)),
        "variables": dict(individual.X),
    }


def save_pareto(candidates: list[dict[str, object]], output_dir: Path, mission: Mission) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in candidates:
        row = {
            **candidate["metrics"],
            "feasible": candidate["feasible"],
            "constraint_violation": max(candidate["constraints"]),
            "majority_feasible": candidate["majority_screen"]["majority_feasible"],
            "average_probability": candidate["majority_screen"]["average_probability"],
            **candidate["majority_screen"]["probabilities"],
            **dict(zip(DESIGN_FEATURES, candidate["design"])),
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "nsga2_population.csv", index=False)
    frame.loc[frame["feasible"]].to_csv(output_dir / "nsga2_feasible_pareto.csv", index=False)
    _plot(frame, output_dir / "nsga2_tradeoffs.png", mission)
    (output_dir / "nsga2_config.json").write_text(
        json.dumps({"mission": asdict(mission), "objectives": ["min_mass", "max_ld", "max_payload", "max_fuel", "min_official_loss"], "warmup_source": "data/processed/train_val.csv"}, indent=2) + "\n"
    )


def _plot(frame: pd.DataFrame, path: Path, mission: Mission) -> None:
    if frame.empty:
        return
    feasible = frame["feasible"].astype(bool)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()
    plots = [
        ("ld", "L/D", mission.target_ld, "Aerodynamic efficiency"),
        ("payload_m3", "Payload volume (m³)", mission.target_payload_m3, "Payload capacity"),
        ("fuel_m3", "Fuel volume (m³)", mission.target_fuel_m3, "Fuel capacity"),
        ("official_loss", "Official loss (lower is better)", None, "Competition objective"),
    ]
    for axis, (column, label, target, title) in zip(axes, plots):
        axis.scatter(frame.loc[~feasible, "mass_kg"], frame.loc[~feasible, column], color="#bdbdbd", alpha=0.7, label="Infeasible")
        axis.scatter(frame.loc[feasible, "mass_kg"], frame.loc[feasible, column], color="#2ca02c", alpha=0.8, label="Feasible")

        # Draw the two-dimensional projected Pareto front for this panel.
        # Mass is minimized in every panel; L/D, payload, and fuel are
        # maximized, while the official loss is minimized.
        front = _projected_pareto_front(
            frame.loc[feasible],
            column,
            maximize=column != "official_loss",
        )
        if not front.empty:
            axis.plot(
                front["mass_kg"],
                front[column],
                color="#7b2cbf",
                linewidth=2.2,
                marker="o",
                markersize=3.5,
                label="Pareto front",
                zorder=4,
            )
        if target is not None:
            axis.axhline(target, color="black", linestyle="--", linewidth=1.0, label=f"Target = {target:g}")
            if column in {"payload_m3", "fuel_m3"}:
                feasible_frame = frame[frame["feasible"].astype(bool)]
                meeting = feasible_frame[feasible_frame[column] >= target]
                if not meeting.empty:
                    # If any points perfectly meet the target, take the lightest one
                    ideal = meeting.loc[meeting["mass_kg"].idxmin()]
                elif not feasible_frame.empty:
                    # If no points meet the 100% target, take the one that gets the closest (max volume)
                    ideal = feasible_frame.loc[feasible_frame[column].idxmax()]
                else:
                    ideal = None
                    
                if ideal is not None:
                    axis.scatter(ideal["mass_kg"], ideal[column], marker="*", s=240, color="#7b2cbf", edgecolors="black", label="Best target point")
                    axis.annotate("ideal", (ideal["mass_kg"], ideal[column]), xytext=(6, 6), textcoords="offset points", fontsize=8)
        axis.set(xlabel="Structural mass (kg)", ylabel=label, title=title)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _projected_pareto_front(
    frame: pd.DataFrame,
    response_column: str,
    *,
    maximize: bool,
) -> pd.DataFrame:
    """Return the non-dominated mass/response front for one plot panel."""

    if frame.empty:
        return frame

    ordered = frame.sort_values(
        ["mass_kg", response_column],
        ascending=[True, not maximize],
    ).reset_index(drop=True)
    values = ordered[response_column].to_numpy()
    keep = []
    best = -float("inf") if maximize else float("inf")
    for i, value in enumerate(values):
        improves = value > best if maximize else value < best
        if improves:
            keep.append(i)
            best = value
    return ordered.iloc[keep]


