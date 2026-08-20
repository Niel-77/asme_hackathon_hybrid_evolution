"""Orchestrate global mixed-variable search and local gradient refinement."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.optimization.global_ga import GlobalSearchConfig, run_global_search
from src.optimization.local_refinement import (
    GradientRefinementConfig,
    candidate_array,
    refine_candidate,
)
from src.optimization.problem import (
    HybridSurrogateProblem,
    Mission,
    design_frame,
    official_loss,
)
from src.optimization.nsga2_multiobjective import ParetoSurrogateProblem


@dataclass(frozen=True)
class HybridConfig:
    # None or a non-positive value means refine every feasible Pareto seed.
    top_k: int | None = None
    global_search: GlobalSearchConfig = GlobalSearchConfig()
    local_refinement: GradientRefinementConfig = GradientRefinementConfig()


def run_hybrid_search(mission: Mission, config: HybridConfig = HybridConfig()) -> dict[str, object]:
    """Run NSGA-II, refine every feasible Pareto seed, and select the best design."""
    problem = ParetoSurrogateProblem(mission)
    global_result, candidates = run_global_search(
        mission,
        config=config.global_search,
        problem=problem,
    )
    feasible_candidates = [candidate for candidate in candidates if candidate["constraint"] <= 0.0]
    if config.top_k is None or config.top_k <= 0:
        seed_candidates = feasible_candidates
    else:
        seed_candidates = feasible_candidates[: config.top_k]

    refinements = [
        refine_candidate(problem, candidate, config.local_refinement)
        for candidate in seed_candidates
    ]
    global_fallbacks = []
    for candidate in seed_candidates:
        design = candidate_array(candidate)
        with torch.no_grad():
            _, metrics = official_loss(
                torch.as_tensor(design, dtype=torch.float32),
                mission,
                problem.structural,
                problem.ld_model,
            )
        screen = problem.majority_gate.screen(
            design_frame(design, mission)
        )
        metrics["probability"] = screen["average_probability"]
        global_fallbacks.append(
            {
                "design": design,
                "metrics": metrics,
                "majority_screen": screen,
                "history": [],
                "discrete_values": design[[14, 17, 18]].tolist(),
                "stage": "global",
            }
        )
    for result in refinements:
        result["stage"] = "gradient_refined"
    all_candidates = global_fallbacks + refinements
    accepted = [
        result for result in all_candidates
        if result["majority_screen"]["majority_feasible"]
        and result["metrics"]["mass_kg"] >= 19.5
        and result["metrics"]["payload_m3"] >= 0.0
        and result["metrics"]["fuel_m3"] >= 0.0
    ]
    selected = min(
        accepted or refinements,
        key=lambda result: result["metrics"]["official_loss"],
        default=None,
    )
    return {
        "mission": asdict(mission),
        "config": asdict(config),
        "global_candidate_count": len(candidates),
        "global_feasible_count": len(feasible_candidates),
        "refinement_seed_count": len(seed_candidates),
        "global_candidates": candidates,
        "refinements": all_candidates,
        "selected": selected,
        "global_result": global_result,
        # The same NSGA-II problem instance used for the global search, kept
        # so callers can derive Pareto trade-space plots from this run's own
        # final population instead of launching a second, separately
        # configured NSGA-II search.
        "problem": problem,
    }


def save_hybrid_result(result: dict[str, object], output_dir: str | Path) -> None:
    """Save serializable summary and refined candidate table."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def serializable(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [serializable(item) for item in value]
        return value

    # "global_result" (raw pymoo Result) and "problem" (the live
    # ParetoSurrogateProblem, including its loaded Torch/XGBoost models) are
    # not JSON-serializable and are kept in the in-memory result only.
    summary = {key: value for key, value in result.items() if key not in {"global_result", "problem"}}
    (output_path / "hybrid_summary.json").write_text(
        json.dumps(serializable(summary), indent=2) + "\n"
    )
    rows = []
    for index, refinement in enumerate(result["refinements"], start=1):
        row = {
            "candidate": index,
            "stage": refinement.get("stage", "gradient_refined"),
            **refinement["metrics"],
            "majority_feasible": refinement["majority_screen"]["majority_feasible"],
            **refinement["majority_screen"]["probabilities"],
        }
        row.update({f"x{i}": value for i, value in enumerate(refinement["design"])})
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_path / "refined_candidates.csv", index=False)


__all__ = ["HybridConfig", "run_hybrid_search", "save_hybrid_result"]
