"""Global mixed-variable exploration with pymoo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymoo.core.mixed import MixedVariableGA, MixedVariableMating, MixedVariableDuplicateElimination, MixedVariableSampling
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from src.optimization.problem import HybridSurrogateProblem, Mission


@dataclass(frozen=True)
class GlobalSearchConfig:
    population_size: int = 100
    generations: int = 100
    seed: int = 42
    verbose: bool = False


def _candidate_from_individual(individual) -> dict[str, object]:
    constraints = np.asarray(individual.G, dtype=float).ravel()
    return {
        "variables": dict(individual.X),
        "objective": float(np.asarray(individual.F).ravel()[0]),
        "constraint": float(constraints.max(initial=0.0)),
        "constraints": constraints.tolist(),
    }


def run_global_search(
    mission: Mission,
    config: GlobalSearchConfig = GlobalSearchConfig(),
    problem: HybridSurrogateProblem | None = None,
):
    """Run mixed-variable GA and return the pymoo result plus ranked candidates."""
    problem = problem or HybridSurrogateProblem(mission)
    if problem.n_obj > 1:
        algorithm = NSGA2(
            pop_size=config.population_size,
            sampling=MixedVariableSampling(),
            mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
            eliminate_duplicates=MixedVariableDuplicateElimination(),
        )
    else:
        algorithm = MixedVariableGA(pop_size=config.population_size)
    result = minimize(
        problem,
        algorithm,
        ("n_gen", config.generations),
        seed=config.seed,
        verbose=config.verbose,
        save_history=False,
    )
    population = result.pop if result.pop is not None else None
    candidates = []
    if population is not None:
        candidates = [_candidate_from_individual(individual) for individual in population]
        for candidate in candidates:
            candidate["design"] = problem.array_from_dict(candidate["variables"])
    if problem.n_obj == 1:
        candidates.sort(key=lambda item: (item["constraint"] > 0, item["objective"]))
    else:
        # For multi-objective, sort only by feasibility to keep Pareto diversity
        candidates.sort(key=lambda item: item["constraint"] > 0)
    return result, candidates


__all__ = ["GlobalSearchConfig", "run_global_search"]
