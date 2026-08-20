"""What happens if NSGA-II must hit 100% of every mission target, hard?

The production ``ParetoSurrogateProblem`` (nsga2_multiobjective.py) uses an
80%-of-target floor on payload/fuel as an inequality constraint, and never
constrains L/D at all -- L/D only appears inside the target-gap objective.
This script answers a "what if" experiment: replace that floor with a hard
constraint requiring L/D >= target, payload >= target, and fuel >= target
(100%, not 80%), and run NSGA-II alone -- no local refinement -- to see
whether the global search can even find a feasible population under that
requirement, and what the least-mass feasible (or least-violating, if none
are feasible) design looks like.

Everything else (objectives, GA settings, surrogates, majority gate) is kept
identical to the production run so the only variable under test is the
constraint's strictness.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.mixed import MixedVariableDuplicateElimination, MixedVariableMating, MixedVariableSampling
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

from src.optimization.differentiable_surrogate_optimizer import DESIGN_FEATURES
from src.optimization.nsga2_multiobjective import _candidate, save_pareto
from src.optimization.problem import HybridSurrogateProblem, Mission, design_frame, official_loss, target_gap_loss

CASES = {
    "high_speed_dash": Mission(15.0, 120.0, 1.0, 6.0, 0.75, 0.45),
    "max_endurance": Mission(15.0, 45.0, 8.0, 10.0, 0.80, 0.45),
    "max_capacity": Mission(5.0, 220.0, 4.5, 15.0, 1.00, 0.65),
}


class HardTargetParetoProblem(Problem):
    """Same 2-objective NSGA-II as production, but L/D/payload/fuel must hit 100% of target."""

    def __init__(self, mission: Mission):
        base = HybridSurrogateProblem(mission)
        super().__init__(vars=base.vars, n_obj=2, n_ieq_constr=5, elementwise=True)
        self.mission = mission
        self.structural = base.structural
        self.ld_model = base.ld_model
        self.majority_gate = base.majority_gate
        self.array_from_dict = base.array_from_dict

    def _evaluate(self, values, out, *args, **kwargs):
        design = self.array_from_dict(values)
        with torch.no_grad():
            _, metrics = official_loss(
                torch.as_tensor(design, dtype=torch.float32), self.mission, self.structural, self.ld_model
            )
            gap_loss_tensor, _ = target_gap_loss(
                torch.as_tensor(design, dtype=torch.float32), self.mission, self.structural, self.ld_model
            )
        screen = self.majority_gate.screen(design_frame(design, self.mission))
        out["F"] = [metrics["mass_kg"] / 50.0, gap_loss_tensor.item()]
        out["G"] = [
            0.0 if screen["majority_feasible"] else 1.0,
            19.5 - metrics["mass_kg"],
            self.mission.target_ld - metrics["ld"],
            self.mission.target_payload_m3 - metrics["payload_m3"],
            self.mission.target_fuel_m3 - metrics["fuel_m3"],
        ]
        out["metrics"] = metrics
        out["majority_screen"] = screen


def run_case(mission: Mission, population: int, generations: int, seed: int = 42) -> dict[str, object]:
    problem = HardTargetParetoProblem(mission)
    algorithm = NSGA2(
        pop_size=population,
        sampling=MixedVariableSampling(),
        mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
        eliminate_duplicates=MixedVariableDuplicateElimination(),
    )
    result = minimize(problem, algorithm, ("n_gen", generations), seed=seed, verbose=False, save_history=False)

    # Same 2-objective (mass vs. target-gap loss) structure as the production
    # ParetoSurrogateProblem, so the shared _candidate/save_pareto helpers
    # work unmodified and give this ablation the same trade-space plot.
    pareto_candidates = [_candidate(individual, problem) for individual in result.pop]

    population_records = []
    for individual in result.pop:
        constraints = np.asarray(individual.G, dtype=float).ravel()
        record = {
            "feasible": bool(np.all(constraints <= 0.0)),
            "constraint_violation": float(constraints.clip(min=0.0).sum()),
            "design": problem.array_from_dict(dict(individual.X)),
            **individual.get("metrics"),
        }
        population_records.append(record)

    frame = pd.DataFrame([{k: v for k, v in r.items() if k != "design"} for r in population_records])
    n_feasible = int(frame["feasible"].sum())
    if n_feasible > 0:
        feasible_frame = frame[frame["feasible"]]
        best_index = feasible_frame["mass_kg"].idxmin()
        best_record = population_records[best_index]
        selection_note = "lightest feasible design (all three targets met)"
    else:
        best_index = frame["constraint_violation"].idxmin()
        best_record = population_records[best_index]
        selection_note = "least-constraint-violating design (no individual met all three targets)"

    return {
        "mission": mission,
        "n_population": len(population_records),
        "n_feasible": n_feasible,
        "selection_note": selection_note,
        "best": best_record,
        "population_frame": frame,
        "pareto_candidates": pareto_candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/nsga2_hard_targets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for case_name, mission in CASES.items():
        print(f"Running hard-target NSGA-II (no local refinement): {case_name}")
        result = run_case(mission, population=args.population, generations=args.generations)
        case_dir = args.output / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        result["population_frame"].to_csv(case_dir / "final_population.csv", index=False)
        save_pareto(result["pareto_candidates"], case_dir, mission)

        best = result["best"]
        print(
            f"  {result['n_feasible']}/{result['n_population']} feasible "
            f"({result['selection_note']})"
        )
        print(
            f"  best: mass={best['mass_kg']:.2f}kg ld={best['ld']:.3f} "
            f"payload={best['payload_m3']:.3f} fuel={best['fuel_m3']:.3f} "
            f"stress={best['stress_mpa']:.1f}MPa official_loss={best['official_loss']:.4f}"
        )
        rows.append(
            {
                "case": case_name,
                "n_feasible": result["n_feasible"],
                "n_population": result["n_population"],
                "selection_note": result["selection_note"],
                "mass_kg": best["mass_kg"],
                "ld": best["ld"],
                "payload_m3": best["payload_m3"],
                "fuel_m3": best["fuel_m3"],
                "stress_mpa": best["stress_mpa"],
                "official_loss": best["official_loss"],
                **dict(zip(DESIGN_FEATURES, best["design"])),
            }
        )
        (case_dir / "summary.json").write_text(
            json.dumps(
                {k: v for k, v in rows[-1].items() if k not in DESIGN_FEATURES},
                indent=2,
                default=float,
            )
            + "\n"
        )

    summary_frame = pd.DataFrame(rows)
    summary_frame.to_csv(args.output / "hard_target_summary.csv", index=False)
    print("\nSummary:")
    print(summary_frame[["case", "n_feasible", "n_population", "mass_kg", "ld", "payload_m3", "fuel_m3", "official_loss"]].to_string(index=False))


if __name__ == "__main__":
    main()
