"""Local refinement seeded from the hard-target NSGA-II population.

The production hybrid pipeline (run_hybrid_experiment.py) always seeds local
refinement from ParetoSurrogateProblem's own NSGA-II search, whose global
stage relaxes payload/fuel to an 80%-of-target floor. This script instead
seeds refinement from the hard-target NSGA-II population (run_nsga2_hard_targets.py,
>=100% of every target) -- already saved, feasible, and fully re-derived
under the committed NN checkpoint in results/nsga2_hard_targets/<case>/nsga2_population.csv.
No NN retraining and no NSGA-II rerun: the feasible seed designs are read
directly from that CSV. Local refinement keeps the exact production
GradientRefinementConfig (epsilon_ld=epsilon_payload=epsilon_fuel=0.20,
steps=200) from run_hybrid_experiment.py -- only the seed population differs.

Everything is written under results/hybrid_optimizer_hard_seed/ so nothing
under results/hybrid_optimizer/, results/nsga2_soft_targets/,
best_designs.csv, or output_summary.csv is touched.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch

from src.optimization.differentiable_surrogate_optimizer import DESIGN_FEATURES
from src.optimization.local_refinement import GradientRefinementConfig, refine_candidate
from src.optimization.nsga2_multiobjective import ParetoSurrogateProblem
from src.optimization.problem import Mission, design_frame, official_loss
from src.optimization.run_hybrid import save_hybrid_result

CASES = {
    "high_speed_dash": Mission(15.0, 120.0, 1.0, 6.0, 0.75, 0.45),
    "max_endurance": Mission(15.0, 45.0, 8.0, 10.0, 0.80, 0.45),
    "max_capacity": Mission(5.0, 220.0, 4.5, 15.0, 1.00, 0.65),
}
SEED_SOURCE = Path("results/nsga2_hard_targets")
OUTPUT = Path("results/hybrid_optimizer_hard_seed")
REFINE_CONFIG = GradientRefinementConfig(
    steps=200,
    learning_rate=0.01,
    epsilon_ld=0.20,
    epsilon_payload=0.20,
    epsilon_fuel=0.20,
)


def load_feasible_designs(case_name: str) -> list:
    frame = pd.read_csv(SEED_SOURCE / case_name / "nsga2_population.csv")
    feasible = frame[frame["feasible"].astype(bool)]
    return [row[DESIGN_FEATURES].to_numpy(dtype=float) for _, row in feasible.iterrows()]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    best_rows = []
    summary_rows = []

    for case_name, mission in CASES.items():
        print(f"[{case_name}] loading hard-target seed population")
        designs = load_feasible_designs(case_name)
        print(f"  {len(designs)} feasible hard-target seeds")

        problem = ParetoSurrogateProblem(mission)
        refinements = [
            refine_candidate(problem, {"design": design}, REFINE_CONFIG) for design in designs
        ]
        for refinement in refinements:
            refinement["stage"] = "gradient_refined"

        global_fallbacks = []
        for design in designs:
            with torch.no_grad():
                _, metrics = official_loss(
                    torch.as_tensor(design, dtype=torch.float32),
                    mission,
                    problem.structural,
                    problem.ld_model,
                )
            screen = problem.majority_gate.screen(design_frame(design, mission))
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

        all_candidates = global_fallbacks + refinements
        accepted = [
            result for result in all_candidates
            if result["majority_screen"]["majority_feasible"]
            and result["metrics"]["mass_kg"] >= 19.5
            and result["metrics"]["payload_m3"] >= 0.0
            and result["metrics"]["fuel_m3"] >= 0.0
        ]
        selected = min(accepted or refinements, key=lambda result: result["metrics"]["official_loss"], default=None)
        print(
            f"  selected: mass={selected['metrics']['mass_kg']:.2f}kg "
            f"loss={selected['metrics']['official_loss']:.4f} ld={selected['metrics']['ld']:.3f} "
            f"payload={selected['metrics']['payload_m3']:.3f} fuel={selected['metrics']['fuel_m3']:.3f} "
            f"stress={selected['metrics']['stress_mpa']:.1f}MPa"
        )

        result = {
            "mission": asdict(mission),
            "config": {
                "note": (
                    "Seeded from results/nsga2_hard_targets/<case>/nsga2_population.csv "
                    "(>=100%-of-target NSGA-II) instead of ParetoSurrogateProblem's own "
                    "80%-floor search; local refinement epsilon left at the production "
                    "default (0.20)."
                ),
                "global_search": {"source": "nsga2_hard_targets", "seed_population_size": len(designs)},
                "local_refinement": asdict(REFINE_CONFIG),
                "top_k": 0,
            },
            "global_candidate_count": len(designs),
            "global_feasible_count": len(designs),
            "refinement_seed_count": len(designs),
            "global_candidates": [],
            "refinements": all_candidates,
            "selected": selected,
        }

        case_dir = OUTPUT / case_name
        save_hybrid_result(result, case_dir)

        summary_rows.append(
            {
                "case": case_name,
                "official_loss": selected["metrics"]["official_loss"],
                "mass_kg": selected["metrics"]["mass_kg"],
                "payload_m3": selected["metrics"]["payload_m3"],
                "fuel_m3": selected["metrics"]["fuel_m3"],
                "stress_mpa": selected["metrics"]["stress_mpa"],
                "ld": selected["metrics"]["ld"],
                "majority_feasible": selected["majority_screen"]["majority_feasible"],
                "average_probability": selected["majority_screen"]["average_probability"],
                "xgboost_probability": selected["majority_screen"]["probabilities"]["xgboost"],
                "gp_probability": selected["majority_screen"]["probabilities"]["gp"],
                "multitask_probability": selected["majority_screen"]["probabilities"]["multitask"],
            }
        )
        best_rows.append(
            {
                "case": case_name,
                **selected["metrics"],
                "majority_feasible": selected["majority_screen"]["majority_feasible"],
                "average_probability": selected["majority_screen"]["average_probability"],
                **selected["majority_screen"]["probabilities"],
                **dict(zip(DESIGN_FEATURES, selected["design"])),
            }
        )

    pd.DataFrame(summary_rows).to_csv(OUTPUT / "best_designs_summary.csv", index=False)
    pd.DataFrame(best_rows).to_csv(OUTPUT / "best_designs.csv", index=False)
    (OUTPUT / "experiment_config.json").write_text(
        json.dumps(
            {
                "seed_source": str(SEED_SOURCE),
                "local_refinement": asdict(REFINE_CONFIG),
            },
            indent=2,
        )
        + "\n"
    )
    print("\n" + pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
