"""Run the hybrid optimizer for the three reference mission cases."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.optimization.global_ga import GlobalSearchConfig
from src.optimization.local_refinement import GradientRefinementConfig
from src.optimization.problem import Mission
from src.optimization.differentiable_surrogate_optimizer import DESIGN_FEATURES
from src.optimization.nsga2_multiobjective import _candidate, save_pareto
from src.optimization.run_hybrid import HybridConfig, run_hybrid_search, save_hybrid_result


CASES = {
    "high_speed_dash": Mission(15.0, 120.0, 1.0, 6.0, 0.75, 0.45),
    "max_endurance": Mission(15.0, 45.0, 8.0, 10.0, 0.80, 0.45),
    "max_capacity": Mission(5.0, 220.0, 4.5, 15.0, 1.00, 0.65),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=60)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--local-steps", type=int, default=200)
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Number of Pareto seeds to refine; 0 refines every feasible seed.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/hybrid_optimizer"))
    parser.add_argument(
        "--pareto-output",
        type=Path,
        default=Path("results/nsga2_soft_targets"),
        help="Where to save the Pareto trade-space plots/CSVs derived from this run's own NSGA-II population.",
    )
    args = parser.parse_args()

    config = HybridConfig(
        top_k=args.top_k,
        global_search=GlobalSearchConfig(
            population_size=args.population,
            generations=args.generations,
            seed=42,
            verbose=False,
        ),
        local_refinement=GradientRefinementConfig(
            steps=args.local_steps,
            learning_rate=0.01,
            epsilon_ld=0.20,
            epsilon_payload=0.20,
            epsilon_fuel=0.20,
        ),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    best_design_rows = []

    for case_name, mission in CASES.items():
        print(f"Running hybrid optimization: {case_name}")
        result = run_hybrid_search(mission, config)
        case_dir = args.output / case_name
        save_hybrid_result(result, case_dir)

        # Derive the Pareto trade-space plot from this run's own NSGA-II
        # final population (the same population that seeded local
        # refinement) instead of launching a second, separately configured
        # NSGA-II search just for visualization.
        problem = result["problem"]
        population = result["global_result"].pop
        pareto_candidates = [_candidate(individual, problem) for individual in population]
        save_pareto(pareto_candidates, args.pareto_output / case_name, mission)
        feasible_count = sum(item["feasible"] for item in pareto_candidates)
        print(f"  Pareto population: {feasible_count} / {len(pareto_candidates)} feasible")

        selected = result["selected"]
        if selected is not None:
            summaries.append(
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
            best_design_rows.append(
                {
                    "case": case_name,
                    **selected["metrics"],
                    "majority_feasible": selected["majority_screen"]["majority_feasible"],
                    "average_probability": selected["majority_screen"]["average_probability"],
                    **selected["majority_screen"]["probabilities"],
                    **dict(zip(DESIGN_FEATURES, selected["design"])),
                }
            )

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(args.output / "best_designs_summary.csv", index=False)
    pd.DataFrame(best_design_rows).to_csv(args.output / "best_designs.csv", index=False)
    (args.output / "experiment_config.json").write_text(
        json.dumps(
            {
                "population": args.population,
                "generations": args.generations,
                "local_steps": args.local_steps,
                "top_k": args.top_k,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary_frame.to_string(index=False))


if __name__ == "__main__":
    main()
