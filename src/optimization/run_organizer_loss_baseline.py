"""Single-objective GA baseline: minimize the official competition loss directly.

Unlike the production hybrid pipeline (NSGA-II on normalized mass + target-gap
loss, then Adam local refinement with an epsilon-constraint loss), this runs
``OrganizerLossProblem`` (src/optimization/plot_organizer_loss_collapse.py) --
a single-objective mixed-variable GA whose fitness *is* ``official_loss``
directly -- against the three real competition missions, so the two
approaches can be compared on equal footing (same missions, comparable
population/generation budget, same majority-ensemble safety gate).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.mixed import MixedVariableDuplicateElimination, MixedVariableMating, MixedVariableSampling
from pymoo.optimize import minimize

from src.optimization.differentiable_surrogate_optimizer import DESIGN_FEATURES
from src.optimization.plot_organizer_loss_collapse import OrganizerLossProblem
from src.optimization.problem import Mission

CASES = {
    "high_speed_dash": Mission(15.0, 120.0, 1.0, 6.0, 0.75, 0.45),
    "max_endurance": Mission(15.0, 45.0, 8.0, 10.0, 0.80, 0.45),
    "max_capacity": Mission(5.0, 220.0, 4.5, 15.0, 1.00, 0.65),
}


def run_case(mission: Mission, population: int, generations: int, seed: int = 42) -> dict[str, object]:
    problem = OrganizerLossProblem(mission)
    algorithm = GA(
        pop_size=population,
        sampling=MixedVariableSampling(),
        mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
        eliminate_duplicates=MixedVariableDuplicateElimination(),
    )
    result = minimize(
        problem,
        algorithm,
        ("n_gen", generations),
        seed=seed,
        verbose=False,
        save_history=True,
    )

    convergence = []
    for generation, algo in enumerate(result.history):
        pop = algo.pop
        if pop is None or len(pop) == 0:
            continue
        feasible = [individual for individual in pop if individual.G[0] <= 0]
        if not feasible:
            continue
        best = min(feasible, key=lambda individual: individual.F[0])
        convergence.append({"generation": generation, "official_loss": float(best.F[0]), **best.get("metrics")})

    final_pop = result.pop
    feasible_final = [individual for individual in final_pop if individual.G[0] <= 0] if final_pop is not None else []
    if not feasible_final:
        return {"mission": mission, "feasible": False, "convergence": convergence, "design": None}

    best_individual = min(feasible_final, key=lambda individual: individual.F[0])
    design = problem.array_from_dict(dict(best_individual.X))
    metrics = best_individual.get("metrics")
    return {
        "mission": mission,
        "feasible": True,
        "official_loss": float(best_individual.F[0]),
        "metrics": metrics,
        "design": design,
        "convergence": convergence,
    }


def _plot_convergence(case_name: str, convergence: list[dict], output_path: Path, mission: Mission) -> None:
    if not convergence:
        return
    frame = pd.DataFrame(convergence)
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    axes[0].plot(frame["generation"], frame["official_loss"], "k-", linewidth=2)
    axes[0].set_ylabel("Official loss\n(lower is better)")
    axes[0].set_title(f"Single-objective GA on official_loss — {case_name}")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(frame["generation"], frame["mass_kg"], "b-", linewidth=2)
    axes[1].axhline(19.5, color="r", linestyle="--", label="Min mass boundary")
    axes[1].set_ylabel("Mass (kg)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(frame["generation"], frame["payload_m3"], "g-", linewidth=2, label="Payload vol")
    axes[2].plot(frame["generation"], frame["fuel_m3"], "m-", linewidth=2, label="Fuel vol")
    axes[2].axhline(mission.target_payload_m3, color="g", linestyle="--", alpha=0.5, label="Target payload")
    axes[2].axhline(mission.target_fuel_m3, color="m", linestyle="--", alpha=0.5, label="Target fuel")
    axes[2].set_xlabel("GA generation")
    axes[2].set_ylabel("Volume (m³)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/organizer_loss_baseline"))
    parser.add_argument(
        "--hybrid-summary",
        type=Path,
        default=Path("results/hybrid_optimizer/best_designs_summary.csv"),
        help="Hybrid-pipeline summary to compare against, if present.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for case_name, mission in CASES.items():
        print(f"Running single-objective official-loss GA: {case_name}")
        result = run_case(mission, population=args.population, generations=args.generations)
        case_dir = args.output / case_name
        case_dir.mkdir(parents=True, exist_ok=True)

        if result["feasible"]:
            metrics = result["metrics"]
            design_row = {
                "case": case_name,
                "feasible": True,
                "official_loss": result["official_loss"],
                **metrics,
                **dict(zip(DESIGN_FEATURES, result["design"])),
            }
            print(f"  best official_loss = {result['official_loss']:.4f}, mass = {metrics['mass_kg']:.2f} kg")
        else:
            design_row = {"case": case_name, "feasible": False}
            print("  no feasible design found in the final population")
        rows.append(design_row)

        pd.DataFrame(result["convergence"]).to_csv(case_dir / "convergence.csv", index=False)
        (case_dir / "summary.json").write_text(
            json.dumps(
                {
                    "mission": asdict(mission),
                    "feasible": result["feasible"],
                    "official_loss": result.get("official_loss"),
                    "metrics": result.get("metrics"),
                    "design": result["design"].tolist() if result["design"] is not None else None,
                },
                indent=2,
                default=float,
            )
            + "\n"
        )
        _plot_convergence(case_name, result["convergence"], case_dir / "loss_collapse.png", mission)

    baseline_frame = pd.DataFrame(rows)
    baseline_frame.to_csv(args.output / "baseline_best_designs.csv", index=False)

    if args.hybrid_summary.exists():
        hybrid_frame = pd.read_csv(args.hybrid_summary).set_index("case")
        comparison_rows = []
        for _, row in baseline_frame.iterrows():
            case_name = row["case"]
            if case_name not in hybrid_frame.index or not row.get("feasible", False):
                continue
            hybrid_row = hybrid_frame.loc[case_name]
            comparison_rows.append(
                {
                    "case": case_name,
                    "official_loss_baseline_ga": row["official_loss"],
                    "official_loss_hybrid": hybrid_row["official_loss"],
                    "mass_kg_baseline_ga": row["mass_kg"],
                    "mass_kg_hybrid": hybrid_row["mass_kg"],
                    "ld_baseline_ga": row["ld"],
                    "ld_hybrid": hybrid_row["ld"],
                    "payload_m3_baseline_ga": row["payload_m3"],
                    "payload_m3_hybrid": hybrid_row["payload_m3"],
                    "fuel_m3_baseline_ga": row["fuel_m3"],
                    "fuel_m3_hybrid": hybrid_row["fuel_m3"],
                }
            )
        comparison_frame = pd.DataFrame(comparison_rows)
        comparison_frame.to_csv(args.output / "comparison_vs_hybrid.csv", index=False)
        print("\nComparison vs. hybrid pipeline:")
        print(comparison_frame.to_string(index=False))
    else:
        print(f"\nHybrid summary not found at {args.hybrid_summary}; skipping comparison table.")

    print("\nBaseline best designs:")
    print(baseline_frame.to_string(index=False))


if __name__ == "__main__":
    main()
