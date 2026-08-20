"""One-command reproducible entry point for the inverse-design submission."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.optimization.validate_obtained_optimal_designs import (
    ROOT,
    run_preflight,
    validate_artifacts,
)


def run(command: list[str]) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def train_models() -> None:
    run([sys.executable, "src/data_processing.py"])
    run([sys.executable, "-m", "src.train_surrogates"])
    run([sys.executable, "-m", "src.train_surrogates.nn.train_raw_feature_multitask_consistency"])
    run([sys.executable, "-m", "src.train_surrogates.classifiers.gp_classifier"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="retrain all surrogate models")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--local-steps", type=int, default=200)
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Number of Pareto seeds to refine; 0 refines every feasible seed.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/hybrid_optimizer"))
    args = parser.parse_args()

    if args.retrain or not validate_artifacts(ROOT)["valid"]:
        train_models()
    else:
        run([sys.executable, "src/data_processing.py"])

    run([
        sys.executable,
        "src/optimization/run_hybrid_experiment.py",
        "--population", str(args.population),
        "--generations", str(args.generations),
        "--local-steps", str(args.local_steps),
        "--top-k", str(args.top_k),
        "--output", str(args.output),
    ])
    run([
        sys.executable,
        "src/optimization/plot_hybrid_results.py",
        "--results", str(args.output),
    ])
    shutil.copy2(args.output / "best_designs.csv", ROOT / "output_summary.csv")
    report = run_preflight(
        output_path=ROOT / "output_summary.csv",
        report_path=args.output / "validation_report.json",
    )
    print(f"Submission preflight passed: {report['output']['rows']} designs validated")


if __name__ == "__main__":
    main()
