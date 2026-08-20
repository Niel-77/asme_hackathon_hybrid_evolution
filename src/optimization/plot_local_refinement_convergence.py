"""Plot per-step convergence of the Adam local-refinement stage.

Reads ``hybrid_summary.json`` (written by ``run_hybrid.py::save_hybrid_result``)
for each mission case, and plots the per-step trajectory recorded in every
gradient-refined candidate's ``history`` list: official loss, structural mass,
L/D, and stress versus refinement step. Every refined seed is drawn as a thin
gray line to show the spread across the population; the seed that was
ultimately ``selected`` for that mission is highlighted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt

CASE_LABELS = {
    "high_speed_dash": "High-speed dash",
    "max_endurance": "Max endurance",
    "max_capacity": "Max capacity",
}


def plot_case(case_dir: Path) -> bool:
    summary_path = case_dir / "hybrid_summary.json"
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    refinements = [
        candidate
        for candidate in summary["refinements"]
        if candidate.get("stage") == "gradient_refined" and candidate.get("history")
    ]
    if not refinements:
        return False

    selected = summary.get("selected")
    selected_index = None
    if selected is not None:
        for index, candidate in enumerate(refinements):
            if candidate["design"] == selected["design"]:
                selected_index = index
                break

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()
    panels = [
        ("official_loss", "Official loss (lower is better)"),
        ("mass_kg", "Structural mass (kg)"),
        ("ld", "L/D"),
        ("stress_mpa", "Max hotspot stress (MPa)"),
    ]

    for axis, (column, label) in zip(axes, panels):
        for index, candidate in enumerate(refinements):
            if index == selected_index:
                continue
            history = candidate["history"]
            values = [entry[column] for entry in history]
            axis.plot(range(len(values)), values, color="#bdbdbd", alpha=0.3, linewidth=0.8, zorder=1)
        if selected_index is not None:
            history = refinements[selected_index]["history"]
            values = [entry[column] for entry in history]
            accepted_steps = [i for i, entry in enumerate(history) if entry["accepted"] > 0.5]
            accepted_values = [values[i] for i in accepted_steps]
            axis.plot(range(len(values)), values, color="#d62728", linewidth=1.8, zorder=3, label="Selected seed")
            axis.scatter(accepted_steps, accepted_values, color="#2ca02c", s=12, zorder=4, label="Accepted step")
        if column == "stress_mpa":
            axis.axhline(335.0, color="black", linestyle="--", linewidth=1.0, label="335 MPa limit")
        axis.set(xlabel="Local-refinement step", ylabel=label, title=label)

    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"Local-refinement (Adam) convergence — {CASE_LABELS.get(case_dir.name, case_dir.name)}"
        f" ({len(refinements)} refined seeds)"
    )
    fig.tight_layout()
    fig.savefig(case_dir / "local_refinement_convergence.png", dpi=180, bbox_inches="tight")
    fig.savefig(case_dir / "local_refinement_convergence.pdf", bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/hybrid_optimizer"))
    args = parser.parse_args()
    for case_dir in sorted(path for path in args.results_dir.iterdir() if path.is_dir()):
        if plot_case(case_dir):
            print(f"Plotted local-refinement convergence for {case_dir.name}")


if __name__ == "__main__":
    main()
