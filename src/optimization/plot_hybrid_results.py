"""Create tradeoff and safety plots for hybrid optimization results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import pandas as pd


TARGETS = {
    "high_speed_dash": {"payload_m3": 0.75, "fuel_m3": 0.45},
    "max_endurance": {"payload_m3": 0.80, "fuel_m3": 0.45},
    "max_capacity": {"payload_m3": 1.00, "fuel_m3": 0.65},
}


def _lowest_mass_target_point(frame: pd.DataFrame, column: str, target: float):
    feasible = frame[frame["majority_feasible"].astype(bool)]
    meeting = feasible[feasible[column] >= target]
    if not meeting.empty:
        return meeting.loc[meeting["mass_kg"].idxmin()], "Lowest-mass target point"
    if feasible.empty:
        return None, "No feasible point"
    closest = feasible.assign(_gap=(target - feasible[column]).clip(lower=0.0))
    closest = closest.sort_values(["_gap", "mass_kg"]).iloc[0]
    return closest, "Closest point (target unmet)"


def plot_case(case_dir: Path) -> None:
    frame = pd.read_csv(case_dir / "refined_candidates.csv")
    if frame.empty:
        return
    accepted = frame["majority_feasible"].astype(bool)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].scatter(
        frame.loc[~accepted, "mass_kg"],
        frame.loc[~accepted, "ld"],
        color="#bdbdbd",
        label="Rejected by majority",
    )
    axes[0, 0].scatter(
        frame.loc[accepted, "mass_kg"],
        frame.loc[accepted, "ld"],
        color="#2ca02c",
        label="Majority-feasible",
    )
    axes[0, 0].set(xlabel="Mass (kg)", ylabel="L/D", title="Mass–aerodynamic tradeoff")
    axes[0, 0].legend()

    axes[0, 1].scatter(
        frame["mass_kg"],
        frame["payload_m3"],
        c=frame["stress_mpa"],
        cmap="viridis",
        edgecolors=["#2ca02c" if value else "#d62728" for value in accepted],
        linewidths=1.2,
    )
    target = TARGETS.get(case_dir.name, {}).get("payload_m3")
    if target is not None:
        ideal, label = _lowest_mass_target_point(frame, "payload_m3", target)
        if ideal is not None:
            axes[0, 1].scatter(ideal["mass_kg"], ideal["payload_m3"], marker="*", s=220, color="#7b2cbf", edgecolors="black", label=label)
            axes[0, 1].annotate("payload ideal" if "Lowest" in label else "payload closest", (ideal["mass_kg"], ideal["payload_m3"]), xytext=(6, 6), textcoords="offset points", fontsize=8)
            axes[0, 1].legend(fontsize=8)
    axes[0, 1].set(xlabel="Mass (kg)", ylabel="Payload volume (m³)", title="Mass–payload tradeoff")

    axes[1, 0].scatter(
        frame["mass_kg"],
        frame["fuel_m3"],
        c=frame["stress_mpa"],
        cmap="plasma",
        edgecolors=["#2ca02c" if value else "#d62728" for value in accepted],
        linewidths=1.2,
    )
    target = TARGETS.get(case_dir.name, {}).get("fuel_m3")
    if target is not None:
        ideal, label = _lowest_mass_target_point(frame, "fuel_m3", target)
        if ideal is not None:
            axes[1, 0].scatter(ideal["mass_kg"], ideal["fuel_m3"], marker="*", s=220, color="#7b2cbf", edgecolors="black", label=label)
            axes[1, 0].annotate("fuel ideal" if "Lowest" in label else "fuel closest", (ideal["mass_kg"], ideal["fuel_m3"]), xytext=(6, 6), textcoords="offset points", fontsize=8)
            axes[1, 0].legend(fontsize=8)
    axes[1, 0].set(xlabel="Mass (kg)", ylabel="Fuel volume (m³)", title="Mass–fuel tradeoff")

    colors = ["#2ca02c" if value else "#d62728" for value in accepted]
    axes[1, 1].scatter(frame["official_loss"], frame["stress_mpa"], c=colors)
    axes[1, 1].axhline(335.0, color="black", linestyle="--", linewidth=1.0)
    axes[1, 1].set(
        xlabel="Official competition loss",
        ylabel="Predicted hotspot stress (MPa)",
        title="Objective–stress tradeoff",
    )
    fig.suptitle(f"Hybrid optimization tradeoffs: {case_dir.name}")
    fig.tight_layout()
    fig.savefig(case_dir / "tradeoff_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/hybrid_optimizer"))
    args = parser.parse_args()
    for case_dir in sorted(path for path in args.results.iterdir() if path.is_dir()):
        plot_case(case_dir)


if __name__ == "__main__":
    main()
