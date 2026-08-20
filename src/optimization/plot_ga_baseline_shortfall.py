"""Slide figures: each ablation's official loss alongside its target shortfalls.

Every search-strategy ablation reports an official loss and a mass, but those
two numbers alone hide how close the design actually came to the mission's
L/D/payload/fuel targets. This script renders one bar per metric as a
percentage of its mission target, colored by whether it clears 100%, with
each case's official loss and mass annotated above the group -- so a viewer
can see loss and target attainment together. Figures are saved with a
transparent background for dropping directly into slides.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGETS = {
    "high_speed_dash": {"ld": 6.0, "payload_m3": 0.75, "fuel_m3": 0.45},
    "max_endurance": {"ld": 10.0, "payload_m3": 0.80, "fuel_m3": 0.45},
    "max_capacity": {"ld": 15.0, "payload_m3": 1.00, "fuel_m3": 0.65},
}
CASE_LABELS = {"high_speed_dash": "Dash", "max_endurance": "Endurance", "max_capacity": "Capacity"}
METRICS = [("ld", "L/D"), ("payload_m3", "Payload"), ("fuel_m3", "Fuel")]


def plot_shortfall(
    summary_path: str | Path = "results/organizer_loss_baseline/baseline_best_designs.csv",
    output_path: str | Path = "results/organizer_loss_baseline/target_shortfall_slide.png",
    title: str = "Single-objective GA on official loss: a low loss can hide large target shortfalls",
    subtitle: str = (
        "Green = meets/exceeds mission target, red = shortfall. "
        "The GA is not penalized enough for payload/fuel misses to avoid them."
    ),
) -> None:
    frame = pd.read_csv(summary_path).set_index("case")
    cases = [case for case in TARGETS if case in frame.index]

    figure, axes = plt.subplots(1, len(cases), figsize=(4.6 * len(cases), 5.2), sharey=True)
    if len(cases) == 1:
        axes = [axes]

    for axis, case in zip(axes, cases):
        pct = [100.0 * float(frame.loc[case, col]) / TARGETS[case][col] for col, _ in METRICS]
        colors = ["#2ca02c" if value >= 100.0 else "#d62728" for value in pct]
        x = np.arange(len(METRICS))
        bars = axis.bar(x, pct, color=colors, width=0.6)
        axis.axhline(100.0, color="black", linestyle="--", linewidth=1)
        for bar_obj, value in zip(bars, pct):
            axis.text(
                bar_obj.get_x() + bar_obj.get_width() / 2,
                value + 2,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        axis.set_xticks(x, [label for _, label in METRICS])
        axis.set_ylim(0, max(120, max(pct) + 15))
        loss = float(frame.loc[case, "official_loss"])
        mass = float(frame.loc[case, "mass_kg"])
        axis.set_title(
            f"{CASE_LABELS[case]}\nOfficial loss = {loss:.3f}  |  mass = {mass:.1f} kg",
            fontsize=11,
        )
        axis.grid(axis="y", alpha=0.3)
        axis.set_facecolor("none")

    axes[0].set_ylabel("Achieved / target (%)")
    figure.suptitle(title, fontsize=13, fontweight="bold")
    figure.text(0.5, 0.01, subtitle, ha="center", fontsize=9, style="italic")
    figure.tight_layout(rect=(0, 0.05, 1, 0.92))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight", transparent=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
    plt.close(figure)
    print(f"Wrote {output} and {output.with_suffix('.pdf')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=Path("results/organizer_loss_baseline/baseline_best_designs.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/organizer_loss_baseline/target_shortfall_slide.png")
    )
    parser.add_argument(
        "--title",
        default="Single-objective GA on official loss: a low loss can hide large target shortfalls",
    )
    parser.add_argument(
        "--subtitle",
        default=(
            "Green = meets/exceeds mission target, red = shortfall. "
            "The GA is not penalized enough for payload/fuel misses to avoid them."
        ),
    )
    args = parser.parse_args()
    plot_shortfall(args.summary, args.output, args.title, args.subtitle)


if __name__ == "__main__":
    main()
