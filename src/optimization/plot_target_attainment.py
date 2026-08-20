"""Plot achieved-versus-target metrics for the three selected missions."""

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


def plot_target_attainment(
    summary_path: str | Path = "results/hybrid_optimizer/best_designs.csv",
    output_path: str | Path = "results/hybrid_optimizer/target_attainment.png",
) -> None:
    frame = pd.read_csv(summary_path).set_index("case")
    cases = [case for case in TARGETS if case in frame.index]
    metrics = [("ld", "L/D"), ("payload_m3", "Payload volume (m³)"), ("fuel_m3", "Fuel volume (m³)")]

    figure, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    x = np.arange(len(cases))
    width = 0.36
    for axis, (column, label) in zip(axes, metrics):
        achieved = np.array([float(frame.loc[case, column]) for case in cases])
        target = np.array([TARGETS[case][column] for case in cases])
        axis.bar(x - width / 2, target, width, label="Target", color="#4c78a8")
        axis.bar(x + width / 2, achieved, width, label="Achieved", color="#f58518")
        for index, value in enumerate(achieved):
            axis.text(index + width / 2, value, f"{value:.3g}", ha="center", va="bottom", fontsize=9)
        for index, value in enumerate(target):
            axis.text(index - width / 2, value, f"{value:.3g}", ha="center", va="bottom", fontsize=9)
        axis.set_xticks(x, ["Dash", "Endurance", "Capacity"])
        axis.set_ylabel(label)
        axis.set_title(f"{label}: achieved vs target")
        axis.legend()
        axis.grid(False)

    figure.suptitle("Selected-design target attainment across mission cases")
    figure.text(
        0.5,
        0.01,
        "Values below target are the shortfalls penalized by the official ReLU objective.",
        ha="center",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/hybrid_optimizer/best_designs.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/hybrid_optimizer/target_attainment.png"))
    args = parser.parse_args()
    plot_target_attainment(args.summary, args.output)


if __name__ == "__main__":
    main()
