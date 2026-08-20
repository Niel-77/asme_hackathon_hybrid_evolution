import sys
from pathlib import Path
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.core.mixed import MixedVariableMating, MixedVariableSampling, MixedVariableDuplicateElimination
from pymoo.core.problem import Problem
from pymoo.core.variable import Real, Choice
import torch

from src.optimization.problem import (
    Mission, BOUNDS_MIN, BOUNDS_MAX, DISCRETE_INDICES,
    snap_discrete, design_frame, official_loss
)
from src.optimization.differentiable_surrogate_optimizer import DifferentiableStructuralSurrogate, MajorityEnsembleGate
from models.ld_surrogate.differentiable_ld import DifferentiableLDSurrogate


class OrganizerLossProblem(Problem):
    def __init__(self, mission: Mission):
        variables = {}
        for index, (lower, upper) in enumerate(zip(BOUNDS_MIN, BOUNDS_MAX)):
            if index == 14:
                variables[f"x{index}"] = Choice(options=list(range(3, 15)))
            elif index == 17:
                variables[f"x{index}"] = Choice(options=list(range(3, 12, 2)))
            elif index == 18:
                variables[f"x{index}"] = Choice(options=list(range(3, 13)))
            else:
                variables[f"x{index}"] = Real(bounds=(0.0, 1.0))
        super().__init__(vars=variables, n_obj=1, n_ieq_constr=1, elementwise=True)
        self.mission = mission
        self.structural = DifferentiableStructuralSurrogate(
            Path("results/raw_feature_multitask_nn_consistency/raw_feature_multitask_consistency.pt")
        )
        self.ld_model = DifferentiableLDSurrogate()
        self.majority_gate = MajorityEnsembleGate()

    @staticmethod
    def array_from_dict(values: dict[str, float]) -> np.ndarray:
        design = np.empty(21, dtype=float)
        for index, (lower, upper) in enumerate(zip(BOUNDS_MIN, BOUNDS_MAX)):
            value = float(values[f"x{index}"])
            if index in DISCRETE_INDICES:
                design[index] = value
            else:
                design[index] = lower + value * (upper - lower)
        return snap_discrete(design)

    def _evaluate(self, values, out, *args, **kwargs):
        design = self.array_from_dict(values)
        with torch.no_grad():
            loss, metrics = official_loss(
                torch.as_tensor(design, dtype=torch.float32),
                self.mission,
                self.structural,
                self.ld_model,
            )
        # Apply safety gate
        screen = self.majority_gate.screen(design_frame(design, self.mission))
        metrics["probability"] = screen["average_probability"]
        
        # Optimize OFFICIAL loss!
        out["F"] = [float(loss.detach())]
        # Only constraint is stress feasibility and minimum mass (so we don't go negative)
        out["G"] = [0.0 if screen["majority_feasible"] and metrics["mass_kg"] >= 19.5 else 1.0]
        out["metrics"] = metrics


def main():
    # Use the max capacity mission to show how badly it fails
    mission = Mission(altitude_kft=35.0, kcas=250.0, aoa_deg=5.0, target_ld=15.0, target_payload_m3=1.0, target_fuel_m3=1.75)
    problem = OrganizerLossProblem(mission)
    
    algorithm = GA(
        pop_size=50,
        sampling=MixedVariableSampling(),
        mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
        eliminate_duplicates=MixedVariableDuplicateElimination(),
    )
    
    print("Running GA on Organizer Loss...")
    result = minimize(
        problem,
        algorithm,
        ("n_gen", 150),
        seed=42,
        verbose=True,
        save_history=True,
    )
    
    history = result.history
    generations = []
    best_scores = []
    best_masses = []
    best_payloads = []
    best_fuels = []
    
    for gen, algo in enumerate(history):
        pop = algo.pop
        if pop is None or len(pop) == 0:
            continue
        
        # Filter feasible
        feasible = [ind for ind in pop if ind.G[0] <= 0]
        if not feasible:
            continue
            
        # Get best individual by official loss (F)
        best_ind = min(feasible, key=lambda ind: ind.F[0])
        metrics = best_ind.get("metrics")
        
        generations.append(gen)
        best_scores.append(best_ind.F[0])
        best_masses.append(metrics["mass_kg"])
        best_payloads.append(metrics["payload_m3"])
        best_fuels.append(metrics["fuel_m3"])
        
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    
    axes[0].plot(generations, best_scores, 'k-', linewidth=2)
    axes[0].set_ylabel("Official Organizer Score\n(Lower is Better)")
    axes[0].set_title("Genetic Algorithm Minimizing Organizer Loss")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(generations, best_masses, 'b-', linewidth=2)
    axes[1].axhline(19.5, color='r', linestyle='--', label="Absolute Min Mass Boundary")
    axes[1].set_ylabel("Aircraft Empty Weight (kg)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(generations, best_payloads, 'g-', linewidth=2, label="Payload Vol")
    axes[2].plot(generations, best_fuels, 'm-', linewidth=2, label="Fuel Vol")
    axes[2].axhline(mission.target_payload_m3, color='g', linestyle='--', alpha=0.5, label="Target Payload")
    axes[2].axhline(mission.target_fuel_m3, color='m', linestyle='--', alpha=0.5, label="Target Fuel")
    axes[2].set_xlabel("GA Generation")
    axes[2].set_ylabel("Volume ($m^3$)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = Path("results/ga_global/organizer_loss_collapse.png")
    plot_path.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(plot_path, dpi=200)
    print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    main()
