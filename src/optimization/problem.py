"""Shared problem definition for the hybrid global/local optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymoo.core.variable import Choice, Real
from pymoo.core.problem import Problem

from src.optimization.differentiable_surrogate_optimizer import (
    BOUNDS_MAX,
    BOUNDS_MIN,
    DESIGN_FEATURES,
    FEATURES,
    DISCRETE_INDICES,
    DifferentiableStructuralSurrogate,
    MajorityEnsembleGate,
)


@dataclass(frozen=True)
class Mission:
    altitude_kft: float
    kcas: float
    aoa_deg: float
    target_ld: float
    target_payload_m3: float
    target_fuel_m3: float


def snap_discrete(design: np.ndarray) -> np.ndarray:
    """Apply the fixed integer/odd-rib rules used by both search stages."""
    result = np.asarray(design, dtype=float).copy()
    result[14] = np.round(result[14])
    result[17] = 3.0 + 2.0 * np.round((result[17] - 3.0) / 2.0)
    result[18] = np.round(result[18])
    return np.clip(result, BOUNDS_MIN, BOUNDS_MAX)


def design_frame(design: np.ndarray, mission: Mission) -> pd.DataFrame:
    values = np.concatenate(
        [design[:10], [mission.altitude_kft, mission.kcas, mission.aoa_deg], design[10:]]
    )
    return pd.DataFrame([values], columns=FEATURES)


def official_loss(
    design: torch.Tensor,
    mission: Mission,
    structural: DifferentiableStructuralSurrogate,
    ld_model,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the competition objective without embedding stress in it."""
    mission_tensor = design.new_tensor(
        [mission.altitude_kft, mission.kcas, mission.aoa_deg]
    )
    features = torch.cat([design[:10], mission_tensor, design[10:]])[None, :]
    prediction = structural(features)
    geometry = {name: design[i] for i, name in enumerate(DESIGN_FEATURES[:10])}
    aero = ld_model.from_mapping(
        geometry,
        altitude_kft=mission.altitude_kft,
        kcas=mission.kcas,
        aoa=mission.aoa_deg,
    )

    loss = (
        0.4 * prediction["mass"][0] / 50.0
        + 0.2 * torch.relu((mission.target_ld - aero["ld"]) / mission.target_ld)
        + 0.2 * torch.relu(
            (mission.target_fuel_m3 - prediction["fuel"][0] / 1e9)
            / mission.target_fuel_m3
        )
        + 0.2 * torch.relu(
            (mission.target_payload_m3 - prediction["payload"][0] / 1e9)
            / mission.target_payload_m3
        )
    )
    return loss, {
        "official_loss": float(loss.detach()),
        "mass_kg": float(prediction["mass"][0].detach()),
        "payload_m3": float((prediction["payload"][0] / 1e9).detach()),
        "fuel_m3": float((prediction["fuel"][0] / 1e9).detach()),
        "stress_mpa": float(prediction["stress"][0].detach()),
        "probability": float(prediction["probability"][0].detach()),
        "ld": float(aero["ld"].detach()),
    }


def target_gap_loss(
    design: torch.Tensor,
    mission: Mission,
    structural: DifferentiableStructuralSurrogate,
    ld_model,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return an L2-based gap penalty for optimization, plus official metrics."""
    # We still need the official metrics for reporting
    _, metrics = official_loss(design, mission, structural, ld_model)
    
    # Extract detached/reattached gradients where needed, but we can compute directly
    mission_tensor = design.new_tensor(
        [mission.altitude_kft, mission.kcas, mission.aoa_deg]
    )
    features = torch.cat([design[:10], mission_tensor, design[10:]])[None, :]
    prediction = structural(features)
    geometry = {name: design[i] for i, name in enumerate(DESIGN_FEATURES[:10])}
    aero = ld_model.from_mapping(
        geometry,
        altitude_kft=mission.altitude_kft,
        kcas=mission.kcas,
        aoa=mission.aoa_deg,
    )

    ld_gap = (mission.target_ld - aero["ld"]) / mission.target_ld
    fuel_gap = (mission.target_fuel_m3 - prediction["fuel"][0] / 1e9) / mission.target_fuel_m3
    payload_gap = (mission.target_payload_m3 - prediction["payload"][0] / 1e9) / mission.target_payload_m3
    
    gap_loss = (ld_gap ** 2) + (fuel_gap ** 2) + (payload_gap ** 2) + 0.1 * (prediction["mass"][0] / 50.0)
    
    return gap_loss, metrics


class HybridSurrogateProblem(Problem):
    """Mixed-variable pymoo problem with majority-vote feasibility constraint."""

    def __init__(self, mission: Mission, majority_gate: MajorityEnsembleGate | None = None):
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
        super().__init__(vars=variables, n_obj=1, n_ieq_constr=4, elementwise=True)
        self.mission = mission
        checkpoint_path = Path(
            "results/raw_feature_multitask_nn_consistency/"
            "raw_feature_multitask_consistency.pt"
        )
        self.structural = DifferentiableStructuralSurrogate(checkpoint_path)
        from models.ld_surrogate.differentiable_ld import DifferentiableLDSurrogate

        self.ld_model = DifferentiableLDSurrogate()
        self.majority_gate = majority_gate or MajorityEnsembleGate()

        # GPU-resident copies of the same two differentiable models, used only
        # by the Adam local-refinement stage (src/optimization/local_refinement.py),
        # which repeatedly backprops through them. The GA above and the
        # majority-vote screen stay on `self.structural`/`self.ld_model` (CPU):
        # both are elementwise, non-differentiable, single-design calls that
        # gain nothing from a device transfer. When CUDA isn't available these
        # just alias the CPU objects.
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.structural_device = DifferentiableStructuralSurrogate(checkpoint_path, device=self.device)
            self.ld_model_device = DifferentiableLDSurrogate().to(self.device)
        else:
            self.device = torch.device("cpu")
            self.structural_device = self.structural
            self.ld_model_device = self.ld_model

    @staticmethod
    def array_from_dict(values: dict[str, float]) -> np.ndarray:
        """Convert normalized GA variables and discrete choices to physical units."""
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
            gap_loss, metrics = target_gap_loss(
                torch.as_tensor(design, dtype=torch.float32),
                self.mission,
                self.structural,
                self.ld_model,
            )
        screen = self.majority_gate.screen(design_frame(design, self.mission))
        metrics["probability"] = screen["average_probability"]
        # Use the gap loss as the main objective for the GA
        out["F"] = [float(gap_loss.detach())]
        out["G"] = [
            0.0 if screen["majority_feasible"] else 1.0,
            19.5 - metrics["mass_kg"],
            -metrics["payload_m3"],
            -metrics["fuel_m3"],
        ]
        out["metrics"] = metrics
        out["majority_screen"] = screen


__all__ = ["HybridSurrogateProblem", "Mission", "design_frame", "official_loss", "snap_discrete"]
