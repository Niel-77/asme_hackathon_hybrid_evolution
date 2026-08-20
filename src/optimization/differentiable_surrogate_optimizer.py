"""Differentiable inverse-design models and majority-vote safety screen.

Continuous design variables are optimized with the retained multitask
consistency neural surrogate. Rib and fuselage-member counts are held fixed
throughout each search. The multitask feasibility probability can provide a
soft gradient-path safety signal, while XGBoost, a sparse variational GP
classifier, and multitask outputs are still evaluated together by the hard
majority screen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
import xgboost as xgb

from models.ld_surrogate.differentiable_ld import DifferentiableLDSurrogate
from src.train_surrogates.classifiers.gp_model import GPStressClassifier
from src.train_surrogates.nn.raw_feature_multitask import BWBMultiHeadNN


ROOT = Path(__file__).resolve().parents[2]
FEATURES = [
    "C2/C1", "C3/C1", "C4/C1", "B1/C1", "B2/C1", "B3/C1", "X3/C1",
    "S1", "S3", "C1", "Altitude", "KCAS", "AOA", "Skin Thickness",
    "Front Spar Chord %", "Rear Spar Chord %", "Spar Thickness", "# of Ribs",
    "Rib Thickness", "Wingbox Cutout", "# of Fuselage Ribs",
    "# of Fuselage Spars", "Fuselage Struct Thickness", "Fuselage Struct Width",
]

# The optimizer vector excludes the fixed mission variables Altitude/KCAS/AOA.
DESIGN_FEATURES = FEATURES[:10] + FEATURES[13:]
DISCRETE_INDICES = (14, 17, 18)
BOUNDS_MIN = np.array([
    0.55, 0.18, 0.06, 0.10, 0.05, 0.35, 0.50, 40.0, 20.0, 2500.0,
    0.00030, 0.18, 0.55, 0.00098, 3.0, 0.0015, 0.01, 3.0, 3.0, 0.002, 0.0010,
])
BOUNDS_MAX = np.array([
    0.85, 0.28, 0.09, 0.20, 0.20, 0.70, 0.65, 60.0, 40.0, 4000.0,
    0.0050, 0.35, 0.75, 0.0080, 14.0, 0.015, 0.05, 11.0, 12.0, 0.025, 0.015,
])


@dataclass(frozen=True)
class OptimizationCase:
    altitude_kft: float
    kcas: float
    aoa_deg: float
    target_ld: float
    target_payload_m3: float
    target_fuel_m3: float


def _load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


class DifferentiableStructuralSurrogate:
    """Frozen consistency NN with physical-unit output conversion."""

    def __init__(self, checkpoint_path: Path, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        checkpoint = _load_checkpoint(checkpoint_path)
        config = checkpoint["training_config"]
        self.model = BWBMultiHeadNN(
            n_inputs=len(checkpoint["feature_columns"]),
            hidden_dim=config["hidden_dim"],
            latent_dim=config["latent_dim"],
            dropout=config["dropout"],
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.to(self.device)
        self.feature_columns = checkpoint["feature_columns"]
        self.feature_mean = torch.as_tensor(
            checkpoint["feature_scaler_mean"], dtype=torch.float32, device=self.device
        )
        self.feature_scale = torch.as_tensor(
            checkpoint["feature_scaler_scale"], dtype=torch.float32, device=self.device
        )
        self.target_scalers = checkpoint["target_scalers"]

    def _inverse(self, name: str, value: torch.Tensor) -> torch.Tensor:
        scaler = self.target_scalers[name]
        result = value * float(scaler["scale"][0]) + float(scaler["mean"][0])
        return torch.expm1(result) if name == "stress" else result

    def __call__(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        scaled = (features - self.feature_mean.to(features)) / self.feature_scale.to(features)
        prediction = self.model(scaled)
        return {
            "mass": self._inverse("mass", prediction["mass"]),
            "payload": self._inverse("payload", prediction["payload"]),
            "fuel": self._inverse("fuel", prediction["fuel"]),
            "stress": self._inverse("stress", prediction["stress"]),
            "probability": torch.sigmoid(prediction["feasible_logit"]),
        }


class MajorityEnsembleGate:
    """Non-differentiable screening gate used after gradient optimization."""

    def __init__(self) -> None:
        self.xgb = xgb.XGBClassifier()
        self.xgb.load_model(ROOT / "results/xgb_stress_baseline/xgb_stress_feasibility_baseline.json")
        self.thresholds = {
            "xgboost": self._threshold("xgb_stress_baseline/baseline_classifier_summary.json"),
            "gp": self._threshold("gp_stress_classifier/gp_classifier_summary.json"),
            "multitask": self._threshold(
                "raw_feature_multitask_nn_consistency/"
                "raw_feature_multitask_consistency_summary.json"
            ),
        }
        self.gp = GPStressClassifier(ROOT / "results/gp_stress_classifier/gp_stress_feasibility_svgp.pt")
        checkpoint_path = ROOT / "results/raw_feature_multitask_nn_consistency/raw_feature_multitask_consistency.pt"
        self.multitask = DifferentiableStructuralSurrogate(checkpoint_path)

    @staticmethod
    def _threshold(relative_path: str) -> float:
        summary = json.loads((ROOT / "results" / relative_path).read_text())
        return float(summary["selected_probability_threshold"])

    @torch.no_grad()
    def screen(self, features: np.ndarray | pd.DataFrame) -> dict[str, object]:
        frame = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features, columns=FEATURES)
        xgb_probability = float(self.xgb.predict_proba(frame[FEATURES])[:, 1][0])
        tensor = torch.as_tensor(frame[FEATURES].to_numpy(dtype=np.float32))
        gp_probability = float(self.gp.predict_proba(tensor)[0])
        multitask_probability = float(self.multitask(tensor)["probability"][0])
        probabilities = {
            "xgboost": xgb_probability,
            "gp": gp_probability,
            "multitask": multitask_probability,
        }
        average_probability = float(np.mean(list(probabilities.values())))
        votes = {
            name: value >= self.thresholds[name]
            for name, value in probabilities.items()
        }
        return {
            "probabilities": probabilities,
            "average_probability": average_probability,
            "thresholds": self.thresholds,
            "votes": votes,
            "majority_feasible": sum(votes.values()) >= 2,
        }


class DifferentiableOptimizer:
    """Projected Adam optimizer with frozen discrete design variables."""

    def __init__(self, case: OptimizationCase, discrete_values: dict[int, float]) -> None:
        self.case = case
        self.discrete_values = discrete_values
        self.ld_model = DifferentiableLDSurrogate()
        self.structural = DifferentiableStructuralSurrogate(
            ROOT / "results/raw_feature_multitask_nn_consistency/raw_feature_multitask_consistency.pt"
        )

    def _full_design(self, continuous: torch.Tensor) -> torch.Tensor:
        values = []
        continuous_index = 0
        for index in range(len(DESIGN_FEATURES)):
            if index in DISCRETE_INDICES:
                values.append(continuous.new_tensor(self.discrete_values[index]))
            else:
                values.append(continuous[continuous_index])
                continuous_index += 1
        return torch.stack(values)

    def _feature_frame(self, design: torch.Tensor) -> torch.Tensor:
        mission = design.new_tensor([
            self.case.altitude_kft,
            self.case.kcas,
            self.case.aoa_deg,
        ])
        return torch.cat([design[:10], mission, design[10:]])

    def objective(self, continuous: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        design = self._full_design(continuous)
        features = self._feature_frame(design).unsqueeze(0)
        prediction = self.structural(features)
        geometry = {
            name: design[index]
            for index, name in enumerate(DESIGN_FEATURES[:10])
        }
        aero = self.ld_model.from_mapping(
            geometry,
            altitude_kft=self.case.altitude_kft,
            kcas=self.case.kcas,
            aoa=self.case.aoa_deg,
        )
        shortfall = lambda value, target: functional.softplus((target - value) / 0.05)
        loss = (
            0.40 * prediction["mass"][0] / 50.0
            + 0.20 * shortfall(aero["ld"], self.case.target_ld)
            + 0.20 * shortfall(prediction["payload"][0] / 1e9, self.case.target_payload_m3)
            + 0.20 * shortfall(prediction["fuel"][0] / 1e9, self.case.target_fuel_m3)
            + 2.0 * functional.softplus((prediction["stress"][0] - 335.0) / 25.0)
        )
        diagnostics = {
            "loss": float(loss.detach()),
            "mass_kg": float(prediction["mass"][0].detach()),
            "stress_mpa": float(prediction["stress"][0].detach()),
            "ld": float(aero["ld"].detach()),
        }
        return loss, diagnostics

    def run(self, initial_design: np.ndarray, steps: int = 500, learning_rate: float = 0.02) -> dict:
        initial = torch.as_tensor(initial_design, dtype=torch.float32)
        continuous_mask = torch.ones(len(DESIGN_FEATURES), dtype=torch.bool)
        continuous_mask[list(DISCRETE_INDICES)] = False
        continuous = torch.nn.Parameter(initial[continuous_mask].clone())
        optimizer = torch.optim.Adam([continuous], lr=learning_rate)
        history = []
        lower = torch.as_tensor(BOUNDS_MIN[continuous_mask], dtype=continuous.dtype)
        upper = torch.as_tensor(BOUNDS_MAX[continuous_mask], dtype=continuous.dtype)
        for _ in range(steps):
            optimizer.zero_grad()
            clipped = torch.max(torch.min(continuous, upper), lower)
            loss, diagnostics = self.objective(clipped)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                continuous.clamp_(lower, upper)
            history.append(diagnostics)
        final = self._full_design(continuous.detach())
        return {"design": final.numpy(), "history": history}


def design_frame(design: np.ndarray, case: OptimizationCase) -> pd.DataFrame:
    values = np.concatenate([design[:10], [case.altitude_kft, case.kcas, case.aoa_deg], design[10:]])
    return pd.DataFrame([values], columns=FEATURES)


def run_case(
    case: OptimizationCase,
    discrete_values: dict[int, float],
    initial_design: np.ndarray | None = None,
    steps: int = 500,
    learning_rate: float = 0.02,
) -> dict[str, object]:
    """Optimize one fixed-discrete case and apply the majority screen."""
    if initial_design is None:
        initial_design = (BOUNDS_MIN + BOUNDS_MAX) / 2.0
    optimizer = DifferentiableOptimizer(case, discrete_values)
    result = optimizer.run(initial_design, steps=steps, learning_rate=learning_rate)
    frame = design_frame(result["design"], case)
    result["majority_screen"] = MajorityEnsembleGate().screen(frame)
    result["features"] = frame
    return result


__all__ = [
    "DESIGN_FEATURES",
    "DifferentiableOptimizer",
    "MajorityEnsembleGate",
    "OptimizationCase",
    "design_frame",
    "run_case",
]
