"""Raw-feature multi-task neural surrogate used by the training workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as functional
from torch import nn


class MLPBlock(nn.Module):
    """Linear, batch-normalization, SiLU, and dropout block."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualMLPBlock(nn.Module):
    """Smooth residual block that does not depend on batch statistics."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.LayerNorm(out_features),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_features, out_features),
            nn.LayerNorm(out_features),
        )
        self.skip = (
            nn.Identity()
            if in_features == out_features
            else nn.Linear(in_features, out_features)
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.skip(x))


class SmoothHead(nn.Module):
    """Small LayerNorm/SiLU head for differentiable outputs."""

    def __init__(self, in_features: int, hidden_features: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.LayerNorm(hidden_features),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ResidualBWBMultiHeadNN(nn.Module):
    """Residual, smooth-activation version for gradient-based optimization."""

    def __init__(
        self,
        n_inputs: int = 24,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            ResidualMLPBlock(n_inputs, hidden_dim, dropout),
            ResidualMLPBlock(hidden_dim, hidden_dim, dropout),
            ResidualMLPBlock(hidden_dim, latent_dim, dropout),
        )
        self.mass_head = SmoothHead(latent_dim, 64, dropout)
        self.payload_head = SmoothHead(latent_dim, 64, dropout)
        self.fuel_head = SmoothHead(latent_dim, 64, dropout)
        self.stress_encoder = nn.Sequential(
            ResidualMLPBlock(latent_dim, 128, dropout),
            ResidualMLPBlock(128, 64, dropout),
        )
        self.stress_head = nn.Linear(64, 1)
        self.feasibility_head = nn.Sequential(
            nn.Linear(65, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.shared(x)
        stress_latent = self.stress_encoder(shared)
        stress = self.stress_head(stress_latent)
        feasibility_input = torch.cat([stress_latent, stress], dim=1)
        return {
            "mass": self.mass_head(shared).squeeze(-1),
            "payload": self.payload_head(shared).squeeze(-1),
            "fuel": self.fuel_head(shared).squeeze(-1),
            "stress": stress.squeeze(-1),
            "feasible_logit": self.feasibility_head(
                feasibility_input
            ).squeeze(-1),
        }


class BWBMultiHeadNN(nn.Module):
    """Multi-task surrogate with coupled stress and feasibility heads."""

    def __init__(
        self,
        n_inputs: int = 24,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.shared = nn.Sequential(
            MLPBlock(n_inputs, hidden_dim, dropout),
            MLPBlock(hidden_dim, hidden_dim, dropout),
            MLPBlock(hidden_dim, latent_dim, dropout),
        )

        self.mass_head = nn.Sequential(
            MLPBlock(latent_dim, 64, dropout),
            nn.Linear(64, 1),
        )
        self.payload_head = nn.Sequential(
            MLPBlock(latent_dim, 64, dropout),
            nn.Linear(64, 1),
        )
        self.fuel_head = nn.Sequential(
            MLPBlock(latent_dim, 64, dropout),
            nn.Linear(64, 1),
        )

        self.stress_encoder = nn.Sequential(
            MLPBlock(latent_dim, 128, dropout),
            MLPBlock(128, 64, dropout),
        )
        self.stress_head = nn.Linear(64, 1)

        # The stress prediction remains attached to the graph. Classification
        # gradients therefore update both the stress head and representation.
        self.feasibility_head = nn.Sequential(
            nn.Linear(64 + 1, 32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.shared(x)
        stress_latent = self.stress_encoder(shared)
        stress_pred = self.stress_head(stress_latent)
        feasibility_input = torch.cat([stress_latent, stress_pred], dim=1)

        return {
            "mass": self.mass_head(shared).squeeze(-1),
            "payload": self.payload_head(shared).squeeze(-1),
            "fuel": self.fuel_head(shared).squeeze(-1),
            "stress": stress_pred.squeeze(-1),
            "feasible_logit": self.feasibility_head(
                feasibility_input
            ).squeeze(-1),
        }


@dataclass(frozen=True)
class MonotonicFeature:
    """Soft prior for the direction of a stress response."""

    name: str
    direction: int
    perturb_fraction: float = 0.05

    def __post_init__(self) -> None:
        if self.direction not in {-1, 1}:
            raise ValueError("direction must be -1 or +1")


DEFAULT_MONOTONIC_FEATURES = (
    MonotonicFeature("Skin Thickness", -1),
    MonotonicFeature("Spar Thickness", -1),
    MonotonicFeature("Rib Thickness", -1),
    MonotonicFeature("Fuselage Struct Thickness", -1),
    MonotonicFeature("Fuselage Struct Width", -1),
)


def counterfactual_monotonicity_loss(
    model: nn.Module,
    features_scaled: torch.Tensor,
    feature_columns: Sequence[str],
    scaled_feature_min: torch.Tensor,
    scaled_feature_max: torch.Tensor,
    monotonic_features: Sequence[MonotonicFeature] = DEFAULT_MONOTONIC_FEATURES,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Penalize stress moving opposite to selected soft structural priors.

    ``features_scaled`` is the tensor actually passed to the network. The
    supplied bounds and perturbations are therefore expected in the same
    standardized coordinate system. Only the stress output participates in
    this regularizer; the other multitask heads are unaffected.
    """
    if not monotonic_features:
        return features_scaled.new_zeros(()), {}

    counterfactuals = []
    indices = []
    deltas = []
    diagnostics: dict[str, float] = {}
    for spec in monotonic_features:
        if spec.name not in feature_columns:
            raise ValueError(f"Unknown monotonic feature: {spec.name}")
        index = feature_columns.index(spec.name)
        delta = spec.perturb_fraction * (
            scaled_feature_max[index] - scaled_feature_min[index]
        )
        counterfactual = features_scaled.clone()
        counterfactual[:, index] = torch.clamp(
            counterfactual[:, index] + delta,
            max=scaled_feature_max[index],
        )
        counterfactuals.append(counterfactual)
        indices.append(spec)
        deltas.append(delta)

    # One forward pass for the base batch and all counterfactual batches. This
    # keeps the regularizer tractable during five-fold ablations.
    stacked = torch.cat([features_scaled, *counterfactuals], dim=0)
    stacked_stress = model(stacked)["stress"]
    batch_size = features_scaled.shape[0]
    base_stress = stacked_stress[:batch_size]
    penalties = []
    for offset, spec in enumerate(indices, start=1):
        counterfactual_stress = stacked_stress[
            offset * batch_size : (offset + 1) * batch_size
        ]
        change = counterfactual_stress - base_stress
        violation = functional.relu(-spec.direction * change)
        penalties.append(violation.square().mean())
        diagnostics[f"mono_{spec.name}"] = float(
            violation.detach().mean().cpu()
        )
    return torch.stack(penalties).mean(), diagnostics


@torch.no_grad()
def monotonic_violation_rates(
    model: nn.Module,
    features_scaled: torch.Tensor,
    feature_columns: Sequence[str],
    scaled_feature_min: torch.Tensor,
    scaled_feature_max: torch.Tensor,
    monotonic_features: Sequence[MonotonicFeature] = DEFAULT_MONOTONIC_FEATURES,
) -> dict[str, float]:
    """Measure the fraction of counterfactual stress-direction violations."""
    model.eval()
    counterfactuals = []
    specs = []
    results: dict[str, float] = {}
    for spec in monotonic_features:
        index = feature_columns.index(spec.name)
        delta = spec.perturb_fraction * (
            scaled_feature_max[index] - scaled_feature_min[index]
        )
        counterfactual = features_scaled.clone()
        counterfactual[:, index] = torch.clamp(
            counterfactual[:, index] + delta,
            max=scaled_feature_max[index],
        )
        counterfactuals.append(counterfactual)
        specs.append(spec)
    stacked = torch.cat([features_scaled, *counterfactuals], dim=0)
    stacked_stress = model(stacked)["stress"]
    batch_size = features_scaled.shape[0]
    base_stress = stacked_stress[:batch_size]
    for offset, spec in enumerate(specs, start=1):
        change = (
            stacked_stress[offset * batch_size : (offset + 1) * batch_size]
            - base_stress
        )
        results[spec.name] = float(
            (spec.direction * change < 0).float().mean().cpu()
        )
    return results


class MultiTaskLoss(nn.Module):
    """Weighted Huber regression and binary feasibility objective."""

    def __init__(
        self,
        lambda_mass: float = 1.0,
        lambda_payload: float = 1.0,
        lambda_fuel: float = 1.0,
        lambda_stress: float = 2.0,
        lambda_feasible: float = 3.0,
        lambda_consistency: float = 0.0,
        stress_boundary_scaled: float | None = None,
        consistency_temperature_scaled: float = 1.0,
        feasible_pos_weight: float | None = None,
        lambda_vae: float = 0.0,
    ) -> None:
        super().__init__()
        self.loss_weights = {
            "mass": lambda_mass,
            "payload": lambda_payload,
            "fuel": lambda_fuel,
            "stress": lambda_stress,
            "feasible": lambda_feasible,
            "consistency": lambda_consistency,
            "vae": lambda_vae,
        }
        self.stress_boundary_scaled = stress_boundary_scaled
        self.consistency_temperature_scaled = consistency_temperature_scaled
        self.regression_loss = nn.HuberLoss(delta=1.0)
        pos_weight = (
            None
            if feasible_pos_weight is None
            else torch.tensor([feasible_pos_weight], dtype=torch.float32)
        )
        self.classification_loss = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

    def forward(
        self,
        predictions: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        losses = {
            name: self.regression_loss(predictions[name], targets[name])
            for name in ("mass", "payload", "fuel", "stress")
        }
        losses["feasible"] = self.classification_loss(
            predictions["feasible_logit"], targets["feasible"]
        )
        if "vae_reconstruction" in predictions:
            losses["vae_reconstruction"] = nn.functional.mse_loss(
                predictions["vae_reconstruction"], targets["features"]
            )
            log_var = predictions["vae_log_var"]
            mu = predictions["vae_mu"]
            losses["vae_kl"] = -0.5 * torch.mean(
                torch.sum(1.0 + log_var - mu.square() - log_var.exp(), dim=1)
            )
            losses["vae"] = (
                losses["vae_reconstruction"] + losses["vae_kl"]
            )
        else:
            losses["vae_reconstruction"] = predictions["stress"].new_zeros(())
            losses["vae_kl"] = predictions["stress"].new_zeros(())
            losses["vae"] = predictions["stress"].new_zeros(())
        if self.loss_weights["consistency"]:
            if self.stress_boundary_scaled is None:
                raise ValueError(
                    "stress_boundary_scaled is required for consistency loss"
                )
            stress_feasibility = torch.sigmoid(
                (
                    self.stress_boundary_scaled - predictions["stress"]
                ) / self.consistency_temperature_scaled
            )
            classifier_feasibility = torch.sigmoid(
                predictions["feasible_logit"]
            )
            losses["consistency"] = nn.functional.mse_loss(
                classifier_feasibility,
                stress_feasibility,
            )
        else:
            losses["consistency"] = predictions["stress"].new_zeros(())
        losses["total"] = sum(
            self.loss_weights[name] * losses[name]
            for name in ("mass", "payload", "fuel", "stress", "feasible", "consistency")
        ) + self.loss_weights["vae"] * losses["vae"]
        return losses
