"""Sparse variational GP model definition and frozen inference-time loader
for the stress-feasibility classifier.

Shared by ``gp_classifier.py`` (training/evaluation) and
``src/optimization/differentiable_surrogate_optimizer.py`` (the production
majority ensemble gate), so the exact same model architecture is used for
training and for scoring designs during optimization. Deliberately has no
matplotlib/plotting dependency so it stays safe to import on the production
optimization hot path.
"""

from __future__ import annotations

from pathlib import Path

import gpytorch
import torch


class SVGPClassifier(gpytorch.models.ApproximateGP):
    """Sparse variational GP with an ARD RBF kernel over the 24 raw features."""

    def __init__(self, inducing_points: torch.Tensor):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.size(1))
        )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class GPStressClassifier:
    """Frozen inference wrapper around a trained SVGP + BernoulliLikelihood
    checkpoint. Scores raw-physical-unit feature rows (mean/scale
    standardization is applied internally, matching training)."""

    def __init__(self, checkpoint_path: Path, device: str = "cpu") -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.mean = torch.as_tensor(checkpoint["scaler_mean"], dtype=torch.float32)
        self.scale = torch.as_tensor(checkpoint["scaler_scale"], dtype=torch.float32)

        inducing_points = torch.zeros(checkpoint["num_inducing"], checkpoint["input_dim"])
        self.model = SVGPClassifier(inducing_points)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.likelihood = gpytorch.likelihoods.BernoulliLikelihood()
        self.likelihood.load_state_dict(checkpoint["likelihood_state_dict"])
        self.likelihood.eval()

    @torch.no_grad()
    def predict_proba(self, raw_features: torch.Tensor) -> torch.Tensor:
        """raw_features: (n, 24) tensor in original physical units."""
        scaled = (raw_features - self.mean.to(raw_features)) / self.scale.to(raw_features)
        preds = self.likelihood(self.model(scaled))
        return preds.probs


__all__ = ["SVGPClassifier", "GPStressClassifier"]
