import torch

from src.train_surrogates.nn.raw_feature_multitask import (
    BWBMultiHeadNN,
    MultiTaskLoss,
)


def test_multitask_model_shapes_and_coupled_gradient() -> None:
    torch.manual_seed(42)
    model = BWBMultiHeadNN(n_inputs=24, hidden_dim=32, latent_dim=16, dropout=0.0)
    model.train()
    predictions = model(torch.randn(8, 24))

    assert set(predictions) == {
        "mass", "payload", "fuel", "stress", "feasible_logit"
    }
    assert all(value.shape == (8,) for value in predictions.values())

    predictions["feasible_logit"].sum().backward()
    assert model.stress_head.weight.grad is not None
    assert torch.count_nonzero(model.stress_head.weight.grad).item() > 0


def test_multitask_loss_returns_all_components() -> None:
    predictions = {
        name: torch.zeros(8) for name in (
            "mass", "payload", "fuel", "stress", "feasible_logit"
        )
    }
    targets = {
        name: torch.zeros(8) for name in (
            "mass", "payload", "fuel", "stress", "feasible"
        )
    }
    losses = MultiTaskLoss()(predictions, targets)
    assert set(losses) == {
        "total", "mass", "payload", "fuel", "stress", "feasible", "consistency",
        "vae", "vae_reconstruction", "vae_kl"
    }
    assert losses["total"].ndim == 0


def test_consistency_loss_penalizes_disagreement() -> None:
    predictions = {
        name: torch.zeros(8) for name in (
            "mass", "payload", "fuel", "stress", "feasible_logit"
        )
    }
    predictions["feasible_logit"] = torch.full((8,), -5.0)
    targets = {
        name: torch.zeros(8) for name in (
            "mass", "payload", "fuel", "stress", "feasible"
        )
    }
    criterion = MultiTaskLoss(
        lambda_consistency=1.0,
        stress_boundary_scaled=1.0,
        consistency_temperature_scaled=0.2,
    )
    losses = criterion(predictions, targets)
    assert losses["consistency"].item() > 0.9
