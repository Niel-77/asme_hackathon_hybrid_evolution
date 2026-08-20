"""
Train and evaluate a sparse variational Gaussian Process (SVGP) classifier
for BWB stress feasibility, directly comparable to the XGBoost baseline in
``xgboost_classifier.py``.

This script imports the feature definition, data loading, threshold
selection, and metric functions straight from ``xgboost_classifier.py`` so
the two models are scored under identical rules -- same 24 raw features,
same train/val/test splits, same threshold-selection objective (maximize
feasible recall subject to false-feasible-rate <= 0.05 on validation), same
metric formulas. It does not modify anything in that file or any other
production module; it only trains a new candidate model and reports a
comparison.

Classification definition
--------------------------
feasible = 1   -> Max Hotspot Stress <= 335 MPa
infeasible = 0 -> Max Hotspot Stress > 335 MPa

Why a sparse variational GP instead of an exact GP
---------------------------------------------------
Exact GP inference is O(n^3) in the number of training points. With ~9.5k
training rows that is intractable. A sparse variational GP (Hensman et al.,
2015) approximates the posterior using a small set of learned inducing
points, which scales to this dataset size while still producing a
genuinely Bayesian posterior (unlike the VAE surrogate's classifier head,
which conditions on a deterministic mean latent vector at inference time
and therefore carries no real predictive-uncertainty signal).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
import time

# NOTE: matplotlib must be imported before torch/gpytorch in this process.
# xgboost_classifier.py imports matplotlib at module level; on this machine
# the conda env's libstdc++ only satisfies matplotlib's native extension if
# it is the first thing to dlopen it -- if torch/gpytorch load first, they
# pull in the system libstdc++ (via their bundled CUDA libs), which lacks
# the CXXABI version matplotlib's C extension needs. Importing matplotlib
# first avoids the conflict without touching the conda environment.
import matplotlib  # noqa: F401

import gpytorch
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.train_surrogates.classifiers.gp_model import SVGPClassifier
from src.train_surrogates.classifiers.xgboost_classifier import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    STRESS_LIMIT,
    classification_metrics,
    load_split,
    select_threshold,
)


def train_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_inducing: int,
    num_epochs: int,
    lr: float,
    device: torch.device,
    seed: int = RANDOM_STATE,
) -> tuple[SVGPClassifier, gpytorch.likelihoods.BernoulliLikelihood, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_t = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)

    kmeans = KMeans(n_clusters=num_inducing, random_state=seed, n_init=10).fit(X_train)
    inducing_points = torch.as_tensor(
        kmeans.cluster_centers_, dtype=torch.float32, device=device
    )

    model = SVGPClassifier(inducing_points).to(device)
    likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(
        [{"params": model.parameters()}, {"params": likelihood.parameters()}],
        lr=lr,
    )
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=y_t.size(0))

    losses = []
    start = time.time()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(X_t)
        loss = -mll(output, y_t)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(
                f"  epoch {epoch + 1:4d}/{num_epochs}  "
                f"elbo_loss={loss.item():.4f}  "
                f"elapsed={time.time() - start:.1f}s"
            )

    return model, likelihood, losses


@torch.no_grad()
def predict_proba(
    model: SVGPClassifier,
    likelihood: gpytorch.likelihoods.BernoulliLikelihood,
    X: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """P(feasible) via Gauss-Hermite quadrature marginalization over the
    latent GP posterior (BernoulliLikelihood's default marginal) -- this
    already integrates out the latent-function uncertainty, so no manual
    Monte Carlo sampling/averaging is needed here."""
    model.eval()
    likelihood.eval()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    preds = likelihood(model(X_t))
    return preds.probs.cpu().numpy()


def run_training(
    processed_dir: Path,
    output_dir: Path,
    max_false_feasible_rate: float,
    num_inducing: int,
    num_epochs: int,
    lr: float,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir.mkdir(parents=True, exist_ok=True)

    X_train_df, y_train, stress_train = load_split(processed_dir / "train.csv")
    X_val_df, y_val, stress_val = load_split(processed_dir / "val.csv")
    X_test_df, y_test, stress_test = load_split(processed_dir / "test.csv")

    print("\nDataset sizes")
    print("-" * 50)
    print(f"Train:      {len(X_train_df):6d}")
    print(f"Validation: {len(X_val_df):6d}")
    print(f"Test:       {len(X_test_df):6d}")

    scaler = StandardScaler().fit(X_train_df.to_numpy(dtype=float))
    X_train = scaler.transform(X_train_df.to_numpy(dtype=float))
    X_val = scaler.transform(X_val_df.to_numpy(dtype=float))
    X_test = scaler.transform(X_test_df.to_numpy(dtype=float))

    print(f"\nTraining SVGP classifier ({num_inducing} inducing points, {num_epochs} epochs)")
    print("-" * 100)
    model, likelihood, losses = train_gp(
        X_train,
        y_train.astype(np.float32),
        num_inducing=num_inducing,
        num_epochs=num_epochs,
        lr=lr,
        device=device,
    )

    val_probability = predict_proba(model, likelihood, X_val, device=device)
    test_probability = predict_proba(model, likelihood, X_test, device=device)

    threshold, val_threshold_table = select_threshold(
        y_val, val_probability, max_false_feasible_rate
    )
    print(f"\nSelected probability threshold (validation): {threshold:.4f}")

    val_metrics = classification_metrics(y_val, val_probability, threshold)
    val_metrics["roc_auc"] = float(roc_auc_score(y_val, val_probability))
    val_metrics["average_precision"] = float(
        average_precision_score(y_val, val_probability)
    )

    test_metrics = classification_metrics(y_test, test_probability, threshold)
    test_metrics["roc_auc"] = float(roc_auc_score(y_test, test_probability))
    test_metrics["average_precision"] = float(
        average_precision_score(y_test, test_probability)
    )

    print("\nValidation metrics")
    print("-" * 50)
    for key, value in val_metrics.items():
        print(f"  {key:30s}: {value}")

    print("\nTest metrics")
    print("-" * 50)
    for key, value in test_metrics.items():
        print(f"  {key:30s}: {value}")

    summary = {
        "positive_class": "feasible (stress <= 335 MPa)",
        "stress_limit_mpa": STRESS_LIMIT,
        "model": "sparse_variational_gp",
        "kernel": "ARD RBF + ConstantMean, BernoulliLikelihood",
        "num_inducing_points": num_inducing,
        "num_epochs": num_epochs,
        "learning_rate": lr,
        "final_elbo_loss": losses[-1],
        "selected_probability_threshold": threshold,
        "maximum_allowed_false_feasible_rate": max_false_feasible_rate,
        "number_of_raw_features": len(FEATURE_COLUMNS),
        "model_feature_columns": FEATURE_COLUMNS,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }

    (output_dir / "gp_classifier_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "likelihood_state_dict": likelihood.state_dict(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "num_inducing": num_inducing,
            "input_dim": len(FEATURE_COLUMNS),
        },
        output_dir / "gp_stress_feasibility_svgp.pt",
    )
    print(f"\nSaved summary to {output_dir / 'gp_classifier_summary.json'}")
    print(f"Saved model to {output_dir / 'gp_stress_feasibility_svgp.pt'}")

    xgb_summary_path = Path("results/xgb_stress_baseline/baseline_classifier_summary.json")
    if xgb_summary_path.exists():
        xgb_summary = json.loads(xgb_summary_path.read_text())
        print("\nComparison vs XGBoost baseline (test set)")
        print("-" * 100)
        header = f"{'metric':25s} {'xgboost':>15s} {'gp':>15s}"
        print(header)
        print("-" * len(header))
        compare_keys = [
            "roc_auc",
            "average_precision",
            "feasible_recall",
            "feasible_precision",
            "false_feasible_rate",
            "balanced_accuracy",
            "threshold",
        ]
        for key in compare_keys:
            xgb_value = xgb_summary["test_metrics"].get(key)
            gp_value = test_metrics.get(key)
            print(f"{key:25s} {xgb_value:15.4f} {gp_value:15.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/gp_stress_classifier")
    )
    parser.add_argument("--max-false-feasible-rate", type=float, default=0.05)
    parser.add_argument("--num-inducing", type=int, default=400)
    parser.add_argument("--num-epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)

    args = parser.parse_args()

    run_training(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        max_false_feasible_rate=args.max_false_feasible_rate,
        num_inducing=args.num_inducing,
        num_epochs=args.num_epochs,
        lr=args.lr,
    )
