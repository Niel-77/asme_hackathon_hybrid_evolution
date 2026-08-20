import numpy as np
import pandas as pd
import torch

from models.ld_surrogate.differentiable_ld import (
    GEOM_KEYS,
    DifferentiableLDSurrogate,
)
from models.ld_surrogate.predict_ld import predict_ld


def _test_rows() -> pd.DataFrame:
    return pd.read_csv("data/processed/test.csv").iloc[[0, 100, 500]]


def test_torch_ld_matches_numpy_checkpoint() -> None:
    model = DifferentiableLDSurrogate()
    rows = _test_rows()
    x = torch.tensor(
        rows[list(GEOM_KEYS) + ["Altitude", "KCAS", "AOA"]].to_numpy(),
        dtype=torch.float64,
    )
    output = model(x)
    for index, (_, row) in enumerate(rows.iterrows()):
        numpy_output = predict_ld(
            {key: row[key] for key in GEOM_KEYS},
            row["Altitude"],
            row["KCAS"],
            row["AOA"],
        )
        assert np.isclose(output["cl"][index].item(), numpy_output["CL"], atol=1e-12)
        assert np.isclose(output["cd"][index].item(), numpy_output["CD"], atol=1e-12)
        assert np.isclose(output["ld"][index].item(), numpy_output["LD"], atol=1e-12)


def test_torch_ld_gradients_match_finite_difference() -> None:
    model = DifferentiableLDSurrogate()
    row = _test_rows().iloc[[0]]
    x = torch.tensor(
        row[list(GEOM_KEYS) + ["Altitude", "KCAS", "AOA"]].to_numpy(),
        dtype=torch.float64,
        requires_grad=True,
    )
    ld = model(x)["ld"]
    gradient = torch.autograd.grad(ld.sum(), x)[0][0].detach().numpy()
    epsilon = 1e-4
    finite_difference = []
    for index in range(x.shape[1]):
        plus = x.detach().clone()
        minus = x.detach().clone()
        plus[0, index] += epsilon
        minus[0, index] -= epsilon
        finite_difference.append(
            (
                model(plus)["ld"].item()
                - model(minus)["ld"].item()
            )
            / (2.0 * epsilon)
        )
    assert np.all(np.isfinite(gradient))
    assert np.allclose(gradient, finite_difference, rtol=2e-4, atol=2e-6)


def test_mapping_api_matches_tensor_api() -> None:
    model = DifferentiableLDSurrogate()
    row = _test_rows().iloc[0]
    geometry = {key: row[key] for key in GEOM_KEYS}
    mapped = model.from_mapping(
        geometry, row["Altitude"], row["KCAS"], row["AOA"]
    )
    vector = torch.tensor(
        [[row[key] for key in GEOM_KEYS + ("Altitude", "KCAS", "AOA")]],
        dtype=torch.float64,
    )
    direct = model(vector)
    assert torch.allclose(mapped["ld"], direct["ld"], atol=1e-12)
