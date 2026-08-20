"""Differentiable Torch port of the shipped NumPy L/D surrogate.

The model intentionally loads the existing ``reg_full.json`` checkpoint and
reproduces its feature ordering, standardization, ISA/CAS conversion, and
``CL / CD`` output calculation.  No aerodynamic retraining is performed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch
from torch import nn


G0 = 9.80665
R_AIR = 287.05287
GAMMA = 1.4
T0_SL = 288.15
P0_SL = 101325.0
A0_SL = 340.294
LAPSE = 0.0065
H_TROP = 11000.0
T_TROP = 216.65
P_TROP = 22632.06
MU_REF = 1.716e-5
T_REF = 273.15
S_SUTH = 110.4
FT_TO_M = 0.3048
KT_TO_MS = 0.514444444444
AERO_C1_REF_MM = 1000.0

GEOM_KEYS = (
    "B1/C1", "B2/C1", "B3/C1", "C2/C1", "C3/C1", "C4/C1",
    "S1", "S3", "X3/C1", "C1",
)
INPUT_KEYS = GEOM_KEYS + ("Altitude", "KCAS", "AOA")


def _as_tensor(value: torch.Tensor | float, *, dtype, device) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def isa_torch(alt_kft: torch.Tensor) -> dict[str, torch.Tensor]:
    """Torch-native ISA atmosphere matching ``flight_conversion.isa``."""
    h = alt_kft * 1000.0 * FT_TO_M
    troposphere = h < H_TROP
    t_trop = T0_SL - LAPSE * h
    p_trop = P0_SL * (t_trop / T0_SL) ** (G0 / (R_AIR * LAPSE))
    t_iso = torch.full_like(h, T_TROP)
    p_iso = P_TROP * torch.exp(-G0 * (h - H_TROP) / (R_AIR * T_TROP))
    temperature = torch.where(troposphere, t_trop, t_iso)
    pressure = torch.where(troposphere, p_trop, p_iso)
    density = pressure / (R_AIR * temperature)
    speed_of_sound = torch.sqrt(GAMMA * R_AIR * temperature)
    viscosity = (
        MU_REF
        * (temperature / T_REF) ** 1.5
        * (T_REF + S_SUTH)
        / (temperature + S_SUTH)
    )
    return {
        "temperature": temperature,
        "pressure": pressure,
        "density": density,
        "speed_of_sound": speed_of_sound,
        "viscosity": viscosity,
    }


def cas_to_mach_torch(
    kcas: torch.Tensor,
    static_pressure: torch.Tensor,
) -> torch.Tensor:
    """Compressible calibrated-airspeed to Mach conversion."""
    v_cas = kcas * KT_TO_MS
    exponent_compressible = GAMMA / (GAMMA - 1.0)
    exponent_inverse = (GAMMA - 1.0) / GAMMA
    impact_pressure = P0_SL * (
        (1.0 + 0.5 * (GAMMA - 1.0) * (v_cas / A0_SL) ** 2)
        ** exponent_compressible
        - 1.0
    )
    mach_squared = 2.0 / (GAMMA - 1.0) * (
        (impact_pressure / static_pressure + 1.0) ** exponent_inverse - 1.0
    )
    return torch.sqrt(torch.clamp_min(mach_squared, 0.0))


class DifferentiableLDSurrogate(nn.Module):
    """Exact differentiable port of the NumPy aerodynamic surrogate."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        super().__init__()
        if checkpoint_path is None:
            checkpoint_path = Path(__file__).with_name("reg_full.json")
        checkpoint = json.loads(Path(checkpoint_path).read_text())
        model_state = checkpoint["model"]
        dims = model_state["dims"]
        self.input_dim = dims[0]
        self.output_dim = dims[-1]
        if dims != [12, 128, 128, 128, 2]:
            raise ValueError(f"Unexpected L/D checkpoint architecture: {dims}")
        self.register_buffer("x_mean", torch.tensor(checkpoint["std"]["xm"], dtype=torch.float64))
        self.register_buffer("x_scale", torch.tensor(checkpoint["std"]["xs"], dtype=torch.float64))
        self.register_buffer("y_mean", torch.tensor(checkpoint["std"]["ym"], dtype=torch.float64))
        self.register_buffer("y_scale", torch.tensor(checkpoint["std"]["ys"], dtype=torch.float64))
        for index, (weights, bias) in enumerate(zip(model_state["W"], model_state["b"])):
            self.register_buffer(f"weight_{index}", torch.tensor(weights, dtype=torch.float64))
            self.register_buffer(f"bias_{index}", torch.tensor(bias, dtype=torch.float64))

    def _mlp(self, features: torch.Tensor) -> torch.Tensor:
        value = (features - self.x_mean) / self.x_scale
        for index in range(len(self.weight_names())):
            value = value @ getattr(self, f"weight_{index}") + getattr(self, f"bias_{index}")
            if index < len(self.weight_names()) - 1:
                value = torch.nn.functional.silu(value)
        return value * self.y_scale + self.y_mean

    def weight_names(self) -> list[str]:
        return sorted(
            (name for name in self._buffers if name.startswith("weight_")),
            key=lambda name: int(name.split("_")[1]),
        )

    def _flight_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        altitude, kcas, aoa = x[..., 10], x[..., 11], x[..., 12]
        atmosphere = isa_torch(altitude)
        mach = cas_to_mach_torch(kcas, atmosphere["pressure"])
        true_airspeed = mach * atmosphere["speed_of_sound"]
        reference_length = x[..., 9] / 1000.0
        reynolds = (
            atmosphere["density"] * true_airspeed * reference_length
            / atmosphere["viscosity"]
        )
        geometry = x[..., :9]
        scaled_geometry = torch.cat(
            [geometry[..., :6] * AERO_C1_REF_MM, geometry[..., 6:]], dim=-1
        )
        features = torch.cat(
            [scaled_geometry, reynolds[..., None], mach[..., None], aoa[..., None]],
            dim=-1,
        )
        return {
            "features": features,
            "reynolds": reynolds,
            "mach": mach,
            "true_airspeed": true_airspeed,
            "density": atmosphere["density"],
            "pressure": atmosphere["pressure"],
            "temperature": atmosphere["temperature"],
            "viscosity": atmosphere["viscosity"],
        }

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Evaluate canonical ``[10 geometry, 3 flight]`` tensors."""
        if x.shape[-1] != len(INPUT_KEYS):
            raise ValueError(f"expected {len(INPUT_KEYS)} inputs, got {x.shape[-1]}")
        x = x.to(dtype=self.x_mean.dtype, device=self.x_mean.device)
        converted = self._flight_features(x)
        coefficients = self._mlp(converted["features"])
        cl, cd = coefficients[..., 0], coefficients[..., 1]
        return {
            "cl": cl,
            "cd": cd,
            "ld": cl / cd,
            **{key: value for key, value in converted.items() if key != "features"},
        }

    def from_mapping(
        self,
        geometry: Mapping[str, torch.Tensor | float],
        altitude_kft: torch.Tensor | float,
        kcas: torch.Tensor | float,
        aoa: torch.Tensor | float,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a geometry mapping using the canonical wrapper ordering."""
        values = [geometry[key] for key in GEOM_KEYS]
        reference = next(
            (value for value in values if isinstance(value, torch.Tensor)),
            altitude_kft if isinstance(altitude_kft, torch.Tensor) else torch.tensor(0.0),
        )
        dtype, device = reference.dtype, reference.device
        tensors = [
            _as_tensor(value, dtype=dtype, device=device) for value in values
        ] + [
            _as_tensor(altitude_kft, dtype=dtype, device=device),
            _as_tensor(kcas, dtype=dtype, device=device),
            _as_tensor(aoa, dtype=dtype, device=device),
        ]
        tensors = list(torch.broadcast_tensors(*tensors))
        vector = torch.stack(
            tensors,
            dim=-1,
        )
        return self(vector)


def load_differentiable_ld(checkpoint_path: str | Path | None = None) -> DifferentiableLDSurrogate:
    """Load the shipped full-data differentiable L/D surrogate."""
    return DifferentiableLDSurrogate(checkpoint_path)
