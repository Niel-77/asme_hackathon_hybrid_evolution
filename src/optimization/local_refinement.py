"""Gradient refinement of continuous variables from global-search seeds."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, TypedDict

import numpy as np
import torch
import torch.nn.functional as functional

from src.optimization.differentiable_surrogate_optimizer import (
    BOUNDS_MAX,
    BOUNDS_MIN,
    DISCRETE_INDICES,
    DESIGN_FEATURES,
)
from src.optimization.problem import HybridSurrogateProblem, design_frame, official_loss, snap_discrete


@dataclass(frozen=True)
class GradientRefinementConfig:
    steps: int = 200
    learning_rate: float = 1e-2
    # Local trust region as a fraction of each variable's full physical range.
    trust_region_fraction: float = 0.08
    acceptance_tolerance: float = 1e-7
    min_learning_rate: float = 1e-5
    # These are deliberately configurable rather than hidden constants.  The
    # stress scale is a soft-barrier temperature, not a claimed physical law.
    stress_scale_mpa: float = 50.0
    stress_penalty_weight: float = 0.5
    ensemble_penalty_weight: float = 0.15
    ensemble_probability_margin: float = 0.02
    epsilon_ld: float = 0.05
    epsilon_payload: float = 0.05
    epsilon_fuel: float = 0.05
    # Temperature for normalized, smooth target-constraint penalties.
    constraint_temperature: float = 0.05
    # MPa scale for the differentiable stress barrier.
    stress_temperature: float = 25.0


class CandidateRecord(TypedDict, total=False):
    """Schema for global-search and local-refinement candidate records."""
    design: list[float] | np.ndarray
    variables: dict[str, float]
    metrics: dict[str, float]
    majority_screen: dict[str, Any]
    history: list[dict[str, float]]
    discrete_values: list[float]
    stage: str
    accepted_steps: int
    rejected_steps: int
    initial_official_loss: float


def candidate_array(candidate: CandidateRecord) -> np.ndarray:
    if "design" in candidate:
        return snap_discrete(np.asarray(candidate["design"], dtype=float))
    variables = candidate["variables"] if "variables" in candidate else candidate
    return snap_discrete(
        np.array([variables[f"x{i}"] for i in range(len(DESIGN_FEATURES))], dtype=float)
    )


def refine_candidate(
    problem: HybridSurrogateProblem,
    candidate: CandidateRecord,
    config: GradientRefinementConfig = GradientRefinementConfig(),
) -> CandidateRecord:
    """Refine one candidate while keeping all discrete indices fixed."""
    # The Adam forward/backward pass is the only part of the hybrid pipeline
    # that benefits from a device switch (the GA and majority-vote screen are
    # per-individual, non-differentiable, tiny-batch calls), so this stage
    # runs on `problem.device` (CUDA if available, else CPU) via the
    # GPU-resident model copies `problem.structural_device`/`ld_model_device`,
    # while `evaluate()` below keeps using the original CPU-resident models
    # for bookkeeping/acceptance checks against numpy proposal arrays.
    device = problem.device
    initial = candidate_array(candidate)
    continuous_mask = np.ones(len(DESIGN_FEATURES), dtype=bool)
    continuous_mask[list(DISCRETE_INDICES)] = False
    fixed_discrete = initial[list(DISCRETE_INDICES)].copy()
    lower = torch.as_tensor(BOUNDS_MIN[continuous_mask], dtype=torch.float32, device=device)
    upper = torch.as_tensor(BOUNDS_MAX[continuous_mask], dtype=torch.float32, device=device)
    continuous = torch.nn.Parameter(
        torch.as_tensor(initial[continuous_mask], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam([continuous], lr=config.learning_rate)
    history = []
    trust_lower = torch.maximum(
        lower,
        torch.as_tensor(
            initial[continuous_mask]
            - config.trust_region_fraction
            * (BOUNDS_MAX[continuous_mask] - BOUNDS_MIN[continuous_mask]),
            dtype=torch.float32,
            device=device,
        ),
    )
    trust_upper = torch.minimum(
        upper,
        torch.as_tensor(
            initial[continuous_mask]
            + config.trust_region_fraction
            * (BOUNDS_MAX[continuous_mask] - BOUNDS_MIN[continuous_mask]),
            dtype=torch.float32,
            device=device,
        ),
    )

    def assemble(values: torch.Tensor) -> torch.Tensor:
        full_values = []
        cursor = 0
        discrete_cursor = 0
        for index in range(len(DESIGN_FEATURES)):
            if index in DISCRETE_INDICES:
                full_values.append(values.new_tensor(fixed_discrete[discrete_cursor]))
                discrete_cursor += 1
            else:
                full_values.append(values[cursor])
                cursor += 1
        return torch.stack(full_values)

    def evaluate(design_array: np.ndarray) -> tuple[dict[str, float], dict[str, object]]:
        frame = design_frame(design_array, problem.mission)
        with torch.no_grad():
            _, evaluation_metrics = official_loss(
                torch.as_tensor(design_array, dtype=torch.float32),
                problem.mission,
                problem.structural,
                problem.ld_model,
            )
        screen = problem.majority_gate.screen(frame)
        # The reported ensemble probability is the arithmetic mean. The
        # individual probabilities remain available for auditability.
        evaluation_metrics["probability"] = screen["average_probability"]
        return evaluation_metrics, screen

    initial_metrics, initial_screen = evaluate(initial)
    best_design = initial.copy()
    best_metrics = initial_metrics
    best_screen = initial_screen
    accepted_steps = 0
    rejected_steps = 0

    for _ in range(config.steps):
        optimizer.zero_grad()
        clipped = torch.maximum(torch.minimum(continuous, trust_upper), trust_lower)
        design = assemble(clipped)
        # Get differentiable feature predictions first
        feature_prediction = problem.structural_device(
            torch.cat([
                design[:10],
                design.new_tensor([
                    problem.mission.altitude_kft,
                    problem.mission.kcas,
                    problem.mission.aoa_deg,
                ]),
                design[10:],
            ])[None, :]
        )

        # Keep all optimization terms as Torch tensors.  The reporting
        # metrics returned by official_loss/target_gap_loss are Python floats
        # and must not be used to build gradient-guiding penalties.
        geometry = {
            name: design[index]
            for index, name in enumerate(DESIGN_FEATURES[:10])
        }
        aero = problem.ld_model_device.from_mapping(
            geometry,
            altitude_kft=problem.mission.altitude_kft,
            kcas=problem.mission.kcas,
            aoa=problem.mission.aoa_deg,
        )

        ld_gap = (
            problem.mission.target_ld - aero["ld"]
        ) / problem.mission.target_ld
        payload_gap = (
            problem.mission.target_payload_m3
            - feature_prediction["payload"][0] / 1e9
        ) / problem.mission.target_payload_m3
        fuel_gap = (
            problem.mission.target_fuel_m3
            - feature_prediction["fuel"][0] / 1e9
        ) / problem.mission.target_fuel_m3

        # Minimize mass while smoothly penalizing target shortfalls.  All
        # terms remain attached to the Torch computation graph.
        mass_kg_tensor = feature_prediction["mass"][0]
        loss = mass_kg_tensor / 50.0

        epsilon_penalty = (
            functional.softplus(
                (ld_gap - config.epsilon_ld)
                / config.constraint_temperature
            )
            + functional.softplus(
                (payload_gap - config.epsilon_payload)
                / config.constraint_temperature
            )
            + functional.softplus(
                (fuel_gap - config.epsilon_fuel)
                / config.constraint_temperature
            )
        )
        loss = loss + config.constraint_temperature * epsilon_penalty

        # Give Adam a continuous structural-safety direction.  The hard
        # majority screen below remains authoritative for proposal acceptance.
        stress_penalty = functional.softplus(
            (feature_prediction["stress"][0] - 335.0)
            / config.stress_temperature
        )
        loss = loss + config.stress_penalty_weight * stress_penalty

        validity_penalty = (
            2.0 * functional.softplus((19.5 - feature_prediction["mass"][0]) / 5.0)
            + functional.softplus(-feature_prediction["payload"][0] / 1e8)
            + functional.softplus(-feature_prediction["fuel"][0] / 1e8)
        )
        # Differentiable safety proxy from the multitask NN. XGBoost/GP and
        # majority voting are evaluated after the update because they are not
        # differentiable with respect to the design variables.
        prob = torch.clamp(feature_prediction["probability"][0], min=1e-6, max=1.0 - 1e-6)
        log_barrier = -torch.log(prob)
        loss = (
            loss
            + validity_penalty
            + config.ensemble_penalty_weight * log_barrier
        )
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        previous = continuous.detach().clone()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([continuous], max_norm=10.0)
        optimizer.step()
        with torch.no_grad():
            continuous.clamp_(trust_lower, trust_upper)
        proposal = snap_discrete(assemble(continuous).detach().cpu().numpy())
        proposal_metrics, proposal_screen = evaluate(proposal)
        proposal_valid = (
            proposal_screen["majority_feasible"]
            and proposal_metrics["mass_kg"] >= 19.5
            and proposal_metrics["payload_m3"] >= 0.0
            and proposal_metrics["fuel_m3"] >= 0.0
        )
        
        # Acceptance based on mass and epsilon constraints. If both proposal
        # and best-so-far are within epsilon of every target, accept the
        # lighter one; if only the proposal is within epsilon, accept it
        # outright; otherwise reject.
        proposal_ld_gap = (problem.mission.target_ld - proposal_metrics["ld"]) / problem.mission.target_ld
        proposal_payload_gap = (problem.mission.target_payload_m3 - proposal_metrics["payload_m3"]) / problem.mission.target_payload_m3
        proposal_fuel_gap = (problem.mission.target_fuel_m3 - proposal_metrics["fuel_m3"]) / problem.mission.target_fuel_m3

        within_eps = (
            proposal_ld_gap <= config.epsilon_ld and
            proposal_payload_gap <= config.epsilon_payload and
            proposal_fuel_gap <= config.epsilon_fuel
        )

        best_ld_gap = (problem.mission.target_ld - best_metrics["ld"]) / problem.mission.target_ld
        best_payload_gap = (problem.mission.target_payload_m3 - best_metrics["payload_m3"]) / problem.mission.target_payload_m3
        best_fuel_gap = (problem.mission.target_fuel_m3 - best_metrics["fuel_m3"]) / problem.mission.target_fuel_m3
        best_within_eps = (
            best_ld_gap <= config.epsilon_ld and
            best_payload_gap <= config.epsilon_payload and
            best_fuel_gap <= config.epsilon_fuel
        )

        if within_eps and not best_within_eps:
            improved = True
        elif within_eps and best_within_eps:
            improved = proposal_metrics["mass_kg"] <= best_metrics["mass_kg"] + config.acceptance_tolerance
        else:
            improved = False

        if proposal_valid and improved:
            best_design = proposal
            best_metrics = proposal_metrics
            best_screen = proposal_screen
            accepted_steps += 1
            history.append({**proposal_metrics, "accepted": 1.0})
        else:
            with torch.no_grad():
                continuous.copy_(previous)
            optimizer.load_state_dict(optimizer_state)
            for group in optimizer.param_groups:
                group["lr"] = max(
                    float(group["lr"]) * 0.5,
                    config.min_learning_rate,
                )
            rejected_steps += 1
            history.append({**proposal_metrics, "accepted": 0.0})

    return {
        "design": best_design,
        "metrics": best_metrics,
        "majority_screen": best_screen,
        "history": history,
        "discrete_values": fixed_discrete.tolist(),
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "initial_official_loss": initial_metrics["official_loss"],
    }


__all__ = [
    "CandidateRecord",
    "GradientRefinementConfig",
    "candidate_array",
    "refine_candidate",
]
