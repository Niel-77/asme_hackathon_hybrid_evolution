import numpy as np

from src.optimization.local_refinement import GradientRefinementConfig
from src.optimization.problem import snap_discrete


def test_snap_discrete_preserves_bounds_and_topology_rules():
    design = np.array([
        0.55, 0.18, 0.06, 0.10, 0.05, 0.35, 0.50, 40.0, 20.0, 2500.0,
        0.0003, 0.18, 0.55, 0.00098, 8.6, 0.0015, 0.01, 6.2, 7.7, 0.002, 0.001,
    ])
    snapped = snap_discrete(design)
    assert snapped[14] == 9.0
    assert snapped[17] == 7.0
    assert snapped[18] == 8.0
    assert np.all(np.isfinite(snapped))


def test_gradient_config_exposes_calibrated_safety_controls():
    config = GradientRefinementConfig()
    assert config.trust_region_fraction > 0.0
    assert config.stress_scale_mpa > 0.0
    assert config.stress_penalty_weight >= 0.0
    assert config.ensemble_penalty_weight >= 0.0
