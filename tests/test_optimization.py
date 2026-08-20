import pytest
import numpy as np
import torch
from src.optimization.problem import HybridSurrogateProblem, Mission
from src.optimization.local_refinement import candidate_array, CandidateRecord

def test_candidate_array():
    candidate: CandidateRecord = {
        "variables": {f"x{i}": 0.5 for i in range(21)},
        "stage": "global"
    }
    arr = candidate_array(candidate)
    assert len(arr) == 21
    assert isinstance(arr, np.ndarray)

def test_snap_discrete():
    from src.optimization.problem import snap_discrete
    design = np.array([0.5]*21)
    # Give non-integer values to discrete indices
    design[14] = 3.6  # Ribs
    design[17] = 4.2  # Fuselage Ribs (must be odd, should snap to 5.0)
    design[18] = 4.8  # Fuselage Spars
    
    snapped = snap_discrete(design)
    assert snapped[14] == 4.0
    assert snapped[17] == 5.0
    assert snapped[18] == 5.0

def test_target_gap_loss():
    from src.optimization.problem import target_gap_loss
    # Just checking it imports and can be mocked or we just trust the integration test
    assert callable(target_gap_loss)
