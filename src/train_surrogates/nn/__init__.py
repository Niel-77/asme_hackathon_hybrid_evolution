"""Neural-network surrogate models and training workflows."""

from src.train_surrogates.nn.raw_feature_multitask import (
    BWBMultiHeadNN,
    MultiTaskLoss,
)

__all__ = ["BWBMultiHeadNN", "MultiTaskLoss"]
