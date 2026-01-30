"""
Core module for FCSTOMP

Contains fundamental components for reinforcement learning:
- Feature representations
- General Value Functions (GVFs)
- Policies
- Value function approximations
"""

from fcstomp.core.features import (
    FeatureFunction,
    TabularFeatures,
    StateActionFeatures,
)
from fcstomp.core.gvf import (
    GeneralValueFunction,
    RewardRespectingSubtask,
    ShortestPathSubtask,
)
from fcstomp.core.policy import (
    Policy,
    SoftmaxPolicy,
    EpsilonGreedyPolicy,
    RandomPolicy,
)
from fcstomp.core.value_function import (
    LinearValueFunction,
    TabularValueFunction,
)

__all__ = [
    # Features
    "FeatureFunction",
    "TabularFeatures",
    "StateActionFeatures",
    # GVFs
    "GeneralValueFunction",
    "RewardRespectingSubtask",
    "ShortestPathSubtask",
    # Policies
    "Policy",
    "SoftmaxPolicy",
    "EpsilonGreedyPolicy",
    "RandomPolicy",
    # Value Functions
    "LinearValueFunction",
    "TabularValueFunction",
]
