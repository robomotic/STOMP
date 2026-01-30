"""
Learning Module

Temporal-difference learning algorithms for STOMP:
- Generic TD error function
- UWT (UpdateWeights&Traces) procedure
- Option learning (actor-critic)
- Model learning
"""

from fcstomp.learning.td import (
    td_error,
    update_weights_and_traces,
    UWT,
)
from fcstomp.learning.option_learning import (
    OptionLearner,
    learn_option_step,
)
from fcstomp.learning.model_learning import (
    ModelLearner,
    learn_model_step,
)

__all__ = [
    # TD basics
    "td_error",
    "update_weights_and_traces",
    "UWT",
    # Option learning
    "OptionLearner",
    "learn_option_step",
    # Model learning
    "ModelLearner",
    "learn_model_step",
]
