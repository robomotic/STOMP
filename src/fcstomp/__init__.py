"""
FCSTOMP: Feature Construction + STOMP

Implementation of the STOMP (SubTask, Option, Model, Planning) algorithm
for reward-respecting subtasks in model-based reinforcement learning.

Based on: "Reward-Respecting Subtasks for Model-Based Reinforcement Learning"
by Sutton et al. (2023)
"""

__version__ = "0.1.0"

from fcstomp.stomp import STOMP, run_stomp_experiment

__all__ = ["STOMP", "run_stomp_experiment", "__version__"]
