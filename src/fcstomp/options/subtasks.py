"""
Subtask Creation Utilities

Helper functions for creating subtasks and options from environments.
"""

from typing import List, Tuple, Optional
import numpy as np

from fcstomp.core.gvf import (
    GeneralValueFunction,
    RewardRespectingSubtask,
    ShortestPathSubtask,
)
from fcstomp.options.option import LearnedOption


def create_feature_attainment_subtask(
    n_states: int,
    feature_index: int,
    bonus_weight: float = 1.0,
    gamma: float = 0.99,
    name: Optional[str] = None,
) -> RewardRespectingSubtask:
    """
    Create a reward-respecting subtask for attaining a specific feature.

    From the paper: The subtask maximizes original reward while aiming
    to stop in states where feature_index is high.

    Args:
        n_states: Number of states
        feature_index: Index of feature to attain (i)
        bonus_weight: Bonus weight w̄^i (default 1.0)
        gamma: Discount factor
        name: Optional name for the subtask

    Returns:
        RewardRespectingSubtask instance
    """
    return RewardRespectingSubtask(
        n_states=n_states,
        feature_index=feature_index,
        bonus_weight=bonus_weight,
        gamma=gamma,
        name=name,
    )


def create_shortest_path_subtask(
    n_states: int,
    goal_states: List[int],
    gamma: float = 0.99,
    name: str = "ShortestPath",
) -> ShortestPathSubtask:
    """
    Create a shortest-path subtask (non-reward-respecting baseline).

    From the paper: Ct = -1, z(s) = 0 at goal, -∞ otherwise.

    Args:
        n_states: Number of states
        goal_states: List of goal state indices
        gamma: Discount factor
        name: Name for the subtask

    Returns:
        ShortestPathSubtask instance
    """
    return ShortestPathSubtask(
        n_states=n_states,
        goal_states=goal_states,
        gamma=gamma,
        name=name,
    )


def create_subtasks_for_hallways(
    n_states: int,
    hallway_state_indices: List[int],
    bonus_weight: float = 1.0,
    gamma: float = 0.99,
    reward_respecting: bool = True,
) -> List[GeneralValueFunction]:
    """
    Create subtasks for reaching hallway states.

    Args:
        n_states: Number of states
        hallway_state_indices: List of hallway state indices
        bonus_weight: Bonus weight for reward-respecting subtasks
        gamma: Discount factor
        reward_respecting: If True, create reward-respecting subtasks;
                          if False, create shortest-path subtasks

    Returns:
        List of subtasks (GVFs)
    """
    subtasks = []

    for i, hallway_idx in enumerate(hallway_state_indices):
        if reward_respecting:
            # Reward-respecting: maximize reward, stop when hallway feature is high
            subtask = create_feature_attainment_subtask(
                n_states=n_states,
                feature_index=hallway_idx,
                bonus_weight=bonus_weight,
                gamma=gamma,
                name=f"Hallway_{i}_FeatureAttainment",
            )
        else:
            # Shortest-path: minimize steps to hallway
            subtask = create_shortest_path_subtask(
                n_states=n_states,
                goal_states=[hallway_idx],
                gamma=gamma,
                name=f"Hallway_{i}_ShortestPath",
            )
        subtasks.append(subtask)

    return subtasks


def create_options_from_env(
    env,
    bonus_weight: float = 1.0,
    reward_respecting: bool = True,
    include_primitives: bool = True,
) -> Tuple[List, List[int]]:
    """
    Create options from a gridworld environment.

    Creates learned options for each hallway state and optionally
    primitive options for all actions.

    Args:
        env: Gymnasium environment (must have hallway_state_indices)
        bonus_weight: Bonus weight for reward-respecting subtasks
        reward_respecting: Whether to use reward-respecting subtasks
        include_primitives: Whether to include primitive action options

    Returns:
        Tuple of (list of options, list of hallway feature indices)
    """
    from fcstomp.options.option import create_primitive_options

    n_states = env.n_states
    n_actions = env.n_actions
    gamma = env.gamma

    options = []

    # Add primitive options if requested
    if include_primitives:
        primitives = create_primitive_options(n_states, n_actions)
        options.extend(primitives)

    # Get hallway state indices
    hallway_indices = env.hallway_state_indices

    # Create subtasks for hallways
    subtasks = create_subtasks_for_hallways(
        n_states=n_states,
        hallway_state_indices=hallway_indices,
        bonus_weight=bonus_weight,
        gamma=gamma,
        reward_respecting=reward_respecting,
    )

    # Create learned options from subtasks
    for subtask in subtasks:
        option = LearnedOption(
            n_states=n_states,
            n_actions=n_actions,
            subtask=subtask,
        )
        options.append(option)

    return options, hallway_indices


def create_options_for_experiment(
    n_states: int,
    n_actions: int,
    hallway_indices: List[int],
    gamma: float = 0.99,
    bonus_weights: Optional[List[float]] = None,
    include_primitives: bool = True,
) -> List:
    """
    Create options for STOMP experiments.

    Args:
        n_states: Number of states
        n_actions: Number of actions
        hallway_indices: List of hallway state indices
        gamma: Discount factor
        bonus_weights: List of bonus weights (one per hallway), or single value
        include_primitives: Whether to include primitive options

    Returns:
        List of options
    """
    from fcstomp.options.option import create_primitive_options

    options = []

    # Primitive options
    if include_primitives:
        options.extend(create_primitive_options(n_states, n_actions))

    # Set up bonus weights
    if bonus_weights is None:
        bonus_weights = [1.0] * len(hallway_indices)
    elif isinstance(bonus_weights, (int, float)):
        bonus_weights = [bonus_weights] * len(hallway_indices)

    # Learned options for hallways
    for i, hallway_idx in enumerate(hallway_indices):
        subtask = RewardRespectingSubtask(
            n_states=n_states,
            feature_index=hallway_idx,
            bonus_weight=bonus_weights[i],
            gamma=gamma,
            name=f"Hallway_{i}",
        )
        option = LearnedOption(
            n_states=n_states,
            n_actions=n_actions,
            subtask=subtask,
            name=f"Option_Hallway_{i}",
        )
        options.append(option)

    return options
