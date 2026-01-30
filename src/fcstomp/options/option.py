"""
Option Class

An option o = (π, β) consists of:
- π: policy (how to select actions)
- β: stopping function (when to terminate)

Options are interchangeable with primitive actions in planning.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np

from fcstomp.core.policy import Policy, SoftmaxPolicy, RandomPolicy
from fcstomp.core.value_function import LinearValueFunction
from fcstomp.core.gvf import GeneralValueFunction, RewardRespectingSubtask


class Option(ABC):
    """
    Abstract base class for options.

    An option specifies:
    - How to select actions (policy)
    - When to stop (termination condition)
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        name: str = "Option",
    ):
        """
        Initialize option.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            name: Option name for identification
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.name = name

    @abstractmethod
    def select_action(
        self,
        state: int,
        features: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """
        Select an action according to the option's policy.

        Args:
            state: Current state
            features: Feature vector for state
            rng: Random number generator

        Returns:
            Selected action
        """
        pass

    @abstractmethod
    def should_terminate(
        self,
        state: int,
        features: np.ndarray,
        value_weights: np.ndarray,
        terminal: bool = False,
    ) -> bool:
        """
        Check if the option should terminate.

        Args:
            state: Current state
            features: Feature vector for state
            value_weights: Current value function weights (main task)
            terminal: Whether state is terminal

        Returns:
            True if option should terminate
        """
        pass

    @abstractmethod
    def get_action_probabilities(
        self,
        state: int,
        features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Get action probabilities for the option's policy.

        Args:
            state: Current state
            features: Optional feature vector

        Returns:
            Array of action probabilities
        """
        pass

    def get_termination_probability(
        self,
        state: int,
        features: np.ndarray,
        value_weights: np.ndarray,
    ) -> float:
        """
        Get termination probability β(s).

        Args:
            state: Current state
            features: Feature vector
            value_weights: Value function weights

        Returns:
            Termination probability in [0, 1]
        """
        if self.should_terminate(state, features, value_weights, terminal=False):
            return 1.0
        return 0.0


class PrimitiveOption(Option):
    """
    Primitive option (single action).

    A primitive option always selects a specific action and
    terminates after one step (β = 1).
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        action: int,
    ):
        """
        Initialize primitive option.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            action: The action this option takes
        """
        super().__init__(n_states, n_actions, name=f"Action_{action}")
        self.action = action

    def select_action(
        self,
        state: int,
        features: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """Always return the primitive action."""
        return self.action

    def should_terminate(
        self,
        state: int,
        features: np.ndarray,
        value_weights: np.ndarray,
        terminal: bool = False,
    ) -> bool:
        """Always terminate after one step."""
        return True

    def get_action_probabilities(
        self,
        state: int,
        features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return one-hot for the primitive action."""
        probs = np.zeros(self.n_actions)
        probs[self.action] = 1.0
        return probs

    def get_termination_probability(
        self,
        state: int,
        features: np.ndarray,
        value_weights: np.ndarray,
    ) -> float:
        """Always 1.0 for primitive options."""
        return 1.0


class LearnedOption(Option):
    """
    Learned option with trainable policy and value function.

    This implements the reward-respecting options from the paper:
    - Policy is learned via actor-critic
    - Termination is based on stopping value vs estimated subtask value
    - Has its own value function for the subtask
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        subtask: GeneralValueFunction,
        name: Optional[str] = None,
    ):
        """
        Initialize learned option.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            subtask: GVF defining the subtask
            name: Option name
        """
        if name is None:
            name = f"LearnedOption_{subtask.name}"
        super().__init__(n_states, n_actions, name=name)

        self.subtask = subtask

        # Policy for this option (softmax with linear preferences)
        self.policy = SoftmaxPolicy(n_states, n_actions)

        # Value function for the subtask
        self.value_function = LinearValueFunction(n_states)

        # Eligibility traces for learning
        self.value_trace = np.zeros(n_states, dtype=np.float64)
        self.policy_trace = np.zeros(n_states * n_actions, dtype=np.float64)

    def select_action(
        self,
        state: int,
        features: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """
        Select action according to learned policy.

        Args:
            state: Current state
            features: Feature vector (not used for tabular)
            rng: Random number generator

        Returns:
            Selected action
        """
        return self.policy.sample_action(state, rng=rng)

    def should_terminate(
        self,
        state: int,
        features: np.ndarray,
        value_weights: np.ndarray,
        terminal: bool = False,
    ) -> bool:
        """
        Check termination based on Eq. 9.

        β^i(s) = 1 if z^i(s) ≥ w^{i,T} x(s), else 0

        Always terminates at terminal states.

        Args:
            state: Current state
            features: Feature vector
            value_weights: Main task value weights (for computing stopping value)
            terminal: Whether state is terminal

        Returns:
            True if should terminate
        """
        if terminal:
            return True

        # Compute stopping probability using subtask
        beta = self.subtask.stopping_probability(
            state=state,
            value_weights=value_weights,
            feature_vector=features,
        )

        return beta >= 0.5  # Deterministic: terminate if β = 1

    def get_termination_probability(
        self,
        state: int,
        features: np.ndarray,
        value_weights: np.ndarray,
    ) -> float:
        """
        Get termination probability β(s).

        For reward-respecting subtasks, this is deterministic (0 or 1).
        """
        return self.subtask.stopping_probability(
            state=state,
            value_weights=value_weights,
            feature_vector=features,
        )

    def get_action_probabilities(
        self,
        state: int,
        features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Get action probabilities from learned policy."""
        return self.policy.action_probabilities(state)

    def get_value(self, features: np.ndarray) -> float:
        """Get estimated subtask value v̂^i(x, w^i)."""
        return self.value_function(features)

    def get_stopping_value(
        self,
        state: int,
        features: np.ndarray,
        main_task_weights: np.ndarray,
    ) -> float:
        """Get stopping value z^i(s)."""
        return self.subtask.stopping_value(
            state=state,
            value_weights=main_task_weights,
            feature_vector=features,
        )

    def reset_traces(self):
        """Reset eligibility traces."""
        self.value_trace.fill(0.0)
        self.policy_trace.fill(0.0)

    def get_greedy_action(self, state: int) -> int:
        """Get greedy action from policy."""
        return self.policy.get_greedy_action(state)


def create_primitive_options(n_states: int, n_actions: int) -> list:
    """
    Create primitive options for all actions.

    Args:
        n_states: Number of states
        n_actions: Number of actions

    Returns:
        List of PrimitiveOption instances
    """
    return [
        PrimitiveOption(n_states, n_actions, action)
        for action in range(n_actions)
    ]


def create_learned_options_for_features(
    n_states: int,
    n_actions: int,
    feature_indices: list,
    bonus_weight: float = 1.0,
    gamma: float = 0.99,
) -> list:
    """
    Create learned options for feature attainment subtasks.

    Args:
        n_states: Number of states
        n_actions: Number of actions
        feature_indices: List of feature indices to attain
        bonus_weight: Bonus weight w̄^i for all subtasks
        gamma: Discount factor

    Returns:
        List of LearnedOption instances
    """
    options = []
    for idx in feature_indices:
        subtask = RewardRespectingSubtask(
            n_states=n_states,
            feature_index=idx,
            bonus_weight=bonus_weight,
            gamma=gamma,
        )
        option = LearnedOption(n_states, n_actions, subtask)
        options.append(option)
    return options
