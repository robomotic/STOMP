"""
General Value Functions (GVFs)

GVFs extend value functions with:
1. Cumulant function c(s) - generalized "reward"
2. Stopping function β(s) - probabilistic termination
3. Stopping value z(s) - value added at stopping

From the paper (Eq. 2):
    v^{c,z}_{π,β}(s) = E_{π,β}[∑_{j=1}^K γ^{j-1} c(S_j) + γ^{K-1} z(S_K) | S_0 = s]

Reward-respecting subtasks (Eq. 4):
    z^i(s) = w^T x(s) - w_i x_i(s) + w̄^i x_i(s)
"""

from abc import ABC, abstractmethod
from typing import Optional, Callable
import numpy as np


class GeneralValueFunction(ABC):
    """
    Abstract base class for General Value Functions.

    A GVF defines a subtask through:
    - cumulant: What to accumulate (c function)
    - stopping: When to stop (β function)
    - stopping_value: What to add at stopping (z function)
    """

    def __init__(
        self,
        n_states: int,
        gamma: float = 0.99,
        name: str = "GVF",
    ):
        """
        Initialize GVF.

        Args:
            n_states: Number of states
            gamma: Discount factor
            name: Name for identification
        """
        self.n_states = n_states
        self.gamma = gamma
        self.name = name

    @abstractmethod
    def cumulant(self, state: int, reward: float, next_state: int) -> float:
        """
        Compute the cumulant for a transition.

        For reward-respecting subtasks: c(s) = R (the original reward)
        For shortest-path subtasks: c(s) = -1

        Args:
            state: Current state
            reward: Environment reward
            next_state: Next state

        Returns:
            Cumulant value
        """
        pass

    @abstractmethod
    def stopping_probability(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Compute the stopping probability β(s).

        Args:
            state: Current state
            value_weights: Current value function weights
            feature_vector: Feature vector for state

        Returns:
            Probability of stopping in [0, 1]
        """
        pass

    @abstractmethod
    def stopping_value(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Compute the stopping value z(s).

        Args:
            state: Current state
            value_weights: Current value function weights
            feature_vector: Feature vector for state

        Returns:
            Stopping value
        """
        pass

    def is_terminal(self, state: int, terminal: bool) -> bool:
        """Check if state is terminal (β(⊥) = 1)."""
        return terminal


class RewardRespectingSubtask(GeneralValueFunction):
    """
    Reward-respecting subtask for feature attainment.

    From the paper:
    - Cumulant equals the original reward: c(S_t) = R_t
    - Stopping value uses bonus weight: z^i(s) = w^T x(s) - w_i x_i(s) + w̄^i x_i(s)
    - The stopping bonus is: (w̄^i - w_i) x_i(s)

    The option stops when the stopping value >= estimated subtask value (Eq. 9):
        β^i(s) = 1 if z^i(s) ≥ w^{i,T} x(s), else 0
    """

    def __init__(
        self,
        n_states: int,
        feature_index: int,
        bonus_weight: float = 1.0,
        gamma: float = 0.99,
        name: Optional[str] = None,
    ):
        """
        Initialize reward-respecting subtask for feature attainment.

        Args:
            n_states: Number of states
            feature_index: Index of feature to attain (i)
            bonus_weight: Bonus weight w̄^i (default 1.0 as in paper)
            gamma: Discount factor
            name: Name for identification
        """
        if name is None:
            name = f"FeatureAttainment_{feature_index}"
        super().__init__(n_states=n_states, gamma=gamma, name=name)

        self.feature_index = feature_index
        self.bonus_weight = bonus_weight

    def cumulant(self, state: int, reward: float, next_state: int) -> float:
        """
        Cumulant is the original reward (reward-respecting).

        c(S_t) = R_t
        """
        return reward

    def stopping_probability(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Compute stopping probability.

        From Eq. 9: β^i(s) = 1 if z^i(s) ≥ w^{i,T} x(s), else 0

        Args:
            state: Current state
            value_weights: Subtask value function weights w^i
            feature_vector: Feature vector x(s)

        Returns:
            1.0 if should stop, 0.0 otherwise
        """
        z = self.stopping_value(state, value_weights, feature_vector)
        v = np.dot(value_weights, feature_vector)

        return 1.0 if z >= v else 0.0

    def stopping_value(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Compute stopping value z^i(s).

        From Eq. 4:
            z^i(s) = w^T x(s) - w_i x_i(s) + w̄^i x_i(s)

        The quantity (w̄^i - w_i) x_i(s) is the stopping bonus.

        Note: We use the main task value weights here, not subtask weights.
        In practice, we need access to the main task weights which should
        be passed or stored separately.

        For simplicity, we compute:
            z^i(s) = v̂(s) + (w̄^i - w_i) x_i(s)

        where v̂(s) = w^T x(s) is the estimated value.

        Args:
            state: Current state
            value_weights: Main task value weights w
            feature_vector: Feature vector x(s)

        Returns:
            Stopping value
        """
        # Estimated value
        v_hat = np.dot(value_weights, feature_vector)

        # Get current weight for feature i
        w_i = value_weights[self.feature_index] if self.feature_index < len(value_weights) else 0.0

        # Get feature value x_i(s)
        x_i = feature_vector[self.feature_index] if self.feature_index < len(feature_vector) else 0.0

        # Stopping bonus: (w̄^i - w_i) x_i(s)
        bonus = (self.bonus_weight - w_i) * x_i

        return v_hat + bonus

    def compute_stopping_bonus(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Compute the stopping bonus term.

        (w̄^i - w_i) x_i(s)

        Returns:
            The stopping bonus
        """
        w_i = value_weights[self.feature_index] if self.feature_index < len(value_weights) else 0.0
        x_i = feature_vector[self.feature_index] if self.feature_index < len(feature_vector) else 0.0
        return (self.bonus_weight - w_i) * x_i


class ShortestPathSubtask(GeneralValueFunction):
    """
    Shortest-path subtask (non-reward-respecting baseline).

    From the paper:
    - Cumulant is -1: c(S_t) = -1 (minimizing steps)
    - Stops at goal states with z(s) = 0
    - z(s) = -∞ otherwise (must reach goal)
    """

    def __init__(
        self,
        n_states: int,
        goal_states: list,
        gamma: float = 0.99,
        name: str = "ShortestPath",
    ):
        """
        Initialize shortest-path subtask.

        Args:
            n_states: Number of states
            goal_states: List of goal state indices
            gamma: Discount factor
            name: Name for identification
        """
        super().__init__(n_states=n_states, gamma=gamma, name=name)
        self.goal_states = set(goal_states)

    def cumulant(self, state: int, reward: float, next_state: int) -> float:
        """
        Cumulant is -1 (minimize path length).

        c(S_t) = -1
        """
        return -1.0

    def stopping_probability(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Stop at goal states.

        β(s) = 1 if s in goal_states, else 0
        """
        return 1.0 if state in self.goal_states else 0.0

    def stopping_value(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        """
        Stopping value is 0 at goals, -∞ otherwise.

        z(s) = 0 if s in goal_states
        z(s) = -∞ otherwise
        """
        if state in self.goal_states:
            return 0.0
        return float('-inf')


class IntrinsicRewardSubtask(GeneralValueFunction):
    """
    Subtask with custom intrinsic reward (cumulant).

    Useful for curiosity-driven or auxiliary task learning.
    """

    def __init__(
        self,
        n_states: int,
        cumulant_fn: Callable[[int, float, int], float],
        stopping_fn: Callable[[int], float],
        stopping_value_fn: Callable[[int, np.ndarray, np.ndarray], float],
        gamma: float = 0.99,
        name: str = "IntrinsicReward",
    ):
        """
        Initialize intrinsic reward subtask.

        Args:
            n_states: Number of states
            cumulant_fn: Function (state, reward, next_state) -> cumulant
            stopping_fn: Function state -> stopping probability
            stopping_value_fn: Function (state, weights, features) -> value
            gamma: Discount factor
            name: Name for identification
        """
        super().__init__(n_states=n_states, gamma=gamma, name=name)
        self._cumulant_fn = cumulant_fn
        self._stopping_fn = stopping_fn
        self._stopping_value_fn = stopping_value_fn

    def cumulant(self, state: int, reward: float, next_state: int) -> float:
        return self._cumulant_fn(state, reward, next_state)

    def stopping_probability(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        return self._stopping_fn(state)

    def stopping_value(
        self,
        state: int,
        value_weights: np.ndarray,
        feature_vector: np.ndarray,
    ) -> float:
        return self._stopping_value_fn(state, value_weights, feature_vector)
