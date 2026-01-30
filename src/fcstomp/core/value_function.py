"""
Value Function Approximations

Linear and tabular value function approximations.
The paper uses linear function approximation: v̂(x(s), w) = w^T x(s)
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class ValueFunction(ABC):
    """
    Abstract base class for value functions.

    A value function approximates the expected return from a state.
    """

    def __init__(self, n_features: int):
        """
        Initialize value function.

        Args:
            n_features: Dimension of feature vectors
        """
        self.n_features = n_features

    @abstractmethod
    def __call__(self, features: np.ndarray) -> float:
        """
        Evaluate value function at feature vector.

        Args:
            features: Feature vector x(s)

        Returns:
            Estimated value v̂(x(s))
        """
        pass

    @abstractmethod
    def gradient(self, features: np.ndarray) -> np.ndarray:
        """
        Compute gradient with respect to weights.

        Args:
            features: Feature vector x(s)

        Returns:
            Gradient ∇_w v̂(x(s), w)
        """
        pass

    @abstractmethod
    def update(
        self,
        features: np.ndarray,
        target: float,
        alpha: float,
        eligibility: Optional[np.ndarray] = None,
    ):
        """
        Update weights toward target.

        Args:
            features: Feature vector
            target: Target value
            alpha: Step size
            eligibility: Optional eligibility trace
        """
        pass


class LinearValueFunction(ValueFunction):
    """
    Linear value function approximation.

    From the paper (Eq. 3):
        v_π(s) ≈ v̂(x(s), w) = w^T x(s) = Σ_{i=1}^d w_i x_i(s)

    where w ∈ ℝ^d is a modifiable weight vector.
    """

    def __init__(self, n_features: int):
        """
        Initialize linear value function.

        Args:
            n_features: Dimension of feature/weight vectors
        """
        super().__init__(n_features)
        self.weights = np.zeros(n_features, dtype=np.float64)

    def __call__(self, features: np.ndarray) -> float:
        """
        Compute v̂(x, w) = w^T x.

        Args:
            features: Feature vector x(s)

        Returns:
            Estimated value
        """
        return np.dot(self.weights, features)

    def gradient(self, features: np.ndarray) -> np.ndarray:
        """
        Gradient of linear function is just the features.

        ∇_w v̂(x, w) = ∇_w (w^T x) = x

        Args:
            features: Feature vector x(s)

        Returns:
            Features (gradient)
        """
        return features.copy()

    def update(
        self,
        features: np.ndarray,
        target: float,
        alpha: float,
        eligibility: Optional[np.ndarray] = None,
    ):
        """
        Update weights using SGD.

        w ← w + α * (target - v̂(x, w)) * ∇_w v̂(x, w)

        Or with eligibility traces:
        w ← w + α * δ * e

        Args:
            features: Feature vector
            target: Target value (e.g., TD target)
            alpha: Step size
            eligibility: Optional eligibility trace
        """
        if eligibility is not None:
            # Using eligibility trace (δ should be computed externally)
            error = target  # In this case, target is actually α * δ
            self.weights += error * eligibility
        else:
            # Standard SGD update
            error = target - self(features)
            gradient = self.gradient(features)
            self.weights += alpha * error * gradient

    def update_with_td_error(
        self,
        td_error: float,
        alpha: float,
        eligibility: np.ndarray,
    ):
        """
        Update weights with pre-computed TD error and eligibility.

        w ← w + α * δ * e

        Args:
            td_error: TD error δ
            alpha: Step size
            eligibility: Eligibility trace vector
        """
        self.weights += alpha * td_error * eligibility

    def get_weight(self, index: int) -> float:
        """Get weight at specific index."""
        return self.weights[index]

    def set_weight(self, index: int, value: float):
        """Set weight at specific index."""
        self.weights[index] = value

    def reset(self):
        """Reset weights to zero."""
        self.weights.fill(0.0)

    def copy_weights_from(self, other: 'LinearValueFunction'):
        """Copy weights from another value function."""
        np.copyto(self.weights, other.weights)


class TabularValueFunction(ValueFunction):
    """
    Tabular value function (special case of linear with one-hot features).

    V(s) for each state s, equivalent to linear with one-hot features.
    """

    def __init__(self, n_states: int):
        """
        Initialize tabular value function.

        Args:
            n_states: Number of states
        """
        super().__init__(n_features=n_states)
        self.n_states = n_states
        self.values = np.zeros(n_states, dtype=np.float64)

    def __call__(self, features: np.ndarray) -> float:
        """
        Get value for state (from one-hot features).

        Args:
            features: One-hot feature vector

        Returns:
            Value for active state
        """
        state = np.argmax(features)
        return self.values[state]

    def get_value(self, state: int) -> float:
        """Get value for state directly."""
        return self.values[state]

    def set_value(self, state: int, value: float):
        """Set value for state directly."""
        self.values[state] = value

    def gradient(self, features: np.ndarray) -> np.ndarray:
        """Return one-hot gradient (the features themselves)."""
        return features.copy()

    def update(
        self,
        features: np.ndarray,
        target: float,
        alpha: float,
        eligibility: Optional[np.ndarray] = None,
    ):
        """
        Update value for state.

        Args:
            features: One-hot feature vector
            target: Target value
            alpha: Step size
            eligibility: Optional eligibility trace
        """
        if eligibility is not None:
            self.values += alpha * target * eligibility
        else:
            state = np.argmax(features)
            error = target - self.values[state]
            self.values[state] += alpha * error

    def update_state(self, state: int, target: float, alpha: float):
        """Direct update for a state."""
        error = target - self.values[state]
        self.values[state] += alpha * error

    def reset(self):
        """Reset all values to zero."""
        self.values.fill(0.0)

    @property
    def weights(self) -> np.ndarray:
        """Return values as weights (for compatibility with LinearValueFunction)."""
        return self.values

    @weights.setter
    def weights(self, values: np.ndarray):
        """Set values from weights array."""
        self.values = values


class ActionValueFunction:
    """
    State-action value function Q(s, a).

    Not used directly in the paper but useful for comparison methods
    like Q-learning.
    """

    def __init__(self, n_states: int, n_actions: int):
        """
        Initialize Q-function.

        Args:
            n_states: Number of states
            n_actions: Number of actions
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.q_values = np.zeros((n_states, n_actions), dtype=np.float64)

    def __call__(self, state: int, action: int) -> float:
        """Get Q(s, a)."""
        return self.q_values[state, action]

    def get_value(self, state: int, action: int) -> float:
        """Get Q(s, a)."""
        return self.q_values[state, action]

    def get_max_value(self, state: int) -> float:
        """Get max_a Q(s, a)."""
        return np.max(self.q_values[state])

    def get_greedy_action(self, state: int) -> int:
        """Get argmax_a Q(s, a)."""
        return int(np.argmax(self.q_values[state]))

    def update(
        self,
        state: int,
        action: int,
        target: float,
        alpha: float,
    ):
        """Update Q(s, a) toward target."""
        error = target - self.q_values[state, action]
        self.q_values[state, action] += alpha * error

    def reset(self):
        """Reset all Q-values to zero."""
        self.q_values.fill(0.0)
