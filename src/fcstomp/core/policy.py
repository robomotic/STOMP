"""
Policy Implementations

Policies for action selection in reinforcement learning.
The paper uses softmax policies with linear preferences (Eq. 11).
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class Policy(ABC):
    """
    Abstract base class for policies.

    A policy maps states to action probabilities.
    """

    def __init__(self, n_states: int, n_actions: int):
        """
        Initialize policy.

        Args:
            n_states: Number of states
            n_actions: Number of actions
        """
        self.n_states = n_states
        self.n_actions = n_actions

    @abstractmethod
    def action_probabilities(
        self,
        state: int,
        state_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Get action probabilities for a state.

        Args:
            state: Current state index
            state_features: Optional feature vector for state

        Returns:
            Array of action probabilities (sums to 1)
        """
        pass

    def sample_action(
        self,
        state: int,
        state_features: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """
        Sample an action according to the policy.

        Args:
            state: Current state index
            state_features: Optional feature vector
            rng: Random number generator

        Returns:
            Sampled action index
        """
        if rng is None:
            rng = np.random.default_rng()

        probs = self.action_probabilities(state, state_features)
        return rng.choice(self.n_actions, p=probs)

    def get_probability(
        self,
        state: int,
        action: int,
        state_features: Optional[np.ndarray] = None,
    ) -> float:
        """
        Get probability of specific action in state.

        Args:
            state: Current state index
            action: Action index
            state_features: Optional feature vector

        Returns:
            Probability of action
        """
        probs = self.action_probabilities(state, state_features)
        return probs[action]


class SoftmaxPolicy(Policy):
    """
    Softmax policy with linear preferences.

    From the paper (Eq. 11):
        π(a|s, θ) = exp(θ^T ϕ(s,a)) / Σ_b exp(θ^T ϕ(s,b))

    where ϕ(s,a) are state-action feature vectors.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        temperature: float = 1.0,
    ):
        """
        Initialize softmax policy.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            temperature: Softmax temperature (higher = more random)
        """
        super().__init__(n_states, n_actions)
        self.temperature = temperature

        # Policy parameters θ (state-action features)
        # Shape: (n_states * n_actions,) for one-hot features
        self.theta = np.zeros(n_states * n_actions, dtype=np.float64)

    def get_preferences(self, state: int) -> np.ndarray:
        """
        Get action preferences (logits) for a state.

        For one-hot state-action features:
            θ^T ϕ(s,a) = θ[s * n_actions + a]

        Args:
            state: Current state

        Returns:
            Array of preferences for each action
        """
        start_idx = state * self.n_actions
        end_idx = start_idx + self.n_actions
        return self.theta[start_idx:end_idx]

    def action_probabilities(
        self,
        state: int,
        state_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute softmax action probabilities.

        π(a|s) = exp(preference[a] / τ) / Σ_b exp(preference[b] / τ)

        Args:
            state: Current state
            state_features: Ignored (uses one-hot internally)

        Returns:
            Action probabilities
        """
        preferences = self.get_preferences(state)
        scaled = preferences / self.temperature

        # Numerically stable softmax
        scaled = scaled - np.max(scaled)
        exp_prefs = np.exp(scaled)
        probs = exp_prefs / np.sum(exp_prefs)

        return probs

    def log_gradient(
        self,
        state: int,
        action: int,
    ) -> np.ndarray:
        """
        Compute gradient of log π(a|s, θ) with respect to θ.

        ∇_θ ln π(a|s, θ) = ϕ(s,a) - Σ_b π(b|s) ϕ(s,b)

        For one-hot features, this simplifies considerably.

        Args:
            state: Current state
            action: Taken action

        Returns:
            Gradient vector (same shape as θ)
        """
        gradient = np.zeros_like(self.theta)
        probs = self.action_probabilities(state)

        # For one-hot features:
        # ∇_θ ln π = e_{s,a} - Σ_b π(b|s) e_{s,b}
        start_idx = state * self.n_actions

        for a in range(self.n_actions):
            idx = start_idx + a
            if a == action:
                gradient[idx] = 1.0 - probs[a]
            else:
                gradient[idx] = -probs[a]

        return gradient

    def get_greedy_action(self, state: int) -> int:
        """Get the greedy (highest preference) action."""
        preferences = self.get_preferences(state)
        return int(np.argmax(preferences))

    def update(
        self,
        state: int,
        action: int,
        delta: float,
        alpha: float,
        eligibility: Optional[np.ndarray] = None,
    ):
        """
        Update policy parameters.

        θ ← θ + α * δ * ∇_θ ln π(a|s, θ)

        Or with eligibility traces:
        θ ← θ + α * δ * e

        Args:
            state: State where action was taken
            action: Action taken
            delta: TD error or advantage
            alpha: Step size
            eligibility: Optional eligibility trace
        """
        if eligibility is not None:
            self.theta += alpha * delta * eligibility
        else:
            gradient = self.log_gradient(state, action)
            self.theta += alpha * delta * gradient


class EpsilonGreedyPolicy(Policy):
    """
    Epsilon-greedy policy over Q-values.

    With probability ε, choose random action.
    With probability 1-ε, choose greedy action.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        epsilon: float = 0.1,
    ):
        """
        Initialize epsilon-greedy policy.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            epsilon: Exploration probability
        """
        super().__init__(n_states, n_actions)
        self.epsilon = epsilon

        # Q-values (state-action values)
        self.q_values = np.zeros((n_states, n_actions), dtype=np.float64)

    def action_probabilities(
        self,
        state: int,
        state_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute epsilon-greedy action probabilities.

        Args:
            state: Current state
            state_features: Ignored

        Returns:
            Action probabilities
        """
        probs = np.ones(self.n_actions) * (self.epsilon / self.n_actions)
        greedy_action = np.argmax(self.q_values[state])
        probs[greedy_action] += 1 - self.epsilon
        return probs

    def get_greedy_action(self, state: int) -> int:
        """Get the greedy action."""
        return int(np.argmax(self.q_values[state]))

    def update_q(self, state: int, action: int, value: float):
        """Update Q-value for state-action pair."""
        self.q_values[state, action] = value


class RandomPolicy(Policy):
    """
    Uniformly random policy (behavior policy for off-policy learning).

    From the paper: μ(a|s) = 0.25 for all s, a (equi-probable random)
    """

    def __init__(self, n_states: int, n_actions: int):
        """
        Initialize random policy.

        Args:
            n_states: Number of states
            n_actions: Number of actions
        """
        super().__init__(n_states, n_actions)

    def action_probabilities(
        self,
        state: int,
        state_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Return uniform probabilities.

        Args:
            state: Ignored
            state_features: Ignored

        Returns:
            Uniform action probabilities
        """
        return np.ones(self.n_actions) / self.n_actions


class GreedyPolicy(Policy):
    """
    Greedy policy with respect to value function.

    Used during planning to select best option/action.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        value_fn: Optional[callable] = None,
    ):
        """
        Initialize greedy policy.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            value_fn: Function (state, action) -> value
        """
        super().__init__(n_states, n_actions)
        self.value_fn = value_fn
        self._action_values = np.zeros((n_states, n_actions))

    def set_action_values(self, state: int, values: np.ndarray):
        """Set action values for a state."""
        self._action_values[state] = values

    def action_probabilities(
        self,
        state: int,
        state_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Return 1.0 for greedy action, 0.0 otherwise.

        Args:
            state: Current state
            state_features: Ignored

        Returns:
            One-hot for greedy action
        """
        probs = np.zeros(self.n_actions)
        greedy = np.argmax(self._action_values[state])
        probs[greedy] = 1.0
        return probs

    def get_greedy_action(self, state: int) -> int:
        """Get greedy action."""
        return int(np.argmax(self._action_values[state]))
