"""
Approximate Value Iteration (AVI)

Planning with option models using approximate value iteration.

From Section 5:

Tabular value iteration (Eq. 18):
    V(s) ← max_{o∈O(s)} [r(s, o) + Σ_{s'} p(s'|s, o) V(s')]

Approximate value iteration (Eq. 19):
    w ← w + α [max_{o∈O(x)} [r̂(x, o) + v̂(n̂(x, o), w)] - v̂(x, w)] ∇_w v̂(x, w)

The backed-up value r̂(x, o) + v̂(n̂(x, o), w) is the target for planning.
Computing this counts as one "planning look-ahead operation".
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from fcstomp.options.option import Option
from fcstomp.models.expectation import ExpectationModel


def backed_up_value(
    features: np.ndarray,
    model: ExpectationModel,
    value_weights: np.ndarray,
) -> float:
    """
    Compute backed-up value for a state and option.

    From Eq. 19:
        r̂(x, o) + v̂(n̂(x, o), w)

    Args:
        features: State feature vector x
        model: Expectation model for option o
        value_weights: Value function weights w

    Returns:
        Backed-up value
    """
    return model.backed_up_value(features, value_weights)


def planning_step(
    features: np.ndarray,
    models: Dict[str, ExpectationModel],
    value_weights: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[float, str, int]:
    """
    Perform one planning step (update for one state).

    Implements Eq. 19:
        w ← w + α [max_o [r̂(x, o) + v̂(n̂(x, o), w)] - v̂(x, w)] ∇_w v̂(x, w)

    For linear value function, ∇_w v̂(x, w) = x.

    Args:
        features: State feature vector x
        models: Dictionary of option models
        value_weights: Value function weights w (modified in place)
        alpha: Step size

    Returns:
        Tuple of (TD error, best option name, number of look-ahead ops)
    """
    # Current value estimate
    current_value = np.dot(value_weights, features)

    # Find best backed-up value (max over options)
    best_value = float('-inf')
    best_option = None
    n_lookups = 0

    for name, model in models.items():
        backup = backed_up_value(features, model, value_weights)
        n_lookups += 1

        if backup > best_value:
            best_value = backup
            best_option = name

    # TD error (planning)
    td_error = best_value - current_value

    # Update weights (for linear: w ← w + α * δ * x)
    value_weights += alpha * td_error * features

    return td_error, best_option, n_lookups


class ApproximateValueIteration:
    """
    Approximate Value Iteration (AVI) planner.

    Performs asynchronous value iteration with option models
    to improve the value function estimate.
    """

    def __init__(
        self,
        n_features: int,
        models: Dict[str, ExpectationModel],
        alpha: float = 1.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize AVI planner.

        Args:
            n_features: Feature dimension d
            models: Dictionary of option models
            alpha: Step size for updates
            seed: Random seed for state sampling
        """
        self.n_features = n_features
        self.models = models
        self.alpha = alpha

        # Value function weights
        self.value_weights = np.zeros(n_features, dtype=np.float64)

        # Random generator for state sampling
        self.rng = np.random.default_rng(seed)

        # Statistics
        self.total_lookups = 0
        self.total_updates = 0
        self.value_history: List[float] = []

    def plan_step(self, features: np.ndarray) -> Tuple[float, str]:
        """
        Perform one planning step for given state features.

        Args:
            features: State feature vector x

        Returns:
            Tuple of (TD error, best option name)
        """
        td_error, best_option, n_lookups = planning_step(
            features=features,
            models=self.models,
            value_weights=self.value_weights,
            alpha=self.alpha,
        )

        self.total_lookups += n_lookups
        self.total_updates += 1

        return td_error, best_option

    def plan_sweep(
        self,
        all_features: np.ndarray,
        shuffle: bool = True,
    ) -> float:
        """
        Perform one sweep over all states.

        Args:
            all_features: Matrix of all state features (n_states × n_features)
            shuffle: Whether to shuffle state order

        Returns:
            Average absolute TD error
        """
        n_states = all_features.shape[0]
        indices = np.arange(n_states)

        if shuffle:
            self.rng.shuffle(indices)

        total_error = 0.0

        for idx in indices:
            features = all_features[idx]
            td_error, _ = self.plan_step(features)
            total_error += abs(td_error)

        return total_error / n_states

    def plan_n_steps(
        self,
        n_steps: int,
        all_features: np.ndarray,
        record_interval: int = 100,
        start_state: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """
        Perform n planning steps with random state sampling.

        Args:
            n_steps: Number of planning steps
            all_features: Matrix of all state features
            record_interval: How often to record value of start state
            start_state: State index for recording progress

        Returns:
            Dictionary with 'start_values' and 'td_errors' lists
        """
        n_states = all_features.shape[0]
        start_values = []
        td_errors = []

        for step in range(n_steps):
            # Sample random state
            state_idx = self.rng.integers(n_states)
            features = all_features[state_idx]

            # Planning step
            td_error, _ = self.plan_step(features)
            td_errors.append(td_error)

            # Record progress
            if step % record_interval == 0 and start_state is not None:
                start_features = all_features[start_state]
                start_value = np.dot(self.value_weights, start_features)
                start_values.append(start_value)
                self.value_history.append(start_value)

        return {
            'start_values': start_values,
            'td_errors': td_errors,
        }

    def get_value(self, features: np.ndarray) -> float:
        """Get estimated value for state features."""
        return float(np.dot(self.value_weights, features))

    def get_state_value(self, state: int, all_features: np.ndarray) -> float:
        """Get estimated value for state index."""
        return self.get_value(all_features[state])

    def get_greedy_option(self, features: np.ndarray) -> str:
        """
        Get the greedy option for state features.

        Args:
            features: State feature vector

        Returns:
            Name of best option
        """
        best_value = float('-inf')
        best_option = None

        for name, model in self.models.items():
            backup = backed_up_value(features, model, self.value_weights)
            if backup > best_value:
                best_value = backup
                best_option = name

        return best_option

    def get_all_values(self, all_features: np.ndarray) -> np.ndarray:
        """Get values for all states."""
        return all_features @ self.value_weights

    def reset(self):
        """Reset value function to zero."""
        self.value_weights.fill(0.0)
        self.total_lookups = 0
        self.total_updates = 0
        self.value_history.clear()


class TabularValueIteration:
    """
    Exact (tabular) value iteration for comparison.

    Uses the environment's true dynamics instead of learned models.
    """

    def __init__(
        self,
        env,
        gamma: float = 0.99,
    ):
        """
        Initialize tabular VI.

        Args:
            env: Environment with known dynamics
            gamma: Discount factor
        """
        self.env = env
        self.gamma = gamma
        self.n_states = env.n_states
        self.n_actions = env.n_actions

        self.values = np.zeros(self.n_states, dtype=np.float64)

    def backup(self, state: int) -> float:
        """
        Compute Bellman backup for a state.

        V(s) ← max_a [r(s, a) + γ Σ_{s'} p(s'|s, a) V(s')]
        """
        pos = self.env.state_to_pos[state]
        best_value = float('-inf')

        for action in range(self.n_actions):
            expected_value = 0.0

            if self.env.stochastic:
                for actual_action in range(self.n_actions):
                    if actual_action == action:
                        prob = self.env.success_prob
                    else:
                        prob = (1 - self.env.success_prob) / 3

                    next_pos = self.env._get_next_pos(pos, actual_action)
                    reward = self.env._get_reward(next_pos)

                    if next_pos == self.env.goal_pos:
                        next_value = 0.0
                    else:
                        next_state = self.env.pos_to_state[next_pos]
                        next_value = self.values[next_state]

                    expected_value += prob * (reward + self.gamma * next_value)
            else:
                next_pos = self.env._get_next_pos(pos, action)
                reward = self.env._get_reward(next_pos)

                if next_pos == self.env.goal_pos:
                    next_value = 0.0
                else:
                    next_state = self.env.pos_to_state[next_pos]
                    next_value = self.values[next_state]

                expected_value = reward + self.gamma * next_value

            if expected_value > best_value:
                best_value = expected_value

        return best_value

    def sweep(self) -> float:
        """
        Perform one sweep of value iteration.

        Returns:
            Maximum absolute value change
        """
        max_delta = 0.0

        for state in range(self.n_states):
            old_value = self.values[state]
            new_value = self.backup(state)
            self.values[state] = new_value
            max_delta = max(max_delta, abs(new_value - old_value))

        return max_delta

    def solve(self, tolerance: float = 1e-6, max_iterations: int = 1000) -> int:
        """
        Run value iteration until convergence.

        Returns:
            Number of iterations
        """
        for i in range(max_iterations):
            delta = self.sweep()
            if delta < tolerance:
                return i + 1
        return max_iterations

    def get_optimal_value(self, state: int) -> float:
        """Get optimal value for state."""
        return self.values[state]
