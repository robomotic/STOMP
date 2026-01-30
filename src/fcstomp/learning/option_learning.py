"""
Option Learning

Off-policy learning of option value functions and policies.

From Section 3 of the paper (Eq. 10):
    For each subtask i ∈ T we do:
        δ ← δ(R_{t+1}, z^i(S_{t+1}), v̂(x_t, w^i), v̂(x_{t+1}, w^i), β^i(S_{t+1}))
        UWT(w^i, e^i, ∇v̂(x_t, w^i), αδ, ρ^i_t, γλ(1-β^i(S_{t+1})))
        UWT(θ^i, e'^i, ∇ln π(A_t|S_t, θ^i), α'δ, ρ^i_t, γλ'(1-β^i(S_{t+1})))
"""

from typing import Optional, List, Tuple, Dict
import numpy as np

from fcstomp.options.option import LearnedOption
from fcstomp.learning.td import td_error, update_weights_and_traces


class OptionLearner:
    """
    Off-policy learner for option value functions and policies.

    Learns:
    - Value function w^i for each subtask
    - Policy parameters θ^i for each subtask

    Uses UWT with importance sampling ratios for off-policy learning.
    """

    def __init__(
        self,
        options: List[LearnedOption],
        n_states: int,
        n_actions: int,
        alpha_value: float = 0.1,
        alpha_policy: float = 0.1,
        lambda_value: float = 0.0,
        lambda_policy: float = 0.0,
        gamma: float = 0.99,
    ):
        """
        Initialize option learner.

        Args:
            options: List of LearnedOption instances to train
            n_states: Number of states
            n_actions: Number of actions
            alpha_value: Step size for value learning
            alpha_policy: Step size for policy learning
            lambda_value: Trace decay for value
            lambda_policy: Trace decay for policy
            gamma: Discount factor
        """
        self.options = options
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha_value = alpha_value
        self.alpha_policy = alpha_policy
        self.lambda_value = lambda_value
        self.lambda_policy = lambda_policy
        self.gamma = gamma

        # Track learning progress
        self.update_count = 0
        self.td_errors: Dict[str, List[float]] = {opt.name: [] for opt in options}

    def learn_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        features: np.ndarray,
        next_features: np.ndarray,
        main_task_weights: np.ndarray,
        behavior_policy_probs: np.ndarray,
        terminal: bool = False,
    ) -> Dict[str, float]:
        """
        Perform one learning step for all options.

        Implements Eq. 10 from the paper for each option.

        Args:
            state: Current state S_t
            action: Action taken A_t
            reward: Reward R_{t+1}
            next_state: Next state S_{t+1}
            features: Feature vector x(S_t)
            next_features: Feature vector x(S_{t+1})
            main_task_weights: Main task value weights w (for stopping values)
            behavior_policy_probs: π_μ(a|s) for all actions
            terminal: Whether episode ended

        Returns:
            Dictionary of TD errors for each option
        """
        td_errors = {}

        for option in self.options:
            # Compute importance sampling ratio
            # ρ^i_t = π^i(A_t|S_t) / μ(A_t|S_t)
            option_probs = option.get_action_probabilities(state)
            rho = option_probs[action] / max(behavior_policy_probs[action], 1e-10)

            # Compute stopping probability and value
            beta = option.get_termination_probability(
                next_state, next_features, main_task_weights
            )

            if terminal:
                beta = 1.0

            stopping_value = option.get_stopping_value(
                next_state, next_features, main_task_weights
            )

            # Get cumulant (reward for reward-respecting subtasks)
            cumulant = option.subtask.cumulant(state, reward, next_state)

            # Compute current and next values
            current_value = option.get_value(features)
            next_value = 0.0 if terminal else option.get_value(next_features)

            # Compute TD error (Eq. 5)
            delta = td_error(
                cumulant=cumulant,
                stopping_value=stopping_value,
                current_value=current_value,
                next_value=next_value,
                beta=beta,
                gamma=self.gamma,
            )

            # Update value function (first UWT in Eq. 10)
            update_weights_and_traces(
                weights=option.value_function.weights,
                eligibility=option.value_trace,
                gradient=features,  # ∇v̂ = x for linear
                alpha=self.alpha_value,
                td_error=delta,
                rho=rho,
                gamma=self.gamma,
                lambda_=self.lambda_value,
                beta=beta,
            )

            # Update policy (second UWT in Eq. 10)
            policy_gradient = option.policy.log_gradient(state, action)
            update_weights_and_traces(
                weights=option.policy.theta,
                eligibility=option.policy_trace,
                gradient=policy_gradient,
                alpha=self.alpha_policy,
                td_error=delta,
                rho=rho,
                gamma=self.gamma,
                lambda_=self.lambda_policy,
                beta=beta,
            )

            td_errors[option.name] = delta
            self.td_errors[option.name].append(delta)

        self.update_count += 1
        return td_errors

    def reset_traces(self):
        """Reset all eligibility traces (at episode start)."""
        for option in self.options:
            option.reset_traces()

    def get_rmse(self, true_values: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
        """
        Compute RMSE between learned and true values (if known).

        Args:
            true_values: Dictionary mapping option names to true value vectors

        Returns:
            Dictionary of RMSE for each option
        """
        if true_values is None:
            return {}

        rmse = {}
        for option in self.options:
            if option.name in true_values:
                diff = option.value_function.weights - true_values[option.name]
                rmse[option.name] = np.sqrt(np.mean(diff ** 2))
        return rmse


def learn_option_step(
    option: LearnedOption,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    features: np.ndarray,
    next_features: np.ndarray,
    main_task_weights: np.ndarray,
    behavior_prob: float,
    alpha_value: float = 0.1,
    alpha_policy: float = 0.1,
    lambda_value: float = 0.0,
    lambda_policy: float = 0.0,
    gamma: float = 0.99,
    terminal: bool = False,
) -> float:
    """
    Perform one learning step for a single option.

    Functional interface for option learning.

    Args:
        option: LearnedOption to update
        state: Current state
        action: Action taken
        reward: Reward received
        next_state: Next state
        features: Current state features
        next_features: Next state features
        main_task_weights: Main task value weights
        behavior_prob: Behavior policy probability for action
        alpha_value: Value step size
        alpha_policy: Policy step size
        lambda_value: Value trace decay
        lambda_policy: Policy trace decay
        gamma: Discount factor
        terminal: Whether episode ended

    Returns:
        TD error
    """
    # Importance sampling ratio
    option_prob = option.get_action_probabilities(state)[action]
    rho = option_prob / max(behavior_prob, 1e-10)

    # Stopping probability
    beta = option.get_termination_probability(
        next_state, next_features, main_task_weights
    )
    if terminal:
        beta = 1.0

    # Stopping value
    stopping_value = option.get_stopping_value(
        next_state, next_features, main_task_weights
    )

    # Cumulant
    cumulant = option.subtask.cumulant(state, reward, next_state)

    # Values
    current_value = option.get_value(features)
    next_value = 0.0 if terminal else option.get_value(next_features)

    # TD error
    delta = td_error(
        cumulant=cumulant,
        stopping_value=stopping_value,
        current_value=current_value,
        next_value=next_value,
        beta=beta,
        gamma=gamma,
    )

    # Update value function
    update_weights_and_traces(
        weights=option.value_function.weights,
        eligibility=option.value_trace,
        gradient=features,
        alpha=alpha_value,
        td_error=delta,
        rho=rho,
        gamma=gamma,
        lambda_=lambda_value,
        beta=beta,
    )

    # Update policy
    policy_gradient = option.policy.log_gradient(state, action)
    update_weights_and_traces(
        weights=option.policy.theta,
        eligibility=option.policy_trace,
        gradient=policy_gradient,
        alpha=alpha_policy,
        td_error=delta,
        rho=rho,
        gamma=gamma,
        lambda_=lambda_policy,
        beta=beta,
    )

    return delta


class MainTaskLearner:
    """
    Learner for the main task value function and policy.

    The main task is treated as subtask 0 with β^0 = 0 (no stopping).
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha_value: float = 0.1,
        alpha_policy: float = 0.1,
        lambda_value: float = 0.0,
        lambda_policy: float = 0.0,
        gamma: float = 0.99,
    ):
        """
        Initialize main task learner.

        Args:
            n_states: Number of states
            n_actions: Number of actions
            alpha_value: Value step size
            alpha_policy: Policy step size
            lambda_value: Value trace decay
            lambda_policy: Policy trace decay
            gamma: Discount factor
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha_value = alpha_value
        self.alpha_policy = alpha_policy
        self.lambda_value = lambda_value
        self.lambda_policy = lambda_policy
        self.gamma = gamma

        # Value function
        self.value_weights = np.zeros(n_states, dtype=np.float64)
        self.value_trace = np.zeros(n_states, dtype=np.float64)

        # Policy (softmax)
        self.policy_weights = np.zeros(n_states * n_actions, dtype=np.float64)
        self.policy_trace = np.zeros(n_states * n_actions, dtype=np.float64)

    def get_value(self, features: np.ndarray) -> float:
        """Get estimated value."""
        return np.dot(self.value_weights, features)

    def get_action_probabilities(self, state: int) -> np.ndarray:
        """Get action probabilities."""
        start_idx = state * self.n_actions
        preferences = self.policy_weights[start_idx:start_idx + self.n_actions]
        preferences = preferences - np.max(preferences)
        exp_prefs = np.exp(preferences)
        return exp_prefs / np.sum(exp_prefs)

    def learn_step(
        self,
        state: int,
        action: int,
        reward: float,
        features: np.ndarray,
        next_features: np.ndarray,
        terminal: bool = False,
    ) -> float:
        """
        Perform one learning step for main task.

        Main task has β = 0 (no stopping except at terminal).

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            features: Current features
            next_features: Next features
            terminal: Whether episode ended

        Returns:
            TD error
        """
        current_value = self.get_value(features)
        next_value = 0.0 if terminal else self.get_value(next_features)
        beta = 1.0 if terminal else 0.0

        delta = td_error(
            cumulant=reward,
            stopping_value=0.0,
            current_value=current_value,
            next_value=next_value,
            beta=beta,
            gamma=self.gamma,
        )

        # Update value
        update_weights_and_traces(
            weights=self.value_weights,
            eligibility=self.value_trace,
            gradient=features,
            alpha=self.alpha_value,
            td_error=delta,
            rho=1.0,  # On-policy
            gamma=self.gamma,
            lambda_=self.lambda_value,
            beta=beta,
        )

        # Update policy
        policy_gradient = self._policy_gradient(state, action)
        update_weights_and_traces(
            weights=self.policy_weights,
            eligibility=self.policy_trace,
            gradient=policy_gradient,
            alpha=self.alpha_policy,
            td_error=delta,
            rho=1.0,
            gamma=self.gamma,
            lambda_=self.lambda_policy,
            beta=beta,
        )

        return delta

    def _policy_gradient(self, state: int, action: int) -> np.ndarray:
        """Compute policy gradient."""
        gradient = np.zeros_like(self.policy_weights)
        probs = self.get_action_probabilities(state)
        start_idx = state * self.n_actions

        for a in range(self.n_actions):
            if a == action:
                gradient[start_idx + a] = 1.0 - probs[a]
            else:
                gradient[start_idx + a] = -probs[a]

        return gradient

    def reset_traces(self):
        """Reset eligibility traces."""
        self.value_trace.fill(0.0)
        self.policy_trace.fill(0.0)
