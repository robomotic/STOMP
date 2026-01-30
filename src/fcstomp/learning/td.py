"""
Temporal-Difference Learning Core

Generic TD error and update procedures for learning values, policies, and models.

From the paper (Eq. 5):
    δ(c, z, v, v', β) = c + βz + γ(1-β)v' - v

The UWT (UpdateWeights&Traces) procedure (Section 3):
    e ← ρ(e + ∇)
    w ← w + αδe
    e ← γλ(1-β)e
"""

from typing import Optional, Tuple
import numpy as np


def td_error(
    cumulant: float,
    stopping_value: float,
    current_value: float,
    next_value: float,
    beta: float,
    gamma: float = 0.99,
) -> float:
    """
    Compute generic TD error.

    From Eq. 5:
        δ(c, z, v, v', β) = c + βz + γ(1-β)v' - v

    Args:
        cumulant: Cumulant c (reward or intrinsic signal)
        stopping_value: Stopping value z
        current_value: Current state value v
        next_value: Next state value v'
        beta: Stopping probability β
        gamma: Discount factor

    Returns:
        TD error δ
    """
    target = cumulant + beta * stopping_value + gamma * (1 - beta) * next_value
    return target - current_value


def td_target(
    cumulant: float,
    stopping_value: float,
    next_value: float,
    beta: float,
    gamma: float = 0.99,
) -> float:
    """
    Compute TD target (without subtracting current value).

    target = c + βz + γ(1-β)v'

    Args:
        cumulant: Cumulant c
        stopping_value: Stopping value z
        next_value: Next state value v'
        beta: Stopping probability β
        gamma: Discount factor

    Returns:
        TD target
    """
    return cumulant + beta * stopping_value + gamma * (1 - beta) * next_value


class UWT:
    """
    UpdateWeights&Traces (UWT) procedure.

    A general update procedure for learning with eligibility traces.
    Used for learning values, policies, and models throughout STOMP.

    From Section 3:
        e ← ρ(e + ∇)
        w ← w + αδe
        e ← γλ(1-β)e

    Where:
        w: weight vector (modified in place)
        e: eligibility trace (modified in place)
        ∇: gradient vector
        α: step size
        δ: TD error
        ρ: importance sampling ratio
        γ: discount factor
        λ: trace decay parameter
        β: stopping probability
    """

    def __init__(
        self,
        n_features: int,
        alpha: float = 0.1,
        lambda_: float = 0.0,
        gamma: float = 0.99,
    ):
        """
        Initialize UWT.

        Args:
            n_features: Dimension of weight/trace vectors
            alpha: Step size parameter
            lambda_: Eligibility trace decay (0 = TD(0), 1 = MC)
            gamma: Discount factor
        """
        self.n_features = n_features
        self.alpha = alpha
        self.lambda_ = lambda_
        self.gamma = gamma

        # Weight vector and eligibility trace
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.eligibility = np.zeros(n_features, dtype=np.float64)

    def update(
        self,
        gradient: np.ndarray,
        td_error: float,
        rho: float = 1.0,
        beta: float = 0.0,
    ) -> np.ndarray:
        """
        Perform one UWT update step.

        From the paper:
            e ← ρ(e + ∇)
            w ← w + αδe
            e ← γλ(1-β)e

        Args:
            gradient: Gradient vector ∇ (e.g., features for linear case)
            td_error: TD error δ
            rho: Importance sampling ratio ρ (1.0 for on-policy)
            beta: Stopping probability β

        Returns:
            Updated weight vector
        """
        # e ← ρ(e + ∇)
        self.eligibility = rho * (self.eligibility + gradient)

        # w ← w + αδe
        self.weights += self.alpha * td_error * self.eligibility

        # e ← γλ(1-β)e
        self.eligibility *= self.gamma * self.lambda_ * (1 - beta)

        return self.weights

    def reset_trace(self):
        """Reset eligibility trace to zero."""
        self.eligibility.fill(0.0)

    def reset(self):
        """Reset weights and trace to zero."""
        self.weights.fill(0.0)
        self.eligibility.fill(0.0)


def update_weights_and_traces(
    weights: np.ndarray,
    eligibility: np.ndarray,
    gradient: np.ndarray,
    alpha: float,
    td_error: float,
    rho: float,
    gamma: float,
    lambda_: float,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Functional version of UWT update.

    Modifies weights and eligibility in place.

    Args:
        weights: Weight vector w (modified in place)
        eligibility: Eligibility trace e (modified in place)
        gradient: Gradient vector ∇
        alpha: Step size α
        td_error: TD error δ
        rho: Importance sampling ratio ρ
        gamma: Discount factor γ
        lambda_: Trace decay parameter λ
        beta: Stopping probability β

    Returns:
        Tuple of (weights, eligibility) after update
    """
    # e ← ρ(e + ∇)
    eligibility[:] = rho * (eligibility + gradient)

    # w ← w + αδe
    weights += alpha * td_error * eligibility

    # e ← γλ(1-β)e
    eligibility *= gamma * lambda_ * (1 - beta)

    return weights, eligibility


class TDLearner:
    """
    TD(λ) learner for value function estimation.

    Implements on-policy or off-policy TD learning using UWT.
    """

    def __init__(
        self,
        n_features: int,
        alpha: float = 0.1,
        lambda_: float = 0.0,
        gamma: float = 0.99,
    ):
        """
        Initialize TD learner.

        Args:
            n_features: Feature dimension
            alpha: Step size
            lambda_: Trace decay
            gamma: Discount factor
        """
        self.n_features = n_features
        self.alpha = alpha
        self.lambda_ = lambda_
        self.gamma = gamma

        self.weights = np.zeros(n_features, dtype=np.float64)
        self.eligibility = np.zeros(n_features, dtype=np.float64)

    def value(self, features: np.ndarray) -> float:
        """Compute estimated value v̂(x, w) = w^T x."""
        return np.dot(self.weights, features)

    def update(
        self,
        features: np.ndarray,
        reward: float,
        next_features: np.ndarray,
        terminal: bool = False,
        rho: float = 1.0,
    ) -> float:
        """
        Perform one TD update.

        Args:
            features: Current state features x_t
            reward: Reward R_{t+1}
            next_features: Next state features x_{t+1}
            terminal: Whether next state is terminal
            rho: Importance sampling ratio

        Returns:
            TD error
        """
        current_value = self.value(features)

        if terminal:
            next_value = 0.0
            beta = 1.0
        else:
            next_value = self.value(next_features)
            beta = 0.0

        delta = td_error(
            cumulant=reward,
            stopping_value=0.0,
            current_value=current_value,
            next_value=next_value,
            beta=beta,
            gamma=self.gamma,
        )

        update_weights_and_traces(
            weights=self.weights,
            eligibility=self.eligibility,
            gradient=features,  # ∇v̂ = x for linear
            alpha=self.alpha,
            td_error=delta,
            rho=rho,
            gamma=self.gamma,
            lambda_=self.lambda_,
            beta=beta,
        )

        return delta

    def reset_trace(self):
        """Reset eligibility trace at episode start."""
        self.eligibility.fill(0.0)


class ActorCriticLearner:
    """
    Actor-Critic learner for policy and value function.

    Learns both:
    - Critic: value function v̂(x, w)
    - Actor: policy π(a|s, θ)
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha_critic: float = 0.1,
        alpha_actor: float = 0.1,
        lambda_critic: float = 0.0,
        lambda_actor: float = 0.0,
        gamma: float = 0.99,
    ):
        """
        Initialize actor-critic.

        Args:
            n_states: Number of states (feature dimension)
            n_actions: Number of actions
            alpha_critic: Critic step size
            alpha_actor: Actor step size
            lambda_critic: Critic trace decay
            lambda_actor: Actor trace decay
            gamma: Discount factor
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha_critic = alpha_critic
        self.alpha_actor = alpha_actor
        self.lambda_critic = lambda_critic
        self.lambda_actor = lambda_actor
        self.gamma = gamma

        # Critic (value function)
        self.critic_weights = np.zeros(n_states, dtype=np.float64)
        self.critic_trace = np.zeros(n_states, dtype=np.float64)

        # Actor (policy parameters)
        self.actor_weights = np.zeros(n_states * n_actions, dtype=np.float64)
        self.actor_trace = np.zeros(n_states * n_actions, dtype=np.float64)

    def value(self, features: np.ndarray) -> float:
        """Get value estimate."""
        return np.dot(self.critic_weights, features)

    def action_probabilities(self, state: int) -> np.ndarray:
        """Get softmax action probabilities."""
        start_idx = state * self.n_actions
        preferences = self.actor_weights[start_idx:start_idx + self.n_actions]
        preferences = preferences - np.max(preferences)  # Numerical stability
        exp_prefs = np.exp(preferences)
        return exp_prefs / np.sum(exp_prefs)

    def sample_action(self, state: int, rng: np.random.Generator) -> int:
        """Sample action from policy."""
        probs = self.action_probabilities(state)
        return rng.choice(self.n_actions, p=probs)

    def policy_gradient(self, state: int, action: int) -> np.ndarray:
        """Compute ∇ ln π(a|s, θ)."""
        gradient = np.zeros_like(self.actor_weights)
        probs = self.action_probabilities(state)
        start_idx = state * self.n_actions

        for a in range(self.n_actions):
            if a == action:
                gradient[start_idx + a] = 1.0 - probs[a]
            else:
                gradient[start_idx + a] = -probs[a]

        return gradient

    def update(
        self,
        state: int,
        action: int,
        features: np.ndarray,
        reward: float,
        next_features: np.ndarray,
        terminal: bool = False,
        rho: float = 1.0,
        beta: float = 0.0,
        stopping_value: float = 0.0,
    ) -> float:
        """
        Perform one actor-critic update.

        Args:
            state: Current state index
            action: Action taken
            features: Current state features
            reward: Reward received
            next_features: Next state features
            terminal: Whether episode ended
            rho: Importance sampling ratio
            beta: Stopping probability
            stopping_value: Stopping value z

        Returns:
            TD error
        """
        current_value = self.value(features)
        next_value = 0.0 if terminal else self.value(next_features)

        if terminal:
            beta = 1.0

        delta = td_error(
            cumulant=reward,
            stopping_value=stopping_value,
            current_value=current_value,
            next_value=next_value,
            beta=beta,
            gamma=self.gamma,
        )

        # Update critic
        update_weights_and_traces(
            weights=self.critic_weights,
            eligibility=self.critic_trace,
            gradient=features,
            alpha=self.alpha_critic,
            td_error=delta,
            rho=rho,
            gamma=self.gamma,
            lambda_=self.lambda_critic,
            beta=beta,
        )

        # Update actor
        policy_grad = self.policy_gradient(state, action)
        update_weights_and_traces(
            weights=self.actor_weights,
            eligibility=self.actor_trace,
            gradient=policy_grad,
            alpha=self.alpha_actor,
            td_error=delta,
            rho=rho,
            gamma=self.gamma,
            lambda_=self.lambda_actor,
            beta=beta,
        )

        return delta

    def reset_traces(self):
        """Reset eligibility traces."""
        self.critic_trace.fill(0.0)
        self.actor_trace.fill(0.0)
