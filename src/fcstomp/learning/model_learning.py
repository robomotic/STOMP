"""
Model Learning

Learning environment models (reward and transition) for options.

From Section 4 (Eq. 17):
    For each option o ∈ O:
        # Reward model
        δ ← δ(R_{t+1}, 0, r̂(x_t, o), r̂(x_{t+1}, o), β^o(S_{t+1}))
        UWT(w^o_r, e^o_r, ∇r̂(x_t, o), α_r δ, ρ^o_t, γλ(1-β^o(S_{t+1})))

        # Transition model (for each feature j)
        δ ← δ(0, x_{j,t+1}, n̂_j(x_t, o), n̂_j(x_{t+1}, o), β^o(S_{t+1}))
        UWT(w^o_j, e^o_j, ∇n̂_j(x_t, o), α_p δ, ρ^o_t, γλ(1-β^o(S_{t+1})))
"""

from typing import List, Dict, Optional, Tuple
import numpy as np

from fcstomp.options.option import Option, LearnedOption, PrimitiveOption
from fcstomp.learning.td import td_error, update_weights_and_traces


class ExpectationModel:
    """
    Linear expectation model for an option.

    From the paper (Eq. 16):
        r̂(x, o) = w^o_r^T x  (reward model)
        n̂(x, o) = W^o x      (transition model)

    Where W^o is a d×d matrix with rows w^o_j.
    """

    def __init__(self, n_features: int):
        """
        Initialize expectation model.

        Args:
            n_features: Feature dimension d
        """
        self.n_features = n_features

        # Reward model weights
        self.reward_weights = np.zeros(n_features, dtype=np.float64)
        self.reward_trace = np.zeros(n_features, dtype=np.float64)

        # Transition model weights (matrix W^o)
        self.transition_weights = np.zeros(
            (n_features, n_features), dtype=np.float64
        )
        self.transition_traces = np.zeros(
            (n_features, n_features), dtype=np.float64
        )

    def predict_reward(self, features: np.ndarray) -> float:
        """
        Predict cumulative discounted reward.

        r̂(x, o) = w^o_r^T x

        Args:
            features: State feature vector

        Returns:
            Predicted reward
        """
        return np.dot(self.reward_weights, features)

    def predict_next_features(self, features: np.ndarray) -> np.ndarray:
        """
        Predict expected next feature vector.

        n̂(x, o) = W^o x

        From Eq. 15:
            n̂(x(s), o) ≈ E_o[γ^K x(S_{t+K}) | S_t = s]

        Args:
            features: Current state feature vector

        Returns:
            Expected (discounted) next feature vector
        """
        return self.transition_weights @ features

    def backed_up_value(
        self,
        features: np.ndarray,
        value_weights: np.ndarray,
    ) -> float:
        """
        Compute backed-up value for planning.

        From Eq. 19:
            r̂(x, o) + v̂(n̂(x, o), w)

        For linear value function v̂(x, w) = w^T x:
            = r̂(x, o) + w^T n̂(x, o)

        Args:
            features: Current state features x
            value_weights: Value function weights w

        Returns:
            Backed-up value
        """
        reward = self.predict_reward(features)
        next_features = self.predict_next_features(features)
        next_value = np.dot(value_weights, next_features)
        return reward + next_value

    def reset_traces(self):
        """Reset eligibility traces."""
        self.reward_trace.fill(0.0)
        self.transition_traces.fill(0.0)

    def reset(self):
        """Reset all weights and traces."""
        self.reward_weights.fill(0.0)
        self.reward_trace.fill(0.0)
        self.transition_weights.fill(0.0)
        self.transition_traces.fill(0.0)


class ModelLearner:
    """
    Off-policy learner for option models.

    Learns reward and transition models for all options using TD(λ).
    """

    def __init__(
        self,
        options: List[Option],
        n_features: int,
        alpha_reward: float = 0.1,
        alpha_transition: float = 0.1,
        lambda_: float = 0.0,
        gamma: float = 0.99,
    ):
        """
        Initialize model learner.

        Args:
            options: List of options to learn models for
            n_features: Feature dimension
            alpha_reward: Step size for reward model
            alpha_transition: Step size for transition model
            lambda_: Trace decay parameter
            gamma: Discount factor
        """
        self.options = options
        self.n_features = n_features
        self.alpha_reward = alpha_reward
        self.alpha_transition = alpha_transition
        self.lambda_ = lambda_
        self.gamma = gamma

        # Create models for each option
        self.models: Dict[str, ExpectationModel] = {}
        for option in options:
            self.models[option.name] = ExpectationModel(n_features)

        self.update_count = 0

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
    ):
        """
        Perform one learning step for all option models.

        Implements Eq. 17 from the paper.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            features: Current state features x_t
            next_features: Next state features x_{t+1}
            main_task_weights: Main task value weights
            behavior_policy_probs: Behavior policy probabilities
            terminal: Whether episode ended
        """
        for option in self.options:
            model = self.models[option.name]

            # Compute importance sampling ratio
            option_probs = option.get_action_probabilities(state)
            rho = option_probs[action] / max(behavior_policy_probs[action], 1e-10)

            # Get stopping probability
            beta = option.get_termination_probability(
                next_state, next_features, main_task_weights
            )
            if terminal:
                beta = 1.0

            # Learn reward model
            self._learn_reward_model(
                model, features, next_features, reward, rho, beta, terminal
            )

            # Learn transition model
            self._learn_transition_model(
                model, features, next_features, rho, beta, terminal
            )

        self.update_count += 1

    def _learn_reward_model(
        self,
        model: ExpectationModel,
        features: np.ndarray,
        next_features: np.ndarray,
        reward: float,
        rho: float,
        beta: float,
        terminal: bool,
    ):
        """
        Update reward model weights.

        From Eq. 17:
            δ ← δ(R_{t+1}, 0, r̂(x_t, o), r̂(x_{t+1}, o), β^o(S_{t+1}))
            UWT(w^o_r, e^o_r, ∇r̂(x_t, o), α_r δ, ρ^o_t, γλ(1-β^o(S_{t+1})))
        """
        current_pred = model.predict_reward(features)
        next_pred = 0.0 if terminal else model.predict_reward(next_features)

        delta = td_error(
            cumulant=reward,
            stopping_value=0.0,
            current_value=current_pred,
            next_value=next_pred,
            beta=beta,
            gamma=self.gamma,
        )

        update_weights_and_traces(
            weights=model.reward_weights,
            eligibility=model.reward_trace,
            gradient=features,  # ∇r̂ = x for linear
            alpha=self.alpha_reward,
            td_error=delta,
            rho=rho,
            gamma=self.gamma,
            lambda_=self.lambda_,
            beta=beta,
        )

    def _learn_transition_model(
        self,
        model: ExpectationModel,
        features: np.ndarray,
        next_features: np.ndarray,
        rho: float,
        beta: float,
        terminal: bool,
    ):
        """
        Update transition model weights.

        From Eq. 17, for each feature j:
            δ ← δ(0, x_{j,t+1}, n̂_j(x_t, o), n̂_j(x_{t+1}, o), β^o(S_{t+1}))
            UWT(w^o_j, e^o_j, ∇n̂_j(x_t, o), α_p δ, ρ^o_t, γλ(1-β^o(S_{t+1})))
        """
        current_pred = model.predict_next_features(features)
        if terminal:
            next_pred = np.zeros(self.n_features)
        else:
            next_pred = model.predict_next_features(next_features)

        for j in range(self.n_features):
            # Cumulant is 0, stopping value is x_{j,t+1}
            delta = td_error(
                cumulant=0.0,
                stopping_value=next_features[j],
                current_value=current_pred[j],
                next_value=next_pred[j],
                beta=beta,
                gamma=self.gamma,
            )

            update_weights_and_traces(
                weights=model.transition_weights[j],
                eligibility=model.transition_traces[j],
                gradient=features,  # ∇n̂_j = x for linear
                alpha=self.alpha_transition,
                td_error=delta,
                rho=rho,
                gamma=self.gamma,
                lambda_=self.lambda_,
                beta=beta,
            )

    def reset_traces(self):
        """Reset all eligibility traces."""
        for model in self.models.values():
            model.reset_traces()

    def get_model(self, option_name: str) -> ExpectationModel:
        """Get model for a specific option."""
        return self.models[option_name]

    def get_reward_error(
        self,
        true_rewards: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Compute RMSE for reward models."""
        if true_rewards is None:
            return {}

        errors = {}
        for name, model in self.models.items():
            if name in true_rewards:
                diff = model.reward_weights - true_rewards[name]
                errors[name] = np.sqrt(np.mean(diff ** 2))
        return errors

    def get_transition_error(
        self,
        true_transitions: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Compute RMSE for transition models."""
        if true_transitions is None:
            return {}

        errors = {}
        for name, model in self.models.items():
            if name in true_transitions:
                diff = model.transition_weights - true_transitions[name]
                errors[name] = np.sqrt(np.mean(diff ** 2))
        return errors


def learn_model_step(
    model: ExpectationModel,
    option: Option,
    state: int,
    action: int,
    reward: float,
    features: np.ndarray,
    next_features: np.ndarray,
    main_task_weights: np.ndarray,
    behavior_prob: float,
    alpha_reward: float = 0.1,
    alpha_transition: float = 0.1,
    lambda_: float = 0.0,
    gamma: float = 0.99,
    terminal: bool = False,
):
    """
    Functional interface for model learning step.

    Args:
        model: ExpectationModel to update
        option: Option whose model is being learned
        state: Current state
        action: Action taken
        reward: Reward received
        features: Current features
        next_features: Next features
        main_task_weights: Main task value weights
        behavior_prob: Behavior policy probability for action
        alpha_reward: Reward model step size
        alpha_transition: Transition model step size
        lambda_: Trace decay
        gamma: Discount factor
        terminal: Whether episode ended
    """
    # Importance sampling
    option_prob = option.get_action_probabilities(state)[action]
    rho = option_prob / max(behavior_prob, 1e-10)

    # Stopping probability
    beta = option.get_termination_probability(
        state, features, main_task_weights  # Note: using current state for stopping
    )
    if terminal:
        beta = 1.0

    n_features = len(features)

    # Reward model update
    current_r = model.predict_reward(features)
    next_r = 0.0 if terminal else model.predict_reward(next_features)

    delta_r = td_error(
        cumulant=reward,
        stopping_value=0.0,
        current_value=current_r,
        next_value=next_r,
        beta=beta,
        gamma=gamma,
    )

    update_weights_and_traces(
        weights=model.reward_weights,
        eligibility=model.reward_trace,
        gradient=features,
        alpha=alpha_reward,
        td_error=delta_r,
        rho=rho,
        gamma=gamma,
        lambda_=lambda_,
        beta=beta,
    )

    # Transition model update
    current_n = model.predict_next_features(features)
    next_n = np.zeros(n_features) if terminal else model.predict_next_features(next_features)

    for j in range(n_features):
        delta_j = td_error(
            cumulant=0.0,
            stopping_value=next_features[j],
            current_value=current_n[j],
            next_value=next_n[j],
            beta=beta,
            gamma=gamma,
        )

        update_weights_and_traces(
            weights=model.transition_weights[j],
            eligibility=model.transition_traces[j],
            gradient=features,
            alpha=alpha_transition,
            td_error=delta_j,
            rho=rho,
            gamma=gamma,
            lambda_=lambda_,
            beta=beta,
        )
