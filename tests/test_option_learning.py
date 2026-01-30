"""
Tests for Option Learning (TD error and UWT procedure).

Tests cover:
- TD error computation (Eq. 5)
- TD target computation
- UWT (UpdateWeights&Traces) procedure (Section 3)
- Functional update_weights_and_traces
- TDLearner class
- ActorCriticLearner class
- MainTaskLearner class
"""

import pytest
import numpy as np

from fcstomp.learning.td import (
    td_error,
    td_target,
    UWT,
    update_weights_and_traces,
    TDLearner,
    ActorCriticLearner,
)
from fcstomp.learning.option_learning import MainTaskLearner


class TestTDError:
    """Tests for td_error function (Eq. 5: delta = c + beta*z + gamma*(1-beta)*v' - v)."""

    def test_basic_td_error(self):
        """Test basic TD error computation."""
        # delta = c + beta*z + gamma*(1-beta)*v' - v
        # delta = 1.0 + 0.0*0.0 + 0.99*(1-0.0)*10.0 - 5.0
        # delta = 1.0 + 0.0 + 9.9 - 5.0 = 5.9
        delta = td_error(
            cumulant=1.0,
            stopping_value=0.0,
            current_value=5.0,
            next_value=10.0,
            beta=0.0,
            gamma=0.99,
        )
        assert np.isclose(delta, 5.9)

    def test_td_error_with_stopping(self):
        """Test TD error when stopping (beta = 1)."""
        # delta = c + beta*z + gamma*(1-beta)*v' - v
        # delta = 1.0 + 1.0*5.0 + 0.99*(1-1.0)*10.0 - 3.0
        # delta = 1.0 + 5.0 + 0.0 - 3.0 = 3.0
        delta = td_error(
            cumulant=1.0,
            stopping_value=5.0,
            current_value=3.0,
            next_value=10.0,
            beta=1.0,
            gamma=0.99,
        )
        assert np.isclose(delta, 3.0)

    def test_td_error_partial_stopping(self):
        """Test TD error with partial stopping probability (beta = 0.5)."""
        # delta = c + beta*z + gamma*(1-beta)*v' - v
        # delta = 1.0 + 0.5*4.0 + 0.99*(1-0.5)*10.0 - 5.0
        # delta = 1.0 + 2.0 + 4.95 - 5.0 = 2.95
        delta = td_error(
            cumulant=1.0,
            stopping_value=4.0,
            current_value=5.0,
            next_value=10.0,
            beta=0.5,
            gamma=0.99,
        )
        assert np.isclose(delta, 2.95)

    def test_td_error_zero_cumulant(self):
        """Test TD error with zero cumulant."""
        # delta = 0 + 0*0 + 0.99*1*5 - 4 = 4.95 - 4 = 0.95
        delta = td_error(
            cumulant=0.0,
            stopping_value=0.0,
            current_value=4.0,
            next_value=5.0,
            beta=0.0,
            gamma=0.99,
        )
        assert np.isclose(delta, 0.95)

    def test_td_error_negative_cumulant(self):
        """Test TD error with negative cumulant (like step cost)."""
        # delta = -1.0 + 0*0 + 0.99*1*5 - 3 = -1.0 + 4.95 - 3.0 = 0.95
        delta = td_error(
            cumulant=-1.0,
            stopping_value=0.0,
            current_value=3.0,
            next_value=5.0,
            beta=0.0,
            gamma=0.99,
        )
        assert np.isclose(delta, 0.95)

    def test_td_error_terminal_state(self):
        """Test TD error at terminal state (next_value = 0, beta = 1)."""
        # At terminal: next_value is 0 and beta = 1
        # delta = 10.0 + 1.0*0 + 0.99*(1-1)*0 - 5 = 10.0 - 5.0 = 5.0
        delta = td_error(
            cumulant=10.0,
            stopping_value=0.0,
            current_value=5.0,
            next_value=0.0,
            beta=1.0,
            gamma=0.99,
        )
        assert np.isclose(delta, 5.0)

    def test_td_error_custom_gamma(self):
        """Test TD error with custom discount factor."""
        # gamma = 0.5
        # delta = 1.0 + 0*0 + 0.5*1*10 - 4 = 1.0 + 5.0 - 4.0 = 2.0
        delta = td_error(
            cumulant=1.0,
            stopping_value=0.0,
            current_value=4.0,
            next_value=10.0,
            beta=0.0,
            gamma=0.5,
        )
        assert np.isclose(delta, 2.0)

    def test_td_error_exact_value(self):
        """Test when current value is exactly right (delta = 0)."""
        # v = c + gamma * v'
        # If c = 1, gamma = 0.99, v' = 10, then v = 1 + 9.9 = 10.9
        delta = td_error(
            cumulant=1.0,
            stopping_value=0.0,
            current_value=10.9,
            next_value=10.0,
            beta=0.0,
            gamma=0.99,
        )
        assert np.isclose(delta, 0.0)


class TestTDTarget:
    """Tests for td_target function."""

    def test_basic_target(self):
        """Test basic TD target computation."""
        # target = c + beta*z + gamma*(1-beta)*v'
        # target = 1.0 + 0.0*0.0 + 0.99*(1-0.0)*10.0 = 1.0 + 9.9 = 10.9
        target = td_target(
            cumulant=1.0,
            stopping_value=0.0,
            next_value=10.0,
            beta=0.0,
            gamma=0.99,
        )
        assert np.isclose(target, 10.9)

    def test_target_with_stopping(self):
        """Test TD target with stopping."""
        # target = 1.0 + 1.0*5.0 + 0.99*(1-1.0)*10.0 = 1.0 + 5.0 + 0.0 = 6.0
        target = td_target(
            cumulant=1.0,
            stopping_value=5.0,
            next_value=10.0,
            beta=1.0,
            gamma=0.99,
        )
        assert np.isclose(target, 6.0)

    def test_target_equals_td_error_plus_value(self):
        """Test that target = td_error + current_value."""
        cumulant = 1.0
        stopping_value = 2.0
        next_value = 10.0
        current_value = 5.0
        beta = 0.3
        gamma = 0.99

        target = td_target(cumulant, stopping_value, next_value, beta, gamma)
        delta = td_error(cumulant, stopping_value, current_value, next_value, beta, gamma)

        assert np.isclose(target, delta + current_value)


class TestUWT:
    """Tests for UWT (UpdateWeights&Traces) class."""

    def test_initialization(self):
        """Test UWT initialization."""
        uwt = UWT(n_features=5, alpha=0.1, lambda_=0.5, gamma=0.99)

        assert uwt.n_features == 5
        assert uwt.alpha == 0.1
        assert uwt.lambda_ == 0.5
        assert uwt.gamma == 0.99
        assert uwt.weights.shape == (5,)
        assert uwt.eligibility.shape == (5,)
        assert np.all(uwt.weights == 0.0)
        assert np.all(uwt.eligibility == 0.0)

    def test_update_basic(self):
        """Test basic UWT update step."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.0, gamma=0.99)

        gradient = np.array([1.0, 0.0, 0.0])
        td_err = 2.0
        rho = 1.0
        beta = 0.0

        # Initial: e = [0, 0, 0], w = [0, 0, 0]
        # After e <- rho*(e + grad): e = 1.0 * ([0,0,0] + [1,0,0]) = [1,0,0]
        # After w <- w + alpha*delta*e: w = [0,0,0] + 0.1*2.0*[1,0,0] = [0.2, 0, 0]
        # After e <- gamma*lambda*(1-beta)*e: e = 0.99*0.0*(1-0)*[1,0,0] = [0,0,0]

        uwt.update(gradient, td_err, rho, beta)

        assert np.isclose(uwt.weights[0], 0.2)
        assert np.isclose(uwt.weights[1], 0.0)
        assert np.isclose(uwt.weights[2], 0.0)
        # With lambda=0, trace should be zeroed
        assert np.all(uwt.eligibility == 0.0)

    def test_update_with_traces(self):
        """Test UWT update with eligibility traces (lambda > 0)."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        gradient = np.array([1.0, 0.0, 0.0])
        td_err = 2.0

        # First update
        uwt.update(gradient, td_err, rho=1.0, beta=0.0)

        # e should be: gamma * lambda * (1-beta) * e = 0.99 * 0.5 * 1 * [1,0,0] = [0.495, 0, 0]
        assert np.isclose(uwt.eligibility[0], 0.495)
        assert np.isclose(uwt.weights[0], 0.2)

        # Second update with same gradient
        uwt.update(gradient, td_err, rho=1.0, beta=0.0)

        # e <- 1.0 * (0.495 + 1.0) = 1.495
        # w <- 0.2 + 0.1 * 2.0 * 1.495 = 0.2 + 0.299 = 0.499
        # e <- 0.99 * 0.5 * 1.0 * 1.495 = 0.74
        assert np.isclose(uwt.weights[0], 0.499)
        assert np.isclose(uwt.eligibility[0], 0.74, rtol=0.01)

    def test_update_with_importance_sampling(self):
        """Test UWT update with importance sampling ratio != 1."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.0, gamma=0.99)

        gradient = np.array([1.0, 0.0, 0.0])
        td_err = 2.0
        rho = 0.5  # Half weight

        uwt.update(gradient, td_err, rho=rho, beta=0.0)

        # e <- 0.5 * (0 + 1) = 0.5
        # w <- 0 + 0.1 * 2.0 * 0.5 = 0.1
        assert np.isclose(uwt.weights[0], 0.1)

    def test_update_with_stopping(self):
        """Test UWT update with stopping probability (beta = 1)."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        gradient = np.array([1.0, 0.0, 0.0])
        td_err = 2.0

        uwt.update(gradient, td_err, rho=1.0, beta=1.0)

        # e <- gamma * lambda * (1 - 1) * e = 0 (trace cleared when stopping)
        assert np.isclose(uwt.eligibility[0], 0.0)
        assert np.isclose(uwt.weights[0], 0.2)

    def test_reset_trace(self):
        """Test resetting eligibility trace."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        # Build up some trace
        gradient = np.array([1.0, 1.0, 1.0])
        uwt.update(gradient, td_error=1.0, rho=1.0, beta=0.0)

        assert not np.all(uwt.eligibility == 0.0)

        uwt.reset_trace()

        assert np.all(uwt.eligibility == 0.0)
        # Weights should be preserved
        assert not np.all(uwt.weights == 0.0)

    def test_reset_full(self):
        """Test full reset (weights and trace)."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        # Build up weights and trace
        gradient = np.array([1.0, 1.0, 1.0])
        uwt.update(gradient, td_error=1.0, rho=1.0, beta=0.0)

        uwt.reset()

        assert np.all(uwt.weights == 0.0)
        assert np.all(uwt.eligibility == 0.0)


class TestUpdateWeightsAndTraces:
    """Tests for functional update_weights_and_traces."""

    def test_basic_update(self):
        """Test basic functional update."""
        weights = np.zeros(3, dtype=np.float64)
        eligibility = np.zeros(3, dtype=np.float64)
        gradient = np.array([1.0, 0.0, 0.0])

        update_weights_and_traces(
            weights=weights,
            eligibility=eligibility,
            gradient=gradient,
            alpha=0.1,
            td_error=2.0,
            rho=1.0,
            gamma=0.99,
            lambda_=0.0,
            beta=0.0,
        )

        assert np.isclose(weights[0], 0.2)

    def test_in_place_modification(self):
        """Test that arrays are modified in place."""
        weights = np.zeros(3, dtype=np.float64)
        eligibility = np.zeros(3, dtype=np.float64)
        weights_id = id(weights)
        eligibility_id = id(eligibility)

        gradient = np.array([1.0, 0.0, 0.0])

        ret_weights, ret_eligibility = update_weights_and_traces(
            weights=weights,
            eligibility=eligibility,
            gradient=gradient,
            alpha=0.1,
            td_error=2.0,
            rho=1.0,
            gamma=0.99,
            lambda_=0.5,
            beta=0.0,
        )

        # Should return the same arrays
        assert id(ret_weights) == weights_id
        assert id(ret_eligibility) == eligibility_id

    def test_matches_uwt_class(self):
        """Test that functional version matches UWT class behavior."""
        n_features = 5
        alpha = 0.1
        lambda_ = 0.5
        gamma = 0.99
        gradient = np.random.randn(n_features)
        td_err = 1.5
        rho = 0.8
        beta = 0.2

        # Using UWT class
        uwt = UWT(n_features, alpha, lambda_, gamma)
        uwt.update(gradient, td_err, rho, beta)
        class_weights = uwt.weights.copy()
        class_eligibility = uwt.eligibility.copy()

        # Using functional version
        func_weights = np.zeros(n_features, dtype=np.float64)
        func_eligibility = np.zeros(n_features, dtype=np.float64)
        update_weights_and_traces(
            func_weights, func_eligibility, gradient,
            alpha, td_err, rho, gamma, lambda_, beta
        )

        assert np.allclose(class_weights, func_weights)
        assert np.allclose(class_eligibility, func_eligibility)


class TestTDLearner:
    """Tests for TDLearner class."""

    def test_initialization(self):
        """Test TDLearner initialization."""
        learner = TDLearner(n_features=10, alpha=0.1, lambda_=0.5, gamma=0.99)

        assert learner.n_features == 10
        assert learner.alpha == 0.1
        assert learner.lambda_ == 0.5
        assert learner.gamma == 0.99
        assert learner.weights.shape == (10,)
        assert learner.eligibility.shape == (10,)

    def test_value_function(self):
        """Test value function computation."""
        learner = TDLearner(n_features=5)
        learner.weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        # One-hot feature for state 2
        features = np.zeros(5)
        features[2] = 1.0

        assert learner.value(features) == 3.0

    def test_update_non_terminal(self):
        """Test TD update for non-terminal transition."""
        learner = TDLearner(n_features=3, alpha=0.1, lambda_=0.0, gamma=0.99)

        features = np.array([1.0, 0.0, 0.0])
        next_features = np.array([0.0, 1.0, 0.0])
        reward = 1.0

        delta = learner.update(features, reward, next_features, terminal=False)

        # v = 0, v' = 0, r = 1
        # delta = r + gamma*v' - v = 1 + 0.99*0 - 0 = 1
        assert np.isclose(delta, 1.0)
        assert np.isclose(learner.weights[0], 0.1)

    def test_update_terminal(self):
        """Test TD update for terminal transition."""
        learner = TDLearner(n_features=3, alpha=0.1, lambda_=0.0, gamma=0.99)

        features = np.array([1.0, 0.0, 0.0])
        next_features = np.array([0.0, 1.0, 0.0])
        reward = 10.0

        delta = learner.update(features, reward, next_features, terminal=True)

        # At terminal: beta = 1, so delta = r + 1*z + gamma*(1-1)*v' - v = r - v
        # delta = 10 - 0 = 10
        assert np.isclose(delta, 10.0)

    def test_learning_sequence(self):
        """Test learning over multiple steps."""
        learner = TDLearner(n_features=3, alpha=0.1, lambda_=0.0, gamma=0.9)

        # State 0 -> State 1 -> State 2 (terminal with reward 10)
        features = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]

        # Train multiple times
        for _ in range(100):
            learner.reset_trace()
            learner.update(features[0], 0.0, features[1], terminal=False)
            learner.update(features[1], 0.0, features[2], terminal=False)
            learner.update(features[2], 10.0, np.zeros(3), terminal=True)

        # Values should converge towards: v(2) = 10, v(1) = 0.9*10 = 9, v(0) = 0.9*9 = 8.1
        assert learner.value(features[2]) > 8  # Should be close to 10
        assert learner.value(features[1]) > 7  # Should be close to 9
        assert learner.value(features[0]) > 6  # Should be close to 8.1

    def test_reset_trace(self):
        """Test trace reset."""
        learner = TDLearner(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        features = np.array([1.0, 0.0, 0.0])
        learner.update(features, 1.0, features, terminal=False)

        learner.reset_trace()

        assert np.all(learner.eligibility == 0.0)


class TestActorCriticLearner:
    """Tests for ActorCriticLearner class."""

    def test_initialization(self):
        """Test ActorCriticLearner initialization."""
        learner = ActorCriticLearner(
            n_states=5,
            n_actions=4,
            alpha_critic=0.1,
            alpha_actor=0.05,
            lambda_critic=0.5,
            lambda_actor=0.3,
            gamma=0.99,
        )

        assert learner.n_states == 5
        assert learner.n_actions == 4
        assert learner.critic_weights.shape == (5,)
        assert learner.actor_weights.shape == (20,)  # 5 states * 4 actions

    def test_value_function(self):
        """Test critic value computation."""
        learner = ActorCriticLearner(n_states=3, n_actions=2)
        learner.critic_weights = np.array([1.0, 2.0, 3.0])

        features = np.zeros(3)
        features[1] = 1.0

        assert learner.value(features) == 2.0

    def test_action_probabilities_uniform(self):
        """Test action probabilities with zero weights (uniform)."""
        learner = ActorCriticLearner(n_states=3, n_actions=4)

        probs = learner.action_probabilities(state=0)

        assert probs.shape == (4,)
        assert np.allclose(probs, [0.25, 0.25, 0.25, 0.25])

    def test_action_probabilities_softmax(self):
        """Test softmax action probabilities with non-zero weights."""
        learner = ActorCriticLearner(n_states=2, n_actions=3)

        # Set preferences for state 0: [1, 2, 0]
        learner.actor_weights[0] = 1.0  # action 0
        learner.actor_weights[1] = 2.0  # action 1
        learner.actor_weights[2] = 0.0  # action 2

        probs = learner.action_probabilities(state=0)

        # softmax([1, 2, 0]) = exp([1,2,0]) / sum(exp([1,2,0]))
        exp_prefs = np.exp([1.0, 2.0, 0.0])
        expected = exp_prefs / np.sum(exp_prefs)

        assert np.allclose(probs, expected)

    def test_policy_gradient(self):
        """Test policy gradient computation."""
        learner = ActorCriticLearner(n_states=2, n_actions=3)

        grad = learner.policy_gradient(state=0, action=1)

        # For uniform policy, probs = [1/3, 1/3, 1/3]
        # grad[a=1] = 1 - 1/3 = 2/3
        # grad[a!=1] = -1/3
        assert grad.shape == (6,)  # 2 states * 3 actions
        assert np.isclose(grad[0], -1/3)  # state 0, action 0
        assert np.isclose(grad[1], 2/3)   # state 0, action 1
        assert np.isclose(grad[2], -1/3)  # state 0, action 2
        # Other state should be zero
        assert np.all(grad[3:] == 0.0)

    def test_sample_action(self):
        """Test action sampling from policy."""
        learner = ActorCriticLearner(n_states=2, n_actions=4)
        rng = np.random.default_rng(42)

        # Sample many actions
        actions = [learner.sample_action(0, rng) for _ in range(100)]

        # With uniform policy, all actions should appear
        unique_actions = set(actions)
        assert len(unique_actions) > 1

    def test_update(self):
        """Test actor-critic update."""
        learner = ActorCriticLearner(
            n_states=3,
            n_actions=4,
            alpha_critic=0.1,
            alpha_actor=0.05,
        )

        features = np.zeros(3)
        features[0] = 1.0
        next_features = np.zeros(3)
        next_features[1] = 1.0

        delta = learner.update(
            state=0,
            action=1,
            features=features,
            reward=1.0,
            next_features=next_features,
            terminal=False,
        )

        # Should have updated both critic and actor
        assert not np.all(learner.critic_weights == 0.0)
        assert not np.all(learner.actor_weights == 0.0)

    def test_reset_traces(self):
        """Test trace reset."""
        learner = ActorCriticLearner(
            n_states=3,
            n_actions=4,
            lambda_critic=0.5,
            lambda_actor=0.5,
        )

        features = np.zeros(3)
        features[0] = 1.0

        learner.update(0, 1, features, 1.0, features, terminal=False)

        learner.reset_traces()

        assert np.all(learner.critic_trace == 0.0)
        assert np.all(learner.actor_trace == 0.0)


class TestMainTaskLearner:
    """Tests for MainTaskLearner class."""

    def test_initialization(self):
        """Test MainTaskLearner initialization."""
        learner = MainTaskLearner(
            n_states=10,
            n_actions=4,
            alpha_value=0.1,
            alpha_policy=0.05,
        )

        assert learner.n_states == 10
        assert learner.n_actions == 4
        assert learner.value_weights.shape == (10,)
        assert learner.policy_weights.shape == (40,)  # 10 * 4

    def test_get_value(self):
        """Test value function computation."""
        learner = MainTaskLearner(n_states=5, n_actions=2)
        learner.value_weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        features = np.zeros(5)
        features[3] = 1.0

        assert learner.get_value(features) == 4.0

    def test_get_action_probabilities(self):
        """Test action probability computation."""
        learner = MainTaskLearner(n_states=2, n_actions=3)

        probs = learner.get_action_probabilities(0)

        assert probs.shape == (3,)
        assert np.isclose(np.sum(probs), 1.0)

    def test_learn_step_non_terminal(self):
        """Test learning step for non-terminal transition."""
        learner = MainTaskLearner(
            n_states=3,
            n_actions=2,
            alpha_value=0.1,
            alpha_policy=0.05,
        )

        features = np.zeros(3)
        features[0] = 1.0
        next_features = np.zeros(3)
        next_features[1] = 1.0

        delta = learner.learn_step(
            state=0,
            action=0,
            reward=1.0,
            features=features,
            next_features=next_features,
            terminal=False,
        )

        # Main task has beta = 0 for non-terminal
        # delta = r + gamma*v' - v = 1 + 0 - 0 = 1
        assert np.isclose(delta, 1.0)
        assert not np.all(learner.value_weights == 0.0)

    def test_learn_step_terminal(self):
        """Test learning step at terminal state."""
        learner = MainTaskLearner(
            n_states=3,
            n_actions=2,
            alpha_value=0.1,
        )

        features = np.zeros(3)
        features[0] = 1.0

        delta = learner.learn_step(
            state=0,
            action=0,
            reward=10.0,
            features=features,
            next_features=np.zeros(3),
            terminal=True,
        )

        # At terminal: beta = 1, next_value = 0
        # delta = r + z - v = 10 + 0 - 0 = 10
        assert np.isclose(delta, 10.0)

    def test_reset_traces(self):
        """Test trace reset."""
        learner = MainTaskLearner(
            n_states=3,
            n_actions=2,
            lambda_value=0.5,
            lambda_policy=0.5,
        )

        features = np.zeros(3)
        features[0] = 1.0

        learner.learn_step(0, 0, 1.0, features, features, terminal=False)

        learner.reset_traces()

        assert np.all(learner.value_trace == 0.0)
        assert np.all(learner.policy_trace == 0.0)

    def test_main_task_beta_zero(self):
        """Test that main task uses beta=0 for non-terminal states."""
        learner = MainTaskLearner(
            n_states=3,
            n_actions=2,
            alpha_value=0.1,
            lambda_value=0.5,  # Non-zero lambda to check trace behavior
        )

        features = np.zeros(3)
        features[0] = 1.0

        # Non-terminal step
        learner.learn_step(0, 0, 1.0, features, features, terminal=False)

        # With beta=0 and lambda=0.5, trace should decay by gamma*lambda*(1-0) = gamma*lambda
        expected_trace_decay = learner.gamma * learner.lambda_value
        # Trace was set to features, then decayed
        assert np.isclose(learner.value_trace[0], expected_trace_decay)


class TestTDErrorEdgeCases:
    """Edge case tests for TD error computations."""

    def test_large_values(self):
        """Test TD error with large values."""
        delta = td_error(
            cumulant=1000.0,
            stopping_value=5000.0,
            current_value=100000.0,
            next_value=200000.0,
            beta=0.5,
            gamma=0.99,
        )

        # Should compute without overflow
        assert np.isfinite(delta)

    def test_small_values(self):
        """Test TD error with very small values."""
        delta = td_error(
            cumulant=1e-10,
            stopping_value=1e-10,
            current_value=1e-10,
            next_value=1e-10,
            beta=0.5,
            gamma=0.99,
        )

        assert np.isfinite(delta)
        assert np.isclose(delta, 0.0, atol=1e-8)

    def test_negative_values(self):
        """Test TD error with all negative values."""
        delta = td_error(
            cumulant=-1.0,
            stopping_value=-5.0,
            current_value=-10.0,
            next_value=-20.0,
            beta=0.3,
            gamma=0.99,
        )

        assert np.isfinite(delta)


class TestUWTEdgeCases:
    """Edge case tests for UWT."""

    def test_zero_td_error(self):
        """Test UWT with zero TD error (no learning)."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        gradient = np.array([1.0, 1.0, 1.0])
        uwt.update(gradient, td_error=0.0, rho=1.0, beta=0.0)

        # Weights should remain zero
        assert np.all(uwt.weights == 0.0)
        # But trace should still be updated
        assert not np.all(uwt.eligibility == 0.0)

    def test_zero_importance_ratio(self):
        """Test UWT with zero importance ratio."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.5, gamma=0.99)

        gradient = np.array([1.0, 1.0, 1.0])
        uwt.update(gradient, td_error=5.0, rho=0.0, beta=0.0)

        # e <- 0 * (e + grad) = 0
        # w <- w + alpha * delta * 0 = w
        assert np.all(uwt.weights == 0.0)
        assert np.all(uwt.eligibility == 0.0)

    def test_large_importance_ratio(self):
        """Test UWT with large importance ratio (off-policy correction)."""
        uwt = UWT(n_features=3, alpha=0.1, lambda_=0.0, gamma=0.99)

        gradient = np.array([1.0, 0.0, 0.0])
        uwt.update(gradient, td_error=1.0, rho=10.0, beta=0.0)

        # e <- 10 * (0 + 1) = 10
        # w <- 0 + 0.1 * 1.0 * 10 = 1.0
        assert np.isclose(uwt.weights[0], 1.0)


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_td_error_with_uwt_convergence(self):
        """Test that TD error drives UWT to correct values."""
        n_features = 5
        uwt = UWT(n_features, alpha=0.1, lambda_=0.0, gamma=0.9)

        # Train to predict value of a terminal state
        # At terminal state with reward r, the correct value is r
        target_value = 10.0
        features = np.zeros(n_features)
        features[0] = 1.0

        for _ in range(100):
            current_value = np.dot(uwt.weights, features)
            # Terminal transition: beta = 1, next_value = 0
            delta = td_error(
                cumulant=target_value,
                stopping_value=0.0,
                current_value=current_value,
                next_value=0.0,
                beta=1.0,  # Terminal
                gamma=0.9,
            )
            uwt.update(features, delta, rho=1.0, beta=1.0)

        # Should converge close to target
        learned_value = np.dot(uwt.weights, features)
        assert np.isclose(learned_value, target_value, rtol=0.1)

    def test_actor_critic_policy_improvement(self):
        """Test that actor-critic improves policy over time."""
        n_states = 2
        n_actions = 2
        learner = ActorCriticLearner(
            n_states=n_states,
            n_actions=n_actions,
            alpha_critic=0.1,
            alpha_actor=0.05,
        )

        # Action 1 always gives reward 1, action 0 gives reward 0
        state = 0
        features = np.zeros(n_states)
        features[state] = 1.0

        for _ in range(200):
            learner.reset_traces()
            # Take action 1, get reward 1
            learner.update(state, action=1, features=features, reward=1.0,
                          next_features=features, terminal=True)
            # Take action 0, get reward 0
            learner.update(state, action=0, features=features, reward=0.0,
                          next_features=features, terminal=True)

        # Policy should favor action 1
        probs = learner.action_probabilities(state)
        assert probs[1] > probs[0], f"Expected action 1 to be preferred, got {probs}"
