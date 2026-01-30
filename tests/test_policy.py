"""
Tests for Policy Classes.

From "Reward-Respecting Subtasks" (Sutton et al. 2023):
    π(a|s, θ) = exp(θ^T ϕ(s,a)) / Σ_b exp(θ^T ϕ(s,b))  (Eq. 11)

From "Between MDPs and semi-MDPs" (Sutton, Precup, Singh 1998):
    - Policy π: S × A → [0,1] maps states to action probabilities
    - Behavior policy μ for off-policy learning

Tests cover:
- Policy abstract base class
- SoftmaxPolicy (Eq. 11 - softmax with linear preferences)
- EpsilonGreedyPolicy
- RandomPolicy (uniform μ for off-policy)
- GreedyPolicy
"""

import pytest
import numpy as np

from fcstomp.core.policy import (
    Policy,
    SoftmaxPolicy,
    EpsilonGreedyPolicy,
    RandomPolicy,
    GreedyPolicy,
)


class TestPolicyAbstract:
    """Tests for Policy abstract base class."""

    def test_policy_is_abstract(self):
        """Test that Policy cannot be instantiated directly."""
        with pytest.raises(TypeError):
            Policy(n_states=10, n_actions=4)

    def test_policy_requires_action_probabilities(self):
        """Test that subclass must implement action_probabilities."""

        class IncompletePolicy(Policy):
            pass

        with pytest.raises(TypeError):
            IncompletePolicy(n_states=10, n_actions=4)


class TestSoftmaxPolicy:
    """Tests for SoftmaxPolicy (Eq. 11 from paper)."""

    def test_creation(self):
        """Test softmax policy creation."""
        policy = SoftmaxPolicy(n_states=10, n_actions=4)

        assert policy.n_states == 10
        assert policy.n_actions == 4
        assert policy.temperature == 1.0
        assert policy.theta.shape == (40,)  # n_states * n_actions
        assert np.all(policy.theta == 0.0)

    def test_creation_with_temperature(self):
        """Test creation with custom temperature."""
        policy = SoftmaxPolicy(n_states=5, n_actions=3, temperature=0.5)

        assert policy.temperature == 0.5

    def test_uniform_probabilities_with_zero_preferences(self):
        """Test that zero preferences give uniform distribution."""
        policy = SoftmaxPolicy(n_states=5, n_actions=4)

        for state in range(5):
            probs = policy.action_probabilities(state)

            assert probs.shape == (4,)
            assert np.isclose(np.sum(probs), 1.0)
            assert np.allclose(probs, 0.25)  # Uniform

    def test_softmax_with_preferences(self):
        """Test softmax computation with non-zero preferences."""
        policy = SoftmaxPolicy(n_states=2, n_actions=3)

        # Set preferences for state 0: [1, 2, 0]
        policy.theta[0] = 1.0
        policy.theta[1] = 2.0
        policy.theta[2] = 0.0

        probs = policy.action_probabilities(state=0)

        # Expected: softmax([1, 2, 0])
        exp_prefs = np.exp([1.0, 2.0, 0.0])
        expected = exp_prefs / np.sum(exp_prefs)

        assert np.allclose(probs, expected)

    def test_get_preferences(self):
        """Test get_preferences returns correct slice."""
        policy = SoftmaxPolicy(n_states=3, n_actions=4)

        # Set preferences for state 1
        policy.theta[4:8] = [0.1, 0.2, 0.3, 0.4]

        prefs = policy.get_preferences(state=1)

        assert np.allclose(prefs, [0.1, 0.2, 0.3, 0.4])

    def test_numerical_stability_large_preferences(self):
        """Test numerical stability with large preference values."""
        policy = SoftmaxPolicy(n_states=2, n_actions=4)

        # Very large preferences
        policy.theta[0:4] = [100, 101, 100, 99]

        probs = policy.action_probabilities(state=0)

        # Should not overflow, should be valid distribution
        assert np.all(np.isfinite(probs))
        assert np.isclose(np.sum(probs), 1.0)
        assert np.all(probs >= 0)
        # Action 1 should have highest probability
        assert probs[1] > probs[0]
        assert probs[1] > probs[2]
        assert probs[1] > probs[3]

    def test_temperature_effect_high(self):
        """Test that high temperature makes distribution more uniform."""
        policy_normal = SoftmaxPolicy(n_states=2, n_actions=4, temperature=1.0)
        policy_high_temp = SoftmaxPolicy(n_states=2, n_actions=4, temperature=10.0)

        # Same preferences
        preferences = [1.0, 2.0, 0.0, 0.5]
        policy_normal.theta[0:4] = preferences
        policy_high_temp.theta[0:4] = preferences

        probs_normal = policy_normal.action_probabilities(0)
        probs_high_temp = policy_high_temp.action_probabilities(0)

        # High temperature should be closer to uniform
        uniform = np.array([0.25, 0.25, 0.25, 0.25])

        dist_normal = np.sum(np.abs(probs_normal - uniform))
        dist_high = np.sum(np.abs(probs_high_temp - uniform))

        assert dist_high < dist_normal

    def test_temperature_effect_low(self):
        """Test that low temperature makes distribution more peaked."""
        policy_normal = SoftmaxPolicy(n_states=2, n_actions=4, temperature=1.0)
        policy_low_temp = SoftmaxPolicy(n_states=2, n_actions=4, temperature=0.1)

        preferences = [1.0, 2.0, 0.0, 0.5]
        policy_normal.theta[0:4] = preferences
        policy_low_temp.theta[0:4] = preferences

        probs_normal = policy_normal.action_probabilities(0)
        probs_low_temp = policy_low_temp.action_probabilities(0)

        # Low temperature should have higher max probability
        assert np.max(probs_low_temp) > np.max(probs_normal)

    def test_log_gradient_computation(self):
        """Test ∇ ln π(a|s, θ) computation."""
        policy = SoftmaxPolicy(n_states=2, n_actions=3)

        grad = policy.log_gradient(state=0, action=1)

        # For uniform policy: probs = [1/3, 1/3, 1/3]
        # grad[state=0, action=1] = 1 - 1/3 = 2/3
        # grad[state=0, action!=1] = -1/3
        assert grad.shape == (6,)  # 2 states * 3 actions

        # State 0 entries
        assert np.isclose(grad[0], -1/3)  # action 0
        assert np.isclose(grad[1], 2/3)   # action 1 (selected)
        assert np.isclose(grad[2], -1/3)  # action 2

        # State 1 entries should be zero
        assert np.all(grad[3:6] == 0.0)

    def test_log_gradient_sums_to_zero(self):
        """Test that log gradient sums to zero for each state."""
        policy = SoftmaxPolicy(n_states=3, n_actions=4)
        policy.theta = np.random.randn(12)

        for state in range(3):
            for action in range(4):
                grad = policy.log_gradient(state, action)

                # Sum of gradient entries for this state should be ~0
                start_idx = state * 4
                state_grad_sum = np.sum(grad[start_idx:start_idx + 4])
                assert np.isclose(state_grad_sum, 0.0, atol=1e-10)

    def test_get_greedy_action(self):
        """Test greedy action selection."""
        policy = SoftmaxPolicy(n_states=2, n_actions=4)

        policy.theta[0:4] = [0.1, 0.5, 0.2, 0.3]

        assert policy.get_greedy_action(0) == 1  # Highest preference

    def test_sample_action(self):
        """Test action sampling from policy."""
        policy = SoftmaxPolicy(n_states=2, n_actions=4)
        rng = np.random.default_rng(42)

        # With uniform policy, should sample all actions
        actions = [policy.sample_action(0, rng=rng) for _ in range(100)]
        unique = set(actions)
        assert len(unique) > 1

    def test_get_probability(self):
        """Test getting probability of specific action."""
        policy = SoftmaxPolicy(n_states=2, n_actions=3)
        policy.theta[0:3] = [1.0, 2.0, 0.0]

        prob_action_1 = policy.get_probability(state=0, action=1)

        # Should equal action_probabilities[1]
        probs = policy.action_probabilities(0)
        assert np.isclose(prob_action_1, probs[1])

    def test_update_with_gradient(self):
        """Test policy update changes preferences."""
        policy = SoftmaxPolicy(n_states=2, n_actions=3)

        initial_theta = policy.theta.copy()

        # Update for state 0, action 1 with positive delta
        policy.update(state=0, action=1, delta=2.0, alpha=0.1)

        # theta should change
        assert not np.allclose(policy.theta, initial_theta)

        # Action 1's preference should increase (grad[1] > 0)
        assert policy.theta[1] > initial_theta[1]

    def test_update_with_eligibility_trace(self):
        """Test policy update with eligibility trace."""
        policy = SoftmaxPolicy(n_states=2, n_actions=3)

        eligibility = np.array([0.5, 0.3, 0.2, 0.0, 0.0, 0.0])

        initial_theta = policy.theta.copy()
        policy.update(state=0, action=1, delta=1.0, alpha=0.1, eligibility=eligibility)

        # theta <- theta + alpha * delta * eligibility
        expected_theta = initial_theta + 0.1 * 1.0 * eligibility
        assert np.allclose(policy.theta, expected_theta)


class TestEpsilonGreedyPolicy:
    """Tests for EpsilonGreedyPolicy."""

    def test_creation(self):
        """Test epsilon-greedy policy creation."""
        policy = EpsilonGreedyPolicy(n_states=10, n_actions=4, epsilon=0.1)

        assert policy.n_states == 10
        assert policy.n_actions == 4
        assert policy.epsilon == 0.1
        assert policy.q_values.shape == (10, 4)

    def test_greedy_with_zero_epsilon(self):
        """Test greedy selection when epsilon=0."""
        policy = EpsilonGreedyPolicy(n_states=5, n_actions=4, epsilon=0.0)

        policy.q_values[0] = [1.0, 3.0, 2.0, 0.0]

        probs = policy.action_probabilities(0)

        # Should be deterministic
        assert probs[1] == 1.0
        assert probs[0] == 0.0
        assert probs[2] == 0.0
        assert probs[3] == 0.0

    def test_exploration_with_epsilon(self):
        """Test exploration probability distribution."""
        policy = EpsilonGreedyPolicy(n_states=5, n_actions=4, epsilon=0.4)

        policy.q_values[0] = [1.0, 3.0, 2.0, 0.0]  # Action 1 is greedy

        probs = policy.action_probabilities(0)

        # epsilon/n_actions for each action
        epsilon_share = 0.4 / 4  # 0.1

        # Non-greedy actions get epsilon/n_actions
        assert np.isclose(probs[0], epsilon_share)
        assert np.isclose(probs[2], epsilon_share)
        assert np.isclose(probs[3], epsilon_share)

        # Greedy action gets 1 - epsilon + epsilon/n_actions
        expected_greedy = 1.0 - 0.4 + 0.1
        assert np.isclose(probs[1], expected_greedy)

    def test_probabilities_sum_to_one(self):
        """Test that probabilities sum to 1."""
        policy = EpsilonGreedyPolicy(n_states=5, n_actions=4, epsilon=0.2)

        policy.q_values[0] = np.random.randn(4)

        probs = policy.action_probabilities(0)
        assert np.isclose(np.sum(probs), 1.0)

    def test_get_greedy_action(self):
        """Test greedy action selection."""
        policy = EpsilonGreedyPolicy(n_states=5, n_actions=4)

        policy.q_values[0] = [1.0, 0.0, 5.0, 2.0]

        assert policy.get_greedy_action(0) == 2

    def test_update_q(self):
        """Test Q-value update."""
        policy = EpsilonGreedyPolicy(n_states=5, n_actions=4)

        policy.update_q(state=2, action=1, value=3.5)

        assert policy.q_values[2, 1] == 3.5


class TestRandomPolicy:
    """Tests for RandomPolicy (uniform behavior policy)."""

    def test_creation(self):
        """Test random policy creation."""
        policy = RandomPolicy(n_states=10, n_actions=4)

        assert policy.n_states == 10
        assert policy.n_actions == 4

    def test_uniform_distribution(self):
        """Test that probabilities are uniform."""
        policy = RandomPolicy(n_states=10, n_actions=4)

        for state in range(10):
            probs = policy.action_probabilities(state)

            assert probs.shape == (4,)
            assert np.allclose(probs, 0.25)

    def test_state_independent(self):
        """Test that probabilities don't depend on state."""
        policy = RandomPolicy(n_states=5, n_actions=3)

        probs_state_0 = policy.action_probabilities(0)
        probs_state_4 = policy.action_probabilities(4)

        assert np.allclose(probs_state_0, probs_state_4)

    def test_sample_action_uniform(self):
        """Test that action sampling is approximately uniform."""
        policy = RandomPolicy(n_states=2, n_actions=4)
        rng = np.random.default_rng(42)

        # Sample many actions
        actions = [policy.sample_action(0, rng=rng) for _ in range(1000)]
        counts = [actions.count(a) for a in range(4)]

        # Each action should appear roughly 250 times
        for count in counts:
            assert 200 < count < 300  # Allowing some variance


class TestGreedyPolicy:
    """Tests for GreedyPolicy."""

    def test_creation(self):
        """Test greedy policy creation."""
        policy = GreedyPolicy(n_states=10, n_actions=4)

        assert policy.n_states == 10
        assert policy.n_actions == 4

    def test_deterministic_distribution(self):
        """Test that distribution is one-hot for greedy action."""
        policy = GreedyPolicy(n_states=5, n_actions=4)

        policy.set_action_values(0, np.array([1.0, 3.0, 2.0, 0.0]))

        probs = policy.action_probabilities(0)

        assert probs[1] == 1.0
        assert probs[0] == 0.0
        assert probs[2] == 0.0
        assert probs[3] == 0.0

    def test_set_action_values(self):
        """Test setting action values."""
        policy = GreedyPolicy(n_states=3, n_actions=4)

        policy.set_action_values(1, np.array([0.5, 0.3, 0.8, 0.2]))

        probs = policy.action_probabilities(1)
        assert probs[2] == 1.0  # Highest value

    def test_get_greedy_action(self):
        """Test greedy action selection."""
        policy = GreedyPolicy(n_states=3, n_actions=4)

        policy.set_action_values(2, np.array([1.0, 4.0, 2.0, 3.0]))

        assert policy.get_greedy_action(2) == 1

    def test_ties_broken_consistently(self):
        """Test that ties are broken consistently (by argmax)."""
        policy = GreedyPolicy(n_states=2, n_actions=4)

        # All equal values
        policy.set_action_values(0, np.array([1.0, 1.0, 1.0, 1.0]))

        # argmax returns first index with max value
        assert policy.get_greedy_action(0) == 0


class TestPolicyIntegration:
    """Integration tests combining multiple policy classes."""

    def test_importance_sampling_ratio(self):
        """Test computing importance sampling ratio ρ = π / μ."""
        # Target policy (softmax)
        target = SoftmaxPolicy(n_states=2, n_actions=4)
        target.theta[0:4] = [0.0, 1.0, 0.0, 0.0]  # Prefer action 1

        # Behavior policy (random)
        behavior = RandomPolicy(n_states=2, n_actions=4)

        target_probs = target.action_probabilities(0)
        behavior_probs = behavior.action_probabilities(0)

        for action in range(4):
            rho = target_probs[action] / behavior_probs[action]
            assert rho > 0  # Always positive

            if action == 1:
                assert rho > 1.0  # Target prefers this action
            else:
                assert rho < 1.0  # Target less likely for other actions

    def test_off_policy_behavior(self):
        """Test off-policy setup with behavior and target policies."""
        n_states = 5
        n_actions = 4

        # Behavior policy (equi-probable random)
        behavior = RandomPolicy(n_states, n_actions)

        # Multiple target policies (options)
        target1 = SoftmaxPolicy(n_states, n_actions)
        target2 = SoftmaxPolicy(n_states, n_actions)

        # Different preferences
        target1.theta[0:4] = [2.0, 0.0, 0.0, 0.0]  # Prefer action 0
        target2.theta[0:4] = [0.0, 0.0, 2.0, 0.0]  # Prefer action 2

        # Sample from behavior
        rng = np.random.default_rng(42)
        state = 0
        action = behavior.sample_action(state, rng=rng)

        # Compute importance ratios
        mu = behavior.get_probability(state, action)
        pi1 = target1.get_probability(state, action)
        pi2 = target2.get_probability(state, action)

        rho1 = pi1 / mu
        rho2 = pi2 / mu

        # Ratios should be different for different targets
        if action in [0, 2]:  # One target prefers 0, other prefers 2
            assert rho1 != rho2

    def test_policy_gradient_for_actor_critic(self):
        """Test policy gradient computation for actor-critic."""
        policy = SoftmaxPolicy(n_states=3, n_actions=4)

        state = 1
        action = 2
        td_error = 1.5
        alpha = 0.1

        initial_theta = policy.theta.copy()

        # Get gradient before update
        grad = policy.log_gradient(state, action)

        # Update: θ ← θ + α * δ * ∇ ln π
        policy.theta += alpha * td_error * grad

        # Verify update occurred
        assert not np.allclose(policy.theta, initial_theta)

        # The selected action's preference should increase
        start_idx = state * 4
        selected_idx = start_idx + action

        # Since td_error > 0 and grad[selected] > 0, theta should increase
        assert policy.theta[selected_idx] > initial_theta[selected_idx]


class TestPolicyMathematicalProperties:
    """Tests for mathematical properties from the papers."""

    def test_probabilities_valid_distribution(self):
        """Test that all policies produce valid probability distributions."""
        policies = [
            SoftmaxPolicy(n_states=5, n_actions=4),
            EpsilonGreedyPolicy(n_states=5, n_actions=4, epsilon=0.1),
            RandomPolicy(n_states=5, n_actions=4),
            GreedyPolicy(n_states=5, n_actions=4),
        ]

        for policy in policies:
            for state in range(5):
                probs = policy.action_probabilities(state)

                # Non-negative
                assert np.all(probs >= 0), f"{type(policy).__name__} has negative prob"

                # Sum to 1
                assert np.isclose(np.sum(probs), 1.0), f"{type(policy).__name__} doesn't sum to 1"

                # Correct shape
                assert probs.shape == (4,), f"{type(policy).__name__} wrong shape"

    def test_softmax_formula_eq11(self):
        """Test softmax formula: π(a|s,θ) = exp(θ^T ϕ(s,a)) / Σ_b exp(θ^T ϕ(s,b))."""
        policy = SoftmaxPolicy(n_states=2, n_actions=3, temperature=1.0)

        # Set preferences
        preferences = np.array([0.5, 1.5, -0.5])
        policy.theta[0:3] = preferences

        probs = policy.action_probabilities(0)

        # Manual softmax computation
        exp_prefs = np.exp(preferences)
        expected = exp_prefs / np.sum(exp_prefs)

        assert np.allclose(probs, expected)

    def test_log_gradient_identity(self):
        """Test ∇ ln π = ϕ(s,a) - E_π[ϕ(s,·)] for one-hot features."""
        policy = SoftmaxPolicy(n_states=2, n_actions=4)
        policy.theta = np.random.randn(8)

        state = 0
        action = 2

        grad = policy.log_gradient(state, action)
        probs = policy.action_probabilities(state)

        # For one-hot features:
        # grad[s,a] = 1 - π(a|s) for selected action
        # grad[s,b] = -π(b|s) for other actions
        start_idx = state * 4

        for a in range(4):
            idx = start_idx + a
            if a == action:
                expected = 1.0 - probs[a]
            else:
                expected = -probs[a]
            assert np.isclose(grad[idx], expected)

    def test_policy_sample_matches_probabilities(self):
        """Test that sampled actions match probability distribution."""
        policy = SoftmaxPolicy(n_states=2, n_actions=4)
        policy.theta[0:4] = [0.0, 1.0, 0.5, -0.5]

        rng = np.random.default_rng(42)
        n_samples = 10000

        # Sample many times
        samples = [policy.sample_action(0, rng=rng) for _ in range(n_samples)]
        counts = np.array([samples.count(a) for a in range(4)])
        empirical_probs = counts / n_samples

        theoretical_probs = policy.action_probabilities(0)

        # Should be close (allowing for sampling variance)
        assert np.allclose(empirical_probs, theoretical_probs, atol=0.03)
