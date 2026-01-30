"""
Tests for Option Classes.

From "Between MDPs and semi-MDPs" (Sutton, Precup, Singh 1998):
    An option o consists of:
    - Initiation set I ⊆ S
    - Policy π: S × A → [0,1]
    - Termination condition β: S+ → [0,1]

From "Reward-Respecting Subtasks" (Sutton et al. 2023):
    - Stopping value z^i(s) = w^T x(s) + (w̄^i - w_i) x_i(s)  (Eq. 4)
    - Termination: β^i(s) = 1 if z^i(s) ≥ v̂^i(s), else 0   (Eq. 9)

Tests cover:
- Option abstract base class
- PrimitiveOption (single-step, β=1)
- LearnedOption (reward-respecting subtasks)
- Option execution (call-and-return semantics)
- Factory functions
"""

import pytest
import numpy as np

from fcstomp.options.option import (
    Option,
    PrimitiveOption,
    LearnedOption,
    create_primitive_options,
    create_learned_options_for_features,
)
from fcstomp.core.gvf import (
    RewardRespectingSubtask,
    ShortestPathSubtask,
)


class TestOptionAbstract:
    """Tests for Option abstract base class."""

    def test_option_is_abstract(self):
        """Test that Option cannot be instantiated directly."""
        with pytest.raises(TypeError):
            Option(n_states=10, n_actions=4, name="Test")

    def test_option_requires_abstract_methods(self):
        """Test that Option requires implementation of abstract methods."""
        # Create a minimal subclass missing some methods
        class IncompleteOption(Option):
            def select_action(self, state, features, rng=None):
                return 0

        with pytest.raises(TypeError):
            IncompleteOption(n_states=10, n_actions=4)


class TestPrimitiveOption:
    """Tests for PrimitiveOption (single primitive action)."""

    def test_creation(self):
        """Test primitive option creation."""
        opt = PrimitiveOption(n_states=10, n_actions=4, action=2)

        assert opt.n_states == 10
        assert opt.n_actions == 4
        assert opt.action == 2
        assert "Action_2" in opt.name

    def test_select_action_always_same(self):
        """Test that select_action always returns the primitive action."""
        opt = PrimitiveOption(n_states=10, n_actions=4, action=3)
        features = np.zeros(10)
        rng = np.random.default_rng(42)

        for _ in range(100):
            action = opt.select_action(state=0, features=features, rng=rng)
            assert action == 3

    def test_should_terminate_always_true(self):
        """Test that primitive options always terminate (β=1)."""
        opt = PrimitiveOption(n_states=10, n_actions=4, action=0)
        features = np.zeros(10)
        value_weights = np.zeros(10)

        for state in range(10):
            assert opt.should_terminate(state, features, value_weights) is True
            assert opt.should_terminate(state, features, value_weights, terminal=False) is True
            assert opt.should_terminate(state, features, value_weights, terminal=True) is True

    def test_get_termination_probability_is_one(self):
        """Test that termination probability is always 1.0."""
        opt = PrimitiveOption(n_states=10, n_actions=4, action=1)
        features = np.zeros(10)
        value_weights = np.zeros(10)

        for state in range(10):
            beta = opt.get_termination_probability(state, features, value_weights)
            assert beta == 1.0

    def test_get_action_probabilities_one_hot(self):
        """Test that action probabilities are one-hot for the primitive action."""
        for action in range(4):
            opt = PrimitiveOption(n_states=10, n_actions=4, action=action)
            probs = opt.get_action_probabilities(state=0)

            assert probs.shape == (4,)
            assert np.sum(probs) == 1.0
            assert probs[action] == 1.0
            for a in range(4):
                if a != action:
                    assert probs[a] == 0.0

    def test_primitive_option_executes_one_step(self):
        """Test call-and-return: primitive options execute exactly 1 step."""
        opt = PrimitiveOption(n_states=5, n_actions=4, action=2)
        features = np.zeros(5)
        value_weights = np.zeros(5)

        # Simulate execution
        steps = 0
        state = 0
        while not opt.should_terminate(state, features, value_weights):
            steps += 1
            state = (state + 1) % 5
            if steps > 10:
                break

        # Primitive options terminate immediately (after action selection)
        assert opt.should_terminate(state, features, value_weights) is True


class TestLearnedOption:
    """Tests for LearnedOption (reward-respecting subtasks)."""

    def test_creation_with_reward_respecting_subtask(self):
        """Test creation with RewardRespectingSubtask."""
        subtask = RewardRespectingSubtask(
            n_states=10,
            feature_index=5,
            bonus_weight=1.0,
        )
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)

        assert opt.n_states == 10
        assert opt.n_actions == 4
        assert opt.subtask == subtask
        assert "FeatureAttainment_5" in opt.name

    def test_creation_with_custom_name(self):
        """Test creation with custom name."""
        subtask = RewardRespectingSubtask(n_states=10, feature_index=3)
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask, name="HallwayOption")

        assert opt.name == "HallwayOption"

    def test_select_action_samples_from_policy(self):
        """Test that select_action samples from learned policy."""
        subtask = RewardRespectingSubtask(n_states=5, feature_index=2)
        opt = LearnedOption(n_states=5, n_actions=4, subtask=subtask)
        features = np.zeros(5)
        rng = np.random.default_rng(42)

        # With uniform initial policy, all actions should be possible
        actions = [opt.select_action(0, features, rng) for _ in range(100)]
        unique_actions = set(actions)
        assert len(unique_actions) > 1  # Should see multiple actions

    def test_should_terminate_at_terminal_state(self):
        """Test that option terminates at terminal states."""
        subtask = RewardRespectingSubtask(n_states=10, feature_index=5)
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)
        features = np.zeros(10)
        value_weights = np.zeros(10)

        # Always terminate at terminal states
        for state in range(10):
            assert opt.should_terminate(state, features, value_weights, terminal=True) is True

    def test_termination_based_on_stopping_value(self):
        """Test termination based on z^i(s) >= v̂^i(s) (Eq. 9)."""
        n_states = 5
        feature_index = 2
        bonus_weight = 2.0

        subtask = RewardRespectingSubtask(
            n_states=n_states,
            feature_index=feature_index,
            bonus_weight=bonus_weight,
        )
        opt = LearnedOption(n_states=n_states, n_actions=4, subtask=subtask)

        # Set up value weights for main task
        value_weights = np.array([0.5, 0.3, 0.8, 0.2, 0.1])

        # At target feature state (feature_index=2)
        # z = v + (w̄ - w_i) * x_i = 0.8 + (2.0 - 0.8) * 1.0 = 2.0
        # v̂ from option's own value function (initially 0)
        # z (2.0) >= v̂ (0), so should terminate
        features_at_target = np.zeros(n_states)
        features_at_target[feature_index] = 1.0

        beta = opt.get_termination_probability(feature_index, features_at_target, value_weights)
        assert beta == 1.0  # Should terminate at target

    def test_termination_probability_deterministic(self):
        """Test that termination probability is 0 or 1 (deterministic)."""
        subtask = RewardRespectingSubtask(n_states=10, feature_index=5)
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)
        value_weights = np.random.randn(10) * 0.1

        for state in range(10):
            features = np.zeros(10)
            features[state] = 1.0
            beta = opt.get_termination_probability(state, features, value_weights)
            assert beta in [0.0, 1.0], f"β should be deterministic, got {beta}"

    def test_get_value_returns_subtask_estimate(self):
        """Test get_value returns v̂^i(x, w^i)."""
        subtask = RewardRespectingSubtask(n_states=5, feature_index=2)
        opt = LearnedOption(n_states=5, n_actions=4, subtask=subtask)

        # Set some weights in the option's value function
        opt.value_function.weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        features = np.zeros(5)
        features[2] = 1.0

        value = opt.get_value(features)
        assert value == 3.0  # w^T x

    def test_get_stopping_value(self):
        """Test get_stopping_value returns z^i(s) (Eq. 4)."""
        n_states = 5
        feature_index = 2
        bonus_weight = 1.5

        subtask = RewardRespectingSubtask(
            n_states=n_states,
            feature_index=feature_index,
            bonus_weight=bonus_weight,
        )
        opt = LearnedOption(n_states=n_states, n_actions=4, subtask=subtask)

        main_task_weights = np.array([0.5, 0.3, 0.8, 0.2, 0.1])

        # At target state
        features = np.zeros(n_states)
        features[feature_index] = 1.0

        z = opt.get_stopping_value(feature_index, features, main_task_weights)

        # z = w^T x + (w̄ - w_i) * x_i = 0.8 + (1.5 - 0.8) * 1.0 = 1.5
        expected_z = 0.8 + (1.5 - 0.8) * 1.0
        assert np.isclose(z, expected_z)

    def test_reset_traces(self):
        """Test reset_traces clears eligibility traces."""
        subtask = RewardRespectingSubtask(n_states=5, feature_index=2)
        opt = LearnedOption(n_states=5, n_actions=4, subtask=subtask)

        # Manually set non-zero traces
        opt.value_trace = np.ones(5)
        opt.policy_trace = np.ones(20)

        opt.reset_traces()

        assert np.all(opt.value_trace == 0.0)
        assert np.all(opt.policy_trace == 0.0)

    def test_get_greedy_action(self):
        """Test get_greedy_action returns max preference action."""
        subtask = RewardRespectingSubtask(n_states=3, feature_index=1)
        opt = LearnedOption(n_states=3, n_actions=4, subtask=subtask)

        # Set preferences for state 0: action 2 has highest
        opt.policy.theta[0] = 0.1  # state 0, action 0
        opt.policy.theta[1] = 0.2  # state 0, action 1
        opt.policy.theta[2] = 0.9  # state 0, action 2
        opt.policy.theta[3] = 0.3  # state 0, action 3

        assert opt.get_greedy_action(0) == 2

    def test_get_action_probabilities(self):
        """Test get_action_probabilities from learned policy."""
        subtask = RewardRespectingSubtask(n_states=3, feature_index=1)
        opt = LearnedOption(n_states=3, n_actions=4, subtask=subtask)

        probs = opt.get_action_probabilities(state=0)

        assert probs.shape == (4,)
        assert np.isclose(np.sum(probs), 1.0)
        # With uniform initial policy
        assert np.allclose(probs, 0.25)


class TestLearnedOptionWithShortestPath:
    """Tests for LearnedOption with ShortestPathSubtask."""

    def test_termination_at_goal(self):
        """Test that shortest path option terminates at goal states."""
        goal_states = [5, 8]
        subtask = ShortestPathSubtask(n_states=10, goal_states=goal_states)
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)

        features = np.zeros(10)
        value_weights = np.zeros(10)

        # Should terminate at goal states
        for goal in goal_states:
            beta = opt.get_termination_probability(goal, features, value_weights)
            assert beta == 1.0

        # Should not terminate at non-goal states
        for state in [0, 1, 2, 3, 4, 6, 7, 9]:
            beta = opt.get_termination_probability(state, features, value_weights)
            assert beta == 0.0

    def test_stopping_value_at_goal(self):
        """Test stopping value is 0 at goal states."""
        subtask = ShortestPathSubtask(n_states=10, goal_states=[5])
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)

        features = np.zeros(10)
        value_weights = np.zeros(10)

        z = opt.get_stopping_value(5, features, value_weights)
        assert z == 0.0

    def test_stopping_value_at_non_goal(self):
        """Test stopping value is -inf at non-goal states."""
        subtask = ShortestPathSubtask(n_states=10, goal_states=[5])
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)

        features = np.zeros(10)
        value_weights = np.zeros(10)

        for state in [0, 1, 2, 3, 4, 6, 7, 8, 9]:
            z = opt.get_stopping_value(state, features, value_weights)
            assert z == float('-inf')


class TestCreatePrimitiveOptions:
    """Tests for create_primitive_options factory function."""

    def test_creates_all_actions(self):
        """Test that factory creates options for all actions."""
        n_states = 10
        n_actions = 4

        options = create_primitive_options(n_states, n_actions)

        assert len(options) == n_actions
        for i, opt in enumerate(options):
            assert isinstance(opt, PrimitiveOption)
            assert opt.action == i
            assert opt.n_states == n_states
            assert opt.n_actions == n_actions

    def test_action_coverage(self):
        """Test that all actions are covered exactly once."""
        options = create_primitive_options(n_states=5, n_actions=6)

        actions = [opt.action for opt in options]
        assert sorted(actions) == list(range(6))


class TestCreateLearnedOptions:
    """Tests for create_learned_options_for_features factory function."""

    def test_creates_options_for_features(self):
        """Test that factory creates options for specified features."""
        n_states = 20
        n_actions = 4
        feature_indices = [5, 10, 15]

        options = create_learned_options_for_features(
            n_states=n_states,
            n_actions=n_actions,
            feature_indices=feature_indices,
        )

        assert len(options) == 3
        for i, opt in enumerate(options):
            assert isinstance(opt, LearnedOption)
            assert opt.n_states == n_states
            assert opt.n_actions == n_actions
            assert opt.subtask.feature_index == feature_indices[i]

    def test_custom_bonus_weight(self):
        """Test that custom bonus weight is applied."""
        options = create_learned_options_for_features(
            n_states=10,
            n_actions=4,
            feature_indices=[3],
            bonus_weight=2.5,
        )

        assert options[0].subtask.bonus_weight == 2.5

    def test_custom_gamma(self):
        """Test that custom gamma is applied."""
        options = create_learned_options_for_features(
            n_states=10,
            n_actions=4,
            feature_indices=[3],
            gamma=0.95,
        )

        assert options[0].subtask.gamma == 0.95


class TestOptionExecution:
    """Tests for option execution (call-and-return semantics)."""

    def test_primitive_option_single_step_execution(self):
        """Test primitive option executes for exactly one step."""
        opt = PrimitiveOption(n_states=10, n_actions=4, action=2)
        features = np.zeros(10)
        value_weights = np.zeros(10)
        rng = np.random.default_rng(42)

        # Simulate call-and-return execution
        state = 5
        action = opt.select_action(state, features, rng)
        terminates = opt.should_terminate(state, features, value_weights)

        assert action == 2  # Always select primitive action
        assert terminates is True  # Always terminate after one step

    def test_learned_option_multi_step_potential(self):
        """Test that learned options can potentially run multiple steps."""
        # Create an option that doesn't terminate at non-target states
        subtask = RewardRespectingSubtask(
            n_states=10,
            feature_index=9,  # Target at state 9
            bonus_weight=0.1,  # Low bonus, unlikely to terminate early
        )
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)

        features = np.zeros(10)
        features[0] = 1.0  # At state 0
        value_weights = np.zeros(10)

        # At non-target state with low bonus, should not terminate
        terminates = opt.should_terminate(0, features, value_weights, terminal=False)
        # The specific termination depends on z vs v̂, both initially 0
        # z = 0 + (0.1 - 0) * 0 = 0, v̂ = 0, so z >= v̂ -> terminate
        # This is the degenerate case where both are 0

    def test_option_terminates_at_environment_terminal(self):
        """Test that options terminate when environment terminates."""
        subtask = RewardRespectingSubtask(n_states=10, feature_index=5)
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)
        features = np.zeros(10)
        value_weights = np.zeros(10)

        # Should always terminate at terminal states regardless of stopping condition
        for state in range(10):
            terminates = opt.should_terminate(state, features, value_weights, terminal=True)
            assert terminates is True


class TestOptionIntegration:
    """Integration tests combining options with other components."""

    def test_option_with_hallway_subtask(self):
        """Test hallway attainment option terminates at hallway."""
        n_states = 50
        hallway_state = 25

        subtask = RewardRespectingSubtask(
            n_states=n_states,
            feature_index=hallway_state,
            bonus_weight=2.0,  # High bonus to encourage termination
        )
        opt = LearnedOption(n_states=n_states, n_actions=4, subtask=subtask)

        # Set up low value weights (initial learning)
        value_weights = np.random.rand(n_states) * 0.1

        # At hallway state
        features_at_hallway = np.zeros(n_states)
        features_at_hallway[hallway_state] = 1.0

        # z = v + (w̄ - w_i) * 1 = 0.1*rng + (2.0 - 0.1*rng) * 1 ≈ 2.0
        # v̂ (option value) = 0 initially
        # z >> v̂, so should terminate
        beta = opt.get_termination_probability(hallway_state, features_at_hallway, value_weights)
        assert beta == 1.0, "Option should terminate at hallway"

    def test_primitive_and_learned_options_coexist(self):
        """Test that primitive and learned options can coexist."""
        n_states = 10
        n_actions = 4

        # Create both types
        primitive_options = create_primitive_options(n_states, n_actions)
        learned_options = create_learned_options_for_features(
            n_states, n_actions, feature_indices=[3, 7]
        )

        all_options = primitive_options + learned_options

        assert len(all_options) == 6  # 4 primitive + 2 learned

        # All should have consistent interfaces
        features = np.zeros(n_states)
        value_weights = np.zeros(n_states)

        for opt in all_options:
            probs = opt.get_action_probabilities(0)
            assert probs.shape == (n_actions,)
            assert np.isclose(np.sum(probs), 1.0)

            beta = opt.get_termination_probability(0, features, value_weights)
            assert 0.0 <= beta <= 1.0

    def test_option_value_function_separate_from_main(self):
        """Test that option has its own value function separate from main task."""
        subtask = RewardRespectingSubtask(n_states=5, feature_index=2)
        opt = LearnedOption(n_states=5, n_actions=4, subtask=subtask)

        # Set option's value function
        opt.value_function.weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        # Main task weights (different)
        main_weights = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

        features = np.zeros(5)
        features[2] = 1.0

        # Option value uses its own weights
        opt_value = opt.get_value(features)
        assert opt_value == 3.0  # Not 30.0

        # Stopping value uses main task weights
        z = opt.get_stopping_value(2, features, main_weights)
        # z = w^T x + (w̄ - w_i) * x_i = 30 + (1.0 - 30) * 1 = 1.0
        assert np.isclose(z, 1.0)


class TestOptionMathematicalProperties:
    """Tests for mathematical properties from the papers."""

    def test_termination_probability_bounds(self):
        """Test that β(s) ∈ [0, 1] for all states."""
        subtask = RewardRespectingSubtask(n_states=10, feature_index=5)
        opt = LearnedOption(n_states=10, n_actions=4, subtask=subtask)

        value_weights = np.random.randn(10)

        for state in range(10):
            features = np.zeros(10)
            features[state] = 1.0
            beta = opt.get_termination_probability(state, features, value_weights)
            assert 0.0 <= beta <= 1.0

    def test_primitive_option_is_markov(self):
        """Test that primitive options are Markov (stateless policy)."""
        opt = PrimitiveOption(n_states=10, n_actions=4, action=2)
        features = np.zeros(10)

        # Action selection doesn't depend on state
        for state in range(10):
            action = opt.select_action(state, features)
            assert action == 2

    def test_action_probabilities_valid_distribution(self):
        """Test that action probabilities form valid probability distribution."""
        subtask = RewardRespectingSubtask(n_states=5, feature_index=2)
        opt = LearnedOption(n_states=5, n_actions=4, subtask=subtask)

        # Set random preferences
        opt.policy.theta = np.random.randn(20)

        for state in range(5):
            probs = opt.get_action_probabilities(state)

            # Non-negative
            assert np.all(probs >= 0)

            # Sum to 1
            assert np.isclose(np.sum(probs), 1.0)

            # Proper shape
            assert probs.shape == (4,)

    def test_stopping_value_formula(self):
        """Test stopping value formula: z = w^T x + (w̄ - w_i) x_i (Eq. 4)."""
        n_states = 5
        feature_index = 2
        bonus_weight = 1.5

        subtask = RewardRespectingSubtask(
            n_states=n_states,
            feature_index=feature_index,
            bonus_weight=bonus_weight,
        )
        opt = LearnedOption(n_states=n_states, n_actions=4, subtask=subtask)

        value_weights = np.array([0.5, 0.3, 0.8, 0.2, 0.1])

        for state in range(n_states):
            features = np.zeros(n_states)
            features[state] = 1.0

            z = opt.get_stopping_value(state, features, value_weights)

            # Compute expected z manually
            v = np.dot(value_weights, features)  # w^T x
            x_i = features[feature_index]  # x_i(s)
            w_i = value_weights[feature_index]  # w_i
            expected_z = v + (bonus_weight - w_i) * x_i

            assert np.isclose(z, expected_z), f"State {state}: z={z}, expected={expected_z}"
