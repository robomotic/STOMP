"""
Expectation Models

Linear expectation models for planning with options.

From Section 4:
    r̂(x, o) = w^o_r^T x  (reward model)
    n̂(x, o) = W^o x      (transition model - expectation model)

The expectation model predicts:
    n̂(x(s), o) ≈ E_o[γ^K x(S_{t+K}) | S_t = s]

This is sufficient for planning when the value function is linear in features.
"""

from typing import Dict, List, Optional
import numpy as np

from fcstomp.options.option import Option


class ExpectationModel:
    """
    Linear expectation model for an option.

    Predicts:
    - Expected cumulative discounted reward
    - Expected (discounted) next state features
    """

    def __init__(self, n_features: int, name: str = "Model"):
        """
        Initialize model.

        Args:
            n_features: Feature dimension d
            name: Model name
        """
        self.n_features = n_features
        self.name = name

        # Reward model: r̂(x, o) = w_r^T x
        self.reward_weights = np.zeros(n_features, dtype=np.float64)

        # Transition model: n̂(x, o) = W x
        # W is d×d matrix, each row w_j predicts expected value of feature j
        self.transition_weights = np.zeros(
            (n_features, n_features), dtype=np.float64
        )

    def predict_reward(self, features: np.ndarray) -> float:
        """
        Predict expected cumulative discounted reward.

        r̂(x, o) = w_r^T x

        Args:
            features: State feature vector x(s)

        Returns:
            Predicted reward r(s, o)
        """
        return float(np.dot(self.reward_weights, features))

    def predict_next_features(self, features: np.ndarray) -> np.ndarray:
        """
        Predict expected discounted next features.

        n̂(x, o) = W x

        This approximates:
            Σ_{s'} p(s'|s, o) x(s')

        where p includes the discount factor.

        Args:
            features: Current state features x(s)

        Returns:
            Expected next features (discounted)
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

    def reset(self):
        """Reset model weights to zero."""
        self.reward_weights.fill(0.0)
        self.transition_weights.fill(0.0)

    def copy(self) -> 'ExpectationModel':
        """Create a copy of the model."""
        new_model = ExpectationModel(self.n_features, self.name)
        np.copyto(new_model.reward_weights, self.reward_weights)
        np.copyto(new_model.transition_weights, self.transition_weights)
        return new_model


class IdealActionModel(ExpectationModel):
    """
    Ideal (exact) model for primitive actions.

    Computes exact expected reward and transitions based on
    known environment dynamics.
    """

    def __init__(
        self,
        n_features: int,
        action: int,
        env,
        gamma: float = 0.99,
    ):
        """
        Initialize ideal action model.

        Args:
            n_features: Feature dimension
            action: Action index
            env: Environment with known dynamics
            gamma: Discount factor
        """
        super().__init__(n_features, name=f"IdealAction_{action}")
        self.action = action
        self.gamma = gamma

        # Precompute model from environment dynamics
        self._compute_from_env(env)

    def _compute_from_env(self, env):
        """Compute exact model from environment."""
        for state in range(env.n_states):
            # Get state features
            features = env.get_feature_vector(state)

            # Compute expected reward and next features
            expected_reward = 0.0
            expected_next_features = np.zeros(self.n_features)

            pos = env.state_to_pos[state]

            if env.stochastic:
                # Stochastic: average over possible outcomes
                for actual_action in range(env.n_actions):
                    if actual_action == self.action:
                        prob = env.success_prob
                    else:
                        prob = (1 - env.success_prob) / 3

                    next_pos = env._get_next_pos(pos, actual_action)
                    next_state = env.pos_to_state[next_pos]
                    reward = env._get_reward(next_pos)

                    expected_reward += prob * reward

                    if next_pos != env.goal_pos:  # Non-terminal
                        next_features = env.get_feature_vector(next_state)
                        expected_next_features += prob * self.gamma * next_features
            else:
                # Deterministic
                next_pos = env._get_next_pos(pos, self.action)
                next_state = env.pos_to_state[next_pos]
                reward = env._get_reward(next_pos)

                expected_reward = reward

                if next_pos != env.goal_pos:
                    next_features = env.get_feature_vector(next_state)
                    expected_next_features = self.gamma * next_features

            # Store in model (linear model, so weights map features to predictions)
            # For tabular (one-hot): w[state] = prediction for that state
            self.reward_weights[state] = expected_reward
            self.transition_weights[:, state] = expected_next_features


def create_models_for_options(
    options: List[Option],
    n_features: int,
) -> Dict[str, ExpectationModel]:
    """
    Create expectation models for a list of options.

    Args:
        options: List of options
        n_features: Feature dimension

    Returns:
        Dictionary mapping option names to models
    """
    models = {}
    for option in options:
        models[option.name] = ExpectationModel(n_features, option.name)
    return models


def create_ideal_action_models(
    env,
    gamma: float = 0.99,
) -> Dict[str, ExpectationModel]:
    """
    Create ideal (exact) models for primitive actions.

    Args:
        env: Environment with known dynamics
        gamma: Discount factor

    Returns:
        Dictionary mapping action names to ideal models
    """
    models = {}
    for action in range(env.n_actions):
        name = f"Action_{action}"
        models[name] = IdealActionModel(
            n_features=env.n_states,
            action=action,
            env=env,
            gamma=gamma,
        )
    return models


class IdealOptionModel(ExpectationModel):
    """
    Ideal (exact) model for an option that terminates at a target state.

    This computes the exact expected reward and transitions for an option
    that navigates optimally to a target state (like hallway attainment).

    The model uses value iteration to compute:
    - Expected cumulative discounted reward from each state TO the target
    - Expected (discounted) features upon option termination

    IMPORTANT: This model only makes sense for states that should navigate
    TO the target. States past the target (e.g., in the goal room) should
    have the option be not applicable or have zero model values.

    For shortest-path (reward_respecting=False):
    - First compute the shortest-path POLICY (minimize steps with -1 cumulant)
    - Then compute the ACTUAL environment rewards that policy would accumulate
    - This models an agent that takes the shortest path but experiences real rewards
    """

    def __init__(
        self,
        n_features: int,
        target_state: int,
        env,
        gamma: float = 0.99,
        reward_respecting: bool = True,
        name: str = "IdealOption",
        initiation_set: Optional[set] = None,
    ):
        """
        Initialize ideal option model.

        Args:
            n_features: Feature dimension
            target_state: State where option terminates
            env: Environment with known dynamics
            gamma: Discount factor
            reward_respecting: If True, optimize for environment rewards.
                              If False, optimize for shortest path (min steps)
                              but report actual environment rewards.
            name: Model name
            initiation_set: Set of states where the option can be initiated.
                           If None, computes based on reachability to target.
        """
        super().__init__(n_features, name=name)
        self.target_state = target_state
        self.gamma = gamma
        self.reward_respecting = reward_respecting
        self.initiation_set = initiation_set

        # Compute model from environment dynamics
        self._compute_from_env(env)

    def _compute_from_env(self, env):
        """
        Compute exact option model using value iteration.

        For reward-respecting (reward_respecting=True):
        - Optimize policy to maximize cumulative environment rewards to target
        - Report those rewards as the option's reward model

        For shortest-path (reward_respecting=False):
        - First compute shortest-path policy (minimize steps)
        - Then compute actual environment rewards that policy would accumulate
        - This captures the cost of going through negative reward regions
        """
        n_states = env.n_states
        n_actions = env.n_actions

        # If no initiation set provided, compute it based on which states
        # can reach the target without going through the goal
        if self.initiation_set is None:
            self.initiation_set = self._compute_initiation_set(env)

        # Small epsilon to break ties in favor of shorter paths
        epsilon = 1e-6

        if not self.reward_respecting:
            # SHORTEST-PATH: Two-phase computation
            # Phase 1: Compute shortest-path policy using -1 step cost
            # Phase 2: Compute actual rewards under that policy
            self._compute_shortest_path_model(env, n_states, n_actions, epsilon)
        else:
            # REWARD-RESPECTING: Single-phase, optimize for actual rewards
            self._compute_reward_respecting_model(env, n_states, n_actions, epsilon)

    def _compute_shortest_path_model(self, env, n_states, n_actions, epsilon):
        """
        Compute shortest-path option model.

        Phase 1: Find the policy that minimizes steps to target (using -1 cumulant)
        Phase 2: Compute actual environment rewards under that policy
        """
        # Phase 1: Value iteration with -1 step cost to find shortest-path policy
        sp_values = np.full(n_states, float('-inf'))
        sp_values[self.target_state] = 0.0
        for state in self.initiation_set:
            if state != self.target_state:
                sp_values[state] = 0.0

        # Store the optimal policy (best action for each state)
        policy = np.zeros(n_states, dtype=int)

        for iteration in range(1000):
            old_values = sp_values.copy()

            for state in range(n_states):
                if state == self.target_state or state not in self.initiation_set:
                    continue

                pos = env.state_to_pos[state]
                best_value = float('-inf')
                best_action = 0

                for action in range(n_actions):
                    if env.stochastic:
                        expected_val = 0.0
                        for actual_action in range(n_actions):
                            prob = env.success_prob if actual_action == action else (1 - env.success_prob) / 3
                            next_pos = env._get_next_pos(pos, actual_action)
                            next_state = env.pos_to_state[next_pos]
                            step_cost = -1.0
                            if next_state == self.target_state:
                                expected_val += prob * (step_cost + epsilon)
                            elif next_state in self.initiation_set:
                                expected_val += prob * (step_cost + self.gamma * sp_values[next_state])
                            else:
                                expected_val += prob * float('-inf')
                    else:
                        next_pos = env._get_next_pos(pos, action)
                        next_state = env.pos_to_state[next_pos]
                        step_cost = -1.0
                        if next_state == self.target_state:
                            expected_val = step_cost + epsilon
                        elif next_state in self.initiation_set:
                            expected_val = step_cost + self.gamma * sp_values[next_state]
                        else:
                            expected_val = float('-inf')

                    if expected_val > best_value:
                        best_value = expected_val
                        best_action = action

                if best_value > float('-inf'):
                    sp_values[state] = best_value
                    policy[state] = best_action

            valid_states = [s for s in self.initiation_set if sp_values[s] > float('-inf')]
            if valid_states:
                delta = max(abs(sp_values[s] - old_values[s]) for s in valid_states)
                if delta < 1e-8:
                    break

        # Phase 2: Compute actual environment rewards under the shortest-path policy
        expected_rewards = np.zeros(n_states)
        expected_features = np.zeros((n_states, n_states))
        expected_features[self.target_state, self.target_state] = 1.0

        # Iterate to compute rewards and features under the fixed policy
        for iteration in range(1000):
            old_rewards = expected_rewards.copy()

            for state in range(n_states):
                if state == self.target_state or state not in self.initiation_set:
                    continue

                pos = env.state_to_pos[state]
                action = policy[state]

                if env.stochastic:
                    exp_reward = 0.0
                    exp_feat = np.zeros(n_states)
                    for actual_action in range(n_actions):
                        prob = env.success_prob if actual_action == action else (1 - env.success_prob) / 3
                        next_pos = env._get_next_pos(pos, actual_action)
                        next_state = env.pos_to_state[next_pos]
                        # Use ACTUAL environment reward
                        reward = env._get_reward(next_pos)
                        if next_state == self.target_state:
                            exp_reward += prob * reward
                            exp_feat += prob * self.gamma * env.get_feature_vector(next_state)
                        elif next_state in self.initiation_set:
                            exp_reward += prob * (reward + self.gamma * expected_rewards[next_state])
                            exp_feat += prob * self.gamma * expected_features[next_state]
                else:
                    next_pos = env._get_next_pos(pos, action)
                    next_state = env.pos_to_state[next_pos]
                    # Use ACTUAL environment reward
                    reward = env._get_reward(next_pos)
                    if next_state == self.target_state:
                        exp_reward = reward
                        exp_feat = self.gamma * env.get_feature_vector(next_state)
                    elif next_state in self.initiation_set:
                        exp_reward = reward + self.gamma * expected_rewards[next_state]
                        exp_feat = self.gamma * expected_features[next_state].copy()
                    else:
                        exp_reward = 0.0
                        exp_feat = np.zeros(n_states)

                expected_rewards[state] = exp_reward
                expected_features[state] = exp_feat

            valid_states = [s for s in self.initiation_set if s != self.target_state]
            if valid_states:
                delta = max(abs(expected_rewards[s] - old_rewards[s]) for s in valid_states)
                if delta < 1e-8:
                    break

        # Store in model weights
        self.reward_weights = expected_rewards.copy()
        self.transition_weights = expected_features.T

    def _compute_reward_respecting_model(self, env, n_states, n_actions, epsilon):
        """
        Compute reward-respecting option model.

        Single phase: optimize for actual environment rewards.
        """
        values = np.full(n_states, float('-inf'))
        values[self.target_state] = 0.0
        for state in self.initiation_set:
            if state != self.target_state:
                values[state] = 0.0

        expected_rewards = np.zeros(n_states)
        expected_features = np.zeros((n_states, n_states))
        expected_features[self.target_state, self.target_state] = 1.0

        for iteration in range(1000):
            old_values = values.copy()

            for state in range(n_states):
                if state == self.target_state or state not in self.initiation_set:
                    continue

                pos = env.state_to_pos[state]
                best_value = float('-inf')
                best_reward = 0.0
                best_features = np.zeros(n_states)

                for action in range(n_actions):
                    if env.stochastic:
                        expected_val = 0.0
                        exp_reward = 0.0
                        exp_feat = np.zeros(n_states)

                        for actual_action in range(n_actions):
                            prob = env.success_prob if actual_action == action else (1 - env.success_prob) / 3
                            next_pos = env._get_next_pos(pos, actual_action)
                            next_state = env.pos_to_state[next_pos]
                            reward = env._get_reward(next_pos)

                            if next_state == self.target_state:
                                expected_val += prob * (reward + epsilon)
                                exp_reward += prob * reward
                                exp_feat += prob * self.gamma * env.get_feature_vector(next_state)
                            elif next_state in self.initiation_set:
                                expected_val += prob * (reward + self.gamma * values[next_state])
                                exp_reward += prob * (reward + self.gamma * expected_rewards[next_state])
                                exp_feat += prob * self.gamma * expected_features[next_state].copy()
                            else:
                                expected_val += prob * float('-inf')
                    else:
                        next_pos = env._get_next_pos(pos, action)
                        next_state = env.pos_to_state[next_pos]
                        reward = env._get_reward(next_pos)

                        if next_state == self.target_state:
                            expected_val = reward + epsilon
                            exp_reward = reward
                            exp_feat = self.gamma * env.get_feature_vector(next_state)
                        elif next_state in self.initiation_set:
                            expected_val = reward + self.gamma * values[next_state]
                            exp_reward = reward + self.gamma * expected_rewards[next_state]
                            exp_feat = self.gamma * expected_features[next_state].copy()
                        else:
                            expected_val = float('-inf')
                            exp_reward = 0.0
                            exp_feat = np.zeros(n_states)

                    if expected_val > best_value:
                        best_value = expected_val
                        best_reward = exp_reward
                        best_features = exp_feat.copy() if isinstance(exp_feat, np.ndarray) else exp_feat

                if best_value > float('-inf'):
                    values[state] = best_value
                    expected_rewards[state] = best_reward
                    expected_features[state] = best_features

            valid_states = [s for s in self.initiation_set if values[s] > float('-inf')]
            if valid_states:
                delta = max(abs(values[s] - old_values[s]) for s in valid_states)
                if delta < 1e-8:
                    break

        expected_rewards = np.where(np.isinf(expected_rewards), 0.0, expected_rewards)
        self.reward_weights = expected_rewards.copy()
        self.transition_weights = expected_features.T

    def _compute_initiation_set(self, env) -> set:
        """
        Compute the initiation set for the option.

        For a hallway attainment option, this includes:
        - The target state (hallway)
        - All states that can reach the target optimally without going through goal

        For simplicity, we use a heuristic: states on the "approach" side of the target.
        """
        target_pos = env.state_to_pos[self.target_state]
        goal_pos = env.goal_pos

        # Determine which side of the target the goal is on
        # For two-room: goal is to the right (higher column) of hallway
        initiation_set = {self.target_state}

        for state in range(env.n_states):
            pos = env.state_to_pos[state]

            # For two-room gridworld: include states with column <= target column
            # This puts all left-room states in the initiation set
            if pos[1] <= target_pos[1]:
                initiation_set.add(state)

        return initiation_set


def create_ideal_option_model(
    env,
    target_state: int,
    gamma: float = 0.99,
    reward_respecting: bool = True,
    name: str = "Option",
) -> ExpectationModel:
    """
    Create an ideal model for an option that terminates at target state.

    Args:
        env: Environment with known dynamics
        target_state: State where option terminates
        gamma: Discount factor
        reward_respecting: If True, use environment rewards; if False, -1 step cost
        name: Model name

    Returns:
        IdealOptionModel instance
    """
    return IdealOptionModel(
        n_features=env.n_states,
        target_state=target_state,
        env=env,
        gamma=gamma,
        reward_respecting=reward_respecting,
        name=name,
    )
