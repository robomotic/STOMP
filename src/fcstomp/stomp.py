"""
STOMP: SubTask, Option, Model, Planning

Main orchestration module for the STOMP progression.

The STOMP progression develops temporally-abstract cognitive structure:
1. SubTask: Define reward-respecting subtasks
2. Option: Learn options (policies) for subtasks
3. Model: Learn models of option consequences
4. Planning: Use models in approximate value iteration

Based on: "Reward-Respecting Subtasks for Model-Based Reinforcement Learning"
by Sutton et al. (2023)
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from fcstomp.envs.base import BaseGridWorld
from fcstomp.core.features import TabularFeatures
from fcstomp.core.gvf import RewardRespectingSubtask, ShortestPathSubtask
from fcstomp.core.policy import RandomPolicy
from fcstomp.options.option import (
    Option,
    PrimitiveOption,
    LearnedOption,
    create_primitive_options,
)
from fcstomp.options.subtasks import create_subtasks_for_hallways
from fcstomp.learning.option_learning import OptionLearner
from fcstomp.learning.model_learning import ModelLearner, ExpectationModel
from fcstomp.planning.avi import ApproximateValueIteration


class STOMP:
    """
    STOMP Progression Manager.

    Orchestrates the full STOMP pipeline:
    - Subtask definition
    - Option learning
    - Model learning
    - Planning

    All steps can be run sequentially or in parallel/interleaved.
    """

    def __init__(
        self,
        env: BaseGridWorld,
        hallway_indices: Optional[List[int]] = None,
        bonus_weight: float = 1.0,
        reward_respecting: bool = True,
        include_primitives: bool = True,
        alpha_option: float = 0.1,
        alpha_policy: float = 0.1,
        alpha_model_r: float = 0.1,
        alpha_model_p: float = 0.1,
        alpha_planning: float = 1.0,
        lambda_: float = 0.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize STOMP.

        Args:
            env: Gymnasium environment (GridWorld)
            hallway_indices: Feature indices for subtasks (uses env defaults if None)
            bonus_weight: Bonus weight w̄^i for reward-respecting subtasks
            reward_respecting: Whether to use reward-respecting subtasks
            include_primitives: Whether to include primitive action options
            alpha_option: Step size for option value learning
            alpha_policy: Step size for option policy learning
            alpha_model_r: Step size for reward model learning
            alpha_model_p: Step size for transition model learning
            alpha_planning: Step size for planning updates
            lambda_: Eligibility trace decay
            seed: Random seed
        """
        self.env = env
        self.gamma = env.gamma
        self.n_states = env.n_states
        self.n_actions = env.n_actions

        # Feature function (tabular)
        self.features = TabularFeatures(self.n_states)

        # Behavior policy (uniform random for off-policy learning)
        self.behavior_policy = RandomPolicy(self.n_states, self.n_actions)

        # Random generator
        self.rng = np.random.default_rng(seed)

        # Get hallway indices
        if hallway_indices is None:
            hallway_indices = env.hallway_state_indices
        self.hallway_indices = hallway_indices

        # Learning parameters
        self.alpha_option = alpha_option
        self.alpha_policy = alpha_policy
        self.alpha_model_r = alpha_model_r
        self.alpha_model_p = alpha_model_p
        self.alpha_planning = alpha_planning
        self.lambda_ = lambda_
        self.bonus_weight = bonus_weight
        self.reward_respecting = reward_respecting

        # === Step 1: Create Subtasks ===
        self.subtasks = create_subtasks_for_hallways(
            n_states=self.n_states,
            hallway_state_indices=hallway_indices,
            bonus_weight=bonus_weight,
            gamma=self.gamma,
            reward_respecting=reward_respecting,
        )

        # === Step 2: Create Options ===
        self.options: List[Option] = []

        # Primitive options (actions)
        if include_primitives:
            self.primitive_options = create_primitive_options(
                self.n_states, self.n_actions
            )
            self.options.extend(self.primitive_options)
        else:
            self.primitive_options = []

        # Learned options (from subtasks)
        self.learned_options: List[LearnedOption] = []
        for subtask in self.subtasks:
            option = LearnedOption(
                n_states=self.n_states,
                n_actions=self.n_actions,
                subtask=subtask,
            )
            self.learned_options.append(option)
            self.options.append(option)

        # === Create Learners ===
        # Option learner (for learned options only)
        self.option_learner = OptionLearner(
            options=self.learned_options,
            n_states=self.n_states,
            n_actions=self.n_actions,
            alpha_value=alpha_option,
            alpha_policy=alpha_policy,
            lambda_value=lambda_,
            lambda_policy=lambda_,
            gamma=self.gamma,
        )

        # Model learner (for all options)
        self.model_learner = ModelLearner(
            options=self.options,
            n_features=self.n_states,
            alpha_reward=alpha_model_r,
            alpha_transition=alpha_model_p,
            lambda_=lambda_,
            gamma=self.gamma,
        )

        # === Create Planner ===
        self.planner = ApproximateValueIteration(
            n_features=self.n_states,
            models=self.model_learner.models,
            alpha=alpha_planning,
            seed=seed,
        )

        # Main task value weights (used for stopping values)
        self.main_task_weights = np.zeros(self.n_states, dtype=np.float64)

        # Statistics
        self.option_learning_steps = 0
        self.model_learning_steps = 0
        self.planning_steps = 0

        # Precompute all state features
        self.all_features = np.eye(self.n_states, dtype=np.float64)

    def learn_options(
        self,
        n_steps: int,
        update_main_task: bool = False,
    ) -> Dict[str, List[float]]:
        """
        Learn options from off-policy experience.

        Runs the agent with behavior policy, updating option value
        functions and policies.

        Args:
            n_steps: Number of environment steps
            update_main_task: Whether to update main task value estimates

        Returns:
            Dictionary with learning statistics
        """
        stats = {name: [] for name in [opt.name for opt in self.learned_options]}
        stats['episode_returns'] = []

        state, info = self.env.reset(seed=int(self.rng.integers(1e9)))
        features = self.features(state)
        episode_return = 0.0

        for step in range(n_steps):
            # Sample action from behavior policy
            action = self.behavior_policy.sample_action(state, rng=self.rng)
            behavior_probs = self.behavior_policy.action_probabilities(state)

            # Take step
            next_state, reward, terminated, truncated, info = self.env.step(action)
            next_features = self.features(next_state)
            done = terminated or truncated

            episode_return += reward * (self.gamma ** (step % 1000))

            # Update options
            td_errors = self.option_learner.learn_step(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                features=features,
                next_features=next_features,
                main_task_weights=self.main_task_weights,
                behavior_policy_probs=behavior_probs,
                terminal=terminated,
            )

            for name, error in td_errors.items():
                stats[name].append(error)

            self.option_learning_steps += 1

            if done:
                stats['episode_returns'].append(episode_return)
                state, info = self.env.reset()
                features = self.features(state)
                episode_return = 0.0
                self.option_learner.reset_traces()
            else:
                state = next_state
                features = next_features

        return stats

    def learn_models(
        self,
        n_steps: int,
    ) -> Dict[str, Any]:
        """
        Learn option models from off-policy experience.

        Args:
            n_steps: Number of environment steps

        Returns:
            Dictionary with learning statistics
        """
        state, info = self.env.reset(seed=int(self.rng.integers(1e9)))
        features = self.features(state)

        for step in range(n_steps):
            # Sample action from behavior policy
            action = self.behavior_policy.sample_action(state, rng=self.rng)
            behavior_probs = self.behavior_policy.action_probabilities(state)

            # Take step
            next_state, reward, terminated, truncated, info = self.env.step(action)
            next_features = self.features(next_state)
            done = terminated or truncated

            # Update models
            self.model_learner.learn_step(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                features=features,
                next_features=next_features,
                main_task_weights=self.main_task_weights,
                behavior_policy_probs=behavior_probs,
                terminal=terminated,
            )

            self.model_learning_steps += 1

            if done:
                state, info = self.env.reset()
                features = self.features(state)
                self.model_learner.reset_traces()
            else:
                state = next_state
                features = next_features

        return {
            'total_steps': self.model_learning_steps,
        }

    def plan(
        self,
        n_steps: int,
        record_interval: int = 100,
    ) -> Dict[str, List[float]]:
        """
        Plan using learned models.

        Args:
            n_steps: Number of planning steps
            record_interval: How often to record progress

        Returns:
            Dictionary with planning statistics
        """
        result = self.planner.plan_n_steps(
            n_steps=n_steps,
            all_features=self.all_features,
            record_interval=record_interval,
            start_state=self.env.start_state,
        )

        self.planning_steps += n_steps

        # Update main task weights from planner
        np.copyto(self.main_task_weights, self.planner.value_weights)

        return result

    def run_stomp(
        self,
        option_steps: int = 50000,
        model_steps: int = 50000,
        planning_steps: int = 6000,
        record_interval: int = 100,
    ) -> Dict[str, Any]:
        """
        Run the full STOMP progression.

        Args:
            option_steps: Steps for option learning
            model_steps: Steps for model learning
            planning_steps: Steps for planning
            record_interval: Recording interval for planning

        Returns:
            Dictionary with all statistics
        """
        results = {}

        # Step 1 & 2: Learn options
        print(f"Learning options for {option_steps} steps...")
        results['option_learning'] = self.learn_options(option_steps)

        # Step 3: Learn models
        print(f"Learning models for {model_steps} steps...")
        results['model_learning'] = self.learn_models(model_steps)

        # Step 4: Planning
        print(f"Planning for {planning_steps} steps...")
        results['planning'] = self.plan(planning_steps, record_interval)

        return results

    def get_option_values(self) -> Dict[str, np.ndarray]:
        """Get learned option value functions."""
        return {
            opt.name: opt.value_function.weights.copy()
            for opt in self.learned_options
        }

    def get_option_policies(self) -> Dict[str, np.ndarray]:
        """Get learned option policy parameters."""
        return {
            opt.name: opt.policy.theta.copy()
            for opt in self.learned_options
        }

    def get_models(self) -> Dict[str, ExpectationModel]:
        """Get learned models."""
        return self.model_learner.models

    def get_planning_value(self, state: int) -> float:
        """Get planned value for a state."""
        features = self.all_features[state]
        return self.planner.get_value(features)

    def get_all_planned_values(self) -> np.ndarray:
        """Get planned values for all states."""
        return self.planner.get_all_values(self.all_features)

    def evaluate_policy(
        self,
        n_episodes: int = 100,
        max_steps: int = 1000,
    ) -> Dict[str, float]:
        """
        Evaluate the greedy policy from planning.

        Args:
            n_episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode

        Returns:
            Dictionary with mean return and success rate
        """
        returns = []
        successes = 0

        for _ in range(n_episodes):
            state, _ = self.env.reset()
            episode_return = 0.0
            discount = 1.0

            for step in range(max_steps):
                features = self.features(state)
                best_option = self.planner.get_greedy_option(features)

                # Get action from option
                for opt in self.options:
                    if opt.name == best_option:
                        action = opt.select_action(state, features, self.rng)
                        break

                next_state, reward, terminated, truncated, _ = self.env.step(action)
                episode_return += discount * reward
                discount *= self.gamma

                if terminated:
                    successes += 1
                    break

                if truncated:
                    break

                state = next_state

            returns.append(episode_return)

        return {
            'mean_return': np.mean(returns),
            'std_return': np.std(returns),
            'success_rate': successes / n_episodes,
        }


def run_stomp_experiment(
    env: BaseGridWorld,
    option_steps: int = 50000,
    model_steps: int = 50000,
    planning_steps: int = 6000,
    bonus_weight: float = 1.0,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[STOMP, Dict[str, Any]]:
    """
    Run a complete STOMP experiment.

    Args:
        env: GridWorld environment
        option_steps: Steps for option learning
        model_steps: Steps for model learning
        planning_steps: Steps for planning
        bonus_weight: Bonus weight for reward-respecting subtasks
        seed: Random seed
        verbose: Whether to print progress

    Returns:
        Tuple of (STOMP instance, results dictionary)
    """
    stomp = STOMP(
        env=env,
        bonus_weight=bonus_weight,
        seed=seed,
    )

    if verbose:
        print(f"Created STOMP with {len(stomp.learned_options)} learned options")
        print(f"Hallway indices: {stomp.hallway_indices}")

    results = stomp.run_stomp(
        option_steps=option_steps,
        model_steps=model_steps,
        planning_steps=planning_steps,
    )

    if verbose:
        eval_results = stomp.evaluate_policy()
        print(f"Evaluation: mean return = {eval_results['mean_return']:.3f}")
        print(f"Success rate: {eval_results['success_rate']:.1%}")

    return stomp, results
