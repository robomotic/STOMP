"""
Random Agent Experiment for Two-Room GridWorld

This experiment runs a random policy agent in the two-room environment
to establish baseline performance statistics.

Configuration:
- 100 runs (episodes)
- 6000 steps per run
- Random uniform action selection
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any

from fcstomp.envs import TwoRoomGridWorld


@dataclass
class RunStatistics:
    """Statistics for a single run."""
    total_reward: float
    steps_taken: int
    found_goal: bool
    goal_reach_step: int  # Step at which goal was first reached (-1 if never)
    found_hallway: bool
    hallway_reach_step: int  # Step at which hallway was first reached (-1 if never)
    negative_reward_count: int  # Number of times negative reward was received


@dataclass
class ExperimentStatistics:
    """Aggregated statistics across all runs."""
    num_runs: int
    steps_per_run: int

    # Goal finding statistics
    runs_found_goal: int
    goal_find_rate: float

    # Hallway finding statistics
    runs_found_hallway: int
    hallway_find_rate: float

    # Reward statistics
    mean_total_reward: float
    std_total_reward: float
    min_total_reward: float
    max_total_reward: float
    median_total_reward: float

    # Steps to goal (only for runs that found goal)
    mean_steps_to_goal: float
    std_steps_to_goal: float
    min_steps_to_goal: int
    max_steps_to_goal: int

    # Steps to hallway (only for runs that found hallway)
    mean_steps_to_hallway: float
    std_steps_to_hallway: float
    min_steps_to_hallway: int
    max_steps_to_hallway: int

    # Negative reward statistics
    mean_negative_rewards: float
    std_negative_rewards: float


def run_random_episode(
    env: TwoRoomGridWorld,
    max_steps: int,
    seed: int = None,
) -> RunStatistics:
    """
    Run a single episode with random actions.

    Args:
        env: The two-room gridworld environment
        max_steps: Maximum number of steps per episode
        seed: Random seed for reproducibility

    Returns:
        RunStatistics for this episode
    """
    rng = np.random.default_rng(seed)

    state, info = env.reset(seed=seed)

    total_reward = 0.0
    found_goal = False
    goal_reach_step = -1
    found_hallway = False
    hallway_reach_step = -1
    negative_reward_count = 0

    # Get hallway state index for comparison
    hallway_state = env.hallway_state_indices[0] if env.hallway_state_indices else -1

    for step in range(max_steps):
        # Random action selection
        action = rng.integers(0, env.n_actions)

        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        if reward < 0:
            negative_reward_count += 1

        # Check if hallway reached (first time only)
        if not found_hallway and next_state == hallway_state:
            found_hallway = True
            hallway_reach_step = step + 1

        if terminated:  # Reached goal
            if not found_goal:  # Record first goal reach only
                found_goal = True
                goal_reach_step = step + 1
            # Reset and continue (we count total steps, not just until goal)
            state, info = env.reset()
        else:
            state = next_state

    return RunStatistics(
        total_reward=total_reward,
        steps_taken=max_steps,
        found_goal=found_goal,
        goal_reach_step=goal_reach_step,
        found_hallway=found_hallway,
        hallway_reach_step=hallway_reach_step,
        negative_reward_count=negative_reward_count,
    )


def run_experiment(
    num_runs: int = 100,
    steps_per_run: int = 6000,
    base_seed: int = 42,
    verbose: bool = True,
) -> ExperimentStatistics:
    """
    Run the random agent experiment.

    Args:
        num_runs: Number of episodes to run
        steps_per_run: Maximum steps per episode
        base_seed: Base random seed for reproducibility
        verbose: Whether to print progress

    Returns:
        ExperimentStatistics with aggregated results
    """
    env = TwoRoomGridWorld(stochastic=False)

    all_runs: List[RunStatistics] = []

    if verbose:
        print(f"Running {num_runs} episodes with {steps_per_run} steps each...")
        print(f"Environment: TwoRoomGridWorld (15x8)")
        print(f"Start: (1, 4), Goal: (10, 1), Hallway: (7, 4)")
        print("-" * 60)

    for run_idx in range(num_runs):
        seed = base_seed + run_idx
        stats = run_random_episode(env, steps_per_run, seed)
        all_runs.append(stats)

        if verbose and (run_idx + 1) % 10 == 0:
            print(f"Completed {run_idx + 1}/{num_runs} runs...")

    # Aggregate statistics
    total_rewards = [r.total_reward for r in all_runs]
    runs_found_goal = sum(1 for r in all_runs if r.found_goal)
    runs_found_hallway = sum(1 for r in all_runs if r.found_hallway)
    negative_counts = [r.negative_reward_count for r in all_runs]

    # Steps to goal for successful runs
    steps_to_goal = [r.goal_reach_step for r in all_runs if r.found_goal]

    # Steps to hallway for successful runs
    steps_to_hallway = [r.hallway_reach_step for r in all_runs if r.found_hallway]

    experiment_stats = ExperimentStatistics(
        num_runs=num_runs,
        steps_per_run=steps_per_run,
        runs_found_goal=runs_found_goal,
        goal_find_rate=runs_found_goal / num_runs,
        runs_found_hallway=runs_found_hallway,
        hallway_find_rate=runs_found_hallway / num_runs,
        mean_total_reward=np.mean(total_rewards),
        std_total_reward=np.std(total_rewards),
        min_total_reward=np.min(total_rewards),
        max_total_reward=np.max(total_rewards),
        median_total_reward=np.median(total_rewards),
        mean_steps_to_goal=np.mean(steps_to_goal) if steps_to_goal else float('nan'),
        std_steps_to_goal=np.std(steps_to_goal) if steps_to_goal else float('nan'),
        min_steps_to_goal=int(np.min(steps_to_goal)) if steps_to_goal else -1,
        max_steps_to_goal=int(np.max(steps_to_goal)) if steps_to_goal else -1,
        mean_steps_to_hallway=np.mean(steps_to_hallway) if steps_to_hallway else float('nan'),
        std_steps_to_hallway=np.std(steps_to_hallway) if steps_to_hallway else float('nan'),
        min_steps_to_hallway=int(np.min(steps_to_hallway)) if steps_to_hallway else -1,
        max_steps_to_hallway=int(np.max(steps_to_hallway)) if steps_to_hallway else -1,
        mean_negative_rewards=np.mean(negative_counts),
        std_negative_rewards=np.std(negative_counts),
    )

    return experiment_stats


def print_statistics(stats: ExperimentStatistics) -> None:
    """Print formatted experiment statistics."""
    print("\n" + "=" * 60)
    print("RANDOM AGENT EXPERIMENT RESULTS")
    print("=" * 60)

    print(f"\nExperiment Configuration:")
    print(f"  Number of runs:    {stats.num_runs}")
    print(f"  Steps per run:     {stats.steps_per_run}")

    print(f"\nHallway Finding Statistics:")
    print(f"  Runs that found hallway:  {stats.runs_found_hallway}/{stats.num_runs}")
    print(f"  Hallway find rate:        {stats.hallway_find_rate:.1%}")

    if stats.runs_found_hallway > 0:
        print(f"\nSteps to First Hallway (for successful runs):")
        print(f"  Mean:    {stats.mean_steps_to_hallway:.1f}")
        print(f"  Std:     {stats.std_steps_to_hallway:.1f}")
        print(f"  Min:     {stats.min_steps_to_hallway}")
        print(f"  Max:     {stats.max_steps_to_hallway}")

    print(f"\nGoal Finding Statistics:")
    print(f"  Runs that found goal:  {stats.runs_found_goal}/{stats.num_runs}")
    print(f"  Goal find rate:        {stats.goal_find_rate:.1%}")

    if stats.runs_found_goal > 0:
        print(f"\nSteps to First Goal (for successful runs):")
        print(f"  Mean:    {stats.mean_steps_to_goal:.1f}")
        print(f"  Std:     {stats.std_steps_to_goal:.1f}")
        print(f"  Min:     {stats.min_steps_to_goal}")
        print(f"  Max:     {stats.max_steps_to_goal}")

    print(f"\nReward Statistics:")
    print(f"  Mean total reward:   {stats.mean_total_reward:.2f}")
    print(f"  Std total reward:    {stats.std_total_reward:.2f}")
    print(f"  Min total reward:    {stats.min_total_reward:.2f}")
    print(f"  Max total reward:    {stats.max_total_reward:.2f}")
    print(f"  Median total reward: {stats.median_total_reward:.2f}")

    print(f"\nNegative Reward Statistics:")
    print(f"  Mean negative rewards per run:  {stats.mean_negative_rewards:.1f}")
    print(f"  Std negative rewards per run:   {stats.std_negative_rewards:.1f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    # Run experiment
    stats = run_experiment(
        num_runs=100,
        steps_per_run=6000,
        base_seed=42,
        verbose=True,
    )

    # Print results
    print_statistics(stats)
