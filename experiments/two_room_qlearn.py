"""
Q-Learning Agent Experiment for Two-Room GridWorld

This experiment runs a Q-learning agent in the two-room environment
to compare against the random baseline.

Configuration:
- 100 runs (episodes)
- 6000 steps per run
- Q-learning with epsilon-greedy exploration
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional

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
    goal_count: int  # Number of times goal was reached during the run


@dataclass
class ExperimentStatistics:
    """Aggregated statistics across all runs."""
    num_runs: int
    steps_per_run: int

    # Goal finding statistics
    runs_found_goal: int
    goal_find_rate: float
    mean_goal_count: float  # Average number of times goal reached per run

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


class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.

    Q-learning update rule:
    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.999,
        epsilon_min: float = 0.01,
        seed: Optional[int] = None,
    ):
        """
        Initialize Q-learning agent.

        Args:
            n_states: Number of states in the environment
            n_actions: Number of actions
            learning_rate: Learning rate (alpha)
            discount_factor: Discount factor (gamma)
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay rate per step
            epsilon_min: Minimum epsilon value
            seed: Random seed
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.rng = np.random.default_rng(seed)

        # Initialize Q-table with zeros
        self.q_table = np.zeros((n_states, n_actions))

    def select_action(self, state: int) -> int:
        """Select action using epsilon-greedy policy."""
        if self.rng.random() < self.epsilon:
            return self.rng.integers(0, self.n_actions)
        else:
            # Break ties randomly
            q_values = self.q_table[state]
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return self.rng.choice(best_actions)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> None:
        """Update Q-value using Q-learning update rule."""
        if terminated:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])

        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error

    def decay_epsilon(self) -> None:
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset Q-table and epsilon."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.n_states, self.n_actions))


def run_qlearning_episode(
    env: TwoRoomGridWorld,
    agent: QLearningAgent,
    max_steps: int,
    train: bool = True,
) -> RunStatistics:
    """
    Run a single episode with Q-learning agent.

    Args:
        env: The two-room gridworld environment
        agent: Q-learning agent
        max_steps: Maximum number of steps per episode
        train: Whether to update Q-values (training mode)

    Returns:
        RunStatistics for this episode
    """
    state, info = env.reset()

    total_reward = 0.0
    found_goal = False
    goal_reach_step = -1
    found_hallway = False
    hallway_reach_step = -1
    negative_reward_count = 0
    goal_count = 0

    # Get hallway state index for comparison
    hallway_state = env.hallway_state_indices[0] if env.hallway_state_indices else -1

    for step in range(max_steps):
        # Select action
        action = agent.select_action(state)

        # Take step
        next_state, reward, terminated, truncated, info = env.step(action)

        # Update Q-values if training
        if train:
            agent.update(state, action, reward, next_state, terminated)
            agent.decay_epsilon()

        total_reward += reward

        if reward < 0:
            negative_reward_count += 1

        # Check if hallway reached (first time only)
        if not found_hallway and next_state == hallway_state:
            found_hallway = True
            hallway_reach_step = step + 1

        if terminated:  # Reached goal
            goal_count += 1
            if not found_goal:  # Record first goal reach only
                found_goal = True
                goal_reach_step = step + 1
            # Reset and continue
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
        goal_count=goal_count,
    )


def run_experiment(
    num_runs: int = 100,
    steps_per_run: int = 6000,
    learning_rate: float = 0.1,
    discount_factor: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.9995,
    epsilon_min: float = 0.01,
    base_seed: int = 42,
    verbose: bool = True,
    cumulative_learning: bool = True,
) -> Tuple[ExperimentStatistics, QLearningAgent]:
    """
    Run the Q-learning agent experiment.

    Args:
        num_runs: Number of episodes to run
        steps_per_run: Maximum steps per episode
        learning_rate: Q-learning learning rate
        discount_factor: Discount factor (gamma)
        epsilon: Initial exploration rate
        epsilon_decay: Epsilon decay rate
        epsilon_min: Minimum epsilon
        base_seed: Base random seed for reproducibility
        verbose: Whether to print progress
        cumulative_learning: If True, Q-values persist across runs (learning)
                           If False, Q-table resets each run (like random baseline)

    Returns:
        Tuple of (ExperimentStatistics, trained QLearningAgent)
    """
    env = TwoRoomGridWorld(stochastic=False)

    agent = QLearningAgent(
        n_states=env.n_states,
        n_actions=env.n_actions,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        seed=base_seed,
    )

    all_runs: List[RunStatistics] = []

    if verbose:
        print(f"Running {num_runs} episodes with {steps_per_run} steps each...")
        print(f"Environment: TwoRoomGridWorld (15x8)")
        print(f"Start: (1, 4), Goal: (10, 1), Hallway: (7, 4)")
        print(f"Q-Learning params: lr={learning_rate}, gamma={discount_factor}, "
              f"epsilon={epsilon}->{epsilon_min}")
        print(f"Cumulative learning: {cumulative_learning}")
        print("-" * 60)

    for run_idx in range(num_runs):
        if not cumulative_learning:
            agent.reset(seed=base_seed + run_idx)
            agent.epsilon = epsilon

        stats = run_qlearning_episode(env, agent, steps_per_run, train=True)
        all_runs.append(stats)

        if verbose and (run_idx + 1) % 10 == 0:
            recent_rewards = [r.total_reward for r in all_runs[-10:]]
            recent_goals = sum(r.goal_count for r in all_runs[-10:])
            print(f"Completed {run_idx + 1}/{num_runs} runs... "
                  f"Recent avg reward: {np.mean(recent_rewards):.1f}, "
                  f"Goals (last 10 runs): {recent_goals}, "
                  f"Epsilon: {agent.epsilon:.4f}")

    # Aggregate statistics
    total_rewards = [r.total_reward for r in all_runs]
    runs_found_goal = sum(1 for r in all_runs if r.found_goal)
    runs_found_hallway = sum(1 for r in all_runs if r.found_hallway)
    negative_counts = [r.negative_reward_count for r in all_runs]
    goal_counts = [r.goal_count for r in all_runs]

    # Steps to goal for successful runs
    steps_to_goal = [r.goal_reach_step for r in all_runs if r.found_goal]

    # Steps to hallway for successful runs
    steps_to_hallway = [r.hallway_reach_step for r in all_runs if r.found_hallway]

    experiment_stats = ExperimentStatistics(
        num_runs=num_runs,
        steps_per_run=steps_per_run,
        runs_found_goal=runs_found_goal,
        goal_find_rate=runs_found_goal / num_runs,
        mean_goal_count=np.mean(goal_counts),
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

    return experiment_stats, agent


def print_statistics(stats: ExperimentStatistics) -> None:
    """Print formatted experiment statistics."""
    print("\n" + "=" * 60)
    print("Q-LEARNING AGENT EXPERIMENT RESULTS")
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
    print(f"  Mean goals per run:    {stats.mean_goal_count:.2f}")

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


def print_learned_policy(agent: QLearningAgent, env: TwoRoomGridWorld) -> None:
    """Print the learned policy as a grid."""
    print("\nLearned Policy (best action per state):")
    print("  Actions: U=Up, D=Down, L=Left, R=Right, #=Wall")
    print()

    action_symbols = {0: 'U', 1: 'D', 2: 'L', 3: 'R'}

    for row in range(env.height):
        line = "  "
        for col in range(env.width):
            pos = (row, col)
            if pos in env.walls:
                line += "# "
            elif pos == env.goal_pos:
                line += "G "
            elif pos == env.start_pos:
                line += "S "
            elif pos in env.hallway_states:
                state = env.pos_to_state.get(pos)
                if state is not None:
                    best_action = np.argmax(agent.q_table[state])
                    line += f"{action_symbols[best_action]} "
                else:
                    line += "H "
            else:
                state = env.pos_to_state.get(pos)
                if state is not None:
                    best_action = np.argmax(agent.q_table[state])
                    line += f"{action_symbols[best_action]} "
                else:
                    line += ". "
        print(line)
    print()


def visualize_policy_on_gridworld(
    agent: QLearningAgent,
    env: TwoRoomGridWorld,
    output_path: str = "docs/two_room_qlearn_policy.png",
    base_image_path: str = "docs/two_room_gridworld.png",
) -> str:
    """
    Visualize the learned policy overlayed on the gridworld image.

    Args:
        agent: Trained Q-learning agent
        env: The two-room gridworld environment
        output_path: Path to save the output image
        base_image_path: Path to the base gridworld image

    Returns:
        Path to the saved image
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.patches import FancyArrow
    import matplotlib.image as mpimg
    from pathlib import Path

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    # Colors for the grid
    colors = {
        'wall': '#000000',        # Black
        'empty': '#FFFFFF',       # White
        'negative': '#808080',    # Gray
        'start': '#00FF00',       # Green
        'goal': '#FF0000',        # Red
        'hallway': '#FFFF00',     # Yellow
    }

    # Draw the grid (similar to test_envs.py generate_gridworld_image)
    for row in range(env.height):
        for col in range(env.width):
            pos = (row, col)

            # Determine cell color
            if pos in env.walls:
                color = colors['wall']
            elif pos == env.start_pos:
                color = colors['start']
            elif pos == env.goal_pos:
                color = colors['goal']
            elif pos in env.hallway_states:
                color = colors['hallway']
            elif pos in env.negative_reward_cells:
                color = colors['negative']
            else:
                color = colors['empty']

            # Draw cell (flip y-axis to match paper coordinate system)
            draw_row = env.height - 1 - row
            rect = patches.Rectangle(
                (col, draw_row),
                1, 1,
                linewidth=0.5,
                edgecolor='black',
                facecolor=color
            )
            ax.add_patch(rect)

    # Action to arrow direction mapping (in display coordinates)
    # UP (action 0): decreases row in code, increases y in display
    # DOWN (action 1): increases row in code, decreases y in display
    # LEFT (action 2): decreases col
    # RIGHT (action 3): increases col
    action_to_delta = {
        0: (0, 0.3),    # UP -> +y in display
        1: (0, -0.3),   # DOWN -> -y in display
        2: (-0.3, 0),   # LEFT -> -x
        3: (0.3, 0),    # RIGHT -> +x
    }

    # Draw arrows for the learned policy
    for row in range(env.height):
        for col in range(env.width):
            pos = (row, col)

            # Skip walls and goal
            if pos in env.walls or pos == env.goal_pos:
                continue

            state = env.pos_to_state.get(pos)
            if state is None:
                continue

            # Get best action
            best_action = np.argmax(agent.q_table[state])
            dx, dy = action_to_delta[best_action]

            # Calculate arrow position (center of cell in display coords)
            draw_row = env.height - 1 - row
            center_x = col + 0.5
            center_y = draw_row + 0.5

            # Draw arrow
            arrow_color = 'blue'
            if pos == env.start_pos:
                arrow_color = 'darkgreen'
            elif pos in env.hallway_states:
                arrow_color = 'darkgoldenrod'
            elif pos in env.negative_reward_cells:
                arrow_color = 'white'

            ax.annotate(
                '',
                xy=(center_x + dx, center_y + dy),
                xytext=(center_x - dx * 0.3, center_y - dy * 0.3),
                arrowprops=dict(
                    arrowstyle='->',
                    color=arrow_color,
                    lw=2,
                    mutation_scale=15,
                ),
            )

    # Add labels for special cells
    # Start
    start_draw_row = env.height - 1 - env.start_pos[0]
    ax.text(env.start_pos[1] + 0.5, start_draw_row + 0.85, 'S',
            ha='center', va='center', fontsize=10, fontweight='bold', color='black')

    # Goal
    goal_draw_row = env.height - 1 - env.goal_pos[0]
    ax.text(env.goal_pos[1] + 0.5, goal_draw_row + 0.5, 'G',
            ha='center', va='center', fontsize=12, fontweight='bold', color='white')

    # Hallway
    for hallway in env.hallway_states:
        hallway_draw_row = env.height - 1 - hallway[0]
        ax.text(hallway[1] + 0.5, hallway_draw_row + 0.85, 'H',
                ha='center', va='center', fontsize=10, fontweight='bold', color='black')

    # Set axis properties
    ax.set_xticks([i + 0.5 for i in range(env.width)])
    ax.set_xticklabels([str(i) for i in range(env.width)])
    ax.set_xlabel('x (paper coordinate)')

    ax.set_yticks([i + 0.5 for i in range(env.height)])
    ax.set_yticklabels([str(i) for i in range(env.height)])
    ax.set_ylabel('y (paper coordinate)')

    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.set_aspect('equal')

    # Title
    ax.set_title('Q-Learning Learned Policy on Two-Room GridWorld\n'
                 'Arrows show best action per state (Blue=normal, White=gray zone)',
                 fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nPolicy visualization saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    # Run experiment with cumulative learning
    stats, agent = run_experiment(
        num_runs=100,
        steps_per_run=6000,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.9995,
        epsilon_min=0.01,
        base_seed=42,
        verbose=True,
        cumulative_learning=True,
    )

    # Print results
    print_statistics(stats)

    # Print learned policy (text)
    env = TwoRoomGridWorld()
    print_learned_policy(agent, env)

    # Visualize learned policy on gridworld image
    visualize_policy_on_gridworld(
        agent,
        env,
        output_path="docs/two_room_qlearn_policy.png",
    )
