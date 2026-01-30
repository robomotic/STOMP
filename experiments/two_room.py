"""
Two-Room GridWorld Experiment

Replicates the illustrative example from Figure 1 of the paper.

Compares:
- Reward-respecting option for reaching hallway
- Shortest-path option for reaching hallway
- Primitive actions only

Measures planning progress (estimated value of start state).
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

from fcstomp.envs.two_room import TwoRoomGridWorld
from fcstomp.stomp import STOMP, run_stomp_experiment
from fcstomp.planning.avi import TabularValueIteration


def compute_optimal_value(env: TwoRoomGridWorld) -> float:
    """
    Compute optimal value of start state using exact value iteration.
    """
    vi = TabularValueIteration(env, gamma=env.gamma)
    vi.solve()
    return vi.get_optimal_value(env.start_state)


def run_planning_comparison(
    env: TwoRoomGridWorld,
    model_steps: int = 50000,
    planning_steps: int = 6000,
    n_runs: int = 30,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Compare planning progress for different option types.

    Args:
        env: Two-room environment
        model_steps: Steps for model learning
        planning_steps: Steps for planning
        n_runs: Number of runs for averaging
        seed: Random seed

    Returns:
        Dictionary with planning curves for each condition
    """
    record_interval = planning_steps // 100

    results = {
        'reward_respecting': [],
        'shortest_path': [],
        'actions_only': [],
    }

    for run in range(n_runs):
        run_seed = seed + run
        print(f"Run {run + 1}/{n_runs}")

        # Reward-respecting options
        stomp_rr = STOMP(
            env=env,
            bonus_weight=1.0,
            reward_respecting=True,
            include_primitives=True,
            seed=run_seed,
        )
        stomp_rr.learn_options(model_steps // 2)
        stomp_rr.learn_models(model_steps)
        rr_result = stomp_rr.plan(planning_steps, record_interval)
        results['reward_respecting'].append(rr_result['start_values'])

        # Shortest-path options
        stomp_sp = STOMP(
            env=env,
            bonus_weight=100.0,  # Large bonus ~ shortest path
            reward_respecting=False,
            include_primitives=True,
            seed=run_seed,
        )
        stomp_sp.learn_options(model_steps // 2)
        stomp_sp.learn_models(model_steps)
        sp_result = stomp_sp.plan(planning_steps, record_interval)
        results['shortest_path'].append(sp_result['start_values'])

        # Actions only (no learned options)
        stomp_ao = STOMP(
            env=env,
            hallway_indices=[],  # No hallway options
            include_primitives=True,
            seed=run_seed,
        )
        stomp_ao.learn_models(model_steps)
        ao_result = stomp_ao.plan(planning_steps, record_interval)
        results['actions_only'].append(ao_result['start_values'])

    # Convert to arrays
    for key in results:
        results[key] = np.array(results[key])

    return results


def plot_planning_progress(
    results: Dict[str, np.ndarray],
    optimal_value: float,
    planning_steps: int = 6000,
    save_path: str = None,
):
    """
    Plot planning progress (replicates Figure 1).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.linspace(0, planning_steps, results['reward_respecting'].shape[1])

    # Plot each condition
    colors = {
        'reward_respecting': 'blue',
        'shortest_path': 'red',
        'actions_only': 'green',
    }
    labels = {
        'reward_respecting': 'Actions plus reward-respecting option',
        'shortest_path': 'Actions plus shortest-path option',
        'actions_only': 'Actions only',
    }

    for key, data in results.items():
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        stderr = std / np.sqrt(data.shape[0])

        ax.plot(x, mean, color=colors[key], label=labels[key], linewidth=2)
        ax.fill_between(x, mean - stderr, mean + stderr, color=colors[key], alpha=0.2)

    # Optimal value line
    ax.axhline(y=optimal_value, color='black', linestyle='--', label=f'v*(s₀) = {optimal_value:.3f}')

    ax.set_xlabel('Number of planning look-ahead operations', fontsize=12)
    ax.set_ylabel('Planning progress\n(estimated value of start state)', fontsize=12)
    ax.set_title('Two-Room GridWorld: Planning with Different Options', fontsize=14)
    ax.legend(loc='lower right')
    ax.set_xlim(0, planning_steps)
    ax.set_ylim(0, optimal_value * 1.1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def visualize_option_policy(
    stomp: STOMP,
    option_idx: int = 0,
    save_path: str = None,
):
    """
    Visualize learned option policy (arrows) and stopping states (red).
    """
    if not stomp.learned_options:
        print("No learned options to visualize")
        return

    option = stomp.learned_options[option_idx]
    env = stomp.env

    fig, ax = plt.subplots(figsize=(12, 7))

    # Create grid
    ax.set_xlim(-0.5, env.width - 0.5)
    ax.set_ylim(-0.5, env.height - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()

    # Draw cells
    for state in range(env.n_states):
        pos = env.state_to_pos[state]
        row, col = pos

        # Determine cell color
        if pos == env.goal_pos:
            color = 'lightgreen'
        elif pos in env.negative_reward_cells:
            color = 'lightgray'
        else:
            color = 'white'

        # Check if stopping state
        features = env.get_feature_vector(state)
        beta = option.get_termination_probability(
            state, features, stomp.main_task_weights
        )
        if beta > 0.5:
            color = 'salmon'

        rect = plt.Rectangle((col - 0.5, row - 0.5), 1, 1,
                            facecolor=color, edgecolor='black', linewidth=0.5)
        ax.add_patch(rect)

        # Draw policy arrow
        if pos != env.goal_pos:
            probs = option.get_action_probabilities(state)
            best_action = np.argmax(probs)

            dx, dy = {0: (0, -0.3), 1: (0, 0.3), 2: (-0.3, 0), 3: (0.3, 0)}[best_action]
            ax.arrow(col, row, dx, dy, head_width=0.15, head_length=0.1,
                    fc='black', ec='black', linewidth=1)

    # Mark start and goal
    start_pos = env.start_pos
    goal_pos = env.goal_pos
    ax.text(start_pos[1], start_pos[0], 'S', ha='center', va='center',
           fontsize=12, fontweight='bold', color='blue')
    ax.text(goal_pos[1], goal_pos[0], 'G', ha='center', va='center',
           fontsize=12, fontweight='bold', color='darkgreen')

    # Mark hallways
    for h_pos in env.hallway_states:
        ax.text(h_pos[1], h_pos[0], 'H', ha='center', va='center',
               fontsize=10, fontweight='bold', color='orange')

    ax.set_title(f'Learned Option Policy: {option.name}', fontsize=14)
    ax.set_xticks(range(env.width))
    ax.set_yticks(range(env.height))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def main():
    """Run the two-room experiment."""
    print("Two-Room GridWorld Experiment")
    print("=" * 50)

    # Create environment
    env = TwoRoomGridWorld(gamma=0.99, stochastic=False)
    print(f"Environment: {env.height}x{env.width} grid, {env.n_states} states")
    print(f"Start: {env.start_pos}, Goal: {env.goal_pos}")
    print(f"Hallways: {env.hallway_states}")

    # Compute optimal value
    optimal_value = compute_optimal_value(env)
    print(f"Optimal value of start state: {optimal_value:.4f}")
    print(f"(Expected: γ^17 ≈ {env.gamma**17:.4f})")

    # Quick demo run
    print("\nRunning quick demonstration...")
    stomp, results = run_stomp_experiment(
        env=env,
        option_steps=10000,
        model_steps=10000,
        planning_steps=2000,
        bonus_weight=1.0,
        seed=42,
        verbose=True,
    )

    # Print final values
    print(f"\nFinal planned value of start state: {stomp.get_planning_value(env.start_state):.4f}")

    return stomp, results


if __name__ == "__main__":
    stomp, results = main()
