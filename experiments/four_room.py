"""
Four-Room GridWorld Experiment

Replicates the larger experiment from Section 7 of the paper.

Compares:
- Reward-respecting options for all 4 hallways
- Shortest-path options
- Eigenoptions (simplified)
- Primitive actions only

Measures planning progress with stochastic dynamics.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

from fcstomp.envs.four_room import FourRoomGridWorld
from fcstomp.stomp import STOMP, run_stomp_experiment
from fcstomp.planning.avi import TabularValueIteration


def compute_optimal_value(env: FourRoomGridWorld) -> float:
    """
    Compute optimal value of start state using exact value iteration.
    """
    vi = TabularValueIteration(env, gamma=env.gamma)
    vi.solve(tolerance=1e-8, max_iterations=10000)
    return vi.get_optimal_value(env.start_state)


def run_single_experiment(
    env: FourRoomGridWorld,
    option_type: str,
    option_steps: int = 200000,
    model_steps: int = 200000,
    planning_steps: int = 20000,
    record_interval: int = 200,
    seed: int = 42,
) -> Dict[str, any]:
    """
    Run a single experiment configuration.

    Args:
        env: Four-room environment
        option_type: 'reward_respecting', 'shortest_path', or 'actions_only'
        option_steps: Steps for option learning
        model_steps: Steps for model learning
        planning_steps: Steps for planning
        record_interval: Recording interval
        seed: Random seed

    Returns:
        Results dictionary
    """
    if option_type == 'reward_respecting':
        stomp = STOMP(
            env=env,
            bonus_weight=1.0,
            reward_respecting=True,
            include_primitives=True,
            seed=seed,
        )
    elif option_type == 'shortest_path':
        stomp = STOMP(
            env=env,
            bonus_weight=100.0,
            reward_respecting=False,
            include_primitives=True,
            seed=seed,
        )
    elif option_type == 'actions_only':
        stomp = STOMP(
            env=env,
            hallway_indices=[],
            include_primitives=True,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown option type: {option_type}")

    # Learn options (if any)
    if stomp.learned_options:
        stomp.learn_options(option_steps)

    # Learn models
    stomp.learn_models(model_steps)

    # Plan
    planning_result = stomp.plan(planning_steps, record_interval)

    return {
        'stomp': stomp,
        'planning_values': planning_result['start_values'],
        'td_errors': planning_result['td_errors'],
    }


def run_comparison(
    env: FourRoomGridWorld,
    option_steps: int = 200000,
    model_steps: int = 200000,
    planning_steps: int = 20000,
    n_runs: int = 30,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Run comparison across different option types.
    """
    record_interval = planning_steps // 100

    results = {
        'reward_respecting': [],
        'shortest_path': [],
        'actions_only': [],
    }

    for run in range(n_runs):
        run_seed = seed + run
        print(f"\n=== Run {run + 1}/{n_runs} ===")

        for option_type in results.keys():
            print(f"  {option_type}...")
            result = run_single_experiment(
                env=env,
                option_type=option_type,
                option_steps=option_steps,
                model_steps=model_steps,
                planning_steps=planning_steps,
                record_interval=record_interval,
                seed=run_seed,
            )
            results[option_type].append(result['planning_values'])

    # Convert to arrays
    for key in results:
        results[key] = np.array(results[key])

    return results


def plot_planning_progress(
    results: Dict[str, np.ndarray],
    optimal_value: float,
    planning_steps: int = 20000,
    save_path: Optional[str] = None,
):
    """
    Plot planning progress (replicates Figure 8).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    n_points = results['reward_respecting'].shape[1]
    x = np.linspace(0, planning_steps, n_points)

    colors = {
        'reward_respecting': 'blue',
        'shortest_path': 'red',
        'actions_only': 'green',
    }
    labels = {
        'reward_respecting': 'Reward-respecting',
        'shortest_path': 'Shortest path',
        'actions_only': 'Actions only',
    }

    for key, data in results.items():
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        stderr = std / np.sqrt(data.shape[0])

        ax.plot(x, mean, color=colors[key], label=labels[key], linewidth=2)
        ax.fill_between(x, mean - stderr, mean + stderr, color=colors[key], alpha=0.2)

    ax.axhline(y=optimal_value, color='black', linestyle='--',
               label=f'v*(s₀) = {optimal_value:.3f}')

    ax.set_xlabel('Number of planning look-ahead operations', fontsize=12)
    ax.set_ylabel('Planning progress\n(estimated value of start state)', fontsize=12)
    ax.set_title('Four-Room GridWorld: Planning with Different Options', fontsize=14)
    ax.legend(loc='lower right')
    ax.set_xlim(0, planning_steps)
    ax.set_ylim(0, max(0.9, optimal_value * 1.1))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def visualize_four_options(
    stomp: STOMP,
    save_path: Optional[str] = None,
):
    """
    Visualize all four learned options (Figure 6 style).
    """
    if len(stomp.learned_options) < 4:
        print(f"Only {len(stomp.learned_options)} options, expected 4")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.flatten()

    env = stomp.env
    hallway_names = env.get_hallway_names() if hasattr(env, 'get_hallway_names') else {}

    for idx, (ax, option) in enumerate(zip(axes, stomp.learned_options[:4])):
        ax.set_xlim(-0.5, env.width - 0.5)
        ax.set_ylim(-0.5, env.height - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()

        for state in range(env.n_states):
            pos = env.state_to_pos[state]
            row, col = pos

            # Cell color
            if pos == env.goal_pos:
                color = 'lightgreen'
            elif pos in env.negative_reward_cells:
                color = 'lightgray'
            else:
                color = 'white'

            # Check stopping
            features = env.get_feature_vector(state)
            beta = option.get_termination_probability(
                state, features, stomp.main_task_weights
            )
            if beta > 0.5:
                color = 'salmon'

            rect = plt.Rectangle((col - 0.5, row - 0.5), 1, 1,
                                facecolor=color, edgecolor='black', linewidth=0.5)
            ax.add_patch(rect)

            # Policy arrow
            if pos != env.goal_pos and pos not in env.walls:
                probs = option.get_action_probabilities(state)
                best_action = np.argmax(probs)
                dx, dy = {0: (0, -0.25), 1: (0, 0.25), 2: (-0.25, 0), 3: (0.25, 0)}[best_action]
                ax.arrow(col, row, dx, dy, head_width=0.12, head_length=0.08,
                        fc='black', ec='black', linewidth=0.5)

        # Mark special positions
        ax.text(env.start_pos[1], env.start_pos[0], 'S', ha='center', va='center',
               fontsize=10, fontweight='bold', color='blue')
        ax.text(env.goal_pos[1], env.goal_pos[0], 'G', ha='center', va='center',
               fontsize=10, fontweight='bold', color='darkgreen')

        for i, h_pos in enumerate(env.hallway_states):
            ax.text(h_pos[1], h_pos[0], f'H{i+1}', ha='center', va='center',
                   fontsize=8, fontweight='bold', color='orange')

        title = hallway_names.get(idx, f'Option {idx + 1}')
        ax.set_title(f'{title}', fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def run_option_learning_experiment(
    env: FourRoomGridWorld,
    n_steps: int = 200000,
    record_interval: int = 1000,
    seed: int = 42,
) -> Dict[str, any]:
    """
    Run option learning and track progress (Figure 7 style).
    """
    stomp = STOMP(
        env=env,
        bonus_weight=1.0,
        reward_respecting=True,
        seed=seed,
    )

    # Track learning progress
    value_errors = {opt.name: [] for opt in stomp.learned_options}
    value_estimates = {opt.name: [] for opt in stomp.learned_options}

    state, info = env.reset(seed=seed)
    features = stomp.features(state)

    for step in range(n_steps):
        # Sample action
        action = stomp.behavior_policy.sample_action(state, rng=stomp.rng)
        behavior_probs = stomp.behavior_policy.action_probabilities(state)

        # Step
        next_state, reward, terminated, truncated, info = env.step(action)
        next_features = stomp.features(next_state)
        done = terminated or truncated

        # Learn
        stomp.option_learner.learn_step(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            features=features,
            next_features=next_features,
            main_task_weights=stomp.main_task_weights,
            behavior_policy_probs=behavior_probs,
            terminal=terminated,
        )

        # Record progress
        if step % record_interval == 0:
            for opt in stomp.learned_options:
                start_value = opt.get_value(stomp.all_features[env.start_state])
                value_estimates[opt.name].append(start_value)

        if done:
            state, info = env.reset()
            features = stomp.features(state)
            stomp.option_learner.reset_traces()
        else:
            state = next_state
            features = next_features

    return {
        'stomp': stomp,
        'value_estimates': value_estimates,
    }


def main():
    """Run the four-room experiment."""
    print("Four-Room GridWorld Experiment")
    print("=" * 50)

    # Create environment
    env = FourRoomGridWorld(gamma=0.99, stochastic=True)
    print(f"Environment: {env.height}x{env.width} grid, {env.n_states} states")
    print(f"Start: {env.start_pos}, Goal: {env.goal_pos}")
    print(f"Hallways: {env.hallway_states}")
    print(f"Stochastic: {env.stochastic}, success_prob: {env.success_prob}")

    # Compute optimal value
    print("\nComputing optimal value...")
    optimal_value = compute_optimal_value(env)
    print(f"Optimal value of start state: {optimal_value:.4f}")

    # Quick demo run
    print("\nRunning quick demonstration...")
    stomp, results = run_stomp_experiment(
        env=env,
        option_steps=20000,
        model_steps=20000,
        planning_steps=5000,
        bonus_weight=1.0,
        seed=42,
        verbose=True,
    )

    print(f"\nFinal planned value: {stomp.get_planning_value(env.start_state):.4f}")

    return stomp, results, optimal_value


if __name__ == "__main__":
    stomp, results, optimal_value = main()
