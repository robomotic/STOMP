"""
Environment Visualization

Visualize the Two-Room and Four-Room GridWorld environments with:
- Walls as black boxes
- Starting location as 'S' in blue
- Hallways marked as 'H' letters
- Goal as 'G' in green
- Reward numbers displayed on each square
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Optional

from fcstomp.envs.two_room import TwoRoomGridWorld
from fcstomp.envs.four_room import FourRoomGridWorld


def visualize_environment(
    env,
    ax: Optional[plt.Axes] = None,
    title: str = "GridWorld Environment",
    show_rewards: bool = True,
    cell_size: float = 1.0,
):
    """
    Visualize a GridWorld environment.

    Args:
        env: GridWorld environment (TwoRoomGridWorld or FourRoomGridWorld)
        ax: Matplotlib axes (if None, creates new figure)
        title: Plot title
        show_rewards: Whether to display reward values on each cell
        cell_size: Size of each cell for display

    Returns:
        matplotlib Figure and Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(env.width * 0.8, env.height * 0.8))
    else:
        fig = ax.get_figure()

    ax.set_xlim(-0.5, env.width - 0.5)
    ax.set_ylim(-0.5, env.height - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()

    # Draw all cells
    for row in range(env.height):
        for col in range(env.width):
            pos = (row, col)

            # Determine cell color and properties
            if pos in env.walls:
                # Walls: black boxes
                color = 'black'
                edgecolor = 'black'
            elif pos == env.goal_pos:
                # Goal: light green
                color = '#90EE90'
                edgecolor = 'darkgreen'
            elif pos in env.negative_reward_cells:
                # Negative reward region: light red/pink
                color = '#FFB6C1'
                edgecolor = 'darkred'
            elif pos in env.hallway_states:
                # Hallway: light yellow
                color = '#FFFACD'
                edgecolor = 'orange'
            elif pos == env.start_pos:
                # Start: light blue
                color = '#ADD8E6'
                edgecolor = 'blue'
            else:
                # Normal cells: white
                color = 'white'
                edgecolor = 'gray'

            # Draw cell
            rect = plt.Rectangle(
                (col - 0.5, row - 0.5), 1, 1,
                facecolor=color,
                edgecolor=edgecolor,
                linewidth=1.5
            )
            ax.add_patch(rect)

            # Add reward text (skip walls)
            if pos not in env.walls and show_rewards:
                reward = env._get_reward(pos)
                if reward != 0:
                    reward_text = f"{reward:+.1f}" if reward != int(reward) else f"{int(reward):+d}"
                    # Position reward in bottom-right corner
                    ax.text(
                        col + 0.35, row + 0.35,
                        reward_text,
                        ha='right', va='bottom',
                        fontsize=8,
                        color='darkred' if reward < 0 else 'darkgreen',
                        fontweight='bold'
                    )

    # Add labels for special positions
    # Start position: 'S' in blue
    ax.text(
        env.start_pos[1], env.start_pos[0],
        'S',
        ha='center', va='center',
        fontsize=16, fontweight='bold',
        color='blue'
    )

    # Goal position: 'G' in green
    ax.text(
        env.goal_pos[1], env.goal_pos[0],
        'G',
        ha='center', va='center',
        fontsize=16, fontweight='bold',
        color='darkgreen'
    )

    # Hallway positions: 'H' in orange
    for i, h_pos in enumerate(env.hallway_states):
        # Don't overwrite S or G
        if h_pos != env.start_pos and h_pos != env.goal_pos:
            ax.text(
                h_pos[1], h_pos[0],
                'H',
                ha='center', va='center',
                fontsize=14, fontweight='bold',
                color='darkorange'
            )

    # Set title and remove axis ticks
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.set_xticks(range(env.width))
    ax.set_yticks(range(env.height))
    ax.set_xticklabels([str(i) for i in range(env.width)], fontsize=8)
    ax.set_yticklabels([str(i) for i in range(env.height)], fontsize=8)
    ax.set_xlabel('Column', fontsize=10)
    ax.set_ylabel('Row', fontsize=10)

    return fig, ax


def create_legend():
    """Create a legend for the environment visualization."""
    legend_elements = [
        mpatches.Patch(facecolor='black', edgecolor='black', label='Wall'),
        mpatches.Patch(facecolor='#ADD8E6', edgecolor='blue', label='Start (S)'),
        mpatches.Patch(facecolor='#90EE90', edgecolor='darkgreen', label='Goal (G) [+1]'),
        mpatches.Patch(facecolor='#FFFACD', edgecolor='orange', label='Hallway (H)'),
        mpatches.Patch(facecolor='#FFB6C1', edgecolor='darkred', label='Negative Reward [-1]'),
        mpatches.Patch(facecolor='white', edgecolor='gray', label='Empty [0]'),
    ]
    return legend_elements


def visualize_two_room(save_path: Optional[str] = None):
    """
    Visualize the Two-Room GridWorld.

    Args:
        save_path: Path to save figure (optional)

    Returns:
        matplotlib Figure
    """
    env = TwoRoomGridWorld()

    fig, ax = plt.subplots(figsize=(14, 8))

    visualize_environment(
        env, ax,
        title=f"Two-Room GridWorld ({env.height}x{env.width}, {env.n_states} states)",
        show_rewards=True
    )

    # Add legend
    legend_elements = create_legend()
    ax.legend(
        handles=legend_elements,
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=9
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def visualize_four_room(save_path: Optional[str] = None):
    """
    Visualize the Four-Room GridWorld.

    Args:
        save_path: Path to save figure (optional)

    Returns:
        matplotlib Figure
    """
    env = FourRoomGridWorld()

    fig, ax = plt.subplots(figsize=(12, 12))

    visualize_environment(
        env, ax,
        title=f"Four-Room GridWorld ({env.height}x{env.width}, {env.n_states} states)",
        show_rewards=True
    )

    # Add legend
    legend_elements = create_legend()
    ax.legend(
        handles=legend_elements,
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=9
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def visualize_both_environments(save_path: Optional[str] = None):
    """
    Visualize both environments side by side.

    Args:
        save_path: Path to save figure (optional)

    Returns:
        matplotlib Figure
    """
    fig = plt.figure(figsize=(20, 10))

    # Two-Room GridWorld (left)
    ax1 = fig.add_subplot(1, 2, 1)
    env1 = TwoRoomGridWorld()
    visualize_environment(
        env1, ax1,
        title=f"Two-Room GridWorld\n({env1.height}x{env1.width}, {env1.n_states} states)",
        show_rewards=True
    )

    # Four-Room GridWorld (right)
    ax2 = fig.add_subplot(1, 2, 2)
    env2 = FourRoomGridWorld()
    visualize_environment(
        env2, ax2,
        title=f"Four-Room GridWorld\n({env2.height}x{env2.width}, {env2.n_states} states)",
        show_rewards=True
    )

    # Add shared legend at bottom
    legend_elements = create_legend()
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=6,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=10
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def print_environment_info(env, name: str):
    """Print detailed information about an environment."""
    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(f"Grid size: {env.height} x {env.width}")
    print(f"Total states: {env.n_states}")
    print(f"Start position: {env.start_pos} (state {env.start_state})")
    print(f"Goal position: {env.goal_pos} (state {env.goal_state})")
    print(f"Hallway positions: {env.hallway_states}")
    print(f"Number of walls: {len(env.walls)}")
    print(f"Number of negative reward cells: {len(env.negative_reward_cells)}")
    print(f"Discount factor (gamma): {env.gamma}")
    print(f"Goal reward: {env.goal_reward}")
    print(f"Step reward: {env.step_reward}")
    print(f"Negative reward: {env.negative_reward}")
    if hasattr(env, 'stochastic'):
        print(f"Stochastic: {env.stochastic}")
        if env.stochastic:
            print(f"Success probability: {env.success_prob}")


def main():
    """Generate environment visualizations."""
    # Ensure figures directory exists
    figures_dir = Path(__file__).parent.parent / "figures"
    figures_dir.mkdir(exist_ok=True)

    # Print environment information
    env1 = TwoRoomGridWorld()
    print_environment_info(env1, "Two-Room GridWorld")

    env2 = FourRoomGridWorld()
    print_environment_info(env2, "Four-Room GridWorld")

    # Generate individual visualizations
    print("\nGenerating visualizations...")

    visualize_two_room(save_path=str(figures_dir / "two_room_env.png"))
    visualize_four_room(save_path=str(figures_dir / "four_room_env.png"))
    visualize_both_environments(save_path=str(figures_dir / "environments.png"))

    print("\nDone! Generated figures:")
    print(f"  - {figures_dir / 'two_room_env.png'}")
    print(f"  - {figures_dir / 'four_room_env.png'}")
    print(f"  - {figures_dir / 'environments.png'}")

    plt.show()


if __name__ == "__main__":
    main()
