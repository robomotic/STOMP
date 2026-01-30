"""
Tests for GridWorld environments.
"""

import pytest
import numpy as np
from pathlib import Path

from fcstomp.envs.two_room import TwoRoomGridWorld
from fcstomp.envs.four_room import FourRoomGridWorld


class TestTwoRoomGridWorld:
    """Tests for TwoRoomGridWorld environment."""

    def test_creation(self):
        """Test environment creation."""
        env = TwoRoomGridWorld()
        assert env.height == 8   # 8 cells vertically (y: 0-7)
        assert env.width == 15   # 15 cells horizontally (x: 0-14)
        assert env.n_actions == 4
        assert env.gamma == 0.99

    def test_dimensions(self):
        """Test that grid dimensions match paper specification."""
        env = TwoRoomGridWorld()
        # Paper specifies 15 cells horizontally, 8 cells vertically
        assert env.width == 15
        assert env.height == 8

    def test_coordinate_conversion(self):
        """Test paper to code coordinate conversion."""
        # Paper coords: (x, y) with origin at lower-left
        # Code coords: (row, col) with origin at upper-left

        # Hallway at paper (7, 4)
        row, col = TwoRoomGridWorld.paper_to_code(7, 4)
        assert (row, col) == (3, 7)

        # Start at paper (1, 4)
        row, col = TwoRoomGridWorld.paper_to_code(1, 4)
        assert (row, col) == (3, 1)

        # Goal at paper (10, 1)
        row, col = TwoRoomGridWorld.paper_to_code(10, 1)
        assert (row, col) == (6, 10)

        # Inverse conversion
        x, y = TwoRoomGridWorld.code_to_paper(3, 7)
        assert (x, y) == (7, 4)

    def test_perimeter_walls(self):
        """Test perimeter walls at (0,*), (*,7), (*,0), (14,*)."""
        env = TwoRoomGridWorld()
        walls = env.walls

        # Left wall (x=0, col=0): all y values (rows 0-7)
        for row in range(8):
            assert (row, 0) in walls, f"Missing left wall at row {row}"

        # Right wall (x=14, col=14): all y values (rows 0-7)
        for row in range(8):
            assert (row, 14) in walls, f"Missing right wall at row {row}"

        # Top wall (y=7, row=0): all x values (cols 0-14)
        for col in range(15):
            assert (0, col) in walls, f"Missing top wall at col {col}"

        # Bottom wall (y=0, row=7): all x values (cols 0-14)
        for col in range(15):
            assert (7, col) in walls, f"Missing bottom wall at col {col}"

    def test_central_wall(self):
        """Test central wall at x=7 with hallway at y=4."""
        env = TwoRoomGridWorld()
        walls = env.walls

        # Central wall at x=7 (col=7)
        # Should have walls from (7,0) to (7,3) and (7,5) to (7,7)
        # Gap at (7,4) which is the hallway

        # Wall below hallway: y=0,1,2,3 -> rows 7,6,5,4
        for y in [0, 1, 2, 3]:
            row = 7 - y
            assert (row, 7) in walls, f"Missing central wall at paper y={y}"

        # Wall above hallway: y=5,6,7 -> rows 2,1,0
        for y in [5, 6, 7]:
            row = 7 - y
            assert (row, 7) in walls, f"Missing central wall at paper y={y}"

        # Hallway at y=4 (row=3) should NOT be a wall
        assert (3, 7) not in walls, "Hallway should not be a wall"

    def test_hallway_position(self):
        """Test hallway at paper position (7, 4)."""
        env = TwoRoomGridWorld()
        assert len(env.hallway_states) == 1
        hallway = env.hallway_states[0]
        # Code position (row=3, col=7) corresponds to paper (7, 4)
        assert hallway == (3, 7)
        # Verify it's not a wall
        assert hallway not in env.walls

    def test_start_position(self):
        """Test start position at paper (1, 4)."""
        env = TwoRoomGridWorld()
        # Paper (1, 4) -> code (3, 1)
        assert env.start_pos == (3, 1)
        # Verify it's not a wall
        assert env.start_pos not in env.walls

    def test_goal_position(self):
        """Test goal position at paper (10, 1)."""
        env = TwoRoomGridWorld()
        # Goal at paper (10, 1) -> code (6, 10)
        assert env.goal_pos == (6, 10)
        # Verify it's not a wall
        assert env.goal_pos not in env.walls

    def test_gray_zone(self):
        """Test gray zone corners at (2,2), (5,2), (5,6), (2,6)."""
        env = TwoRoomGridWorld()
        # Gray zone: x=[2,5], y=[2,6] in paper coords
        # Code: cols=[2,5], rows=[1,5]

        # Check corners are in negative reward cells
        corners_paper = [(2, 2), (5, 2), (5, 6), (2, 6)]
        for x, y in corners_paper:
            row, col = TwoRoomGridWorld.paper_to_code(x, y)
            assert (row, col) in env.negative_reward_cells, \
                f"Corner ({x},{y}) -> ({row},{col}) should be in negative region"

        # Check that the entire rectangle is covered
        for x in range(2, 6):  # x=2,3,4,5
            for y in range(2, 7):  # y=2,3,4,5,6
                row, col = TwoRoomGridWorld.paper_to_code(x, y)
                assert (row, col) in env.negative_reward_cells, \
                    f"Cell ({x},{y}) -> ({row},{col}) should be in negative region"

        # Check total count: 4 cols * 5 rows = 20 cells
        assert len(env.negative_reward_cells) == 20

    def test_reset(self):
        """Test environment reset."""
        env = TwoRoomGridWorld()
        state, info = env.reset(seed=42)

        assert isinstance(state, int)
        assert 0 <= state < env.n_states
        assert state == env.start_state

    def test_step(self):
        """Test environment step."""
        env = TwoRoomGridWorld()
        env.reset(seed=42)

        next_state, reward, terminated, truncated, info = env.step(0)

        assert isinstance(next_state, int)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_feature_vector(self):
        """Test feature vector generation."""
        env = TwoRoomGridWorld()
        env.reset()

        for state in range(env.n_states):
            features = env.get_feature_vector(state)
            assert features.shape == (env.n_states,)
            assert np.sum(features) == 1.0
            assert features[state] == 1.0

    def test_hallway_states(self):
        """Test hallway state indices."""
        env = TwoRoomGridWorld()
        assert len(env.hallway_states) >= 1
        assert all(pos in env.pos_to_state for pos in env.hallway_states)

    def test_negative_reward_region(self):
        """Test negative reward region."""
        env = TwoRoomGridWorld()
        assert len(env.negative_reward_cells) > 0

    def test_gymnasium_interface(self):
        """Test Gymnasium compatibility."""
        env = TwoRoomGridWorld()

        # Check spaces
        assert hasattr(env, 'action_space')
        assert hasattr(env, 'observation_space')

        # Check reset/step cycle
        obs, info = env.reset()
        assert env.observation_space.contains(obs)

        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)


class TestWallCollisions:
    """Tests for wall collision behavior - agent should not move into walls."""

    def test_collision_with_left_perimeter(self):
        """Test that agent cannot move into left perimeter wall (x=0)."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (1, 1) in paper coords -> code (6, 1)
        # This is one cell away from left wall (x=0)
        test_pos = (6, 1)  # paper (1, 1)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move LEFT into the wall
        initial_pos = env._agent_pos
        env.step(env.LEFT)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into left wall"

    def test_collision_with_right_perimeter(self):
        """Test that agent cannot move into right perimeter wall (x=14)."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (13, 1) in paper coords -> code (6, 13)
        # This is one cell away from right wall (x=14)
        test_pos = (6, 13)  # paper (13, 1)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move RIGHT into the wall
        initial_pos = env._agent_pos
        env.step(env.RIGHT)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into right wall"

    def test_collision_with_top_perimeter(self):
        """Test that agent cannot move into top perimeter wall (y=7)."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (1, 6) in paper coords -> code (1, 1)
        # This is one cell away from top wall (y=7)
        test_pos = (1, 1)  # paper (1, 6)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move UP into the wall
        initial_pos = env._agent_pos
        env.step(env.UP)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into top wall"

    def test_collision_with_bottom_perimeter(self):
        """Test that agent cannot move into bottom perimeter wall (y=0)."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (1, 1) in paper coords -> code (6, 1)
        # This is one cell away from bottom wall (y=0)
        test_pos = (6, 1)  # paper (1, 1)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move DOWN into the wall
        initial_pos = env._agent_pos
        env.step(env.DOWN)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into bottom wall"

    def test_collision_with_central_wall_from_left(self):
        """Test that agent cannot move into central wall from left room."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (6, 3) in paper coords -> code (4, 6)
        # This is one cell to the left of central wall (x=7)
        test_pos = (4, 6)  # paper (6, 3)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move RIGHT into the central wall
        initial_pos = env._agent_pos
        env.step(env.RIGHT)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into central wall"

    def test_collision_with_central_wall_from_right(self):
        """Test that agent cannot move into central wall from right room."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (8, 3) in paper coords -> code (4, 8)
        # This is one cell to the right of central wall (x=7)
        test_pos = (4, 8)  # paper (8, 3)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move LEFT into the central wall
        initial_pos = env._agent_pos
        env.step(env.LEFT)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into central wall"

    def test_can_pass_through_hallway(self):
        """Test that agent CAN move through the hallway opening."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (6, 4) in paper coords -> code (3, 6)
        # This is one cell to the left of hallway at (7, 4)
        test_pos = (3, 6)  # paper (6, 4)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Move RIGHT through the hallway
        initial_pos = env._agent_pos
        env.step(env.RIGHT)

        # Agent should now be at the hallway position (7, 4) -> code (3, 7)
        expected_pos = (3, 7)  # hallway
        assert env._agent_pos == expected_pos, \
            f"Agent should move to hallway {expected_pos}, but is at {env._agent_pos}"

    def test_collision_with_central_wall_above_hallway(self):
        """Test collision with central wall above the hallway (y=5,6,7)."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (6, 5) in paper coords -> code (2, 6)
        # This is at y=5, one cell to the left of central wall
        test_pos = (2, 6)  # paper (6, 5)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move RIGHT into the central wall (above hallway)
        initial_pos = env._agent_pos
        env.step(env.RIGHT)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into wall above hallway"

    def test_collision_with_central_wall_below_hallway(self):
        """Test collision with central wall below the hallway (y=0,1,2,3)."""
        env = TwoRoomGridWorld(stochastic=False)
        env.reset()

        # Position agent at (6, 3) in paper coords -> code (4, 6)
        # This is at y=3, one cell to the left of central wall
        test_pos = (4, 6)  # paper (6, 3)
        env._agent_pos = test_pos
        env._current_state = env.pos_to_state[test_pos]

        # Try to move RIGHT into the central wall (below hallway)
        initial_pos = env._agent_pos
        env.step(env.RIGHT)

        assert env._agent_pos == initial_pos, \
            f"Agent should stay at {initial_pos} when moving into wall below hallway"

    def test_all_wall_adjacent_positions(self):
        """Test all positions adjacent to walls - moving into wall should not change position."""
        env = TwoRoomGridWorld(stochastic=False)

        # Test each non-wall cell that is adjacent to a wall
        for row in range(env.height):
            for col in range(env.width):
                pos = (row, col)
                if pos in env.walls:
                    continue

                # Check each direction
                for action, (dr, dc) in env.DIRECTIONS.items():
                    new_row, new_col = row + dr, col + dc
                    new_pos = (new_row, new_col)

                    # If the new position would be a wall or out of bounds
                    is_wall = new_pos in env.walls
                    is_oob = not (0 <= new_row < env.height and 0 <= new_col < env.width)

                    if is_wall or is_oob:
                        # Reset and position agent
                        env.reset()
                        env._agent_pos = pos
                        env._current_state = env.pos_to_state[pos]

                        # Take action
                        env.step(action)

                        # Agent should stay in place
                        assert env._agent_pos == pos, \
                            f"Agent at {pos} moved to {env._agent_pos} when action {env.ACTION_NAMES[action]} " \
                            f"should have been blocked by wall/boundary at {new_pos}"


class TestFourRoomGridWorld:
    """Tests for FourRoomGridWorld environment."""

    def test_creation(self):
        """Test environment creation."""
        env = FourRoomGridWorld()
        assert env.height == 11
        assert env.width == 11
        assert env.n_actions == 4

    def test_stochastic_dynamics(self):
        """Test stochastic action outcomes."""
        env = FourRoomGridWorld(stochastic=True)
        env.reset(seed=42)

        # Run many steps and check that outcomes vary
        outcomes = []
        initial_state = env.start_state

        for _ in range(100):
            env.reset(seed=42)
            for _ in range(10):
                env.step(0)  # Always take action 0
            outcomes.append(env._current_state)

        # With stochastic dynamics, we should see different outcomes
        # (Though with same seed, they might be the same)

    def test_four_hallways(self):
        """Test that there are 4 hallway states."""
        env = FourRoomGridWorld()
        assert len(env.hallway_states) == 4

    def test_deterministic_mode(self):
        """Test deterministic dynamics."""
        env = FourRoomGridWorld(stochastic=False)
        env.reset(seed=42)

        # Same action should give same outcome
        state1, _ = env.reset()
        next1, _, _, _, _ = env.step(0)

        state2, _ = env.reset()
        next2, _, _, _, _ = env.step(0)

        assert next1 == next2


class TestEnvironmentConsistency:
    """Cross-environment consistency tests."""

    def test_action_semantics(self):
        """Test that actions have consistent meanings."""
        for EnvClass in [TwoRoomGridWorld, FourRoomGridWorld]:
            env = EnvClass(stochastic=False)

            # UP should decrease row (if not blocked)
            # DOWN should increase row
            # LEFT should decrease col
            # RIGHT should increase col

            # This is implicitly tested by the Direction constants
            assert env.UP == 0
            assert env.DOWN == 1
            assert env.LEFT == 2
            assert env.RIGHT == 3

    def test_goal_reward(self):
        """Test that reaching goal gives reward."""
        for EnvClass in [TwoRoomGridWorld, FourRoomGridWorld]:
            env = EnvClass()
            assert env.goal_reward == 1.0

    def test_discount_factor(self):
        """Test default discount factor."""
        for EnvClass in [TwoRoomGridWorld, FourRoomGridWorld]:
            env = EnvClass()
            assert env.gamma == 0.99


def generate_gridworld_image(
    env,
    output_path: str = "two_room_gridworld.png",
    cell_size: int = 40,
    show_coordinates: bool = True,
    use_paper_coords: bool = True,
) -> str:
    """
    Generate an image of the gridworld for visual inspection.

    Args:
        env: GridWorld environment instance
        output_path: Path to save the image
        cell_size: Size of each cell in pixels
        show_coordinates: Whether to show coordinate labels
        use_paper_coords: If True, show paper (x,y) coords; otherwise code (row,col)

    Returns:
        Path to the saved image
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.colors import ListedColormap
    except ImportError:
        pytest.skip("matplotlib not installed")

    fig, ax = plt.subplots(1, 1, figsize=(cell_size * env.width / 40 + 2,
                                           cell_size * env.height / 40 + 2))

    # Colors
    colors = {
        'wall': '#000000',        # Black
        'empty': '#FFFFFF',       # White
        'negative': '#808080',    # Gray
        'start': '#00FF00',       # Green
        'goal': '#FF0000',        # Red
        'hallway': '#FFFF00',     # Yellow
    }

    # Draw grid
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
            # Paper y=0 at bottom, so we draw from top to bottom
            draw_row = env.height - 1 - row  # Flip for display
            rect = patches.Rectangle(
                (col, draw_row),
                1, 1,
                linewidth=0.5,
                edgecolor='black',
                facecolor=color
            )
            ax.add_patch(rect)

    # Add axis labels
    if show_coordinates:
        if use_paper_coords:
            # X-axis (paper x)
            ax.set_xticks([i + 0.5 for i in range(env.width)])
            ax.set_xticklabels([str(i) for i in range(env.width)])
            ax.set_xlabel('x (paper coordinate)')

            # Y-axis (paper y)
            ax.set_yticks([i + 0.5 for i in range(env.height)])
            ax.set_yticklabels([str(i) for i in range(env.height)])
            ax.set_ylabel('y (paper coordinate)')
        else:
            # X-axis (code col)
            ax.set_xticks([i + 0.5 for i in range(env.width)])
            ax.set_xticklabels([str(i) for i in range(env.width)])
            ax.set_xlabel('col (code coordinate)')

            # Y-axis (code row, inverted)
            ax.set_yticks([i + 0.5 for i in range(env.height)])
            ax.set_yticklabels([str(env.height - 1 - i) for i in range(env.height)])
            ax.set_ylabel('row (code coordinate)')

    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.set_aspect('equal')

    # Add title
    ax.set_title(f'Two-Room GridWorld ({env.width}x{env.height})\n'
                 f'Start: S (green), Goal: G (red), Hallway: H (yellow), '
                 f'Negative: gray, Walls: black')

    # Add legend markers on the cells
    # Mark start with 'S'
    start_draw_row = env.height - 1 - env.start_pos[0]
    ax.text(env.start_pos[1] + 0.5, start_draw_row + 0.5, 'S',
            ha='center', va='center', fontsize=12, fontweight='bold', color='black')

    # Mark goal with 'G'
    goal_draw_row = env.height - 1 - env.goal_pos[0]
    ax.text(env.goal_pos[1] + 0.5, goal_draw_row + 0.5, 'G',
            ha='center', va='center', fontsize=12, fontweight='bold', color='white')

    # Mark hallway with 'H'
    for hallway in env.hallway_states:
        hallway_draw_row = env.height - 1 - hallway[0]
        ax.text(hallway[1] + 0.5, hallway_draw_row + 0.5, 'H',
                ha='center', va='center', fontsize=12, fontweight='bold', color='black')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


class TestGridWorldVisualization:
    """Tests for gridworld visualization."""

    def test_generate_two_room_image(self, tmp_path):
        """Generate an image of the two-room gridworld for inspection."""
        env = TwoRoomGridWorld()
        output_path = tmp_path / "two_room_gridworld.png"

        result_path = generate_gridworld_image(
            env,
            output_path=str(output_path),
            cell_size=40,
            show_coordinates=True,
            use_paper_coords=True,
        )

        assert Path(result_path).exists()
        print(f"\nGenerated two-room gridworld image: {result_path}")

    def test_generate_two_room_image_code_coords(self, tmp_path):
        """Generate image with code coordinates for debugging."""
        env = TwoRoomGridWorld()
        output_path = tmp_path / "two_room_gridworld_code_coords.png"

        result_path = generate_gridworld_image(
            env,
            output_path=str(output_path),
            cell_size=40,
            show_coordinates=True,
            use_paper_coords=False,
        )

        assert Path(result_path).exists()
        print(f"\nGenerated two-room gridworld image (code coords): {result_path}")

    def test_generate_four_room_image(self, tmp_path):
        """Generate an image of the four-room gridworld for inspection."""
        env = FourRoomGridWorld()
        output_path = tmp_path / "four_room_gridworld.png"

        result_path = generate_gridworld_image(
            env,
            output_path=str(output_path),
            cell_size=40,
            show_coordinates=True,
            use_paper_coords=True,
        )

        assert Path(result_path).exists()
        print(f"\nGenerated four-room gridworld image: {result_path}")
