"""
Four-Room GridWorld Environment

The four-room gridworld from Section 7 of the paper (Figure 6), with:
- Four rooms connected by hallways
- Start state in upper-left room
- Goal state in lower-right room
- Stochastic dynamics (2/3 intended direction, 1/9 each other)
- Optional negative reward region
"""

from typing import Optional, List, Tuple
from fcstomp.envs.base import BaseGridWorld


class FourRoomGridWorld(BaseGridWorld):
    """
    Four-room gridworld environment as described in Sutton et al. (2023).

    Layout (11 rows x 11 cols):
    - Four rooms arranged in 2x2 grid
    - Hallways H1-H4 connecting adjacent rooms
    - Start state in upper-left room
    - Goal state in lower-right room
    - Optional negative reward region in lower-left room

    The environment uses stochastic dynamics by default:
    - 2/3 probability of moving in intended direction
    - 1/9 probability each for other three directions
    """

    def __init__(
        self,
        gamma: float = 0.99,
        stochastic: bool = True,
        success_prob: float = 2/3,
        include_negative_region: bool = True,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the four-room gridworld.

        Args:
            gamma: Discount factor
            stochastic: Whether to use stochastic transitions (default True)
            success_prob: Probability of intended action succeeding
            include_negative_region: Whether to include negative reward area
            render_mode: Rendering mode
        """
        height = 11
        width = 11

        # Build walls
        walls = self._build_walls(height, width)

        # Start in upper-left room, goal in lower-right room
        start_pos = (1, 1)
        goal_pos = (9, 9)

        # Four hallway states (H1-H4 from Figure 6)
        hallway_states = [
            (5, 1),   # H1: Left side, between upper-left and lower-left rooms
            (2, 5),   # H2: Top side, between upper-left and upper-right rooms
            (8, 5),   # H3: Bottom side, between lower-left and lower-right rooms
            (5, 9),   # H4: Right side, between upper-right and lower-right rooms
        ]

        # Negative reward region in lower-left room (optional)
        if include_negative_region:
            negative_reward_cells = self._build_negative_region()
        else:
            negative_reward_cells = []

        super().__init__(
            height=height,
            width=width,
            walls=walls,
            start_pos=start_pos,
            goal_pos=goal_pos,
            negative_reward_cells=negative_reward_cells,
            hallway_states=hallway_states,
            gamma=gamma,
            stochastic=stochastic,
            success_prob=success_prob,
            goal_reward=1.0,
            step_reward=0.0,
            negative_reward=-1.0,
            render_mode=render_mode,
        )

    def _build_walls(self, height: int, width: int) -> List[Tuple[int, int]]:
        """Build the wall configuration for four rooms."""
        walls = []

        # Outer boundary (optional - can be handled by bounds checking)
        # For clarity, we just build internal walls

        # Horizontal wall at row 5 (with hallways at col 1 and col 9)
        for col in range(width):
            if col not in [1, 9]:  # Leave hallways H1 and H4 open
                walls.append((5, col))

        # Vertical wall at col 5 (with hallways at row 2 and row 8)
        for row in range(height):
            if row not in [2, 8]:  # Leave hallways H2 and H3 open
                # Only add if not already a wall (avoid duplicates at intersection)
                if (row, 5) not in walls:
                    walls.append((row, 5))

        return walls

    def _build_negative_region(self) -> List[Tuple[int, int]]:
        """
        Build the negative reward region in lower-left room.

        Based on Figure 6, there's a gray region in the lower-left room.
        """
        negative_cells = []

        # Lower-left room: rows 6-10, cols 0-4
        # Put negative region in part of it
        for row in range(7, 10):
            for col in range(2, 4):
                negative_cells.append((row, col))

        return negative_cells

    def get_hallway_names(self) -> dict:
        """Get mapping of hallway indices to names."""
        return {
            0: "H1 (left)",
            1: "H2 (top)",
            2: "H3 (bottom)",
            3: "H4 (right)",
        }


class FourRoomGridWorldSimple(BaseGridWorld):
    """
    Simplified four-room gridworld without negative reward region.
    """

    def __init__(
        self,
        gamma: float = 0.99,
        stochastic: bool = True,
        success_prob: float = 2/3,
        render_mode: Optional[str] = None,
    ):
        height = 11
        width = 11

        # Build walls
        walls = []
        for col in range(width):
            if col not in [1, 9]:
                walls.append((5, col))
        for row in range(height):
            if row not in [2, 8] and (row, 5) not in walls:
                walls.append((row, 5))

        start_pos = (1, 1)
        goal_pos = (9, 9)
        hallway_states = [(5, 1), (2, 5), (8, 5), (5, 9)]

        super().__init__(
            height=height,
            width=width,
            walls=walls,
            start_pos=start_pos,
            goal_pos=goal_pos,
            negative_reward_cells=[],
            hallway_states=hallway_states,
            gamma=gamma,
            stochastic=stochastic,
            success_prob=success_prob,
            render_mode=render_mode,
        )
