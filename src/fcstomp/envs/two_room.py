"""
Two-Room GridWorld Environment

The two-room gridworld from Figure 1 of the paper, with:
- A start state in the left room
- A goal state in the right room
- A hallway/bottleneck state connecting the rooms
- A field of negative rewards between start and hallway
- Perimeter walls around the entire grid

Paper description (Section 3, Figure 1):
- 15 cells in width (x: 0-14), 8 cells in height (y: 0-7)
- Coordinate system: (x, y) with origin at lower-left, y increases upward
- Perimeter walls at: (0,*), (*,7), (*,0), (14,*)
- Central wall at x=7: from (7,0) to (7,3) and from (7,5) to (7,7)
- Hallway at (7, 4) - the only opening in the central wall
- Starting state S0 at (1, 4)
- Goal state G at (10, 1) in the right room
- Gray zone corners: (2,2), (5,2), (5,6), (2,6)

Coordinate conversion (paper to code):
- Paper uses (x, y) with origin at lower-left, y increases upward
- Code uses (row, col) with origin at upper-left, row increases downward
- Conversion: row = 7 - y, col = x
- Inverse: y = 7 - row, x = col
"""

from typing import Optional, List, Tuple
from fcstomp.envs.base import BaseGridWorld


class TwoRoomGridWorld(BaseGridWorld):
    """
    Two-room gridworld environment as described in Sutton et al. (2023).

    Layout (8 rows x 15 cols):
    - Total grid: 15 wide x 8 tall (paper coordinates x: 0-14, y: 0-7)
    - Perimeter walls at edges
    - Left room: x=1-6 (interior)
    - Right room: x=8-13 (interior)
    - Central wall at x=7
    - Hallway at (7, 4) in paper coords - the only opening in the wall
    - Start state: (1, 4) in paper coords
    - Goal state: (10, 1) in paper coords - right room interior
    - Gray negative reward region: corners at (2,2), (5,2), (5,6), (2,6)

    Paper coordinates (x, y) with lower-left origin:
    - Hallway: (7, 4)
    - Start: (1, 4)
    - Goal: (10, 1)
    - Width: 15 (x: 0-14), Height: 8 (y: 0-7)

    Code coordinates (row, col) with upper-left origin:
    - row = 7 - y
    - col = x
    """

    def __init__(
        self,
        gamma: float = 0.99,
        stochastic: bool = False,
        success_prob: float = 2/3,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the two-room gridworld.

        Args:
            gamma: Discount factor (default 0.99 as in paper)
            stochastic: Whether to use stochastic transitions
            success_prob: Probability of intended action succeeding
            render_mode: Rendering mode
        """
        # Grid is exactly 15x8 as per paper
        height = 8   # y: 0-7
        width = 15   # x: 0-14

        # Build walls - perimeter + vertical wall at x=7, except hallway
        walls = self._build_walls(height, width)

        # Convert paper coordinates (x, y) to code (row, col)
        # row = 7 - y, col = x

        # Paper: start at (1, 4) -> code (row=3, col=1)
        # Paper: hallway at (7, 4) -> code (row=3, col=7)
        # Paper: goal at (10, 1) -> code (row=6, col=10)

        start_pos = (3, 1)    # Paper: (1, 4)
        goal_pos = (6, 10)    # Paper: (10, 1)
        hallway_states = [(3, 7)]  # Paper: (7, 4)

        # Negative reward region (gray area in Figure 1)
        negative_reward_cells = self._build_negative_region()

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
        """
        Build the wall configuration for two rooms with perimeter.

        Perimeter walls (in paper coords):
        - (0, *): left wall at x=0
        - (14, *): right wall at x=14
        - (*, 0): bottom wall at y=0
        - (*, 7): top wall at y=7

        Central wall at x=7:
        - (7, 0) to (7, 3): below hallway
        - (7, 5) to (7, 7): above hallway
        - Gap at (7, 4): hallway
        """
        walls = []

        # Perimeter walls
        # Top (y=7, row=0): all columns
        for col in range(width):
            walls.append((0, col))
        # Bottom (y=0, row=7): all columns
        for col in range(width):
            walls.append((height - 1, col))
        # Left (x=0, col=0): all rows
        for row in range(height):
            walls.append((row, 0))
        # Right (x=14, col=14): all rows
        for row in range(height):
            walls.append((row, width - 1))

        # Central wall at x=7 (col=7)
        # Hallway is at y=4 -> row = 7 - 4 = 3
        hallway_row = 3
        for row in range(height):
            if row != hallway_row:
                walls.append((row, 7))

        return walls

    def _build_negative_region(self) -> List[Tuple[int, int]]:
        """
        Build the negative reward region.

        Based on Figure 1, the gray region is in the left room.
        Gray zone corners (paper coords): (2,2), (5,2), (5,6), (2,6)
        This defines a rectangle: x=[2,5], y=[2,6]

        In code coords: row = 7 - y, col = x
        - x=2-5 -> cols 2, 3, 4, 5
        - y=2-6 -> rows 5, 4, 3, 2, 1 (i.e., rows 1-5)
        """
        negative_cells = []

        # Region in left room interior
        # Paper: x=2-5, y=2-6
        # Code: cols 2-5, rows 1-5
        for row in range(1, 6):  # rows 1, 2, 3, 4, 5 (paper y=6, 5, 4, 3, 2)
            for col in range(2, 6):  # cols 2, 3, 4, 5 (paper x=2, 3, 4, 5)
                negative_cells.append((row, col))

        return negative_cells

    @staticmethod
    def paper_to_code(x: int, y: int) -> Tuple[int, int]:
        """Convert paper coordinates (x, y) to code coordinates (row, col)."""
        return (7 - y, x)

    @staticmethod
    def code_to_paper(row: int, col: int) -> Tuple[int, int]:
        """Convert code coordinates (row, col) to paper coordinates (x, y)."""
        return (col, 7 - row)


class TwoRoomGridWorldSimple(BaseGridWorld):
    """
    Simplified two-room gridworld without negative reward region.

    Same dimensions as the main TwoRoomGridWorld but no negative rewards.
    Useful for basic testing of the STOMP algorithm.
    """

    def __init__(
        self,
        gamma: float = 0.99,
        stochastic: bool = False,
        success_prob: float = 2/3,
        render_mode: Optional[str] = None,
    ):
        # Grid is exactly 15x8 as per paper
        height = 8   # y: 0-7
        width = 15   # x: 0-14

        # Build walls - perimeter + vertical wall at x=7
        walls = []

        # Perimeter walls
        for col in range(width):
            walls.append((0, col))         # Top (y=7)
            walls.append((height - 1, col))  # Bottom (y=0)
        for row in range(height):
            walls.append((row, 0))         # Left (x=0)
            walls.append((row, width - 1))  # Right (x=14)

        # Vertical wall at x=7 (col=7) with hallway at y=4 (row=3)
        hallway_row = 3
        for row in range(height):
            if row != hallway_row:
                walls.append((row, 7))

        start_pos = (3, 1)     # Paper: (1, 4)
        goal_pos = (6, 10)     # Paper: (10, 1)
        hallway_states = [(3, 7)]  # Paper: (7, 4)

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
