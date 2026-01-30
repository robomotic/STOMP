"""
Base GridWorld Environment

A configurable gridworld environment compatible with OpenAI Gymnasium.
"""

from typing import Any, Optional, Tuple, Dict, List
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class BaseGridWorld(gym.Env):
    """
    Base gridworld environment for STOMP experiments.

    The gridworld consists of cells that can be:
    - Empty (passable)
    - Wall (impassable)
    - Goal (terminal state with reward)
    - Negative reward region

    Actions:
        0: Up
        1: Down
        2: Left
        3: Right

    Attributes:
        height: Grid height
        width: Grid width
        walls: Set of (row, col) wall positions
        start_pos: Starting position (row, col)
        goal_pos: Goal position (row, col)
        negative_reward_cells: Set of cells with -1 reward
        hallway_states: List of hallway/bottleneck state positions
        gamma: Discount factor
        stochastic: Whether actions are stochastic
        success_prob: Probability of moving in intended direction (if stochastic)
    """

    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 10}

    # Action constants
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

    ACTION_NAMES = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}

    # Direction deltas (row, col)
    DIRECTIONS = {
        UP: (-1, 0),
        DOWN: (1, 0),
        LEFT: (0, -1),
        RIGHT: (0, 1),
    }

    def __init__(
        self,
        height: int = 7,
        width: int = 12,
        walls: Optional[List[Tuple[int, int]]] = None,
        start_pos: Tuple[int, int] = (0, 0),
        goal_pos: Tuple[int, int] = (6, 11),
        negative_reward_cells: Optional[List[Tuple[int, int]]] = None,
        hallway_states: Optional[List[Tuple[int, int]]] = None,
        gamma: float = 0.99,
        stochastic: bool = False,
        success_prob: float = 2/3,
        goal_reward: float = 1.0,
        step_reward: float = 0.0,
        negative_reward: float = -1.0,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the gridworld environment.

        Args:
            height: Grid height
            width: Grid width
            walls: List of wall positions (row, col)
            start_pos: Starting position
            goal_pos: Goal position (terminal state)
            negative_reward_cells: Cells with negative reward
            hallway_states: Bottleneck/hallway positions for subtasks
            gamma: Discount factor
            stochastic: If True, actions have probabilistic outcomes
            success_prob: Probability of intended action succeeding
            goal_reward: Reward for reaching goal
            step_reward: Default step reward
            negative_reward: Reward in negative reward cells
            render_mode: Rendering mode
        """
        super().__init__()

        self.height = height
        self.width = width
        self.walls = set(walls) if walls else set()
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.negative_reward_cells = set(negative_reward_cells) if negative_reward_cells else set()
        self.hallway_states = list(hallway_states) if hallway_states else []
        self.gamma = gamma
        self.stochastic = stochastic
        self.success_prob = success_prob
        self.goal_reward = goal_reward
        self.step_reward = step_reward
        self.negative_reward = negative_reward
        self.render_mode = render_mode

        # Compute number of states (non-wall cells)
        self.n_states = height * width - len(self.walls)
        self.n_actions = 4

        # Create state <-> position mappings
        self._build_state_mappings()

        # Define action and observation spaces
        self.action_space = spaces.Discrete(self.n_actions)
        # Observation is the current state index
        self.observation_space = spaces.Discrete(self.n_states)

        # Current state
        self._agent_pos: Optional[Tuple[int, int]] = None
        self._current_state: Optional[int] = None

    def _build_state_mappings(self):
        """Build mappings between state indices and grid positions."""
        self.pos_to_state: Dict[Tuple[int, int], int] = {}
        self.state_to_pos: Dict[int, Tuple[int, int]] = {}

        state_idx = 0
        for row in range(self.height):
            for col in range(self.width):
                pos = (row, col)
                if pos not in self.walls:
                    self.pos_to_state[pos] = state_idx
                    self.state_to_pos[state_idx] = pos
                    state_idx += 1

        # Store hallway state indices
        self.hallway_state_indices = [
            self.pos_to_state[pos] for pos in self.hallway_states
            if pos in self.pos_to_state
        ]

        # Store goal state index
        self.goal_state = self.pos_to_state.get(self.goal_pos)
        self.start_state = self.pos_to_state.get(self.start_pos)

    def _get_next_pos(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """Get the next position given current position and action."""
        delta = self.DIRECTIONS[action]
        new_pos = (pos[0] + delta[0], pos[1] + delta[1])

        # Check bounds and walls
        if (0 <= new_pos[0] < self.height and
            0 <= new_pos[1] < self.width and
            new_pos not in self.walls):
            return new_pos
        return pos  # Stay in place if blocked

    def _get_reward(self, pos: Tuple[int, int]) -> float:
        """Get the reward for transitioning to a position."""
        if pos == self.goal_pos:
            return self.goal_reward
        elif pos in self.negative_reward_cells:
            return self.negative_reward
        return self.step_reward

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        self._agent_pos = self.start_pos
        self._current_state = self.pos_to_state[self._agent_pos]

        info = {
            "position": self._agent_pos,
            "is_hallway": self._agent_pos in self.hallway_states,
        }

        return self._current_state, info

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """
        Take a step in the environment.

        Args:
            action: Action to take (0-3)

        Returns:
            observation: New state index
            reward: Reward received
            terminated: Whether episode ended (reached goal)
            truncated: Whether episode was truncated
            info: Additional information
        """
        assert self._agent_pos is not None, "Environment not reset"

        # Handle stochastic actions
        if self.stochastic:
            actual_action = self._sample_stochastic_action(action)
        else:
            actual_action = action

        # Get next position
        new_pos = self._get_next_pos(self._agent_pos, actual_action)

        # Get reward
        reward = self._get_reward(new_pos)

        # Update state
        self._agent_pos = new_pos
        self._current_state = self.pos_to_state[self._agent_pos]

        # Check termination
        terminated = (self._agent_pos == self.goal_pos)
        truncated = False

        info = {
            "position": self._agent_pos,
            "intended_action": action,
            "actual_action": actual_action,
            "is_hallway": self._agent_pos in self.hallway_states,
        }

        return self._current_state, reward, terminated, truncated, info

    def _sample_stochastic_action(self, intended_action: int) -> int:
        """Sample actual action given intended action with stochasticity."""
        if self.np_random.random() < self.success_prob:
            return intended_action
        else:
            # Uniform over other 3 directions
            other_actions = [a for a in range(4) if a != intended_action]
            return self.np_random.choice(other_actions)

    def get_feature_vector(self, state: Optional[int] = None) -> np.ndarray:
        """
        Get one-hot feature vector for a state (tabular representation).

        Args:
            state: State index (uses current state if None)

        Returns:
            One-hot vector of shape (n_states,)
        """
        if state is None:
            state = self._current_state

        x = np.zeros(self.n_states, dtype=np.float64)
        if state is not None and 0 <= state < self.n_states:
            x[state] = 1.0
        return x

    def get_all_states(self) -> List[int]:
        """Get list of all valid state indices."""
        return list(range(self.n_states))

    def get_hallway_feature_indices(self) -> List[int]:
        """Get feature indices corresponding to hallway states."""
        return self.hallway_state_indices

    def get_transition_probability(
        self,
        state: int,
        action: int,
        next_state: int
    ) -> float:
        """
        Get transition probability P(s'|s, a).

        For deterministic environments, returns 1.0 or 0.0.
        For stochastic environments, returns the appropriate probability.
        """
        pos = self.state_to_pos[state]
        next_pos = self.state_to_pos[next_state]

        if not self.stochastic:
            # Deterministic
            expected_pos = self._get_next_pos(pos, action)
            return 1.0 if expected_pos == next_pos else 0.0
        else:
            # Stochastic
            prob = 0.0
            for a in range(4):
                expected_pos = self._get_next_pos(pos, a)
                if expected_pos == next_pos:
                    if a == action:
                        prob += self.success_prob
                    else:
                        prob += (1 - self.success_prob) / 3
            return prob

    def render(self) -> Optional[str]:
        """Render the environment."""
        if self.render_mode == "ansi" or self.render_mode == "human":
            return self._render_ansi()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()
        return None

    def _render_ansi(self) -> str:
        """Render as ASCII string."""
        lines = []
        for row in range(self.height):
            line = ""
            for col in range(self.width):
                pos = (row, col)
                if pos == self._agent_pos:
                    line += "A"
                elif pos == self.goal_pos:
                    line += "G"
                elif pos in self.walls:
                    line += "#"
                elif pos in self.hallway_states:
                    line += "H"
                elif pos in self.negative_reward_cells:
                    line += "-"
                else:
                    line += "."
            lines.append(line)

        result = "\n".join(lines)
        if self.render_mode == "human":
            print(result)
        return result

    def _render_rgb_array(self) -> np.ndarray:
        """Render as RGB array."""
        cell_size = 20
        img = np.ones((self.height * cell_size, self.width * cell_size, 3), dtype=np.uint8) * 255

        for row in range(self.height):
            for col in range(self.width):
                pos = (row, col)
                y1, y2 = row * cell_size, (row + 1) * cell_size
                x1, x2 = col * cell_size, (col + 1) * cell_size

                if pos in self.walls:
                    img[y1:y2, x1:x2] = [0, 0, 0]  # Black for walls
                elif pos in self.negative_reward_cells:
                    img[y1:y2, x1:x2] = [200, 200, 200]  # Gray for negative reward
                elif pos == self.goal_pos:
                    img[y1:y2, x1:x2] = [0, 255, 0]  # Green for goal
                elif pos in self.hallway_states:
                    img[y1:y2, x1:x2] = [255, 255, 0]  # Yellow for hallway
                elif pos == self._agent_pos:
                    img[y1:y2, x1:x2] = [255, 0, 0]  # Red for agent

        return img

    def close(self):
        """Clean up resources."""
        pass
