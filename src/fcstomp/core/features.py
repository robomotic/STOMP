"""
Feature Representations

Provides various feature representations for states and state-action pairs.
The paper uses tabular (one-hot) features for the gridworld experiments.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class FeatureFunction(ABC):
    """
    Abstract base class for feature functions.

    A feature function maps states (or state-action pairs) to feature vectors.
    """

    def __init__(self, n_features: int):
        """
        Initialize feature function.

        Args:
            n_features: Dimension of feature vectors
        """
        self.n_features = n_features

    @abstractmethod
    def __call__(self, state: int, action: Optional[int] = None) -> np.ndarray:
        """
        Compute feature vector for state (or state-action pair).

        Args:
            state: State index
            action: Optional action index

        Returns:
            Feature vector of shape (n_features,)
        """
        pass

    def get_zero_vector(self) -> np.ndarray:
        """Return a zero feature vector (for terminal states)."""
        return np.zeros(self.n_features, dtype=np.float64)


class TabularFeatures(FeatureFunction):
    """
    Tabular (one-hot) feature representation.

    Each state is represented by a one-hot vector where only the
    component corresponding to that state is 1.

    This is the representation used in the paper's gridworld experiments:
        x(s) ∈ ℝ^d where d = |S| (number of states)
        x_i(s) = 1 if i = s, else 0
    """

    def __init__(self, n_states: int):
        """
        Initialize tabular features.

        Args:
            n_states: Number of states (feature dimension)
        """
        super().__init__(n_features=n_states)
        self.n_states = n_states

    def __call__(self, state: int, action: Optional[int] = None) -> np.ndarray:
        """
        Get one-hot feature vector for state.

        Args:
            state: State index
            action: Ignored for state features

        Returns:
            One-hot vector of shape (n_states,)
        """
        x = np.zeros(self.n_states, dtype=np.float64)
        if 0 <= state < self.n_states:
            x[state] = 1.0
        return x

    def get_feature_index(self, state: int) -> int:
        """Get the feature index that is active for a given state."""
        return state


class StateActionFeatures(FeatureFunction):
    """
    State-action feature representation.

    Creates one-hot vectors for state-action pairs, used for
    policy parameterization in actor-critic methods.

    From the paper (Eq. 11):
        ϕ(s, a) ∈ ℝ^d' where d' = |S| × |A|
    """

    def __init__(self, n_states: int, n_actions: int):
        """
        Initialize state-action features.

        Args:
            n_states: Number of states
            n_actions: Number of actions
        """
        super().__init__(n_features=n_states * n_actions)
        self.n_states = n_states
        self.n_actions = n_actions

    def __call__(self, state: int, action: Optional[int] = None) -> np.ndarray:
        """
        Get one-hot feature vector for state-action pair.

        Args:
            state: State index
            action: Action index (required)

        Returns:
            One-hot vector of shape (n_states * n_actions,)
        """
        if action is None:
            raise ValueError("Action is required for state-action features")

        phi = np.zeros(self.n_features, dtype=np.float64)
        if 0 <= state < self.n_states and 0 <= action < self.n_actions:
            idx = state * self.n_actions + action
            phi[idx] = 1.0
        return phi

    def get_feature_index(self, state: int, action: int) -> int:
        """Get the feature index for a state-action pair."""
        return state * self.n_actions + action

    def get_state_action(self, feature_idx: int) -> Tuple[int, int]:
        """Get state and action from a feature index."""
        state = feature_idx // self.n_actions
        action = feature_idx % self.n_actions
        return state, action


class TileCodingFeatures(FeatureFunction):
    """
    Tile coding feature representation.

    A more general feature representation that can handle continuous
    state spaces through discretization with overlapping tilings.

    Not used in the paper's experiments but provided for extensibility.
    """

    def __init__(
        self,
        state_ranges: list,
        n_tilings: int = 8,
        tiles_per_dim: int = 8,
    ):
        """
        Initialize tile coding.

        Args:
            state_ranges: List of (min, max) for each state dimension
            n_tilings: Number of overlapping tilings
            tiles_per_dim: Number of tiles per dimension per tiling
        """
        self.state_dim = len(state_ranges)
        self.state_ranges = np.array(state_ranges)
        self.n_tilings = n_tilings
        self.tiles_per_dim = tiles_per_dim

        # Total features = n_tilings * tiles_per_dim^state_dim
        n_features = n_tilings * (tiles_per_dim ** self.state_dim)
        super().__init__(n_features=n_features)

        # Compute tile widths
        self.tile_widths = (self.state_ranges[:, 1] - self.state_ranges[:, 0]) / tiles_per_dim

        # Compute tiling offsets
        self.offsets = np.zeros((n_tilings, self.state_dim))
        for i in range(n_tilings):
            self.offsets[i] = -i * self.tile_widths / n_tilings

    def __call__(self, state: np.ndarray, action: Optional[int] = None) -> np.ndarray:
        """
        Get tile coding feature vector.

        Args:
            state: Continuous state vector
            action: Ignored

        Returns:
            Binary feature vector
        """
        if isinstance(state, (int, float)):
            state = np.array([state])

        x = np.zeros(self.n_features, dtype=np.float64)

        for tiling in range(self.n_tilings):
            # Get tile indices for this tiling
            shifted_state = state - self.offsets[tiling]
            tile_indices = np.floor(
                (shifted_state - self.state_ranges[:, 0]) / self.tile_widths
            ).astype(int)

            # Clip to valid range
            tile_indices = np.clip(tile_indices, 0, self.tiles_per_dim - 1)

            # Convert to single index
            idx = tiling * (self.tiles_per_dim ** self.state_dim)
            for d in range(self.state_dim):
                idx += tile_indices[d] * (self.tiles_per_dim ** (self.state_dim - 1 - d))

            if 0 <= idx < self.n_features:
                x[int(idx)] = 1.0

        return x
