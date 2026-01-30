"""
FCSTOMP Gymnasium Environments

Custom gridworld environments for STOMP algorithm experiments.
"""

from gymnasium.envs.registration import register

from fcstomp.envs.base import BaseGridWorld
from fcstomp.envs.two_room import TwoRoomGridWorld
from fcstomp.envs.four_room import FourRoomGridWorld


def register_envs():
    """Register FCSTOMP environments with Gymnasium."""
    register(
        id="TwoRoomGridWorld-v0",
        entry_point="fcstomp.envs:TwoRoomGridWorld",
        max_episode_steps=1000,
    )
    register(
        id="FourRoomGridWorld-v0",
        entry_point="fcstomp.envs:FourRoomGridWorld",
        max_episode_steps=1000,
    )


# Auto-register on import
register_envs()

__all__ = [
    "BaseGridWorld",
    "TwoRoomGridWorld",
    "FourRoomGridWorld",
    "register_envs",
]
