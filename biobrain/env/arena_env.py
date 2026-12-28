"""biobrain.env.arena_env — compatibility facade delegating to biobrain.adapters.arc.env."""

from __future__ import annotations

from biobrain.adapters.arc.env import (
    ArenaEnv,
    VALID_MODES,
    _obs_to_frame_dict,
    action_to_game_action,
    make_arcade,
)

__all__ = [
    "ArenaEnv",
    "VALID_MODES",
    "_obs_to_frame_dict",
    "action_to_game_action",
    "make_arcade",
]
