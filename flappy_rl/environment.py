"""Observation encoder and headless adapter for the pinned external simulator."""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
import text_flappy_bird_gym  # Registers TextFlappyBird-screen-v0.

from .agents import State


ENVIRONMENT_ID = "TextFlappyBird-screen-v0"
ENVIRONMENT_OPTIONS = {"height": 15, "width": 20, "pipe_gap": 4}
SIMULATOR_REVISION = "ca2797e9270195313423324c9d0f205f6cbb3d28"


def make_environment() -> gym.Env:
    return gym.make(ENVIRONMENT_ID, **ENVIRONMENT_OPTIONS)


def reset_environment(environment: gym.Env, seed: int) -> tuple[np.ndarray, dict]:
    # The upstream environment calls module-level Python random for pipe gaps.
    # Run one environment at a time per process; policies have separate RNGs.
    random.seed(seed)
    return environment.reset(seed=seed)


def encode_state(screen: np.ndarray) -> State:
    """Preserve the notebook's (horizontal, vertical, absolute y) state bins."""
    height = screen.shape[1]
    players = np.flatnonzero(screen == 1)
    player_x, player_y = divmod(int(players[0]), height) if len(players) else (0, 0)
    y_bin = max(-2, min(2, player_y - height // 2))

    # Axis 0 is x: the simulator's screen is shaped (width, height).
    upcoming = screen[player_x + 1 :] == 2
    columns = np.flatnonzero(np.any(upcoming, axis=1))
    if not len(columns):
        return 7, 0, y_bin
    next_column = int(columns[0])
    distance = next_column + 1
    occupied = np.flatnonzero(upcoming[next_column])
    if len(occupied) == 1:
        return min(7, distance), 0, y_bin

    gap = int(np.argmax(np.diff(occupied)))
    gap_center = (int(occupied[gap]) + int(occupied[gap + 1])) // 2
    distance_bin = distance if distance <= 3 else 3 + (distance - 3) // 2
    return min(7, distance_bin), max(-4, min(4, gap_center - player_y)), y_bin


def trajectory_frame(environment: gym.Env, info: dict, step: int, action: int | None) -> dict:
    """Read display-only coordinates from the simulator; policies see only encoded screens."""
    game = environment.unwrapped._game
    next_pipe = next((pipe for pipe in game.upper_pipes if pipe["x"] >= game.player_x), None)
    gap_top = int(next_pipe["y"]) if next_pipe else None
    return {
        "step": step,
        "y": int(info["player"][1]),
        "pipe_distance": int(next_pipe["x"] - game.player_x) if next_pipe else None,
        "gap_top": gap_top,
        "gap_bottom": gap_top + ENVIRONMENT_OPTIONS["pipe_gap"] if gap_top is not None else None,
        "score": int(info["score"]),
        "action": action,
    }
