"""Agents that turn PushT observations into target positions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch

from compass.env_ops import Pose
from compass.policy_loader import ENV_STATE_KEY, STATE_KEY, LoadedPolicy
from compass.se2 import Frame, goal_frame, to_canonical, to_world

ARENA_LIMITS = (0.0, 512.0)


class Agent(Protocol):
    def reset(self) -> None: ...

    def act(self, agent_pos: np.ndarray, keypoints: np.ndarray) -> np.ndarray: ...


class PolicyAgent:
    """The pretrained policy as is, in world coordinates.

    With `noise_seeds`, one per row, each row draws its diffusion noise from its own stream. Two
    rollouts with the same seed then differ only by what happened to them, not by luck.
    """

    def __init__(self, loaded: LoadedPolicy, noise_seeds: Sequence[int] | None = None) -> None:
        self._loaded = loaded
        self._noise_seeds = None if noise_seeds is None else tuple(noise_seeds)
        self._steps = 0

    def reset(self) -> None:
        self._loaded.policy.reset()
        self._steps = 0

    def act(self, agent_pos: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        normalizer = self._loaded.normalizer
        batch = {
            STATE_KEY: self._to_tensor(normalizer.normalize(STATE_KEY, agent_pos)),
            ENV_STATE_KEY: self._to_tensor(normalizer.normalize(ENV_STATE_KEY, keypoints)),
        }
        with torch.inference_mode():
            normalized_action = self._loaded.policy.select_action(batch, noise=self._noise())
        self._steps += 1
        return normalizer.unnormalize_action(normalized_action.detach().cpu().numpy())

    def _noise(self) -> torch.Tensor | None:
        """Noise for this step's plan. The policy only plans every `n_action_steps` steps."""
        config = self._loaded.policy.config
        if self._noise_seeds is None or self._steps % config.n_action_steps:
            return None
        look = self._steps // config.n_action_steps
        shape = (config.horizon, config.action_feature.shape[0])
        rows = [
            np.random.default_rng([seed, look]).normal(size=shape) for seed in self._noise_seeds
        ]
        return self._to_tensor(np.stack(rows))

    def _to_tensor(self, value: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(
            self._loaded.device
        )


class CompassAgent:
    """Shows the inner agent the world as if each episode's goal were the training goal."""

    def __init__(self, inner: Agent, goals: Sequence[Pose]) -> None:
        self._inner = inner
        self.goals: tuple[Pose, ...] = tuple(goals)
        self._frames: tuple[Frame, ...] = tuple(goal_frame(goal) for goal in self.goals)

    def reset(self) -> None:
        self._inner.reset()

    def retarget(self, goals: Sequence[Pose]) -> CompassAgent:
        """A new compass for new goals. The policy's history was seen in the old frame, so it goes."""
        self._inner.reset()
        return CompassAgent(self._inner, goals)

    def act(self, agent_pos: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        if len(agent_pos) != len(self._frames):
            raise ValueError(f"got {len(agent_pos)} episodes for {len(self._frames)} goals")
        canonical_pos = np.stack(
            [to_canonical(frame, row) for frame, row in zip(self._frames, agent_pos, strict=True)]
        )
        canonical_keypoints = np.stack(
            [
                to_canonical(frame, row.reshape(-1, 2)).reshape(-1)
                for frame, row in zip(self._frames, keypoints, strict=True)
            ]
        )
        canonical_action = self._inner.act(canonical_pos, canonical_keypoints)
        world_action = np.stack(
            [
                to_world(frame, row)
                for frame, row in zip(self._frames, np.asarray(canonical_action), strict=True)
            ]
        )
        return np.clip(world_action, *ARENA_LIMITS)
