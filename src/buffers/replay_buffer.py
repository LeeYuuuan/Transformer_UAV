from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class Transition:
    global_obs: np.ndarray
    active_uav_obs: np.ndarray
    active_uav_ids: np.ndarray
    active_actions: np.ndarray
    reward: float
    next_global_obs: np.ndarray
    next_active_uav_obs: np.ndarray
    next_active_uav_ids: np.ndarray
    done: bool


class VariableReplayBuffer:
    """
    Replay buffer for variable-number active UAV transitions.

    Transitions are stored without padding.
    Padding is only applied when sampling a training batch.
    """

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed))
        self.storage: list[Transition] = []
        self.pos = 0

    def __len__(self) -> int:
        return len(self.storage)

    def add(
        self,
        obs: dict[str, np.ndarray],
        active_actions: np.ndarray,
        reward: float,
        next_obs: dict[str, np.ndarray],
        done: bool,
    ) -> None:
        transition = Transition(
            global_obs=np.asarray(obs["global_obs"], dtype=np.float32).copy(),
            active_uav_obs=np.asarray(obs["active_uav_obs"], dtype=np.float32).copy(),
            active_uav_ids=np.asarray(obs["active_uav_ids"], dtype=np.int64).copy(),
            active_actions=np.asarray(active_actions, dtype=np.float32).copy(),
            reward=float(reward),
            next_global_obs=np.asarray(next_obs["global_obs"], dtype=np.float32).copy(),
            next_active_uav_obs=np.asarray(next_obs["active_uav_obs"], dtype=np.float32).copy(),
            next_active_uav_ids=np.asarray(next_obs["active_uav_ids"], dtype=np.int64).copy(),
            done=bool(done),
        )

        if len(self.storage) < self.capacity:
            self.storage.append(transition)
        else:
            self.storage[self.pos] = transition
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        if len(self.storage) < batch_size:
            raise ValueError(f"buffer has {len(self.storage)} transitions, cannot sample {batch_size}")

        idx = self.rng.choice(len(self.storage), size=int(batch_size), replace=False)
        batch = [self.storage[i] for i in idx]
        return collate_variable_transitions(batch, device=device)


def collate_variable_transitions(
    batch: list[Transition],
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    batch_size = len(batch)
    global_dim = batch[0].global_obs.shape[0]
    uav_obs_dim = batch[0].active_uav_obs.shape[1]
    action_dim = batch[0].active_actions.shape[1]

    max_n = max(t.active_uav_obs.shape[0] for t in batch)
    next_max_n = max(t.next_active_uav_obs.shape[0] for t in batch)

    global_obs = np.zeros((batch_size, global_dim), dtype=np.float32)
    active_uav_obs = np.zeros((batch_size, max_n, uav_obs_dim), dtype=np.float32)
    active_actions = np.zeros((batch_size, max_n, action_dim), dtype=np.float32)
    mask = np.zeros((batch_size, max_n), dtype=bool)

    reward = np.zeros((batch_size, 1), dtype=np.float32)
    done = np.zeros((batch_size, 1), dtype=np.float32)

    next_global_obs = np.zeros((batch_size, global_dim), dtype=np.float32)
    next_active_uav_obs = np.zeros((batch_size, next_max_n, uav_obs_dim), dtype=np.float32)
    next_mask = np.zeros((batch_size, next_max_n), dtype=bool)

    for b, t in enumerate(batch):
        n = t.active_uav_obs.shape[0]
        next_n = t.next_active_uav_obs.shape[0]

        global_obs[b] = t.global_obs
        active_uav_obs[b, :n] = t.active_uav_obs
        active_actions[b, :n] = t.active_actions
        mask[b, :n] = True

        reward[b, 0] = t.reward
        done[b, 0] = float(t.done)

        next_global_obs[b] = t.next_global_obs
        next_active_uav_obs[b, :next_n] = t.next_active_uav_obs
        next_mask[b, :next_n] = True

    return {
        "global_obs": torch.as_tensor(global_obs, dtype=torch.float32, device=device),
        "active_uav_obs": torch.as_tensor(active_uav_obs, dtype=torch.float32, device=device),
        "active_actions": torch.as_tensor(active_actions, dtype=torch.float32, device=device),
        "mask": torch.as_tensor(mask, dtype=torch.bool, device=device),
        "reward": torch.as_tensor(reward, dtype=torch.float32, device=device),
        "done": torch.as_tensor(done, dtype=torch.float32, device=device),
        "next_global_obs": torch.as_tensor(next_global_obs, dtype=torch.float32, device=device),
        "next_active_uav_obs": torch.as_tensor(next_active_uav_obs, dtype=torch.float32, device=device),
        "next_mask": torch.as_tensor(next_mask, dtype=torch.bool, device=device),
    }
