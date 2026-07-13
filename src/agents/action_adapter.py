from __future__ import annotations

import numpy as np
import torch


def obs_to_torch(obs: dict, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global_obs = torch.as_tensor(obs["global_obs"], dtype=torch.float32, device=device)
    active_uav_obs = torch.as_tensor(obs["active_uav_obs"], dtype=torch.float32, device=device)
    active_uav_ids = torch.as_tensor(obs["active_uav_ids"], dtype=torch.long, device=device)
    return global_obs, active_uav_obs, active_uav_ids


def full_action_from_active(
    active_actions: np.ndarray,
    active_uav_ids: np.ndarray,
    max_uavs: int,
) -> np.ndarray:
    full_action = np.zeros((max_uavs, 2), dtype=np.float32)
    if len(active_uav_ids) > 0:
        full_action[np.asarray(active_uav_ids, dtype=np.int64)] = np.asarray(active_actions, dtype=np.float32)
    return full_action


def full_action_from_actor_output(
    action_tensor: torch.Tensor,
    active_uav_ids: torch.Tensor,
    max_uavs: int,
) -> np.ndarray:
    actions = action_tensor.detach().cpu().numpy()
    ids = active_uav_ids.detach().cpu().numpy()

    if actions.ndim == 3:
        actions = actions[0]
    if ids.ndim == 2:
        ids = ids[0]

    return full_action_from_active(actions, ids, max_uavs)
