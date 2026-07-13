from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from models.attention_actor import AttentionActor
from models.attention_critic import TwinAttentionCritic


@dataclass
class SACUpdateInfo:
    critic_loss: float
    actor_loss: float
    q1_mean: float
    q2_mean: float
    target_q_mean: float
    log_prob_mean: float


class AttentionSACAgent:
    """
    SAC update logic for the attention actor/critic.

    reward_scale is important here because the environment reward can contain
    large backlog and out-of-bound penalties.
    """

    def __init__(
        self,
        *,
        global_dim: int,
        uav_obs_dim: int,
        action_dim: int,
        move_limit: float,
        model_cfg: dict[str, Any],
        sac_cfg: dict[str, Any],
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.gamma = float(sac_cfg.get("gamma", 0.99))
        self.tau = float(sac_cfg.get("tau", 0.005))
        self.alpha = float(sac_cfg.get("alpha", 0.2))
        self.reward_scale = float(sac_cfg.get("reward_scale", 0.01))
        self.max_grad_norm = float(sac_cfg.get("max_grad_norm", 1.0))

        hidden_dim = int(model_cfg.get("hidden_dim", 128))
        n_heads = int(model_cfg.get("n_heads", 4))
        n_layers = int(model_cfg.get("n_layers", 2))

        self.actor = AttentionActor(
            global_dim=global_dim,
            uav_obs_dim=uav_obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            move_limit=move_limit,
        ).to(self.device)

        self.critic = TwinAttentionCritic(
            global_dim=global_dim,
            uav_obs_dim=uav_obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            move_limit=move_limit,
        ).to(self.device)

        self.target_critic = TwinAttentionCritic(
            global_dim=global_dim,
            uav_obs_dim=uav_obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            move_limit=move_limit,
        ).to(self.device)

        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(sac_cfg.get("actor_lr", 1e-4)))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(sac_cfg.get("critic_lr", 1e-4)))

    @torch.no_grad()
    def select_action(self, obs: dict[str, Any], deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        global_obs = torch.as_tensor(obs["global_obs"], dtype=torch.float32, device=self.device)
        active_uav_obs = torch.as_tensor(obs["active_uav_obs"], dtype=torch.float32, device=self.device)
        mask = torch.ones(active_uav_obs.shape[0], dtype=torch.bool, device=self.device)

        action, _, mean_action = self.actor(global_obs, active_uav_obs, mask, deterministic=deterministic)
        active_action = mean_action if deterministic else action
        return active_action, torch.as_tensor(obs["active_uav_ids"], dtype=torch.long, device=self.device)

    def update(self, batch: dict[str, torch.Tensor]) -> SACUpdateInfo:
        global_obs = batch["global_obs"]
        active_uav_obs = batch["active_uav_obs"]
        active_actions = batch["active_actions"]
        mask = batch["mask"]

        reward = batch["reward"] * self.reward_scale
        done = batch["done"]

        next_global_obs = batch["next_global_obs"]
        next_active_uav_obs = batch["next_active_uav_obs"]
        next_mask = batch["next_mask"]

        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor(
                next_global_obs,
                next_active_uav_obs,
                next_mask,
                deterministic=False,
            )
            next_log_prob_sum = next_log_prob.sum(dim=1, keepdim=True)

            target_q1, target_q2 = self.target_critic(
                next_global_obs,
                next_active_uav_obs,
                next_actions,
                next_mask,
            )
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob_sum
            backup = reward + (1.0 - done) * self.gamma * target_q
            backup = torch.nan_to_num(backup, nan=0.0, posinf=1e6, neginf=-1e6)

        q1, q2 = self.critic(global_obs, active_uav_obs, active_actions, mask)
        critic_loss = F.smooth_l1_loss(q1, backup) + F.smooth_l1_loss(q2, backup)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.max_grad_norm)
        self.critic_opt.step()

        new_actions, log_prob, _ = self.actor(global_obs, active_uav_obs, mask, deterministic=False)
        log_prob_sum = log_prob.sum(dim=1, keepdim=True)

        q1_pi, q2_pi = self.critic(global_obs, active_uav_obs, new_actions, mask)
        q_pi = torch.min(q1_pi, q2_pi)

        actor_loss = (self.alpha * log_prob_sum - q_pi).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.max_grad_norm)
        self.actor_opt.step()

        self.soft_update_target()

        return SACUpdateInfo(
            critic_loss=float(critic_loss.item()),
            actor_loss=float(actor_loss.item()),
            q1_mean=float(q1.mean().item()),
            q2_mean=float(q2.mean().item()),
            target_q_mean=float(backup.mean().item()),
            log_prob_mean=float(log_prob_sum.mean().item()),
        )

    @torch.no_grad()
    def soft_update_target(self) -> None:
        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.mul_(1.0 - self.tau)
            target_param.data.add_(self.tau * param.data)
