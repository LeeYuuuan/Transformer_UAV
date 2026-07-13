from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from agents.action_adapter import full_action_from_active
from agents.sac import AttentionSACAgent
from buffers.replay_buffer import VariableReplayBuffer
from envs.env import VariableUAVEnv
from envs.world import UAVStatus


# ----------------------------------------------------------------------
# Status / action helpers
# ----------------------------------------------------------------------
def make_status(max_uavs: int, serving_ids: list[int]) -> np.ndarray:
    status = np.full(max_uavs, int(UAVStatus.WAITING), dtype=np.int8)
    status[np.asarray(serving_ids, dtype=np.int64)] = int(UAVStatus.SERVING)
    return status


def random_status(
    max_uavs: int,
    rng: np.random.Generator,
    *,
    min_serving: int = 2,
    max_serving: int | None = None,
) -> np.ndarray:
    if max_serving is None:
        max_serving = max_uavs

    min_serving = max(1, int(min_serving))
    max_serving = min(max_uavs, int(max_serving))

    n_serving = int(rng.integers(min_serving, max_serving + 1))
    serving_ids = rng.choice(max_uavs, size=n_serving, replace=False).tolist()
    return make_status(max_uavs, serving_ids)


def random_active_actions(env: VariableUAVEnv, obs: dict, rng: np.random.Generator) -> np.ndarray:
    n_active = len(obs["active_uav_ids"])
    return rng.uniform(
        -env.move_limit,
        env.move_limit,
        size=(n_active, 2),
    ).astype(np.float32)


@torch.no_grad()
def policy_active_actions(
    agent: AttentionSACAgent,
    obs: dict,
    *,
    deterministic: bool,
) -> np.ndarray:
    action_t, _ = agent.select_action(obs, deterministic=deterministic)
    action_np = action_t.detach().cpu().numpy()

    if action_np.ndim == 3:
        action_np = action_np[0]

    return action_np.astype(np.float32)


# ----------------------------------------------------------------------
# Plot / save helpers
# ----------------------------------------------------------------------
def moving_average(x: np.ndarray, window: int = 10) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    window = max(1, min(window, x.size))
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(x, kernel, mode="valid")


def plot_one_curve(
    values: list[float],
    save_path: Path,
    *,
    title: str,
    ylabel: str,
    ma_window: int = 10,
) -> None:
    y = np.asarray(values, dtype=np.float32)
    x = np.arange(1, len(y) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    ax.plot(x, y, linewidth=1.0, alpha=0.45, label="raw")

    if len(y) >= ma_window:
        ma = moving_average(y, ma_window)
        ma_x = np.arange(ma_window, len(y) + 1)
        ax.plot(ma_x, ma, linewidth=1.8, label=f"MA-{ma_window}")

    ax.set_title(title)
    ax.set_xlabel("episode")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.legend()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_training_plots(out_dir: Path, episode: int, logs: dict[str, list]) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_one_curve(
        logs["episode_return"],
        fig_dir / f"episode_return_ep_{episode:04d}.png",
        title="Episode Return",
        ylabel="return",
    )
    plot_one_curve(
        logs["episode_avg_max_after"],
        fig_dir / f"avg_max_after_ep_{episode:04d}.png",
        title="Average Max Backlog After Collection",
        ylabel="avg max_after",
    )
    plot_one_curve(
        logs["episode_max_max_after"],
        fig_dir / f"max_max_after_ep_{episode:04d}.png",
        title="Worst Max Backlog in Episode",
        ylabel="max max_after",
    )
    plot_one_curve(
        logs["episode_avg_team_max_sum"],
        fig_dir / f"avg_team_max_sum_ep_{episode:04d}.png",
        title="Average Team Max Sum",
        ylabel="avg team_max_sum",
    )
    plot_one_curve(
        logs["episode_oob"],
        fig_dir / f"oob_ep_{episode:04d}.png",
        title="Episode OOB Count",
        ylabel="oob count",
    )

    if len(logs["eval_return"]) > 0:
        plot_one_curve(
            logs["eval_return"],
            fig_dir / f"eval_return_ep_{episode:04d}.png",
            title="Evaluation Return",
            ylabel="eval return",
        )
        plot_one_curve(
            logs["eval_avg_max_after"],
            fig_dir / f"eval_avg_max_after_ep_{episode:04d}.png",
            title="Evaluation Average Max Backlog",
            ylabel="eval avg max_after",
        )

    # Losses are logged by update count, not episode.
    critic = np.asarray(logs["critic_loss"], dtype=np.float32)
    actor = np.asarray(logs["actor_loss"], dtype=np.float32)
    valid = np.isfinite(critic) & np.isfinite(actor)

    if valid.any():
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
        x = np.arange(1, len(critic) + 1)[valid]
        ax.plot(x, critic[valid], linewidth=1.0, alpha=0.7, label="critic_loss")
        ax.plot(x, actor[valid], linewidth=1.0, alpha=0.7, label="actor_loss")
        ax.set_title("SAC Losses")
        ax.set_xlabel("update")
        ax.set_ylabel("loss")
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
        ax.legend()
        fig.savefig(fig_dir / f"loss_ep_{episode:04d}.png", bbox_inches="tight")
        plt.close(fig)

    # Compact summary.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=160)
    axes = axes.ravel()

    series = [
        ("Episode Return", "return", logs["episode_return"]),
        ("Avg Max After", "avg max_after", logs["episode_avg_max_after"]),
        ("Worst Max After", "max max_after", logs["episode_max_max_after"]),
        ("Avg Team Max Sum", "avg team_max_sum", logs["episode_avg_team_max_sum"]),
    ]

    for ax, (title, ylabel, values) in zip(axes, series):
        y = np.asarray(values, dtype=np.float32)
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, linewidth=1.0, alpha=0.45)
        if len(y) >= 10:
            ma = moving_average(y, 10)
            ax.plot(np.arange(10, len(y) + 1), ma, linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    fig.savefig(fig_dir / f"summary_ep_{episode:04d}.png", bbox_inches="tight")
    plt.close(fig)


def save_snapshot(
    *,
    out_dir: Path,
    episode: int,
    total_env_steps: int,
    logs: dict[str, list],
    agent: AttentionSACAgent,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_dir / f"logs_ep_{episode:04d}.npz",
        episode=np.asarray(episode, dtype=np.int64),
        total_env_steps=np.asarray(total_env_steps, dtype=np.int64),
        episode_return=np.asarray(logs["episode_return"], dtype=np.float32),
        episode_avg_max_after=np.asarray(logs["episode_avg_max_after"], dtype=np.float32),
        episode_max_max_after=np.asarray(logs["episode_max_max_after"], dtype=np.float32),
        episode_avg_team_max_sum=np.asarray(logs["episode_avg_team_max_sum"], dtype=np.float32),
        episode_oob=np.asarray(logs["episode_oob"], dtype=np.float32),
        episode_avg_serving=np.asarray(logs["episode_avg_serving"], dtype=np.float32),
        eval_episode=np.asarray(logs["eval_episode"], dtype=np.int64),
        eval_return=np.asarray(logs["eval_return"], dtype=np.float32),
        eval_avg_max_after=np.asarray(logs["eval_avg_max_after"], dtype=np.float32),
        critic_loss=np.asarray(logs["critic_loss"], dtype=np.float32),
        actor_loss=np.asarray(logs["actor_loss"], dtype=np.float32),
        q1_mean=np.asarray(logs["q1_mean"], dtype=np.float32),
        q2_mean=np.asarray(logs["q2_mean"], dtype=np.float32),
        target_q_mean=np.asarray(logs["target_q_mean"], dtype=np.float32),
        log_prob_mean=np.asarray(logs["log_prob_mean"], dtype=np.float32),
    )

    torch.save(
        {
            "episode": episode,
            "total_env_steps": total_env_steps,
            "actor": agent.actor.state_dict(),
            "critic": agent.critic.state_dict(),
            "target_critic": agent.target_critic.state_dict(),
            "actor_opt": agent.actor_opt.state_dict(),
            "critic_opt": agent.critic_opt.state_dict(),
        },
        ckpt_dir / f"ep_{episode:04d}.pt",
    )

    save_training_plots(out_dir, episode, logs)


# ----------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_agent(
    *,
    agent: AttentionSACAgent,
    env_cfg: dict,
    num_eval_episodes: int,
    base_seed: int,
    min_serving: int,
    max_serving: int | None,
) -> tuple[float, float]:
    eval_returns = []
    eval_avg_max_after = []

    for ep in range(num_eval_episodes):
        env = VariableUAVEnv(env_cfg)
        env.world.reset_dyn_rng(base_seed + ep)

        rng = np.random.default_rng(base_seed + 1000 + ep)
        obs = env.reset(reset_dyn_rng=False)

        ep_return = 0.0
        max_after_hist = []

        done = False
        while not done:
            if env.low_step % env.low_steps_per_high == 0:
                status = random_status(
                    env.max_uavs,
                    rng,
                    min_serving=min_serving,
                    max_serving=max_serving,
                )
                obs = env.set_uav_status(status)

            active_ids = obs["active_uav_ids"]
            active_actions = policy_active_actions(agent, obs, deterministic=True)
            full_action = full_action_from_active(active_actions, active_ids, env.max_uavs)

            obs, reward, done, info = env.step(full_action)

            ep_return += float(reward)
            max_after_hist.append(float(info["max_after"]))

        eval_returns.append(ep_return)
        eval_avg_max_after.append(float(np.mean(max_after_hist)))

    return float(np.mean(eval_returns)), float(np.mean(eval_avg_max_after))


def train_one_episode(
    *,
    env: VariableUAVEnv,
    agent: AttentionSACAgent,
    buffer: VariableReplayBuffer,
    rng: np.random.Generator,
    device: str,
    batch_size: int,
    update_after: int,
    update_every: int,
    updates_per_step: int,
    start_env_steps: int,
    total_env_steps: int,
    min_serving: int,
    max_serving: int | None,
    logs: dict[str, list],
) -> tuple[int, dict[str, float]]:
    obs = env.reset(reset_dyn_rng=False)

    ep_return = 0.0
    max_after_hist = []
    team_hist = []
    oob_hist = []
    serving_hist = []

    done = False

    while not done:
        if env.low_step % env.low_steps_per_high == 0:
            status = random_status(
                env.max_uavs,
                rng,
                min_serving=min_serving,
                max_serving=max_serving,
            )
            obs = env.set_uav_status(status)

        active_ids = obs["active_uav_ids"]

        if total_env_steps < start_env_steps:
            active_actions = random_active_actions(env, obs, rng)
        else:
            active_actions = policy_active_actions(agent, obs, deterministic=False)

        full_action = full_action_from_active(active_actions, active_ids, env.max_uavs)
        next_obs, reward, done, info = env.step(full_action)

        buffer.add(obs, active_actions, reward, next_obs, done)

        obs = next_obs
        total_env_steps += 1

        ep_return += float(reward)
        max_after_hist.append(float(info["max_after"]))
        team_hist.append(float(info["team_max_sum"]))
        oob_hist.append(float(info["oob_count"]))
        serving_hist.append(float(len(info["serving_ids"])))

        if len(buffer) >= max(update_after, batch_size) and total_env_steps % update_every == 0:
            for _ in range(updates_per_step):
                batch = buffer.sample(batch_size, device=device)
                update_info = agent.update(batch)

                logs["critic_loss"].append(update_info.critic_loss)
                logs["actor_loss"].append(update_info.actor_loss)
                logs["q1_mean"].append(update_info.q1_mean)
                logs["q2_mean"].append(update_info.q2_mean)
                logs["target_q_mean"].append(update_info.target_q_mean)
                logs["log_prob_mean"].append(update_info.log_prob_mean)

    ep_info = {
        "return": ep_return,
        "avg_max_after": float(np.mean(max_after_hist)),
        "max_max_after": float(np.max(max_after_hist)),
        "avg_team_max_sum": float(np.mean(team_hist)),
        "oob": float(np.sum(oob_hist)),
        "avg_serving": float(np.mean(serving_hist)),
    }

    return total_env_steps, ep_info


def main():
    env_cfg = yaml.safe_load((ROOT / "configs" / "env.yaml").read_text())
    model_cfg = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text())["model"]
    sac_cfg = yaml.safe_load((ROOT / "configs" / "sac.yaml").read_text())["sac"]

    # Defaults are here so this script can run even if sac.yaml has no train section.
    train_cfg = sac_cfg.get("train", {})
    num_episodes = int(train_cfg.get("num_episodes", 200))
    save_interval_episodes = int(train_cfg.get("save_interval_episodes", 20))
    eval_interval_episodes = int(train_cfg.get("eval_interval_episodes", 20))
    eval_episodes = int(train_cfg.get("eval_episodes", 3))

    start_env_steps = int(train_cfg.get("start_env_steps", 2000))
    update_after = int(train_cfg.get("update_after", 1000))
    update_every = int(train_cfg.get("update_every", 1))
    updates_per_step = int(train_cfg.get("updates_per_step", 1))

    min_serving = int(train_cfg.get("min_serving", 2))
    max_serving = train_cfg.get("max_serving", None)
    max_serving = None if max_serving is None else int(max_serving)

    batch_size = int(sac_cfg.get("batch_size", 64))
    buffer_capacity = int(sac_cfg.get("buffer_capacity", 200000))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    rng = np.random.default_rng(int(env_cfg["seeds"]["world_dyn_seed"]))
    torch.manual_seed(0)
    np.random.seed(0)

    env = VariableUAVEnv(env_cfg)
    obs = env.reset(reset_dyn_rng=True)

    global_dim = obs["global_obs"].shape[0]
    uav_obs_dim = obs["active_uav_obs"].shape[1]
    action_dim = int(model_cfg["action_dim"])
    move_limit = float(env_cfg["uav"]["move_limit"])

    agent = AttentionSACAgent(
        global_dim=global_dim,
        uav_obs_dim=uav_obs_dim,
        action_dim=action_dim,
        move_limit=move_limit,
        model_cfg=model_cfg,
        sac_cfg=sac_cfg,
        device=device,
    )

    buffer = VariableReplayBuffer(capacity=buffer_capacity, seed=0)

    run_name = time.strftime("sac_episode_%Y%m%d_%H%M%S")
    out_dir = ROOT / "outputs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    logs = {
        "episode_return": [],
        "episode_avg_max_after": [],
        "episode_max_max_after": [],
        "episode_avg_team_max_sum": [],
        "episode_oob": [],
        "episode_avg_serving": [],
        "eval_episode": [],
        "eval_return": [],
        "eval_avg_max_after": [],
        "critic_loss": [],
        "actor_loss": [],
        "q1_mean": [],
        "q2_mean": [],
        "target_q_mean": [],
        "log_prob_mean": [],
    }

    total_env_steps = 0

    print(f"device: {device}")
    print(f"output dir: {out_dir}")
    print(f"num_episodes: {num_episodes}")
    print(f"episode length: {env.total_low_steps} low-level steps")
    print(f"estimated total env steps: {num_episodes * env.total_low_steps}")

    for episode in range(1, num_episodes + 1):
        total_env_steps, ep_info = train_one_episode(
            env=env,
            agent=agent,
            buffer=buffer,
            rng=rng,
            device=device,
            batch_size=batch_size,
            update_after=update_after,
            update_every=update_every,
            updates_per_step=updates_per_step,
            start_env_steps=start_env_steps,
            total_env_steps=total_env_steps,
            min_serving=min_serving,
            max_serving=max_serving,
            logs=logs,
        )

        logs["episode_return"].append(ep_info["return"])
        logs["episode_avg_max_after"].append(ep_info["avg_max_after"])
        logs["episode_max_max_after"].append(ep_info["max_max_after"])
        logs["episode_avg_team_max_sum"].append(ep_info["avg_team_max_sum"])
        logs["episode_oob"].append(ep_info["oob"])
        logs["episode_avg_serving"].append(ep_info["avg_serving"])

        if episode % eval_interval_episodes == 0:
            eval_return, eval_avg_max_after = evaluate_agent(
                agent=agent,
                env_cfg=env_cfg,
                num_eval_episodes=eval_episodes,
                base_seed=10000 + episode * 100,
                min_serving=min_serving,
                max_serving=max_serving,
            )
            logs["eval_episode"].append(episode)
            logs["eval_return"].append(eval_return)
            logs["eval_avg_max_after"].append(eval_avg_max_after)

        if episode % save_interval_episodes == 0:
            save_snapshot(
                out_dir=out_dir,
                episode=episode,
                total_env_steps=total_env_steps,
                logs=logs,
                agent=agent,
            )

        recent_return = float(np.mean(logs["episode_return"][-10:]))
        recent_max_after = float(np.mean(logs["episode_avg_max_after"][-10:]))
        recent_oob = float(np.mean(logs["episode_oob"][-10:]))

        msg = (
            f"ep {episode:04d} | "
            f"env_steps {total_env_steps:07d} | "
            f"return {ep_info['return']:10.2f} | "
            f"avg10_return {recent_return:10.2f} | "
            f"avg_max_after {ep_info['avg_max_after']:8.2f} | "
            f"avg10_max_after {recent_max_after:8.2f} | "
            f"oob {ep_info['oob']:6.0f} | "
            f"avg10_oob {recent_oob:6.1f} | "
            f"buffer {len(buffer):7d}"
        )

        if len(logs["eval_return"]) > 0 and logs["eval_episode"][-1] == episode:
            msg += (
                f" | eval_return {logs['eval_return'][-1]:10.2f}"
                f" | eval_max_after {logs['eval_avg_max_after'][-1]:8.2f}"
            )

        print(msg)

    save_snapshot(
        out_dir=out_dir,
        episode=num_episodes,
        total_env_steps=total_env_steps,
        logs=logs,
        agent=agent,
    )

    print("Training finished.")
    print(f"results saved in: {out_dir}")


if __name__ == "__main__":
    main()
