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

    n_serving = int(rng.integers(max(1, min_serving), min(max_uavs, max_serving) + 1))
    serving_ids = rng.choice(max_uavs, size=n_serving, replace=False).tolist()
    return make_status(max_uavs, serving_ids)


def safe_random_active_actions(env: VariableUAVEnv, obs: dict, rng: np.random.Generator) -> np.ndarray:
    active_ids = obs["active_uav_ids"]
    actions = np.zeros((len(active_ids), 2), dtype=np.float32)

    for k, uid in enumerate(active_ids):
        pos = env.world.uav_pos[int(uid)]
        low = np.maximum(-env.move_limit, -pos)
        high = np.minimum(env.move_limit, env.world.world_size - pos)
        actions[k] = rng.uniform(low, high).astype(np.float32)

    return actions


@torch.no_grad()
def policy_active_actions(agent: AttentionSACAgent, obs: dict, *, deterministic: bool) -> np.ndarray:
    action_t, _ = agent.select_action(obs, deterministic=deterministic)
    action_np = action_t.detach().cpu().numpy()
    if action_np.ndim == 3:
        action_np = action_np[0]
    return action_np.astype(np.float32)


def moving_average(x: np.ndarray, window: int = 10) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    window = max(1, min(window, x.size))
    return np.convolve(x, np.ones(window, dtype=np.float32) / window, mode="valid")


def plot_one_curve(values: list[float], save_path: Path, *, title: str, xlabel: str, ylabel: str, ma_window: int = 10) -> None:
    y = np.asarray(values, dtype=np.float32)
    x = np.arange(1, len(y) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    ax.plot(x, y, linewidth=1.0, alpha=0.45, label="raw")
    if len(y) >= ma_window:
        ma = moving_average(y, ma_window)
        ax.plot(np.arange(ma_window, len(y) + 1), ma, linewidth=1.8, label=f"MA-{ma_window}")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.legend()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_training_plots(out_dir: Path, episode: int, logs: dict[str, list]) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_one_curve(logs["episode_return"], fig_dir / f"episode_return_ep_{episode:04d}.png", title="Episode Return", xlabel="episode", ylabel="return")
    plot_one_curve(logs["episode_avg_max_after"], fig_dir / f"avg_max_after_ep_{episode:04d}.png", title="Average Max Backlog After Collection", xlabel="episode", ylabel="avg max_after")
    plot_one_curve(logs["episode_max_max_after"], fig_dir / f"max_max_after_ep_{episode:04d}.png", title="Worst Max Backlog in Episode", xlabel="episode", ylabel="max max_after")
    plot_one_curve(logs["episode_avg_team_max_sum"], fig_dir / f"avg_team_max_sum_ep_{episode:04d}.png", title="Average Team Max Sum", xlabel="episode", ylabel="avg team_max_sum")
    plot_one_curve(logs["episode_oob"], fig_dir / f"oob_ep_{episode:04d}.png", title="Episode OOB Count", xlabel="episode", ylabel="oob count")

    if len(logs["eval_return"]) > 0:
        plot_one_curve(logs["eval_return"], fig_dir / f"eval_return_ep_{episode:04d}.png", title="Evaluation Return", xlabel="eval index", ylabel="eval return")
        plot_one_curve(logs["eval_avg_max_after"], fig_dir / f"eval_avg_max_after_ep_{episode:04d}.png", title="Evaluation Average Max Backlog", xlabel="eval index", ylabel="eval avg max_after")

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


def save_eval_buffer_plots(out_dir: Path, episode: int, eval_history: dict[str, np.ndarray]) -> None:
    eval_dir = out_dir / "eval" / f"ep_{episode:04d}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    step = eval_history["step"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=160)
    axes = axes.ravel()

    axes[0].plot(step, eval_history["max_after"], linewidth=1.0)
    axes[0].set_title("Eval Buffer: System Max Backlog")
    axes[0].set_xlabel("low-level step")
    axes[0].set_ylabel("max_after")

    axes[1].plot(step, eval_history["mean_buffer"], linewidth=1.0)
    axes[1].set_title("Eval Buffer: Mean Backlog")
    axes[1].set_xlabel("low-level step")
    axes[1].set_ylabel("mean buffer")

    axes[2].plot(step, eval_history["total_buffer"], linewidth=1.0)
    axes[2].set_title("Eval Buffer: Total Backlog")
    axes[2].set_xlabel("low-level step")
    axes[2].set_ylabel("total buffer")

    axes[3].plot(step, eval_history["team_max_sum"], linewidth=1.0, label="team_max_sum")
    axes[3].plot(step, eval_history["oob_count"], linewidth=1.0, label="oob_count")
    axes[3].set_title("Eval Service / OOB")
    axes[3].set_xlabel("low-level step")
    axes[3].legend()

    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    fig.savefig(eval_dir / "eval_buffer_timeseries.png", bbox_inches="tight")
    plt.close(fig)

    # Sensor backlog heatmap: rows are time, columns are sensors.
    sensor_buffers = eval_history["sensor_buffers"]
    fig, ax = plt.subplots(figsize=(11, 5), dpi=160)
    im = ax.imshow(sensor_buffers, aspect="auto", origin="lower")
    ax.set_title("Eval Sensor Buffer Evolution")
    ax.set_xlabel("sensor id")
    ax.set_ylabel("low-level step")
    fig.colorbar(im, ax=ax, label="buffer size")
    fig.savefig(eval_dir / "eval_sensor_buffer_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def save_eval_render(out_dir: Path, episode: int, env: VariableUAVEnv, eval_history: dict[str, np.ndarray]) -> None:
    eval_dir = out_dir / "eval" / f"ep_{episode:04d}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    user_pos = env.world.user_pos
    final_buffers = env.world.user_pkts
    world_size = env.world.world_size

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=160)

    ax = axes[0]
    sc = ax.scatter(user_pos[:, 0], user_pos[:, 1], c=final_buffers, s=28, alpha=0.85)
    fig.colorbar(sc, ax=ax, label="final buffer")

    ax.scatter(env.world.airship_pos[0], env.world.airship_pos[1], marker="*", s=180, label="airship")

    for i, traj in enumerate(env.traj):
        traj_arr = np.asarray(traj, dtype=np.float32)
        if traj_arr.shape[0] > 0:
            ax.plot(traj_arr[:, 0], traj_arr[:, 1], linewidth=1.0, alpha=0.75, label=f"uav {i}")
            ax.scatter(traj_arr[-1, 0], traj_arr[-1, 1], s=35)

    ax.set_xlim(0, world_size)
    ax.set_ylim(0, world_size)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Eval Render at Episode {episode}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1]
    top_idx = np.argsort(final_buffers)[-15:][::-1]
    ax.bar(np.arange(len(top_idx)), final_buffers[top_idx])
    ax.set_xticks(np.arange(len(top_idx)))
    ax.set_xticklabels(top_idx.tolist(), rotation=45)
    ax.set_title("Top 15 Final Sensor Buffers")
    ax.set_xlabel("sensor id")
    ax.set_ylabel("buffer size")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    fig.savefig(eval_dir / "eval_render_final.png", bbox_inches="tight")
    plt.close(fig)

    # Also save final raw eval state.
    np.savez(
        eval_dir / "eval_history.npz",
        **eval_history,
        final_user_pos=env.world.user_pos,
        final_user_pkts=env.world.user_pkts,
        final_user_last_visit=env.world.user_last_visit,
        final_uav_pos=env.world.uav_pos,
        final_uav_status=env.world.uav_status,
        traj=np.asarray([np.asarray(t, dtype=np.float32) for t in env.traj], dtype=np.float32),
    )


def save_snapshot(out_dir: Path, episode: int, total_env_steps: int, logs: dict[str, list], agent: AttentionSACAgent) -> None:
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


@torch.no_grad()
def run_eval_episode(
    agent: AttentionSACAgent,
    env_cfg: dict,
    *,
    seed: int,
    min_serving: int,
    max_serving: int | None,
) -> tuple[float, float, VariableUAVEnv, dict[str, np.ndarray]]:
    env = VariableUAVEnv(env_cfg)
    env.world.reset_dyn_rng(seed)
    rng = np.random.default_rng(seed + 1000)
    obs = env.reset(reset_dyn_rng=False)

    ep_return = 0.0

    history = {
        "step": [],
        "reward": [],
        "max_after": [],
        "mean_buffer": [],
        "total_buffer": [],
        "team_max_sum": [],
        "oob_count": [],
        "serving_count": [],
        "sensor_buffers": [],
    }

    done = False
    while not done:
        if env.low_step % env.low_steps_per_high == 0:
            status = random_status(env.max_uavs, rng, min_serving=min_serving, max_serving=max_serving)
            obs = env.set_uav_status(status)

        active_ids = obs["active_uav_ids"]
        active_actions = policy_active_actions(agent, obs, deterministic=True)
        full_action = full_action_from_active(active_actions, active_ids, env.max_uavs)

        obs, reward, done, info = env.step(full_action)

        pkts = env.world.user_pkts.copy()
        ep_return += float(reward)

        history["step"].append(int(env.low_step))
        history["reward"].append(float(reward))
        history["max_after"].append(float(info["max_after"]))
        history["mean_buffer"].append(float(np.mean(pkts)))
        history["total_buffer"].append(float(np.sum(pkts)))
        history["team_max_sum"].append(float(info["team_max_sum"]))
        history["oob_count"].append(float(info["oob_count"]))
        history["serving_count"].append(float(len(info["serving_ids"])))
        history["sensor_buffers"].append(pkts.astype(np.float32))

    eval_history = {
        key: np.asarray(value, dtype=np.float32)
        for key, value in history.items()
        if key != "step"
    }
    eval_history["step"] = np.asarray(history["step"], dtype=np.int64)
    eval_history["sensor_buffers"] = np.asarray(history["sensor_buffers"], dtype=np.float32)

    return ep_return, float(np.mean(eval_history["max_after"])), env, eval_history


@torch.no_grad()
def evaluate_agent(
    agent: AttentionSACAgent,
    env_cfg: dict,
    num_eval_episodes: int,
    base_seed: int,
    min_serving: int,
    max_serving: int | None,
    out_dir: Path | None = None,
    episode: int | None = None,
) -> tuple[float, float]:
    eval_returns = []
    eval_avg_max_after = []

    render_env = None
    render_history = None

    for ep in range(num_eval_episodes):
        ret, avg_max_after, env, history = run_eval_episode(
            agent,
            env_cfg,
            seed=base_seed + ep,
            min_serving=min_serving,
            max_serving=max_serving,
        )

        eval_returns.append(ret)
        eval_avg_max_after.append(avg_max_after)

        if ep == 0:
            render_env = env
            render_history = history

    if out_dir is not None and episode is not None and render_env is not None and render_history is not None:
        save_eval_buffer_plots(out_dir, episode, render_history)
        save_eval_render(out_dir, episode, render_env, render_history)

    return float(np.mean(eval_returns)), float(np.mean(eval_avg_max_after))


def train_one_episode(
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
            status = random_status(env.max_uavs, rng, min_serving=min_serving, max_serving=max_serving)
            obs = env.set_uav_status(status)

        active_ids = obs["active_uav_ids"]

        if total_env_steps < start_env_steps:
            active_actions = safe_random_active_actions(env, obs, rng)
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

    train_cfg = sac_cfg.get("train", {})
    num_episodes = int(train_cfg.get("num_episodes", 200))
    save_interval_episodes = int(train_cfg.get("save_interval_episodes", 10))
    eval_interval_episodes = int(train_cfg.get("eval_interval_episodes", 10))
    eval_episodes = int(train_cfg.get("eval_episodes", 3))

    start_env_steps = int(train_cfg.get("start_env_steps", 5000))
    update_after = int(train_cfg.get("update_after", 5000))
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

    agent = AttentionSACAgent(
        global_dim=obs["global_obs"].shape[0],
        uav_obs_dim=obs["active_uav_obs"].shape[1],
        action_dim=int(model_cfg["action_dim"]),
        move_limit=float(env_cfg["uav"]["move_limit"]),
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
            env,
            agent,
            buffer,
            rng,
            device,
            batch_size,
            update_after,
            update_every,
            updates_per_step,
            start_env_steps,
            total_env_steps,
            min_serving,
            max_serving,
            logs,
        )

        logs["episode_return"].append(ep_info["return"])
        logs["episode_avg_max_after"].append(ep_info["avg_max_after"])
        logs["episode_max_max_after"].append(ep_info["max_max_after"])
        logs["episode_avg_team_max_sum"].append(ep_info["avg_team_max_sum"])
        logs["episode_oob"].append(ep_info["oob"])
        logs["episode_avg_serving"].append(ep_info["avg_serving"])

        if episode % eval_interval_episodes == 0:
            eval_return, eval_avg_max_after = evaluate_agent(
                agent,
                env_cfg,
                eval_episodes,
                10000 + episode * 100,
                min_serving,
                max_serving,
                out_dir=out_dir,
                episode=episode,
            )
            logs["eval_episode"].append(episode)
            logs["eval_return"].append(eval_return)
            logs["eval_avg_max_after"].append(eval_avg_max_after)

        if episode % save_interval_episodes == 0:
            save_snapshot(out_dir, episode, total_env_steps, logs, agent)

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
            msg += f" | eval_return {logs['eval_return'][-1]:10.2f} | eval_max_after {logs['eval_avg_max_after'][-1]:8.2f}"

        print(msg)

    save_snapshot(out_dir, num_episodes, total_env_steps, logs, agent)
    print("Training finished.")
    print(f"results saved in: {out_dir}")


if __name__ == "__main__":
    main()
