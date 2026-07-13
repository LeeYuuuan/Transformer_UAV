from __future__ import annotations

from pathlib import Path

import numpy as np


def render_env(
    env,
    *,
    save_path: str | Path | None = None,
    show: bool = True,
    title: str = "Variable UAV Environment",
    draw_coverage: bool = True,
    sensor_value: str = "pkts",
) -> None:
    import matplotlib.pyplot as plt

    world = env.world
    users = world.user_pos
    uavs = world.uav_pos
    statuses = world.uav_status
    pkts = world.user_pkts
    last_visit = world.user_last_visit

    if sensor_value == "pkts":
        values = pkts
        value_label = "Current packets"
    elif sensor_value == "last_visit":
        values = last_visit
        value_label = "Last visit"
    else:
        raise ValueError(f"sensor_value must be 'pkts' or 'last_visit', got {sensor_value}")

    status_names = {
        0: "SERVING",
        1: "WAITING",
        2: "CHARGING",
        3: "DEAD",
    }

    fig = plt.figure(figsize=(15, 5.6), dpi=160)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.85, 0.85])
    ax_map = fig.add_subplot(gs[0, 0])
    ax_sensor = fig.add_subplot(gs[0, 1])
    ax_hist = fig.add_subplot(gs[0, 2])

    fig.suptitle(title, fontsize=15)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.12, top=0.86, wspace=0.28)

    # ------------------------------------------------------------------
    # Map: sensors, UAV trajectories, current coverage.
    # ------------------------------------------------------------------
    ax_map.set_title("Map / Trajectories")
    ax_map.set_xlim(0, world.world_size)
    ax_map.set_ylim(0, world.world_size)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)

    if users.size > 0:
        sc = ax_map.scatter(
            users[:, 0],
            users[:, 1],
            c=values,
            s=26,
            alpha=0.82,
            edgecolors="none",
            label="Sensors",
            zorder=2,
        )
        cbar = fig.colorbar(sc, ax=ax_map, fraction=0.046, pad=0.035)
        cbar.set_label(value_label)

    ax_map.scatter(
        [world.airship_pos[0]],
        [world.airship_pos[1]],
        marker="*",
        s=180,
        c="gold",
        edgecolors="black",
        linewidths=0.8,
        label="Airship",
        zorder=5,
    )

    cmap = plt.get_cmap("tab10")
    for i in range(env.max_uavs):
        color = cmap(i % 10)
        traj_i = np.asarray(env.traj[i], dtype=np.float32) if i < len(env.traj) else np.zeros((0, 2), dtype=np.float32)

        if traj_i.shape[0] > 1:
            ax_map.plot(traj_i[:, 0], traj_i[:, 1], "-", color=color, linewidth=1.4, alpha=0.9, zorder=3)
            ax_map.plot(traj_i[:, 0], traj_i[:, 1], "o", color=color, markersize=2.8, alpha=0.75, zorder=4)

        status = int(statuses[i])
        marker = "o" if status == 0 else "s"
        alpha = 1.0 if status == 0 else 0.45
        ax_map.scatter(
            [uavs[i, 0]],
            [uavs[i, 1]],
            s=65,
            marker=marker,
            color=color,
            alpha=alpha,
            edgecolors="black",
            linewidths=0.8,
            label=f"UAV{i} {status_names.get(status, status)}",
            zorder=6,
        )

        if draw_coverage and status == 0:
            ax_map.add_patch(
                plt.Circle(
                    (float(uavs[i, 0]), float(uavs[i, 1])),
                    float(env.coverage_radius),
                    edgecolor=color,
                    facecolor=color,
                    alpha=0.13,
                    linewidth=1.2,
                    zorder=1,
                )
            )

    ax_map.set_xlabel("x")
    ax_map.set_ylabel("y")
    ax_map.legend(loc="lower left", fontsize=7.5, framealpha=0.85)

    # ------------------------------------------------------------------
    # Current sensor packets.
    # ------------------------------------------------------------------
    ax_sensor.set_title("Current Sensor Packets")
    if pkts.size > 0:
        ids = np.arange(pkts.size)
        ax_sensor.bar(ids, pkts, width=0.85, alpha=0.9)
        ax_sensor.set_xlim(-0.5, pkts.size - 0.5)
        ax_sensor.set_xlabel("sensor id")
        ax_sensor.set_ylabel("packets")
        ax_sensor.grid(True, axis="y", alpha=0.25, linestyle="--", linewidth=0.6)

        top_k = min(5, pkts.size)
        top_ids = np.argsort(pkts)[-top_k:][::-1]
        text = "\n".join([f"id {i}: {pkts[i]:.0f}" for i in top_ids])
        ax_sensor.text(
            0.98,
            0.98,
            "Top backlog\n" + text,
            ha="right",
            va="top",
            transform=ax_sensor.transAxes,
            fontsize=8,
            bbox=dict(boxstyle="round", alpha=0.12),
        )

    # ------------------------------------------------------------------
    # Step history.
    # ------------------------------------------------------------------
    ax_hist.set_title("Step History")
    n = min(len(env.hist_max_pkt), len(env.hist_cov_max_pkt), len(env.hist_reward))
    if n > 0:
        steps = np.arange(n)
        ax_hist.plot(steps, env.hist_max_pkt[:n], marker="o", markersize=2.5, linewidth=1.2, label="max backlog")
        ax_hist.plot(steps, env.hist_cov_max_pkt[:n], marker="o", markersize=2.5, linewidth=1.2, label="max collected")
        ax_hist.set_xlabel("low-level step")
        ax_hist.set_ylabel("packets")
        ax_hist.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)
        ax_hist.legend(fontsize=8)

        ax2 = ax_hist.twinx()
        ax2.plot(steps, env.hist_reward[:n], linestyle="--", linewidth=1.1, alpha=0.65, label="reward")
        ax2.set_ylabel("reward")
    else:
        ax_hist.text(0.5, 0.5, "No history yet", ha="center", va="center", transform=ax_hist.transAxes)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
