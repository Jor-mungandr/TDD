import os
import random

import numpy as np
import matplotlib.pyplot as plt
from env_v import THzPrecodingEnv
from settings import N_AP, N_SMALL, N_UE, LAYOUT, DT, V_MIN, V_MAX


def save_episode_trajectory(
    positions,
    vel_seq,
    pl_seq,
    episode,
    episode_rng_seed,
    gen_seed,
    trajectory_dir,
    num_users,
    num_aps,
    max_steps,
    v_min=None,
    v_max=None,
):
    """
    保存 episode 轨迹：位置、速度、大尺度衰落、信道seed、生成seed与元信息
    兼容baseline评估脚本读取要求：必须包含 user_pos_seq, episode_rng_seed
    新增: 保存速度范围参数 v_min, v_max
    """
    os.makedirs(trajectory_dir, exist_ok=True)
    positions = np.asarray(positions, dtype=np.float32)
    vel_seq = np.asarray(vel_seq, dtype=np.float32)
    pl_seq = np.asarray(pl_seq, dtype=np.float32)

    trajectory_path = os.path.join(trajectory_dir, f"trajectory_ep_{episode:04d}.npz")

    save_dict = {
        "dt": np.float64(DT),
        "layout": LAYOUT,
        "total_aps": np.int64(N_AP),
        "user_pos_seq": positions,
        "user_vel_seq": vel_seq,
        "large_scale_pl_seq": pl_seq,
        "episode_rng_seed": np.int64(episode_rng_seed),
        "gen_seed": np.int64(gen_seed),
        "num_users": np.int64(num_users),
        "num_aps": np.int64(num_aps),
        "max_steps": np.int64(max_steps),
    }

    if v_min is not None and v_max is not None:
        save_dict["v_min"] = np.float64(v_min)
        save_dict["v_max"] = np.float64(v_max)

    np.savez_compressed(trajectory_path, **save_dict)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, max(positions.shape[1], 1)))
    for user_idx in range(positions.shape[1]):
        user_xy = positions[:, user_idx, :2]
        ax.plot(
            user_xy[:, 0],
            user_xy[:, 1],
            color=colors[user_idx % len(colors)],
            linewidth=1.5,
            marker="o",
            markersize=2.5,
            alpha=0.9,
            label=f"UE{user_idx}",
        )
        ax.scatter(
            user_xy[0, 0],
            user_xy[0, 1],
            color=colors[user_idx % len(colors)],
            marker="s",
            s=45,
        )
        ax.scatter(
            user_xy[-1, 0],
            user_xy[-1, 1],
            color=colors[user_idx % len(colors)],
            marker="X",
            s=55,
        )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title(f"User mobility trajectory - Episode {episode}")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    plot_path = os.path.join(trajectory_dir, f"trajectory_ep_{episode:04d}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path, trajectory_path


def generate_trajectory_episode(
    seed,
    episode_rng_seed,
    scenario_mode=N_AP,
    num_users=N_UE,
    mobility_model="constant",
    max_steps=100,
    velocity_hold_steps=50,
    tx_power_bs_dbm=30.0,
    tx_power_ap_dbm=10.0,
    v_min=V_MIN,
    v_max=V_MAX,
    speed_regime_enabled=False,
    speed_switch_period=50,
    speed_regimes=(0.5, 1.0, 2.0),
    speed_regime_mode="random",
):
    """
    严格复刻训练环境的步进逻辑生成轨迹
    Returns:
        pos_seq: [max_steps, num_users, 3]
        vel_seq: [max_steps, num_users, 3]
        pl_seq: [max_steps, num_users, num_aps+1]
        num_aps: int，小型 AP 数量，不含主 AP
        v_min: float, 速度最小值
        v_max: float, 速度最大值
    """
    env = THzPrecodingEnv(
        scenario_mode=scenario_mode,
        num_users=num_users,
        user_dist="random",
        mobility_model=mobility_model,
        max_steps=max_steps,
        seed=seed,
        use_cmt_cache=True,
        external_trajectory=None,
        external_channel_seed=episode_rng_seed,
        velocity_hold_steps=velocity_hold_steps,
        tx_power_bs_dbm=tx_power_bs_dbm,
        tx_power_ap_dbm=tx_power_ap_dbm,
        v_min=v_min,
        v_max=v_max,
        speed_regime_enabled=speed_regime_enabled,
        speed_switch_period=speed_switch_period,
        speed_regimes=speed_regimes,
        speed_regime_mode=speed_regime_mode,
    )

    env.channel.dt = DT
    obs, info = env.reset(seed=seed)
    num_aps = env.num_aps

    pos_seq_list = []
    vel_seq_list = []
    pl_seq_list = []

    pos_seq_list.append(env.user_pos_all.copy())
    vel_seq_list.append(env.channel.mobility.velocities.copy())
    pl_seq_list.append(env.large_scale_pl.copy())

    prev_speed = np.linalg.norm(env.channel.mobility.velocities, axis=1).copy()
    dummy_action = np.zeros(env.action_dim)
    done_flag = False
    t = 0
    while (not done_flag) and (t < max_steps - 1):
        next_obs, reward, done, truncated, info = env.step(dummy_action)
        done_flag = done or truncated
        pos_seq_list.append(env.user_pos_all.copy())
        vel_seq_list.append(env.channel.mobility.velocities.copy())
        pl_seq_list.append(env.large_scale_pl.copy())

        cur_speed = np.linalg.norm(env.channel.mobility.velocities, axis=1)
        if not np.allclose(cur_speed, prev_speed, atol=1e-10):
            print(
                f"  [速度变更] step={t + 1}: 平均速度 {prev_speed.mean():.4f} -> {cur_speed.mean():.4f} m/s, 各UE: {[f'{s:.4f}' for s in cur_speed]}"
            )
            prev_speed = cur_speed.copy()

        t += 1

    pos_seq = np.stack(pos_seq_list, axis=0).astype(np.float32)
    vel_seq = np.stack(vel_seq_list, axis=0).astype(np.float32)
    pl_seq = np.stack(pl_seq_list, axis=0).astype(np.float32)
    return pos_seq, vel_seq, pl_seq, num_aps, v_min, v_max


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--ue", type=int, default=N_UE)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100, help="Number of stored positions")
    parser.add_argument("--out-dir", type=Path, help="Override the generated trajectory directory")
    parser.add_argument("--v", nargs=2, type=float, default=(V_MIN, V_MAX))
    parser.add_argument("--seed", type=int, default=None,
                        help="Base seed for reproducibility. Omit to randomize every run.")
    args = parser.parse_args()
    if not 1 <= args.ue <= 16 or args.episodes < 1 or args.steps < 2 or not 0 <= args.v[0] <= args.v[1]:
        parser.error("Require 1–16 UEs, positive episodes, at least two positions and a valid speed interval")
    num_episodes = args.episodes
    num_users_cfg = args.ue
    ap = N_AP
    mobility = "constant"

    # ===== 混合速度评估：一次评估内覆盖 [V_MIN_CFG, V_MAX_CFG] 的随机速度 ====7
    V_MIN_CFG, V_MAX_CFG = args.v
    # True : 每个 episode 分到一段速度子区间(分层采样, 全范围覆盖更均匀)
    # False: 每个 episode 都在整个 [V_MIN_CFG, V_MAX_CFG] 内随机(每集速度分布相同)
    STRATIFIED = False

    def episode_speed_range(ep_idx):
        """返回第 ep_idx 个 episode 的速度采样区间 (v_lo, v_hi)。"""
        if not STRATIFIED:
            return float(V_MIN_CFG), float(V_MAX_CFG)
        span = (V_MAX_CFG - V_MIN_CFG) / max(num_episodes, 1)
        return (
            float(V_MIN_CFG + span * ep_idx),
            float(V_MIN_CFG + span * (ep_idx + 1)),
        )

    num_aps_cfg = N_SMALL
    out_dir = f"./gen_trajectories_nu{num_users_cfg}_nap{num_aps_cfg}_v{V_MIN_CFG}_v{V_MAX_CFG}"
    out_dir = args.out_dir or out_dir
    os.makedirs(out_dir, exist_ok=True)

    if args.seed is None:
        traj_base = random.SystemRandom().randint(0, 10_000_000)
        ch_base = random.SystemRandom().randint(0, 10_000_000)
        print(f"本次随机 seed: traj_base={traj_base}, ch_base={ch_base} "
              f"(用 --seed {traj_base} 可复现)")
    else:
        traj_base = args.seed
        ch_base = args.seed + 1_000_000
        print(f"本次固定 seed: traj_base={traj_base}, ch_base={ch_base}")

    for ep_idx in range(num_episodes):
        traj_seed = traj_base + ep_idx
        ch_seed = ch_base + ep_idx
        v_lo, v_hi = episode_speed_range(ep_idx)

        pos_sequence, vel_sequence, pl_sequence, num_aps_cfg, _, _ = (
            generate_trajectory_episode(
                seed=traj_seed,
                episode_rng_seed=ch_seed,
                scenario_mode=ap,
                num_users=num_users_cfg,
                mobility_model=mobility,
                max_steps=args.steps,
                velocity_hold_steps=50,
                v_min=v_lo,
                v_max=v_hi,
                speed_regime_enabled=False,
            )
        )
        speeds = np.linalg.norm(vel_sequence[:, :, :2], axis=-1)
        print(
            f"ep {ep_idx}, pos shape={pos_sequence.shape}, "
            f"speed range=[{speeds.min():.3f}, {speeds.max():.3f}] m/s, "
            f"mean={speeds.mean():.3f} m/s"
        )

        png_path, npz_path = save_episode_trajectory(
            positions=pos_sequence,
            vel_seq=vel_sequence,
            pl_seq=pl_sequence,
            episode=ep_idx,
            episode_rng_seed=ch_seed,
            gen_seed=traj_seed,
            trajectory_dir=out_dir,
            num_users=num_users_cfg,
            num_aps=num_aps_cfg,
            max_steps=len(pos_sequence),
            v_min=V_MIN_CFG,
            v_max=V_MAX_CFG,
        )
        print(f"saved npz: {npz_path}, plot: {png_path}")