from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from channels import np
from settings import DT, LAYOUT
from trajectory_v2 import generate_trajectory_episode

ROOT = Path("offline_center/trajectories")


def generate(i):
    ROOT.mkdir(parents=True, exist_ok=True)
    pos, vel, pl, n, lo, hi = generate_trajectory_episode(
        42 + i, 54213 + i, tx_power_bs_dbm=15, max_steps=200
    )
    np.savez(
        ROOT / f"trajectory_ep_{i:04}.npz",
        user_pos_seq=pos,
        user_vel_seq=vel,
        large_scale_pl_seq=pl,
        gen_seed=42 + i,
        episode_rng_seed=54213 + i,
        dt=DT,
        layout=LAYOUT,
        total_aps=n + 1,
        num_aps=n,
        num_users=16,
        max_steps=len(pos),
        v_min=lo,
        v_max=hi,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(generate, range(5)))