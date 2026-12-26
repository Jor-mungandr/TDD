"""Sweep small-AP RF chain count with the hybrid CMT precoder on saved tracks."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from channels import basis, device_design, make, np, phase_rotations, reset
from settings import W
from scipy.linalg import dft, qr


def dft_fill(env):
    """Keep existing served-user beams and fill spare small-AP chains."""
    base = env._build_rf_matrix
    grid = np.kron(dft(8, scale="sqrtn"), dft(8, scale="sqrtn"))

    def build(device, users, *args, **kwargs):
        rf = base(device, users, *args, **kwargs)
        count = len(users)
        if device != "bs" and count < rf.shape[1]:
            subspace = np.linalg.qr(rf[:, :count])[0]
            projected = grid - subspace @ (subspace.conj().T @ grid)
            _, _, pivots = qr(projected, mode="economic", pivoting=True)
            rf[:, count:] = grid[:, pivots[:rf.shape[1] - count]]
        return rf

    env._build_rf_matrix = build


def replay(job):
    path, n_rf, stride, covariance_scale, fill = job
    env = make(small_side=8, n_rf_ap=n_rf)
    env.set_interference_scale(covariance_scale)
    if fill == "dft":
        env.rf_fill_mode = "mute"
        dft_fill(env)
    env.beamwidth_values = list(W)
    pairs = [(i, i) for i in range(len(W))]
    for device in ("bs", "ap_0"):
        env._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(W[j], W[i]) for i, j in pairs], [env.channel.get_rf_count(device)]
        )
    tables = basis(env, pairs)
    with np.load(path) as track:
        assert int(track["total_aps"]) == 24 and int(track["num_users"]) == 16
        assert np.isclose(track["dt"], env.channel.dt)
        env.external_trajectory = track["user_pos_seq"]
        env.traj_max_len = len(env.external_trajectory)
        env.external_channel_seed = int(track["episode_rng_seed"])
        reset(env, int(track["gen_seed"]))
    rows = []
    for frame in range(env.traj_max_len - 1):
        if frame % stride:
            env._generate_channels(advance=True)
            continue
        assert all(len(v) == 6 for v in env.scene.user_serving_devices.values())
        rotation = phase_rotations(env, [0.1])
        designs = []
        for i, device in enumerate(env.device_keys):
            users = env.scene.device_served_users[device]
            if not users:
                continue
            assert len(users) == 16 if i == 0 else len(users) <= n_rf
            idx, rf, _, precoder, power, stream_power = device_design(
                env, device, users, tables[i]
            )
            assert rf.shape == (256, 16) if i == 0 else rf.shape == (64, n_rf)
            shares = np.stack([
                stream_power / stream_power.sum(axis=1, keepdims=True),
                np.broadcast_to(stream_power[3] / stream_power[3].sum(), stream_power.shape),
                np.full_like(stream_power, 1 / len(users)),
            ])
            weights = precoder[None] * (
                np.sqrt(power * shares / stream_power[None]) * rotation[device][0, users]
            )[:, :, None, :]
            np.testing.assert_allclose((abs(weights) ** 2).sum(axis=(-2, -1)), power)
            designs.append((i, idx, users, power, weights))
        env._generate_channels(advance=True)
        assert np.allclose(env.user_pos_all, env.external_trajectory[frame + 1])
        main = np.zeros((3, len(W), 16, 16), complex)
        small = np.zeros_like(main)
        radiation = np.zeros((2, 3, len(W), 16))
        for i, idx, users, _, weights in designs:
            h, j = (np.stack([v[key][idx].ravel().conj() for v in env.current_channels.values()])
                    / np.sqrt(env.channel.noise_power) for key in ("h", "h_tilde"))
            signal = main if i == 0 else small
            signal[..., users] += h @ weights
            radiation[int(i != 0)] += (abs(j @ weights) ** 2).sum(axis=-1)

        for db_bs, db_ap in ((0, 0), (10, 10), (20, 20), (0, 10), (10, 0)):
            scale = 10 ** (np.array([db_bs, db_ap]) / 20)
            signal = abs(scale[0] * main + scale[1] * small) ** 2
            desired = signal.diagonal(axis1=-2, axis2=-1).copy()
            signal[..., range(16), range(16)] = 0
            interference = signal.sum(axis=-1)
            j = (scale[:, None, None, None] ** 2 * radiation).sum(axis=0)
            for suppression in (0, 3, 6, 9, 12, 18, 30, np.inf):
                rates = np.log2(1 + desired / (1 + interference + j * 10 ** (-suppression / 10)))
                for allocation, values in zip(("native", "reference_008", "equal"), rates.sum(axis=-1)):
                    for width, se in zip(W, values):
                        rows.append((path.name, frame, n_rf, covariance_scale, fill, allocation, width,
                                     15 + db_bs, 10 + db_ap, suppression, se))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("--rf", nargs="+", type=int, default=[4, 8, 12, 16, 32])
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--covariance-scale", nargs="+", type=float, default=[0.003])
    parser.add_argument("--fill", choices=["neighbor", "dft"], default="neighbor")
    args = parser.parse_args()
    if args.stride < 1 or not all(4 <= n <= 64 for n in args.rf):
        parser.error("stride must be positive and RF chain counts must be between 4 and 64")
    jobs = [(args.track, n, args.stride, scale, args.fill)
            for n in args.rf for scale in args.covariance_scale]
    with args.output.open("w", newline="") as output, ProcessPoolExecutor(3) as pool:
        writer = csv.writer(output)
        writer.writerow(["track", "frame", "rf", "covariance_scale", "fill", "allocation", "width", "bs_dbm",
                         "ap_dbm", "suppression_db", "SE"])
        for (_, n, _, scale, _), rows in zip(jobs, pool.map(replay, jobs)):
            writer.writerows(rows)
            output.flush()
            print(f"RF={n}, covariance_scale={scale}", flush=True)



