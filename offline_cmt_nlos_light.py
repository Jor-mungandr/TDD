"""Paired 20-step hybrid CMT replay with LoS and geometric NLoS channels."""
import argparse
import csv
from pathlib import Path

from channels import basis, device_design, make, np, phase_rotations, reset
from settings import W

WIDTHS = (0.001, 0.08)
STEPS = 20


def replay(path, nlos, rf=4, suppression=(0,)):
    env = make(small_side=8, nlos_enabled=nlos, n_rf_ap=rf)
    env.beamwidth_values = list(W)
    pairs = [(W.index(w), W.index(w)) for w in (*WIDTHS, 0.01)]
    for device in ("bs", "ap_0"):
        env._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(W[j], W[i]) for i, j in pairs], [env.channel.get_rf_count(device)]
        )
    tables = basis(env, pairs)
    with np.load(path) as track:
        assert np.isclose(track["dt"], env.channel.dt)
        env.external_trajectory = track["user_pos_seq"][:STEPS + 1]
        assert len(env.external_trajectory) == STEPS + 1
        env.traj_max_len = len(env.external_trajectory)
        env.external_channel_seed = int(track["episode_rng_seed"])
        reset(env, int(track["gen_seed"]))
    for step in range(STEPS):
        assert all(len(devices) == 6 for devices in env.scene.user_serving_devices.values())
        rotation = phase_rotations(env, [0.1])
        designs = []
        for i, device in enumerate(env.device_keys):
            users = env.scene.device_served_users[device]
            if not users:
                continue
            idx, analog, _, p, power, shares = device_design(env, device, users, tables[i])
            assert analog.shape[1] == (16 if i == 0 else rf)
            assert len(users) <= analog.shape[1]
            target = power * shares[2] / shares[2].sum()
            p = p[:2] * (np.sqrt(target / shares[:2]) * rotation[device][0, users])[:, None, :]
            np.testing.assert_allclose((abs(p) ** 2).sum(axis=(1, 2)), power)
            designs.append((idx, users, p))
        env._generate_channels(advance=True)
        assert np.allclose(env.user_pos_all, env.external_trajectory[step + 1])
        paths = {link["nlos"]["nlos_paths"] for user in env.current_channels.values()
                 for link in user["env_state"].values()}
        assert paths == ({2} if nlos else {0})
        signal = np.zeros((len(WIDTHS), 16, 16), complex)
        reradiation = np.zeros((len(WIDTHS), 16))
        for idx, users, p in designs:
            h, j = (np.stack([v[key][idx].ravel().conj() for v in env.current_channels.values()])
                    / np.sqrt(env.channel.noise_power) for key in ("h", "h_tilde"))
            signal[..., users] += h @ p
            reradiation += (abs(j @ p) ** 2).sum(axis=-1)
        received = abs(signal) ** 2
        desired = received.diagonal(axis1=-2, axis2=-1).copy()
        received[..., range(16), range(16)] = 0
        interference = received.sum(axis=-1)
        for db in suppression:
            residual = reradiation * 10 ** (-db / 10)
            se = np.log2(1 + desired / (1 + residual + interference)).sum(axis=-1)
            for width, value in zip(WIDTHS, se):
                yield step + 1, int(nlos), next(iter(paths)), rf, width, db, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cmt_nlos_20.csv"))
    parser.add_argument("--nlos-only", action="store_true")
    parser.add_argument("--rf", nargs="+", type=int, default=[4])
    parser.add_argument("--suppression-db", nargs="+", type=float, default=[0])
    args = parser.parse_args()
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["step", "nlos", "scattered_paths", "rf", "width", "suppression_db", "SE"])
        for nlos in ((True,) if args.nlos_only else (False, True)):
            for rf in args.rf:
                writer.writerows(replay(args.track, nlos, rf, args.suppression_db))



