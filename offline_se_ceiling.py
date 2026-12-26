"""Optimistic spectral-efficiency ceilings with the original molecular model."""
import argparse
import csv
from pathlib import Path

from channels import make, np, reset
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron


def replay(path):
    env = make(small_side=8)
    with np.load(path) as track:
        env.external_trajectory = track["user_pos_seq"]
        env.traj_max_len = len(env.external_trajectory)
        env.external_channel_seed = int(track["episode_rng_seed"])
        reset(env, int(track["gen_seed"]))
    users, aps = env.num_users, env.num_aps
    by_user = kron(eye(users), csr_matrix(np.ones((1, aps))), format="csr")
    by_ap = kron(csr_matrix(np.ones((1, users))), eye(aps), format="csr")
    device_indices = range(aps + 1)
    assert set(env.cmt_device_index_map.values()) == set(device_indices)
    for frame in range(1, env.traj_max_len):
        env._generate_channels(advance=True)
        ceiling = np.zeros((3, users))
        marginal = np.zeros((users, aps))
        unconstrained = np.zeros(users)
        for k, user in env.current_channels.items():
            direct = np.array([np.linalg.norm(user["h"][i]) ** 2
                               for i in device_indices])
            radiated = np.array([np.linalg.norm(user["h_tilde"][i]) ** 2
                                 for i in device_indices])
            assert np.all(radiated[direct > 0] > 0)
            ratio = np.divide(direct, radiated, out=np.zeros_like(direct), where=radiated > 0)
            use = [env.cmt_device_index_map[device]
                   for device in env.scene.user_serving_devices[k]]
            main = env.cmt_device_index_map["bs"]
            small = np.arange(len(ratio)) != main
            best = ratio[main] + np.sort(ratio[small])[-5:].sum()
            power = np.where(small, env.tx_power_ap_lin, env.tx_power_bs_lin)
            # Give each user the entire per-AP budget and ignore other streams.
            # Split thermal noise equally over the six allowed links.
            capped = direct / (radiated + env.channel.noise_power / (6 * power))
            best_capped = capped[main] + np.sort(capped[small])[-5:].sum()
            for i in device_indices:
                if direct[i] > 0:
                    h = user["h"][i].ravel() / np.sqrt(direct[i])
                    j = user["h_tilde"][i].ravel() / np.sqrt(radiated[i])
                    np.testing.assert_allclose(abs(np.vdot(h, j)), 1, atol=1e-8)
            marginal[k] = ratio[small] / ((1 + best) * np.log(2))
            unconstrained[k] = np.sort(marginal[k])[-5:].sum()
            ceiling[:, k] = np.log2(1 + np.array([ratio[use].sum(), best, best_capped]))
        matching = linprog(
            -marginal.ravel(), A_eq=by_user, b_eq=np.full(users, 5),
            A_ub=by_ap, b_ub=np.full(aps, 4), bounds=(0, 1), method="highs"
        )
        if not matching.success:
            raise RuntimeError(matching.message)
        capacity_ceiling = ceiling[1].sum() - unconstrained.sum() - matching.fun
        # With no per-user link quota, the linear relaxation separates by AP.
        relaxed_ceiling = ceiling[1].sum() - unconstrained.sum() + np.sort(marginal, axis=0)[-4:].sum()
        yield [path.name, frame, *ceiling.sum(axis=1), capacity_ceiling, relaxed_ceiling]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["track", "frame", "current_association", "best_five", "best_five_15_10_dbm", "capacity_ceiling", "variable_small_count_ceiling"])
        for path in args.tracks:
            writer.writerows(replay(path))



