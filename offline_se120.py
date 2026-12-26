"""Replay saved trajectories with fixed 24 APs, 16 UEs and five small APs per UE."""
import argparse
import csv
from pathlib import Path

from channels import np, make, basis, device_design, reset, phase_rotations
from settings import W

POWER_OFFSETS = (0, 5, 10, 15, 20, 25, 30)
SCENARIOS = [(p, p) for p in POWER_OFFSETS] + [(10, 0), (0, 10), (20, 0), (0, 20)]


def evaluate(h, leakage, offsets, suppression_db):
    scale = 10 ** (np.asarray(offsets) / 20)
    z = abs(scale[0] * h[0] + scale[1] * h[1]) ** 2
    desired = z.diagonal().copy()
    np.fill_diagonal(z, 0)
    j = (scale ** 2 @ leakage) * 10 ** (-suppression_db / 10)
    interference = z.sum(axis=1)
    return [
        np.log2(1 + desired / denominator).sum()
        for denominator in (1 + j + interference, 1 + j, 1 + interference, 1)
    ]


def contributions(blocks, weights):
    n_users = blocks[0][2].shape[0]
    h = np.zeros((2, n_users, n_users), complex)
    j = np.zeros((2, n_users))
    for (group, users, direct, radiation, _), weight in zip(blocks, weights):
        h[group][:, users] += direct @ weight
        j[group] += (abs(radiation @ weight) ** 2).sum(axis=1)
    return h, j


def coordinated_zf(blocks, reradiation_weight):
    """Perfect evaluation-frame CSI with unchanged RF subspaces and associations."""
    weights = [np.zeros((direct.shape[1], len(users)), complex)
               for _, users, direct, _, _ in blocks]
    for user in range(16):
        devices = [i for i, (_, users, *_) in enumerate(blocks) if user in users]
        target = np.eye(16)[:, user]
        whitened = []
        factors = []
        for i in devices:
            _, _, h, radiation, power = blocks[i]
            penalty = np.eye(h.shape[1]) / power
            penalty = penalty + reradiation_weight * radiation.conj().T @ radiation
            factor = np.linalg.cholesky(penalty)
            factors.append(factor)
            whitened.append(np.linalg.solve(factor, h.conj().T).conj().T)
        solution = np.linalg.lstsq(np.concatenate(whitened, axis=1), target, rcond=1e-10)[0]
        start = 0
        for i, factor in zip(devices, factors):
            size = len(factor)
            column = blocks[i][1].index(user)
            weights[i][:, column] = np.linalg.solve(
                factor.conj().T, solution[start:start + size]
            )
            start += size
    scale = min(np.sqrt(block[-1] / np.linalg.norm(weight) ** 2)
                for block, weight in zip(blocks, weights) if np.any(weight))
    return [scale * weight for weight in weights]


def replay(path, stride):
    e = make(small_side=8)
    e.beamwidth_values = list(W)
    pairs = [(4, 4), (3, 3)]
    for device, rank in (("bs", 16), ("ap_0", 4)):
        e._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(W[j], W[i]) for i, j in pairs], [rank]
        )
    tables = basis(e, pairs)
    with np.load(path) as track:
        assert int(track["total_aps"]) == 24 and int(track["num_users"]) == 16
        assert np.isclose(track["dt"], e.channel.dt)
        e.external_trajectory = track["user_pos_seq"]
        e.traj_max_len = len(e.external_trajectory)
        e.external_channel_seed = int(track["episode_rng_seed"])
        reset(e, int(track["gen_seed"]))
    for frame in range(e.traj_max_len - 1):
        if frame % stride:
            e._generate_channels(advance=True)
            continue
        e.scene._assign_served_users()
        assert all(len(set(v)) == 6 for v in e.scene.user_serving_devices.values())
        rot = phase_rotations(e, [0.1])
        designs = []
        for i, device in enumerate(e.device_keys):
            users = list(e.scene.device_served_users[device])
            if not users:
                continue
            assert len(users) == 16 if i == 0 else len(users) <= 4
            idx, rf, _, precoder, power, stream_power = device_design(
                e, device, users, tables[i]
            )
            target = power * stream_power[1] / stream_power[1].sum()
            precoder = precoder[0] * np.sqrt(target / stream_power[0]) * rot[device][0, users]
            assert np.isclose(np.linalg.norm(precoder) ** 2, power)
            orthogonal, singular, _ = np.linalg.svd(rf, full_matrices=False)
            rf_basis = orthogonal[:, singular > singular[0] * 1e-12]
            assert rf_basis.shape[1] <= (16 if i == 0 else 4)
            designs.append((int(i != 0), idx, users, power, precoder, rf_basis))
        e._generate_channels(advance=True)
        assert np.allclose(e.user_pos_all, e.external_trajectory[frame + 1])
        blocks, weights, cmt_blocks = [], [], []
        noise = np.sqrt(e.channel.noise_power)
        for group, idx, users, power, precoder, rf in designs:
            h, j = (np.stack([v[key][idx].ravel().conj() for v in e.current_channels.values()])
                    / noise for key in ("h", "h_tilde"))
            blocks.append((group, users, h @ rf, j @ rf, power))
            cmt_blocks.append((group, users, h, j, power))
            weights.append(precoder)
        methods = {"CMT": contributions(cmt_blocks, weights)}
        for penalty in (0, 1, 3, 10, 30, 100):
            methods[f"CSI_ZF_{penalty}"] = contributions(blocks, coordinated_zf(blocks, penalty))
        for method, (h, j) in methods.items():
            for bs, ap in SCENARIOS:
                for suppression in (0, 3, 6, 9, 12):
                    yield [str(path), frame, method, 15 + bs, 10 + ap, suppression,
                           *evaluate(h, j, (bs, ap), suppression)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["track", "frame", "method", "bs_dbm", "ap_dbm", "suppression_db", "SE",
                         "no_inter_user", "no_reradiation", "noise_only"])
        for track in args.tracks:
            writer.writerows(replay(track, args.stride))
            print(track, flush=True)



