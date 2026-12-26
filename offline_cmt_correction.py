"""CMT with a coordinated digital correction designed from causal position prediction."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from channels import basis, device_design, make, np, reset
from offline_cmt_rf import dft_fill
from offline_se120 import contributions, evaluate
from settings import W


def predict_links(env, device, prediction):
    is_main = device == "bs"
    idx = env.cmt_device_index_map[device]
    location = env.scene.bs_pos if is_main else env.scene.ap_positions[idx]
    steering, _, distance = zip(*(env.channel.far_field_array_response(location, p, is_main)
                                  for p in prediction))
    direct, reradiated = env.channel.compute_thz_path_coefficients(np.array(distance))
    response = np.stack(steering)[..., 0].conj()
    response *= np.sqrt(response.shape[1] / env.channel.noise_power)
    return direct[:, None] * response, reradiated[:, None] * response


def correction(blocks, priors, priority, prior_fraction):
    weights = [prior_fraction * p.copy() for p in priors]
    factors = []
    for _, _, direct, radiation, power in blocks:
        metric = np.eye(direct.shape[1]) / power
        metric = metric + priority * radiation.conj().T @ radiation
        factor = np.linalg.cholesky(metric)
        factors.append((factor, np.linalg.solve(factor, direct.conj().T).conj().T))

    n_users = blocks[0][2].shape[0]
    for user in range(n_users):
        links = [(i, users.index(user)) for i, (_, users, *_) in enumerate(blocks)
                 if user in users]
        initial = sum(blocks[i][2] @ priors[i][:, column] for i, column in links)
        target = np.zeros(n_users, complex)
        target[user] = initial[user]
        parts = [factors[i][1] for i, _ in links]
        delta = np.linalg.lstsq(np.concatenate(parts, axis=1),
                                target - prior_fraction * initial, rcond=1e-10)[0]
        for (i, column), part in zip(links, np.split(
                delta, np.cumsum([p.shape[1] for p in parts])[:-1])):
            weights[i][:, column] += np.linalg.solve(factors[i][0].conj().T, part)

    scale = min(np.sqrt(b[-1]) / np.linalg.norm(w) for b, w in zip(blocks, weights))
    return [scale * w for w in weights]


def replay(job):
    path, n_rf, stride = job
    env = make(small_side=8, n_rf_ap=n_rf)
    env.rf_fill_mode = "mute"
    dft_fill(env)
    env.beamwidth_values = list(W)
    for device in ("bs", "ap_0"):
        env._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(W[3], W[3])], [env.channel.get_rf_count(device)]
        )
    table = basis(env, [(3, 3)])
    with np.load(path) as track:
        env.external_trajectory = track["user_pos_seq"]
        velocity = track["user_vel_seq"]
        env.traj_max_len = len(env.external_trajectory)
        env.external_channel_seed = int(track["episode_rng_seed"])
        reset(env, int(track["gen_seed"]))
    rows = []
    for frame in range(env.traj_max_len - 1):
        if frame % stride:
            env._generate_channels(advance=True)
            continue
        pos = env.user_pos_all.astype(float)
        speed = velocity[frame].astype(float).copy()
        low = env.channel.mobility.x_min, env.channel.mobility.y_min, env.channel.mobility.z_min
        high = env.channel.mobility.x_max, env.channel.mobility.y_max, env.channel.mobility.z_max
        forecast = pos + env.channel.dt * speed
        speed[(forecast < low) | (forecast > high)] *= -1
        forecast = pos + env.channel.dt * speed
        designs = []
        for i, device in enumerate(env.device_keys):
            users = env.scene.device_served_users[device]
            if not users:
                continue
            idx, rf, _, p, power, shares = device_design(env, device, users, table[i])
            p = p[0] * np.sqrt(power / shares[0].sum())
            orthogonal, singular, _ = np.linalg.svd(rf, full_matrices=False)
            rf = orthogonal[:, singular > singular[0] * 1e-12]
            designs.append((device, idx, users, power, rf, p))
        random = np.random.default_rng(frame)
        perturbation = random.normal(size=pos.shape)
        methods = {}
        for error_mm in (0, 0.02, 0.1):
            prediction = forecast + error_mm * 1e-3 * perturbation
            blocks, priors = [], []
            for device, _, users, power, rf, p in designs:
                h, j = predict_links(env, device, prediction)
                location = (env.scene.bs_pos if device == "bs" else
                            env.scene.ap_positions[env.cmt_device_index_map[device]])
                delta = (np.linalg.norm(prediction[users] - location, axis=1)
                         - np.linalg.norm(pos[users] - location, axis=1))
                phase = np.exp(-2j * np.pi * delta / env.channel.wavelength)
                priors.append((rf.conj().T @ p) * phase)
                blocks.append((int(device != "bs"), users, h @ rf, j @ rf, power))
            methods[error_mm, "CMT", 0] = priors
            for priority in (0, 0.3, 1):
                methods[error_mm, "CMT_correction", priority] = correction(
                    blocks, priors, priority, prior_fraction=0.25
                )
        env._generate_channels(advance=True)
        actual = []
        for device, idx, users, power, rf, _ in designs:
            h, j = (np.stack([v[key][idx].ravel().conj() for v in env.current_channels.values()])
                    / np.sqrt(env.channel.noise_power) for key in ("h", "h_tilde"))
            actual.append((int(device != "bs"), users, h @ rf, j @ rf, power))
        for (error_mm, method, priority), weights in methods.items():
            h, j = contributions(actual, weights)
            for increase in (0, 5, 10):
                for suppression in (0, 3, 6, 9, 12, 18):
                    result, *_ = evaluate(h, j, (increase, increase), suppression)
                    rows.append((frame, n_rf, method, error_mm, priority,
                                 15 + increase, 10 + increase, suppression, result))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("--rf", nargs="+", type=int, default=[8, 12, 16])
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1 or not all(4 <= n <= 64 for n in args.rf):
        parser.error("stride must be positive and RF chain counts must be between 4 and 64")
    with args.output.open("w", newline="") as file, ProcessPoolExecutor(3) as pool:
        writer = csv.writer(file)
        writer.writerow(["frame", "rf", "method", "position_error_mm", "priority",
                         "bs_dbm", "ap_dbm", "suppression_db", "SE"])
        for n, rows in zip(args.rf, pool.map(replay, [(args.track, n, args.stride) for n in args.rf])):
            writer.writerows(rows)
            file.flush()
            print(f"RF={n}", flush=True)
