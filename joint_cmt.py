"""Joint multi-AP CMT design shared by training and test evaluation.

The original environment/channel helpers solve one AP at a time.  This module
implements the global problem instead: for every user, the effective channels
of all serving APs are stacked and one coupled leakage-minimisation system is
solved, so the digital weights of different APs are jointly determined.  The
same causal frame builder and solver are used by train_joint_td3.py and the
test branch of experiment.py.
"""

from dataclasses import dataclass

import numpy as np


def global_cmt(blocks, tapers, width_index, noise_factor=1.0):
    """Joint leakage minimisation with local CMT covariance blocks.

    blocks: list of (group, users, h, radiation, power)
        h has shape (n_users, n_rf) and contains the predicted channel seen by
        every user from this AP after the AP's RF subspace.
    tapers: list of local taper metric arrays (n_widths, n_users, n_rf, n_rf)
        or None for a pure joint SLNR solution.
    width_index: scalar or per-block array selecting the taper row.
    """
    n_users = blocks[0][2].shape[0]
    indices = (
        np.broadcast_to(width_index, len(blocks)) if tapers is not None else None
    )
    result = [
        np.zeros((h.shape[1], len(users)), complex)
        for _, users, h, _, _ in blocks
    ]
    for k in range(n_users):
        serving = [i for i, (_, users, *_) in enumerate(blocks) if k in users]
        h = np.concatenate([blocks[i][2] for i in serving], axis=1)
        interferers = np.arange(n_users) != k
        leakage = h[interferers]
        metric = leakage.conj().T @ leakage
        start = 0
        for i in serving:
            size = blocks[i][2].shape[1]
            section = slice(start, start + size)
            if tapers is not None:
                metric[section, section] += tapers[i][indices[i], interferers].sum(
                    axis=0
                )
            metric[section, section] += noise_factor * np.eye(size) / blocks[i][-1]
            start += size
        w = np.linalg.solve(metric, h[k].conj())
        start = 0
        for i in serving:
            users = blocks[i][1]
            size = blocks[i][2].shape[1]
            result[i][:, users.index(k)] = w[start : start + size]
            start += size
    # Balance streams, then apply one common scale to preserve cross-AP phases.
    for k in range(n_users):
        links = [
            (i, users.index(k))
            for i, (_, users, *_) in enumerate(blocks)
            if k in users
        ]
        norm = np.sqrt(
            sum(np.linalg.norm(result[i][:, c]) ** 2 for i, c in links)
        )
        for i, c in links:
            result[i][:, c] /= norm
    scale = min(
        np.sqrt(b[-1]) / np.linalg.norm(w) for b, w in zip(blocks, result)
    )
    return [scale * w for w in result]


def local_tapers(env, device, rf, table, path_index):
    """Local per-AP CMT covariance blocks used inside the joint metric."""
    indices = [
        env._position_to_beam_indices(device, pos) for pos in env.user_pos_all
    ]
    builder = env._get_dict_builder(device)
    a = builder.steering_dict[env._get_ap_id(device)][
        tuple(np.array(indices).T)
    ][:, :, 0]
    z = table[:, None] @ (a.conj()[:, :, None] * rf)
    path_power = 10 ** (-env.large_scale_pl[:, path_index].astype(float) / 10)
    scale = (
        env._interference_scale_for(device)
        * path_power
        / env.channel.noise_power
    )
    return (z.conj().swapaxes(-2, -1) @ z) * scale[None, :, None, None]


def measured_channel(env, idx, name):
    return np.stack(
        [v[name][idx].ravel().conj() for v in env.current_channels.values()]
    ) / np.sqrt(env.channel.noise_power)


def predict_links(env, device, prediction):
    """Predicted LoS steering response and reradiated multipath at positions."""
    is_main = device == "bs"
    idx = env.cmt_device_index_map[device]
    location = env.scene.bs_pos if is_main else env.scene.ap_positions[idx]
    steering, _, distance = zip(
        *(
            env.channel.far_field_array_response(location, p, is_main)
            for p in prediction
        )
    )
    direct, reradiated = env.channel.compute_thz_path_coefficients(
        np.array(distance)
    )
    response = np.stack(steering)[..., 0].conj()
    response *= np.sqrt(response.shape[1] / env.channel.noise_power)
    return direct[:, None] * response, reradiated[:, None] * response


def predict_position(env, velocity, rng):
    """Causal constant-velocity prediction with the same wall reflection."""
    pos = env.user_pos_all.astype(float)
    displacement = env.channel.dt * velocity
    mobility = env.channel.mobility
    low = np.array([mobility.x_min, mobility.y_min, mobility.z_min])
    high = np.array([mobility.x_max, mobility.y_max, mobility.z_max])
    reflected = (pos + displacement < low) | (pos + displacement > high)
    forecast = pos + np.where(reflected, -displacement, displacement)
    return pos, forecast + rng.normal(0, 1e-4, forecast.shape)


def policy_observation(env):
    return np.concatenate(
        (
            (env.user_pos_all / [5, 5, 1.5] - [0, 0, 1]).ravel(),
            (env.large_scale_pl / 100 - 1).ravel(),
        )
    ).astype(np.float32)


def prebeam_reference(env):
    """Nominal single-antenna SNR using the median large-scale link gain."""
    ap_positions = np.vstack((env.scene.bs_pos, env.scene.ap_positions))
    positions = env.external_trajectory[1:].astype(float)
    distances = np.linalg.norm(
        positions[:, :, None, :] - ap_positions, axis=-1
    )
    direct, _ = env.channel.compute_thz_path_coefficients(distances)
    beta = np.median(abs(direct) ** 2)
    stream_power = (
        env.tx_power_bs_lin + env.num_aps * env.tx_power_ap_lin
    ) / env.num_users
    return beta, stream_power * beta / env.channel.noise_power


def device_rf(env, device, users):
    """RF subspace of one AP without solving any per-AP digital precoder."""
    F = env._build_rf_matrix(device, list(users))
    u, singular, _ = np.linalg.svd(F, full_matrices=False)
    rf = u[:, singular > singular[0] * 1e-12]
    power = (
        env.tx_power_bs_lin
        if device == "bs"
        else env.tx_power_ap_lin
    )
    return env.cmt_device_index_map[device], rf, power


@dataclass
class GlobalTables:
    """Basis tables plus the row slices for fixed and policy width pairs."""

    tables: list
    fixed_rows: np.ndarray
    policy_rows: np.ndarray
    fixed_widths: tuple
    policy_widths: tuple


def prepare_global(env, fixed_widths=(), policy_widths=()):
    """Precompute CMT bases for fixed width pairs and policy width pairs."""
    from channels import basis

    fixed_widths = tuple(float(w) for w in fixed_widths)
    policy_widths = tuple(float(w) for w in (policy_widths or ()))
    candidates = list(dict.fromkeys([*fixed_widths, *policy_widths, 0.01]))
    env.beamwidth_values = candidates
    pairs = []

    def row(wu, wv):
        pair = (candidates.index(wu), candidates.index(wv))
        if pair not in pairs:
            pairs.append(pair)
        return pairs.index(pair)

    fixed_rows = [row(w, w) for w in fixed_widths]
    policy_rows = [
        row(u, v) for u in policy_widths for v in policy_widths
    ]
    for device in ("bs", "ap_0"):
        env._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(candidates[j], candidates[i]) for i, j in pairs],
            [env.channel.get_rf_count(device)],
        )
    tables = basis(env, pairs)
    return GlobalTables(
        tables,
        np.asarray(fixed_rows, dtype=int),
        np.asarray(policy_rows, dtype=int),
        fixed_widths,
        policy_widths,
    )


def make_env(n_users, bs, ap, grid_step):
    """Environment setup matching the training replay configuration."""
    from channels import make

    return make(
        users=n_users,
        bs=bs,
        ap=ap,
        small_side=8,
        n_rf_ap=8,
        nlos_enabled=True,
        cmt_grid_step=grid_step,
    )


def frame_design(env, setup, rng, pos, forecast):
    """Build causal predicted channel blocks and local CMT tapers for one frame."""
    blocks, tapers, td3_tapers, designs, active_devices = [], [], [], [], []
    for i, device in enumerate(env.device_keys):
        users = list(env.scene.device_served_users[device])
        if not users:
            continue
        idx, rf, power = device_rf(env, device, users)
        center = (
            env.scene.bs_pos
            if device == "bs"
            else env.scene.ap_positions[idx]
        )
        distance_change = np.linalg.norm(
            forecast - center, axis=1
        ) - np.linalg.norm(pos - center, axis=1)
        phase = np.exp(
            -2j * np.pi * distance_change / env.channel.wavelength
        )
        designs.append((int(i != 0), idx, users, rf, power))

        # Synthetic frame-start pilot estimate. Conditional expected NMSE is -20 dB.
        current = measured_channel(env, idx, "h") @ rf
        noise = rng.standard_normal(current.shape) + 1j * rng.standard_normal(
            current.shape
        )
        noise *= np.sqrt(
            np.mean(abs(current) ** 2, axis=1, keepdims=True) / 200
        )
        estimate = current + noise

        # Carry the measured multipath residual forward with the geometric phase.
        los_now, _ = predict_links(env, device, pos)
        los_next, radiation_next = predict_links(env, device, forecast)
        los_weight = np.sqrt(
            env.channel.nlos_k_linear / (env.channel.nlos_k_linear + 1)
        )
        predicted = (
            estimate - los_weight * (los_now @ rf)
        ) * phase.conj()[:, None] + los_weight * (los_next @ rf)
        ratio = np.linalg.norm(radiation_next, axis=1) / np.linalg.norm(
            los_next, axis=1
        )
        blocks.append(
            (int(i != 0), users, predicted, ratio[:, None] * predicted, power)
        )
        table = setup.tables[i]
        if setup.fixed_rows.size:
            tapers.append(
                local_tapers(
                    env, device, rf, table[setup.fixed_rows], idx
                )
            )
        if setup.policy_rows.size:
            td3_tapers.append(
                local_tapers(
                    env, device, rf, table[setup.policy_rows], idx
                )
            )
        active_devices.append(i)
    return designs, blocks, tapers, td3_tapers, active_devices


def actual_blocks(env, designs):
    """Evaluate the designed RF subspaces on the realised next-frame channel."""
    return [
        (
            group,
            users,
            measured_channel(env, idx, "h") @ rf,
            measured_channel(env, idx, "h_tilde") @ rf,
            power,
        )
        for group, idx, users, rf, power in designs
    ]


def contributions(blocks, weights):
    n_users = blocks[0][2].shape[0]
    h = np.zeros((2, n_users, n_users), complex)
    j = np.zeros((2, n_users))
    for (group, users, direct, radiation, _), weight in zip(blocks, weights):
        h[group][:, users] += direct @ weight
        j[group] += (abs(radiation @ weight) ** 2).sum(axis=1)
    return h, j


def spectral_efficiency(h, j):
    """System spectral efficiency in bit/s/Hz (same convention as replay)."""
    received = abs(h.sum(axis=0)) ** 2
    desired = received.diagonal().copy()
    np.fill_diagonal(received, 0)
    return float(
        np.log2(1 + desired / (1 + j.sum(axis=0) + received.sum(axis=1))).sum()
    )


def user_sinr(h, j):
    received = abs(h.sum(axis=0)) ** 2
    desired = received.diagonal().copy()
    np.fill_diagonal(received, 0)
    return desired / (1 + j.sum(axis=0) + received.sum(axis=1))


def load_trajectory(env, path, frames, reset):
    """Bind a saved trajectory to env and return the per-frame velocities."""
    with np.load(path) as track:
        pos = track["user_pos_seq"][: frames + 1]
        velocities = track["user_vel_seq"][:frames].astype(float)
        env.external_trajectory = pos
        env.traj_max_len = len(pos)
        env.external_channel_seed = int(track["episode_rng_seed"])
        reset(env, int(track["gen_seed"]))
    return velocities


def rollout(
    env,
    setup,
    frames,
    velocities=None,
    *,
    policies=(),
    fixed_widths=False,
    prebeam_snr_db=None,
    on_transition=None,
):
    """Causal global-CMT rollout used for training, validation and testing.

    policies: sequence of callables state -> action with shape (2*N_AP,).
    fixed_widths: if True evaluate every fixed width in setup.fixed_widths.
    velocities: per-frame velocity array, or None to read internal mobility.
    Returns a dict with per-frame SE arrays for fixed widths and each policy,
    plus the binary per-AP width indices chosen by each policy.
    """
    median_gain, nominal_snr = prebeam_reference(env) if (
        prebeam_snr_db is not None or fixed_widths or policies
    ) else (None, None)
    scale = (
        10 ** (prebeam_snr_db / 10) / nominal_snr
        if prebeam_snr_db is not None
        else 1.0
    )
    n_users = env.num_users
    result = {
        "fixed": np.zeros((frames, len(setup.fixed_widths)))
        if fixed_widths
        else None,
        "policies": np.zeros((len(policies), frames)),
        "actions": np.zeros(
            (len(policies), frames, len(env.device_keys), 2), dtype=int
        ),
        "median_gain": median_gain,
    }
    states = [
        {"last_obs": None, "last_feedback": np.zeros(n_users, np.float32)}
        for _ in policies
    ]
    for frame in range(frames):
        rng = np.random.default_rng(120 + frame)
        velocity = (
            env.channel.mobility.velocities.astype(float)
            if velocities is None
            else velocities[frame]
        )
        pos, forecast = predict_position(env, velocity, rng)
        designs, blocks, tapers, td3_tapers, active = frame_design(
            env, setup, rng, pos, forecast
        )
        scaled_blocks = [
            (*b[:-1], b[-1] * scale) for b in blocks
        ]

        observation = policy_observation(env)
        actions = []
        for index, policy in enumerate(policies):
            state = states[index]
            if state["last_obs"] is None:
                state["last_obs"] = observation
            critic_state = np.concatenate(
                (observation, state["last_obs"], state["last_feedback"])
            )
            action = np.asarray(policy(critic_state)).reshape(
                len(env.device_keys), 2
            )
            binary = (action >= 0).astype(int)
            result["actions"][index, frame] = binary
            actions.append((critic_state, action, binary))

        # Design all precoders before accessing the evaluation-frame channel.
        env._generate_channels(advance=True)
        actual = actual_blocks(env, designs)

        if fixed_widths:
            for width_index in range(len(setup.fixed_widths)):
                weights = global_cmt(scaled_blocks, tapers, width_index)
                assert all(
                    np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                    for b, w in zip(scaled_blocks, weights)
                )
                h, j = contributions(actual, weights)
                result["fixed"][frame, width_index] = spectral_efficiency(h, j)

        for index, (critic_state, action, binary) in enumerate(actions):
            active_binary = binary[active]
            width_index = (
                len(setup.policy_widths) * active_binary[:, 0]
                + active_binary[:, 1]
            )
            weights = global_cmt(scaled_blocks, td3_tapers, width_index)
            assert all(
                np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                for b, w in zip(scaled_blocks, weights)
            )
            h, j = contributions(actual, weights)
            se = spectral_efficiency(h, j)
            result["policies"][index, frame] = se
            sinr = user_sinr(h, j)
            feedback = np.clip(
                10 * np.log10(np.maximum(sinr, 1e-12)) / 40, -1, 1
            ).astype(np.float32)
            if on_transition is not None:
                next_state = np.concatenate(
                    (policy_observation(env), observation, feedback)
                )
                on_transition(
                    critic_state,
                    (2 * binary - 1).ravel().astype(np.float32),
                    se / n_users,
                    next_state,
                    frame == frames - 1,
                )
            states[index]["last_obs"] = observation
            states[index]["last_feedback"] = feedback
    return result
