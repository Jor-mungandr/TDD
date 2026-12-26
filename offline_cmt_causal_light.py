"""Causal NLoS replay for local and global CMT, with optional baselines."""
import argparse
import csv
from pathlib import Path

from channels import basis, device_design, make, np, reset
from joint_cmt import (
    global_cmt,
    local_tapers,
    measured_channel,
    policy_observation,
    predict_links,
    predict_position,
    prebeam_reference,
)
from offline_cmt_correction import correction
from offline_cmt_nlos_light import STEPS, WIDTHS
from offline_se120 import contributions, evaluate
from settings import CMT_GRID_STEP
from slnr import beam as slnr_beam


def prepare_replay(n_users, bs, ap, grid_step, widths, policy_enabled):
    env = make(users=n_users, bs=bs, ap=ap, small_side=8, n_rf_ap=8,
               nlos_enabled=True, cmt_grid_step=grid_step)
    env.beamwidth_values = list(dict.fromkeys((*widths, 0.01)))
    for builder in (env.bs_dict_builder, env.ap_dict_builder):
        assert builder.grid_step == grid_step
        assert np.all(np.diff(builder.x_grid) <= grid_step + 1e-12)
        assert builder.x_grid[-1] == builder.scenario.L
    candidates = env.beamwidth_values
    pairs = [(candidates.index(w), candidates.index(w)) for w in (*widths, 0.01)]
    if policy_enabled:
        pairs += [(candidates.index(u), candidates.index(v)) for u in widths for v in widths]
    for device in ("bs", "ap_0"):
        env._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(candidates[j], candidates[i]) for i, j in pairs], [env.channel.get_rf_count(device)]
        )
    tables = basis(env, pairs)

    return env, tables


def policy_observation(env):
    return np.concatenate((
        (env.user_pos_all / [5, 5, 1.5] - [0, 0, 1]).ravel(),
        (env.large_scale_pl / 100 - 1).ravel(),
    )).astype(np.float32)


def replay(path, slnr_only=False, use_global_cmt=True, grid_step=CMT_GRID_STEP,
           link_powers=False, snr_factors=None, prebeam_targets=None, bs=15, ap=10,
           widths=WIDTHS, benchmark=False, policy=None, policy_only=False,
           on_transition=None, setup=None, frames=None):
    """Replay one trajectory; `frames` overrides the legacy STEPS=20 footing.

    All methods (fixed-width CMT, joint SLNR, TD3-CMT) share this frame loop,
    so changing `frames` keeps every method on the same number of frames.
    """
    frames = STEPS if frames is None else int(frames)
    if frames < 1:
        raise ValueError("frames must be positive")
    with np.load(path) as track:
        n_users = int(track["num_users"])
        if not 1 <= n_users <= 16 or track["user_pos_seq"].shape[1] != n_users:
            raise ValueError("This setup supports 1–16 UEs with the current main AP")
    if setup is None:
        setup = prepare_replay(n_users, bs, ap, grid_step, widths, policy is not None)
    env, tables = setup
    if env.num_users != n_users:
        raise ValueError("Trajectory and replay environment UE counts differ")
    with np.load(path) as track:
        assert np.isclose(track["dt"], env.channel.dt)
        env.external_trajectory = track["user_pos_seq"][:frames + 1]
        velocities = track["user_vel_seq"][:frames]
        env.traj_max_len = len(env.external_trajectory)
        assert env.traj_max_len == frames + 1
        env.external_channel_seed = int(track["episode_rng_seed"])
        reset(env, int(track["gen_seed"]))
    if prebeam_targets or benchmark or policy_only:
        median_gain, nominal_snr = prebeam_reference(env)
        power_scales = ([(target, 10 ** (target / 10) / nominal_snr) for target in prebeam_targets]
                        if prebeam_targets else [(10 * np.log10(nominal_snr), 1.0)])
    last_observation = last_feedback = None
    for frame in range(frames):
        rng = np.random.default_rng(120 + frame)
        pos, forecast = predict_position(env, velocities[frame], rng)
        assert all(len(v) == 6 for v in env.scene.user_serving_devices.values())
        blocks, designs, priors = [], [], [[] for _ in widths]
        slnr_weights = []
        tapers = []
        td3_tapers, active_devices = [], []
        if policy is not None:
            observation = policy_observation(env)
            if last_observation is None:
                last_observation = observation
                last_feedback = np.zeros(n_users, dtype=np.float32)
            state = np.concatenate((observation, last_observation, last_feedback))
            action = np.asarray(policy(state)).reshape(len(env.device_keys), 2)
            policy_indices = (action >= 0).astype(int)
            last_observation = observation
        for i, device in enumerate(env.device_keys):
            users = env.scene.device_served_users[device]
            if not users:
                continue
            idx, rf, he, p, power, shares = device_design(env, device, users, tables[i])
            assert rf.shape[1] == (16 if i == 0 else 8)
            target = power * shares[2] / shares[2].sum()
            p = p[:2] * np.sqrt(target / shares[:2])[:, None, :]
            local_slnr = slnr_beam(env, device, rf, he, target) if slnr_only else None
            u, singular, _ = np.linalg.svd(rf, full_matrices=False)
            rf = u[:, singular > singular[0] * 1e-12]
            center = env.scene.bs_pos if i == 0 else env.scene.ap_positions[idx]
            distance_change = (np.linalg.norm(forecast - center, axis=1)
                               - np.linalg.norm(pos - center, axis=1))
            phase = np.exp(-2j * np.pi * distance_change / env.channel.wavelength)
            designs.append((int(i != 0), idx, users, rf, power))
            for slots, precoder in zip(priors, p):
                slots.append((rf.conj().T @ precoder) * phase[users])
            if slnr_only:
                slnr_weights.append((rf.conj().T @ local_slnr) * phase[users])
                continue
            current = measured_channel(env, idx, "h") @ rf
            # Synthetic frame-start pilot estimate. Conditional expected NMSE is -20 dB.
            noise = rng.standard_normal(current.shape) + 1j * rng.standard_normal(current.shape)
            noise *= np.sqrt(np.mean(abs(current) ** 2, axis=1, keepdims=True) / 200)
            estimate = current + noise
            # Carry the measured multipath residual forward with the geometric phase.
            los_now, _ = predict_links(env, device, pos)
            los_next, radiation_next = predict_links(env, device, forecast)
            los_weight = np.sqrt(env.channel.nlos_k_linear / (env.channel.nlos_k_linear + 1))
            predicted = (estimate - los_weight * (los_now @ rf)) * phase.conj()[:, None]
            predicted += los_weight * (los_next @ rf)
            ratio = np.linalg.norm(radiation_next, axis=1) / np.linalg.norm(los_next, axis=1)
            blocks.append((int(i != 0), users, predicted, ratio[:, None] * predicted, power))
            if use_global_cmt:
                tapers.append(local_tapers(env, device, rf, tables[i][:len(widths)], idx))
                if policy is not None:
                    td3_tapers.append(local_tapers(env, device, rf, tables[i][len(widths) + 1:], idx))
                    active_devices.append(i)
        variants = [(width, "CMT", weights) for width, weights in zip(widths, priors)]
        if slnr_only:
            variants.append(("", "SLNR", slnr_weights))
        elif prebeam_targets or benchmark or policy_only:
            variants = []
            for target, scale in power_scales:
                scaled_blocks = [(*b[:-1], b[-1] * scale) for b in blocks]
                if not policy_only:
                    for index, width in enumerate(widths):
                        weights = global_cmt(scaled_blocks, tapers, index)
                        assert all(np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                                   for b, w in zip(scaled_blocks, weights))
                        variants.append((width, target, scale, weights, "global_CMT"))
                if benchmark and not policy_only:
                    weights = global_cmt(scaled_blocks, None, None)
                    variants.append(("", target, scale, weights, "joint_SLNR"))
                if policy is not None:
                    indices = policy_indices[active_devices]
                    indices = len(widths) * indices[:, 0] + indices[:, 1]
                    weights = global_cmt(scaled_blocks, td3_tapers, indices)
                    assert all(np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                               for b, w in zip(scaled_blocks, weights))
                    variants.append(("", target, scale, weights, "TD3-CMT"))
        elif snr_factors:
            variants = []
            for target, factor in snr_factors:
                for index, width in enumerate(widths):
                    weights = global_cmt(blocks, tapers, index, noise_factor=factor)
                    variants.append((width, "global_CMT", weights, target, factor))
                weights = global_cmt(blocks, None, None, noise_factor=factor)
                variants.append(("", "joint_SLNR", weights, target, factor))
            for _, _, weights, _, _ in variants:
                assert all(np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                           for b, w in zip(blocks, weights))
        elif use_global_cmt:
            for index, width in enumerate(widths):
                weights = global_cmt(blocks, tapers, index)
                assert all(np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                           for b, w in zip(blocks, weights))
                variants.append((width, "global_CMT", weights))
        else:
            for width, weights in zip(widths, priors):
                corrected = correction(blocks, weights, priority=0.3, prior_fraction=0.25)
                assert all(np.linalg.norm(w) ** 2 <= b[-1] * (1 + 1e-10)
                           for b, w in zip(blocks, corrected))
                variants.append((width, "CMT_predicted_correction", corrected))
        # Design all precoders before accessing the evaluation-frame channel.
        env._generate_channels(advance=True)
        assert np.allclose(env.user_pos_all, env.external_trajectory[frame + 1])
        assert all(link["nlos"]["nlos_paths"] == 2 for user in env.current_channels.values()
                   for link in user["env_state"].values())
        actual = [(group, users, measured_channel(env, idx, "h") @ rf,
                   measured_channel(env, idx, "h_tilde") @ rf, power)
                  for group, idx, users, rf, power in designs]
        assert all(not np.any(block[3]) for block in actual)
        if prebeam_targets or benchmark or policy_only:
            for width, target, scale, weights, method in variants:
                h, j = contributions(actual, weights)
                se, _, _, _ = evaluate(h, j, (0, 0), 0)
                received = abs(h.sum(axis=0)) ** 2
                desired = received.diagonal().copy()
                np.fill_diagonal(received, 0)
                sinr = desired / (1 + received.sum(axis=1))
                if method == "TD3-CMT":
                    last_feedback = np.clip(10 * np.log10(np.maximum(sinr, 1e-12)) / 40, -1, 1).astype(np.float32)
                    if on_transition is not None:
                        next_state = np.concatenate((policy_observation(env), observation, last_feedback))
                        on_transition(state, (2 * policy_indices - 1).ravel().astype(np.float32),
                                      se / n_users, next_state, frame == frames - 1)
                row = (frame + 1, width, target, se, desired.mean(), sinr.mean(),
                       30 + 10 * np.log10(env.tx_power_bs_lin * scale),
                       30 + 10 * np.log10(env.tx_power_ap_lin * scale),
                       10 * np.log10(median_gain))
                yield (*row, method) if benchmark or policy_only else row
            continue
        if snr_factors:
            for width, method, weights, target, factor in variants:
                h, j = contributions(actual, weights)
                received = abs(h.sum(axis=0)) ** 2
                desired = received.diagonal().copy()
                np.fill_diagonal(received, 0)
                se = np.log2(1 + desired / (factor + j.sum(axis=0) + received.sum(axis=1))).sum()
                yield frame + 1, width, method, target, se, (desired / factor).mean()
            continue
        for width, method, weights in variants:
            h, j = contributions(actual, weights)
            if link_powers:
                if method != "global_CMT":
                    continue
                received = abs(h.sum(axis=0)) ** 2
                desired = received.diagonal().copy()
                np.fill_diagonal(received, 0)
                for user, (wanted, leakage) in enumerate(zip(desired, received.sum(axis=1))):
                    yield frame + 1, width, user, wanted, leakage, env.channel.noise_power
            else:
                se, _, _, _ = evaluate(h, j, (0, 0), 0)
                yield frame + 1, width, method, se

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cmt_nlos_final_20.csv"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--slnr", action="store_true", help="Compare local SLNR and original CMT")
    mode.add_argument("--global-cmt", action="store_true", help="Compare joint and local CMT (default)")
    mode.add_argument("--correction", action="store_true", help="Compare local CMT with digital correction")
    parser.add_argument("--bs", type=float, default=15, help="Main AP power budget in dBm")
    parser.add_argument("--ap", type=float, default=10, help="Each small AP power budget in dBm")
    parser.add_argument("--grid-step", type=float, default=CMT_GRID_STEP)
    parser.add_argument("--link-powers", action="store_true", help="Export global CMT desired and interference powers in thermal-noise units")
    snr_mode = parser.add_mutually_exclusive_group()
    snr_mode.add_argument("--joint-snr", nargs="+", type=float)
    snr_mode.add_argument("--prebeam-snr", nargs="+", type=float,
                          help="Single-antenna nominal SNR targets, with power scaling")
    parser.add_argument("--snr-reference", type=Path, default=Path("cmt_nlos_snr_link_20.csv"))
    args = parser.parse_args()
    if not np.isfinite([args.bs, args.ap]).all():
        parser.error("AP power budgets must be finite")
    if args.prebeam_snr and (args.slnr or args.correction or args.link_powers
                             or not np.all(np.isfinite(args.prebeam_snr))):
        parser.error("--prebeam-snr requires global mode and finite targets")
    factors = None
    if args.joint_snr:
        if args.slnr or args.correction or args.link_powers or args.grid_step != 0.2:
            parser.error("--joint-snr requires global mode and the 0.2 m reference grid")
        with args.snr_reference.open(newline="") as reference_file:
            values = [float(row["desired_over_noise"]) for row in csv.DictReader(reference_file)
                      if float(row["width"]) == 0.08]
        if len(values) != STEPS * 16 or not np.all(np.isfinite(values)) or np.mean(values) <= 0:
            parser.error("Expected a valid 20-step CMT 0.08 SNR reference")
        factors = [(target, np.mean(values) / 10 ** (target / 10)) for target in args.joint_snr]
    if args.link_powers and (args.slnr or args.correction):
        parser.error("Link power export requires global CMT")
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        if args.prebeam_snr:
            writer.writerow(["step", "width", "prebeam_snr_db", "SE", "linear_mean_snr",
                             "linear_mean_sinr", "main_budget_dbm", "small_budget_dbm",
                             "single_antenna_median_gain_db"])
        elif factors:
            writer.writerow(["step", "width", "method", "reference_target_db", "SE", "linear_mean_snr"])
        elif args.link_powers:
            writer.writerow(["step", "width", "ue", "desired_over_noise",
                             "interference_over_noise", "noise_watts"])
        else:
            writer.writerow(["step", "width", "method", "SE"])
        writer.writerows(replay(args.track, args.slnr, not (args.correction or args.slnr),
                                args.grid_step, args.link_powers, factors, args.prebeam_snr, args.bs, args.ap))




