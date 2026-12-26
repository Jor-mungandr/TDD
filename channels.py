"""Channel/RF helpers and legacy per-AP CMT utilities.

Main training and test evaluation solve all APs jointly through joint_cmt.py.
Functions here that return per-AP MMSE/CMT weights are kept for offline
diagnostic baselines and the standalone SLNR script.
"""

import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import contextlib
import io

import numpy as np

from env_v import THzPrecodingEnv
from phase_tracking import phase_rotations
from settings import CMT_GRID_STEP, DT, N_AP, N_UE, OBS_PER_UE, TEST, V_MAX, V_MIN, VALID, W

D = np.array([0.01, 0.03, 0.05, 0.10, 0.15, 0.30])


def reset(e, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        return e.reset(seed=seed)[0]


def physical(c):
    env = make(users=c.ue, bs=c.bs, ap=c.ap, small_side=getattr(c, "small_side", 4),
               centered=getattr(c, "centered", True), small_count=getattr(c, "small_count", 5))
    env.v_min, env.v_max = c.v[0], c.v[-1]
    env.set_interference_scale(0.003)
    env.beamwidth_values = list(W)
    pairs = [(i, j) for i in range(6) for j in range(6)] + [(1, 1), (1, 1), (3, 3)]
    for device in ("bs", "ap_0"):  # all small APs share a taper dictionary
        rank = 16 if device == "bs" else 4
        env._get_dict_builder(device).precompute_tupa_for_beamwidths(
            [(W[j], W[i]) for i, j in pairs], [rank]
        )
    return env, basis(env, pairs)


def make(users=N_UE, bs=15, ap=10, small_side=4, centered=True, small_count=5, n_rf_ap=4,
         nlos_enabled=False, cmt_grid_step=CMT_GRID_STEP):
    with contextlib.redirect_stdout(io.StringIO()):
        e = THzPrecodingEnv(
            scenario_mode=N_AP, small_side=small_side, centered=centered, small_count=small_count,
            num_users=users,
            n_rf_ap=n_rf_ap,
            user_dist="random",
            mobility_model="constant",
            v_min=V_MIN,
            v_max=V_MAX,
            speed_regime_enabled=False,
            beta=0,
            gamma=0,
            reward_scale=0.8,
            R_min_per_user=0.3,
            seed=42,
            external_channel_seed=1,
            tx_power_bs_dbm=bs,
            tx_power_ap_dbm=ap,
            interference_scale=0.003,
            mmse_regularization=1e-14,
            phase_period_ms=0.1,
            reward_mode="advantage",
            observation_mode="mobility_speed",
            use_cmt_cache=False,
            element_gain=True,
            correct_grid_phase=True,
            nlos_enabled=nlos_enabled,
            cmt_grid_step=cmt_grid_step,
            continuous_traj=False,
            max_steps=200,
            paper_widths=True,
        )
    e.scene.n_rf_ap = n_rf_ap
    e.scene._assign_served_users()
    e.channel.dt = DT
    assert np.array_equal(e.beamwidth_values, D)
    return e


def basis(e, pairs=None):
    if pairs is None:
        pairs = [(i, j) for i in range(6) for j in range(6)]
    tables = []
    for dk in e.device_keys:
        r = e.channel.get_rf_count(dk)
        B = []
        for i, j in pairs:
            U, S, _ = e._lookup_svd_basis(dk, i, j, r)
            B.append(np.sqrt(S[:r, None]) * U[:, :r].conj().T)
        tables.append(np.stack(B))
    return tables


def device_design(e, dk, served, table):
    """Shared RF, phase-corrected effective channel and CMT reference powers."""
    idx = e.cmt_device_index_map[dk]
    F = e._build_rf_matrix(dk, served)
    idxs = [e._position_to_beam_indices(dk, q) for q in e.user_pos_all]
    A = e._get_dict_builder(dk).steering_dict[e._get_ap_id(dk)][
        tuple(np.array(idxs).T)
    ][:, :, 0]
    pl = 10.0 ** (-e.large_scale_pl[:, idx].astype(float) / 10)
    phase = np.array([e.grid_phase_factor(dk, k, *idxs[k]) for k in served])
    he = (A[served] @ F.conj()) * (phase * np.sqrt(pl[served]))[:, None]
    Z = table[:, None] @ (A.conj()[:, :, None] * F)
    scale = e._interference_scale_for(dk)
    cov = (Z.conj().swapaxes(-2, -1) @ Z) * (scale * pl)[None, :, None, None]
    R = (
        cov.sum(1, keepdims=True)
        - cov[:, served]
        + e.channel.noise_power * (F.conj().T @ F)
    )
    R = (R + R.conj().swapaxes(-2, -1)) * 0.5 + e.mmse_regularization * np.eye(
        F.shape[1]
    )
    W = (np.linalg.pinv(R) @ he[None, :, :, None])[..., 0].swapaxes(1, 2)
    P = F @ W
    power = e.tx_power_bs_lin if dk == "bs" else e.tx_power_ap_lin
    stream_power = (abs(P) ** 2).sum(axis=1)
    return idx, F, he, P, power, stream_power


def generate(
    e,
    tables,
    seed,
    *,
    directory=None,
    frames=None,
    frozen_directory=None,
    baseline_slot=36,
    include_slnr=False,
):
    if include_slnr:
        from slnr import beam, measure
    reset(e, seed)
    N = (100 if seed in TEST + VALID else 200) if frames is None else frames
    actions = len(tables[0])
    H = np.zeros((N, e.num_devices, actions, e.num_users, e.num_users), np.complex64)
    J = np.zeros((N, e.num_devices, actions, e.num_users), np.float32)
    if frozen_directory is not None:
        H_frozen = np.zeros_like(H) if directory is not None else H
        J_frozen = np.zeros_like(J) if directory is not None else J
    extra = np.empty((N, 1)) if include_slnr else None
    X = np.empty((N + 1, OBS_PER_UE * e.num_users), np.float32)
    for t in range(N + 1):
        X[t] = np.r_[
            (e.user_pos_all / [5, 5, 1.5] - [0, 0, 1]).flatten(),
            (e.large_scale_pl / 100 - 1).flatten(),
        ]
        if t == N:
            break
        rot = phase_rotations(e, [0.1])
        if include_slnr:
            baseline_weights = []
        weights = {}
        for i, dk in enumerate(e.device_keys):
            served = e.scene.device_served_users[dk]
            if not served:
                continue
            idx, F, he, P, power, stream_power = device_design(e, dk, served, tables[i])
            if include_slnr:
                target = stream_power[baseline_slot]
                sl = beam(e, dk, F, he, power * target / target.sum())
                baseline_weights.append((idx, served, sl * rot[dk][0, served]))
            P *= np.sqrt(power / stream_power.sum(axis=1))[:, None, None]
            if frozen_directory is not None:
                share = stream_power / stream_power.sum(axis=1, keepdims=True)
                frozen_scale = np.sqrt(share[baseline_slot] / share)
            else:
                frozen_scale = None
            weights[i] = (idx, served, P * rot[dk][0, served], frozen_scale)
        e._generate_channels(advance=True)
        if include_slnr:
            extra[t] = measure(e, baseline_weights)
        for i, (idx, served, P, frozen_scale) in weights.items():

            def ch(name):
                return np.stack(
                    [v[name][idx].ravel().conj() for v in e.current_channels.values()]
                ) / np.sqrt(e.channel.noise_power)

            signal = ch("h") @ P
            radiation = abs(ch("h_tilde") @ P) ** 2
            if directory is not None:
                H[t, i][:, :, served] = signal
                J[t, i] = radiation.sum(-1)
            if frozen_scale is not None:
                H_frozen[t, i][:, :, served] = signal * frozen_scale[:, None, :]
                J_frozen[t, i] = (radiation * frozen_scale[:, None, :] ** 2).sum(-1)
    if directory is not None:
        save_channels(directory / f"{seed}.npz", H, J, X)
    if frozen_directory is not None:
        save_channels(frozen_directory / f"{seed}.npz", H_frozen, J_frozen, X)

    return extra


def save_channels(path, H, J, X):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, H=H, J=J, X=X)
    temporary.replace(path)


def link(H, J, index):
    z = H[np.arange(H.shape[0]), index].sum(0)
    p = abs(z.astype(np.complex128)) ** 2
    s = p.diagonal().copy()
    rho = s / (p.sum(1) - s + J[np.arange(H.shape[0]), index].sum(0) + 1.0)
    return 0.8 * np.log2(1 + rho), np.clip(
        10 * np.log10(np.maximum(rho, 1e-12)) / 40, -1, 1
    )