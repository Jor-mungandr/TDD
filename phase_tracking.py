"""Causal phase-only tracking for Stage 1 constant-velocity simulation."""

import numpy as np


def phase_rotations(e, periods_ms):
    # With a zero-order hold, frame-end transmission precedes the next pilot.
    # Only the last pilot affects that sample. No future channel is read.
    dt = e.channel.dt
    periods = np.asarray(periods_ms, dtype=float) * 1e-3
    if np.any(periods <= 0) or not np.allclose(dt / periods, np.rint(dt / periods)):
        raise ValueError("positive periods must divide decision interval")
    m = e.channel.mobility
    if (
        m.mobility_model != "constant"
        or e.speed_regime_enabled
        or not e.correct_grid_phase
    ):
        raise ValueError(
            "requires constant internal trajectories, phase-corrected grid and no speed switching"
        )
    pos = m.current_abs_pos.astype(float)
    vel = m.velocities.copy()
    # Same pre-step wall reflection as UserMobility.step for the whole interval.
    if m.x_min is not None:
        lo = np.array([m.x_min, m.y_min, m.z_min])
        hi = np.array([m.x_max, m.y_max, m.z_max])
        test = pos + dt * vel
        vel[(test < lo) | (test > hi)] *= -1
    last = pos[None, :, :] + (dt - periods[:, None, None]) * vel
    if e.external_trajectory is not None:
        # Reconstruct the final pilot within a saved straight segment, only
        # for propagation. The actor sees no future positions.
        t = e.traj_ptr
        p0, p1 = np.asarray(e.external_trajectory[t : t + 2], dtype=float)
        last = p1[None] + (periods[:, None, None] / dt) * (p0 - p1)[None]
    rots = {}
    for dk in e.device_keys:
        key = "bs" if dk == "bs" else e.cmt_device_index_map[dk]
        ap = e.scene.bs_pos if dk == "bs" else e.scene.ap_positions[key]
        d0 = np.array(
            [e.current_channels[k]["d_center"][key] for k in range(e.num_users)]
        )
        d = np.linalg.norm(last - np.asarray(ap), axis=2)
        z = np.exp(-2j * np.pi * (d - d0) / e.channel.wavelength)
        z[np.isclose(periods, dt, atol=1e-12, rtol=0)] = 1.0
        rots[dk] = z
    return rots


def rotate_precoders(e, period_ms, *groups):
    rot = phase_rotations(e, [period_ms])
    for params in groups:
        if params is None:
            continue
        for dk, tx in params.items():
            for k, w in tx["w"].items():
                if tx["alpha"][k]:
                    w *= rot[dk][0, k]
