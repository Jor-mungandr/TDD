"""Paired offline replay. All designs use the same frame-start information."""

import csv
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

from scipy.linalg import cho_factor, cho_solve

from channels import device_design, np, phase_rotations, physical, reset
from offline_tracks import ROOT
from settings import V_MAX, V_MIN, W

OUT = ROOT.parent
MODES = ["Hybrid_0.001", "Hybrid_0.08", "Hybrid_0.2", "Digital_0.08"]


def digital(e, dk, users, table):
    """CMT with identity RF, same truncated taper as hybrid.
    Remove the desired covariance block by Woodbury per stream.
    """
    idx = e.cmt_device_index_map[dk]
    ids = [e._position_to_beam_indices(dk, q) for q in e.user_pos_all]
    A = e._get_dict_builder(dk).steering_dict[e._get_ap_id(dk)][tuple(np.array(ids).T)][
        :, :, 0
    ]
    pl = 10.0 ** (-e.large_scale_pl[:, idx].astype(float) / 10)
    phase = np.array([e.grid_phase_factor(dk, k, *ids[k]) for k in users])
    H = (A[users] * (phase * np.sqrt(pl[users]))[:, None]).T
    Z = (
        table[None]
        * A.conj()[:, None, :]
        * np.sqrt(e._interference_scale_for(dk) * pl)[:, None, None]
    )
    _, r, m = Z.shape
    B = Z.reshape(-1, m)
    R = B.conj().T @ B + (e.channel.noise_power + e.mmse_regularization) * np.eye(m)
    rhs = np.column_stack((H, Z[users].reshape(-1, m).conj().T))
    X = cho_solve(cho_factor(R), rhs)
    y = X[:, : len(users)].T[..., None]
    D = X[:, len(users) :].T.reshape(len(users), r, m).swapaxes(1, 2)
    w = y + D @ np.linalg.solve(np.eye(r) - Z[users] @ D, Z[users] @ y)
    return w[:, :, 0].T


def design(e, b, i, u, rot):
    dk = e.device_keys[i]
    users = list(u)
    idx, _, _, P, p, sp = device_design(e, dk, users, b[i][[0, 21, 28, 36]])
    P[3] = digital(e, dk, users, b[i][21])
    target = p * sp[3] / sp[3].sum()
    P *= (np.sqrt(target / (abs(P) ** 2).sum(1)) * rot[dk][0, users])[:, None, :]
    np.testing.assert_allclose((abs(P) ** 2).sum((1, 2)), p, rtol=1e-6)
    return idx, P


def run(job):
    ep, center, side = job
    counts = ([0, 4, 5] if side == 4 else [4, 5]) if center else [0]
    c = SimpleNamespace(
        ue=16,
        bs=15,
        ap=10,
        v=[V_MIN, V_MAX],
        small_side=side,
        centered=center,
        small_count=counts[-1],
    )
    e, b = physical(c)
    with np.load(ROOT / f"trajectory_ep_{ep:04}.npz") as f:
        assert np.isclose(f["dt"], e.channel.dt)
        assert np.allclose([f["v_min"], f["v_max"]], c.v)
        e.external_trajectory = f["user_pos_seq"]
        e.traj_max_len = len(e.external_trajectory)
        e.external_channel_seed = int(f["episode_rng_seed"])
        reset(e, int(f["gen_seed"]))
    assert e.channel.M_total == side**2 and e.traj_max_len == 200
    rows = []
    for t in range(199):
        assert np.allclose(e.user_pos_all, e.external_trajectory[t])
        rot = phase_rotations(e, [0.1])
        groups = {}
        weights = {}
        for k in counts:
            e.scene.small_count = k
            e.scene._assign_served_users()
            record = e.scene.device_served_users
            if k:
                assert (
                    len(record["bs"]) == 16
                    and max(map(len, list(record.values())[1:])) <= 4
                )
                assert all(
                    len(set(v)) == k + 1 for v in e.scene.user_serving_devices.values()
                )
            groups[k] = [
                (i, tuple(record[dk]))
                for i, dk in enumerate(e.device_keys)
                if record[dk]
            ]
            for i, u in groups[k]:
                if (i, u) not in weights:
                    weights[i, u] = design(e, b, i, u, rot)
        e._generate_channels(advance=True)
        assert np.allclose(e.user_pos_all, e.external_trajectory[t + 1])

        def channel(idx, key):
            return np.stack(
                [v[key][idx].ravel().conj() for v in e.current_channels.values()]
            ) / np.sqrt(e.channel.noise_power)

        links = {}
        for key, (idx, P) in weights.items():
            links[key] = (
                channel(idx, "h") @ P,
                (abs(channel(idx, "h_tilde") @ P) ** 2).sum(2),
            )
        for k, g in groups.items():
            z = np.zeros((4, 16, 16), complex)
            j = np.zeros((4, 16))
            for i, u in g:
                h, r = links[i, u]
                z[:, :, u] += h
                j += r
            m = abs(z) ** 2
            s = m.diagonal(axis1=1, axis2=2).copy()
            m[:, range(16), range(16)] = 0
            interference = m.sum(2)

            def se(den, s=s):
                return np.log2(1 + s / den).sum(1)

            metrics = np.stack(
                [se(1 + j + interference), se(1 + j), se(1 + interference)], axis=1
            )
            assert np.isfinite(metrics).all()
            for method, values in zip(MODES, metrics):
                rows.append([ep, t, int(center), side, k, method, len(g), *values])
    print(job, flush=True)
    return rows


if __name__ == "__main__":
    import pandas as pd

    assert [W[i] for i in [0, 3, 4, 1]] == [0.001, 0.08]
    jobs = [(i, c, s) for i in range(5) for c, s in [(False, 4), (True, 4), (True, 8)]]
    with (
        ProcessPoolExecutor(4) as pool,
        open(OUT / "frames.csv", "w", newline="") as file,
    ):
        writer = csv.writer(file)
        writer.writerow(
            [
                "episode",
                "frame",
                "center",
                "side",
                "k",
                "method",
                "active",
                "SE",
                "no_interference",
                "no_reradiation",
            ]
        )
        for rows in pool.map(run, jobs):
            writer.writerows(rows)
            file.flush()
    data = pd.read_csv(OUT / "frames.csv")
    keys = ["center", "side", "k", "method"]
    ep = data.groupby(keys + ["episode"]).mean(numeric_only=True).drop(columns="frame")
    ep.to_csv(OUT / "episodes.csv")
    summary = ep.groupby(keys).mean()
    summary["sd"] = ep.groupby(keys).SE.std()
    summary.to_csv(OUT / "summary.csv")
    print(summary.round(3).to_string())