"""Standalone per-AP SLNR baseline replay."""

from channels import np, physical, reset, device_design, phase_rotations
from settings import LAYOUT, N_SMALL, N_AP, DT, W
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import argparse, csv, datetime, json


def beam(e, dk, F, he, target):
    # Local leakage only, without CMT tapering. he already includes grid phase.
    noise = e.channel.noise_power * (F.conj().T @ F)
    cov = he[:, :, None] * he[:, None, :].conj()
    R = noise + e._interference_scale_for(dk) * (cov.sum(0) - cov)
    R = 0.5 * (R + R.conj().swapaxes(-1, -2)) + e.mmse_regularization * np.eye(
        F.shape[1]
    )
    p = F @ (np.linalg.pinv(R) @ he[:, :, None])[:, :, 0].T
    raw = (abs(p) ** 2).sum(0)
    if np.any(raw <= 0):
        raise ValueError("Zero SLNR stream power")
    p *= np.sqrt(target / raw)
    if not np.allclose((abs(p) ** 2).sum(0), target, rtol=1e-8, atol=1e-16):
        raise ValueError("Stream power mismatch")
    return p


def measure(e, weights):
    n = e.num_users
    z = np.zeros((n, n), complex)
    noise = np.full(n, float(e.channel.noise_power))
    for idx, users, P in weights:

        def channel(key):
            return np.stack(
                [e.current_channels[u][key][idx].ravel().conj() for u in range(n)]
            )

        z[:, users] += channel("h") @ P
        noise += (abs(channel("h_tilde") @ P) ** 2).sum(-1)
    powers = abs(z) ** 2
    wanted = powers.diagonal().copy()
    np.fill_diagonal(powers, 0)
    return 0.8 * np.log2(1 + wanted / (noise + powers.sum(-1))).sum()


def replay(job):
    folder, ap, bss, ue, dt, files = job
    if not np.isclose(dt, DT) or W[1] != 0.01:
        raise ValueError("Check DT and reference width")
    e, tables = physical(SimpleNamespace(ue=ue, bs=bss[0], ap=ap, v=[1.0]))
    out = {}
    for name in files:
        with np.load(Path(folder) / name) as f:
            x = f["user_pos_seq"]
            k = int(f["gen_seed"])
            e.external_channel_seed = int(f["episode_rng_seed"])
            if (
                x.shape != (len(x), ue, 3)
                or len(x) < 2
                or int(f["num_aps"]) != N_SMALL
                or str(f["layout"]) != LAYOUT
                or not np.isclose(f.get("dt", DT), DT)
            ):
                raise ValueError(name)
            np.testing.assert_allclose(
                np.diff(x.astype(float), axis=0), dt * f["user_vel_seq"][1:], atol=2e-6
            )
        e.external_trajectory = x
        e.traj_max_len = len(x)
        reset(e, k)
        rates = []
        for t in range(len(x) - 1):
            rot = phase_rotations(e, [0.1])
            weights = []
            for i, dk in enumerate(e.device_keys):
                users = e.scene.device_served_users[dk]
                if not users:
                    continue
                idx, F, he, _, power, sp = device_design(e, dk, users, tables[i][36:37])
                p = beam(e, dk, F, he, power * sp[0] / sp[0].sum())
                weights.append((idx, users, p * rot[dk][0, users], dk == "bs"))
            e._generate_channels(advance=True)
            # BS power only changes amplitude after per-node normalization.
            rates.append(
                [
                    measure(
                        e,
                        [
                            (idx, u, p * 10 ** ((bs - bss[0]) / 20) if isbs else p)
                            for idx, u, p, isbs in weights
                        ],
                    )
                    for bs in bss
                ]
            )
        out[name] = (k, len(rates), np.mean(rates, 0))
        print(folder, name, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Replay trajectory_v2 files with calibrated SLNR; no model required."
    )
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--bs", type=float, default=15)
    parser.add_argument("--ap", type=float, default=10)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--episodes", type=int, help="First N files in filename order, default all"
    )
    args = parser.parse_args()
    folder = args.folder.resolve()
    files = sorted(folder.glob("trajectory_ep_*.npz"))
    if not files or args.workers < 1 or not np.isfinite([args.bs, args.ap]).all():
        parser.error("Check folder, worker count and powers")
    if args.episodes is not None:
        if not 1 <= args.episodes <= len(files):
            parser.error("Invalid episode count")
        files = files[: args.episodes]

    def info(p):
        with np.load(p) as f:
            return int(f["num_users"]), float(f["v_min"]), float(f["v_max"])

    ue, lo, hi = info(files[0])
    for path in files:
        if info(path) != (ue, lo, hi):
            parser.error(f"Inconsistent trajectory metadata: {path}")
    speed = f"{lo:g}" if lo == hi else f"{lo:g}-{hi:g}"
    tag = f"{LAYOUT}_UE{ue}_PowerBS{args.bs:g}_AP{args.ap:g}_v{speed}"
    n = min(args.workers, len(files))
    names = [p.name for p in files]
    jobs = [(folder, args.ap, [args.bs], ue, DT, names[i::n]) for i in range(n)]
    if n == 1:
        data = replay(jobs[0])
    else:
        with ProcessPoolExecutor(n) as pool:
            data = {k: v for batch in pool.map(replay, jobs) for k, v in batch.items()}
    out = (
        Path(__file__).resolve().parent
        / "slnr_tests"
        / tag
        / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out.mkdir(parents=True)
    rows = [[name, data[name][0], data[name][1], data[name][2][0]] for name in names]
    total = sum(r[2] for r in rows)
    avg = sum(r[2] * r[3] for r in rows) / total
    with (out / "routes.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["file", "seed", "frames", "SLNR"])
        w.writerows(rows)
    with (out / "summary.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["UE", "BS_dBm", "AP_dBm", "v_min", "v_max", "dt", "frames", "SLNR"])
        w.writerow([ue, args.bs, args.ap, lo, hi, DT, total, avg])
    (out / "config.json").write_text(
        json.dumps(
            dict(
                folder=str(folder),
                total_aps=N_AP,
                layout=LAYOUT,
                files=names,
                ue=ue,
                bs=args.bs,
                ap=args.ap,
                v=[lo, hi],
                dt=DT,
            ),
            indent=2,
        )
    )
    print(out, avg, "Gbps")


if __name__ == "__main__":
    main()
