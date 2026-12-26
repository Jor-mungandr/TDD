"""Parameter-isolated global-CMT expert training and evaluation."""

from pathlib import Path
import json, csv
from channels import np
from settings import (
    CMT_GRID_STEP, N_AP, N_SMALL, N_UE, LAYOUT, TRAIN, VALID, TEST, SEEDS, W,
    DT, V_MIN, V_MAX,
)
import argparse, datetime, os

BASE = Path(__file__).resolve().parent


def label(c):
    return f"AP{N_AP}_UE{c.ue}"


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, default=str, ensure_ascii=False), encoding="utf8"
    )


def location(c):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    p = Path("experiments") / label(c) / (c.mode + "_" + stamp)
    p.mkdir(parents=True)
    save(p / "config.json", vars(c))
    print(p.resolve(), flush=True)
    return p


def main():
    os.chdir(BASE)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "test"])
    p.add_argument("--ue", type=int)
    p.add_argument("--bs", type=float)
    p.add_argument("--ap", type=float)
    p.add_argument("--v", type=float, nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--train-routes", type=int, default=10)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--model", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--dt", type=float, choices=[DT], default=DT)
    p.add_argument("--routes", type=int, nargs="+", default=TEST)
    p.add_argument("--frames", type=int, default=100)
    c = p.parse_args()
    c.layout = LAYOUT
    c.total_aps = N_AP
    if c.mode == "test":
        if c.model is None:
            ue = c.ue
            if ue is None and c.folder:
                files = sorted(c.folder.glob("trajectory_ep_*.npz"))
                if not files:
                    p.error("No trajectory_v2 files")
                with np.load(files[0]) as f:
                    ue = int(f["num_users"])
            if ue is None:
                ue = N_UE
            c.ue = ue
            root = BASE / "experiments" / f"AP{N_AP}_UE{ue}"
            ready = sorted(
                root.glob("train_*/READY"),
                key=lambda q: q.stat().st_mtime,
                reverse=True,
            )
            if not ready:
                p.error(f"No completed training model under {root}; run train first")
            c.model = ready[0].parent.resolve()
        else:
            c.model = c.model.resolve()
        if not (c.model / "READY").is_file():
            p.error("Provide --model with a completed training directory")
        m = argparse.Namespace(
            **json.loads((c.model / "config.json").read_text(encoding="utf8"))
        )
        if getattr(m, "layout", None) != LAYOUT:
            p.error(f"Model must be trained for {LAYOUT}")
        if m.dt != DT:
            p.error(f"Model dt={m.dt} s differs from current DT={DT} s")
        c.seeds = m.seeds
        if c.ue is not None and c.ue != m.ue:
            p.error("UE count differs from the trained model")
        c.ue = m.ue
        if c.folder:
            files = sorted(c.folder.glob("trajectory_ep_*.npz"))
            if not files:
                p.error("No trajectory_v2 files")
            with np.load(files[0]) as f:
                if int(f["num_users"]) != c.ue:
                    p.error("Trajectory UE mismatch")
                v = [float(f["v_min"]), float(f["v_max"])]
                if c.v is not None and [c.v[0], c.v[-1]] != v:
                    p.error("Trajectory speed metadata mismatch")
                c.v = v
        elif set(c.routes) & set(TRAIN + VALID):
            p.error("Use held-out test routes")
    else:
        if c.model or c.folder:
            p.error("Use --model and --folder only for test")
        from run_simulation import GRID_M, MAIN_POWER_DBM, PREBEAM_SNR_DB, SMALL_POWER_DBM, UE, VELOCITY, WIDTHS

        m = argparse.Namespace(ue=UE, bs=MAIN_POWER_DBM, ap=SMALL_POWER_DBM,
                               v=list(VELOCITY), dt=DT)
        c.grid_m, c.widths, c.prebeam_snr = GRID_M, WIDTHS, PREBEAM_SNR_DB
        if len(c.widths) < 1 or sorted(set(c.widths)) != list(c.widths):
            p.error("Joint TD3 requires increasing CMT widths")
    for k in ("ue", "bs", "ap", "v", "dt"):
        if getattr(c, k) is None:
            setattr(c, k, getattr(m, k))

    if (
        len(c.v) > 2
        or not 0 <= c.v[0] <= c.v[-1]
        or not np.isfinite([*c.v, c.bs, c.ap, c.dt]).all()
    ):
        p.error("--v takes one speed or ordered min max")
    if (
        min(c.ue, c.epochs, c.workers, c.frames, c.train_routes) < 1
        or c.train_routes > 100
        or c.dt <= 0
        or not np.isclose(c.dt * 10000, round(c.dt * 10000))
    ):
        p.error("Invalid size or dt")
    if c.mode == "train":
        from train_joint_td3 import train as train_joint

        if (c.ue > 16 or c.batch_size < 2
                or not c.seeds or len(set(c.seeds)) != len(c.seeds)):
            p.error("Invalid joint training configuration")
        if c.output is None:
            out = location(c)
        else:
            out = c.output.resolve()
            out.mkdir(parents=True, exist_ok=False)
            save(out / "config.json", vars(c))
        train_joint(c, out)
    else:
        evaluate_config(c, m, location(c))


def evaluate_config(c, m, out):
    """Evaluate the trained model and six fixed widths with global CMT."""
    from channels import reset
    from fine_td3 import actor, torch
    from joint_cmt import make_env, prepare_global, rollout

    save(out / "model_config.json", vars(m))
    models = []
    for seed in c.seeds:
        path = c.model / f"model{seed}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained model {path}")
        pi = actor(c.ue)
        pi.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["state"]
        )
        models.append((seed, pi.eval()))

    policy_widths = tuple(getattr(m, "widths", ()) or ())
    if not policy_widths:
        raise ValueError("Model config must record the trained CMT widths")
    grid_step = getattr(m, "grid_m", CMT_GRID_STEP)
    prebeam_snr = getattr(m, "prebeam_snr", None)
    env = make_env(c.ue, c.bs, c.ap, grid_step)
    tables = prepare_global(env, fixed_widths=tuple(W), policy_widths=policy_widths)

    def make_policy(pi):
        @torch.no_grad()
        def policy(state):
            return pi(torch.from_numpy(state)).numpy()

        return policy

    policies = [make_policy(pi) for _, pi in models]
    cases = sorted(c.folder.glob("trajectory_ep_*.npz")) if c.folder else c.routes
    rows = []
    # Extra per-frame range columns (Gbps, same unit as the existing averages).
    stats_cols = [f"{stat}_{label}" for label in (*W, "TD3")
                  for stat in ("min", "max")]
    ranges_rows = []
    with (
        (out / "routes.csv").open("w", newline="") as h,
        (out / "actions.csv").open("w", newline="") as g,
    ):
        w = csv.writer(h)
        a = csv.writer(g)
        w.writerow(["file", "seed", "frames", *W, "TD3", *stats_cols])
        a.writerow(["file", "model", "seed", "rate", *W])
        for item in cases:
            if c.folder:
                with np.load(item) as f:
                    if "dt" in f and not np.isclose(float(f["dt"]), DT):
                        raise ValueError(f"Trajectory requires dt={DT} s: {item}")
                    pos = f["user_pos_seq"]
                    k = int(f["gen_seed"])
                    n = len(pos) - 1
                    if (
                        pos.shape != (n + 1, c.ue, 3)
                        or n < 1
                        or int(f["num_aps"]) != N_SMALL
                        or str(f["layout"]) != LAYOUT
                        or [float(f["v_min"]), float(f["v_max"])] != c.v
                    ):
                        raise ValueError(item)
                    np.testing.assert_allclose(
                        np.diff(pos.astype(float), axis=0),
                        c.dt * f["user_vel_seq"][1:],
                        atol=2e-6,
                    )
                    env.external_trajectory = pos
                    env.traj_max_len = n + 1
                    env.external_channel_seed = int(f["episode_rng_seed"])
                    velocities = f["user_vel_seq"][:n].astype(float)
                reset(env, k)
                name = item.name
            else:
                k = item
                n = c.frames
                name = str(k)
                env.external_trajectory = None
                env.traj_max_len = None
                env.external_channel_seed = None
                reset(env, k)
                velocities = None
            # Without a saved trajectory the nominal pre-beam reference is
            # unavailable; evaluate at the configured power budgets.
            target = prebeam_snr if velocities is not None else None
            result = rollout(
                env, tables, n, velocities, policies=policies,
                fixed_widths=True, prebeam_snr_db=target,
            )
            fixed = result["fixed"].mean(0) * 0.8
            scores = result["policies"].mean(1) * 0.8
            width_values = np.asarray(policy_widths)
            for pidx, ((seed, _), score) in enumerate(zip(models, scores)):
                chosen = width_values[result["actions"][pidx]]
                bins = []
                for value in chosen.ravel():
                    match = np.flatnonzero(np.isclose(W, value))
                    if match.size:
                        bins.append(int(match[0]))
                counts = np.bincount(bins, minlength=len(W)).astype(float)
                freq = counts / max(len(bins), 1)
                a.writerow([name, "TD3", seed, score, *freq])
            row = [n, *fixed, float(np.mean(scores))]
            rows.append(row)
            # One series per reported average: each fixed width and the policy.
            series = [*(0.8 * result["fixed"].T), 0.8 * result["policies"].mean(0)]
            ranges = [float(f(s)) for s in series for f in (np.min, np.max)]
            ranges_rows.append(ranges)
            w.writerow([name, k, *row, *ranges])
            h.flush()
            print(name, row[-1], flush=True)
    values = np.array(rows)
    ranges_values = np.array(ranges_rows)
    global_min = ranges_values[:, 0::2].min(0)
    global_max = ranges_values[:, 1::2].max(0)
    global_ranges = np.column_stack((global_min, global_max)).ravel()
    with (out / "summary.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "UE",
                "BS_dBm",
                "AP_dBm",
                "v_min",
                "v_max",
                "dt",
                "frames",
                *W,
                "TD3",
                *stats_cols,
            ]
        )
        w.writerow(
            [
                c.ue,
                c.bs,
                c.ap,
                c.v[0],
                c.v[-1],
                c.dt,
                int(values[:, 0].sum()),
                *np.average(values[:, 1:], axis=0, weights=values[:, 0]),
                *global_ranges,
            ]
        )
    print(out.resolve())


if __name__ == "__main__":
    main()
