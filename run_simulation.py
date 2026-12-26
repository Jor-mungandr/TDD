"""Configuration-driven comparison on matching trajectories."""
import csv
import datetime
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from channels import np
from offline_cmt_causal_light import replay
from offline_cmt_nlos_light import STEPS
from settings import CMT_GRID_STEP, DT, LAYOUT, N_AP, N_UE, V_MAX, V_MIN, W
from trajectory_v2 import generate_trajectory_episode, save_episode_trajectory

ROOT = Path(__file__).resolve().parent

# Edit the experiment settings here. Speed is in m/s and power is in dBm.
UE = N_UE
VELOCITY = (V_MIN, V_MAX)
MAIN_POWER_DBM = 15.0
SMALL_POWER_DBM = 10.0
PREBEAM_SNR_DB = 20  # Set to None to use the fixed power budgets above.
GRID_M = CMT_GRID_STEP
WIDTHS = tuple(W)  # Narrow and wide CMT in settings.py.
FRAMES = 99        # Shared by every method in replay (fixed CMT, SLNR, TD3-CMT).
EPISODES = 1
TD3_CHECKPOINT = "experiments/AP24_UE16/train_20261226_200257_296786/model42.pt"
def matches(path):
    try:
        with np.load(path) as track:
            return (int(track["num_users"]) == UE
                    and int(track["total_aps"]) == N_AP
                    and str(track["layout"]) == LAYOUT
                    and np.isclose(track["dt"], DT)
                    and np.allclose([track["v_min"], track["v_max"]], VELOCITY)
                    and track["user_pos_seq"].shape[1:] == (UE, 3)
                    and len(track["user_pos_seq"]) >= FRAMES + 1
                    and track["user_vel_seq"].shape == track["user_pos_seq"].shape)
    except (KeyError, ValueError, OSError):
        return False


def find_tracks():
    standard = ROOT / f"gen_trajectories_nu{UE}_nap{N_AP - 1}_v{VELOCITY[0]}_v{VELOCITY[1]}"
    groups = [standard.glob("trajectory_ep_*.npz"),
              ROOT.glob("gen_trajectories_*/trajectory_ep_*.npz"),
              (ROOT / "sweeps").rglob("trajectory_ep_*.npz"),
              ROOT.glob("offline_center/trajectories/trajectory_ep_*.npz")]
    chosen, used_seeds = [], set()
    for group in groups:
        for path in sorted(group):
            if not matches(path):
                continue
            with np.load(path) as track:
                seed = int(track["gen_seed"]), int(track["episode_rng_seed"])
            if seed not in used_seeds:
                chosen.append(path)
                used_seeds.add(seed)
                if len(chosen) == EPISODES:
                    return chosen
    output = ROOT / "sweeps" / f"auto_ue{UE}_v{VELOCITY[0]}_{VELOCITY[1]}"
    episode = 0
    while len(chosen) < EPISODES:
        seed = 42 + episode, 54213 + episode
        if seed in used_seeds or (output / f"trajectory_ep_{episode:04}.npz").exists():
            episode += 1
            continue
        with redirect_stdout(StringIO()):
            positions, velocity, loss, n_ap, _, _ = generate_trajectory_episode(
                seed[0], seed[1], num_users=UE, max_steps=FRAMES + 1,
                v_min=VELOCITY[0], v_max=VELOCITY[1], speed_regime_enabled=False,
            )
            _, path = save_episode_trajectory(
                positions, velocity, loss, episode, seed[1], seed[0], output,
                UE, n_ap, len(positions), *VELOCITY,
            )
        path = Path(path)
        if not matches(path):
            raise RuntimeError(f"Generated trajectory does not match the test: {path}")
        chosen.append(path)
        used_seeds.add(seed)
        episode += 1
    return chosen


def load_policy():
    if TD3_CHECKPOINT is None:
        return None, "未配置与联合 CMT 匹配的 TD3 检查点"
    path = ROOT / TD3_CHECKPOINT
    metadata = path.with_suffix(".json")
    if not path.is_file() or not metadata.is_file():
        return None, f"缺少检查点或同名 JSON 元数据：{path}"
    expected = {
        "scheme": "global_cmt", "action_encoding": "signed_binary_per_axis",
        "ue": UE, "total_aps": N_AP, "layout": LAYOUT, "dt": DT,
        "grid_m": GRID_M, "small_rf": 8, "nlos": True, "reradiation": False,
        "widths": list(WIDTHS),
    }
    model_config = json.loads(metadata.read_text(encoding="utf-8-sig"))
    mismatch = [key for key, value in expected.items() if model_config.get(key) != value]
    if mismatch:
        return None, f"检查点不兼容：{', '.join(mismatch)}"
    from fine_td3 import actor, torch

    net = actor(UE)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    net.eval()

    @torch.no_grad()
    def predict(state):
        return net(torch.from_numpy(state)).numpy()

    return predict, "已加载兼容检查点"


def main(): 
    if len(WIDTHS) != 6 or sorted(set(WIDTHS)) != list(WIDTHS):
        raise ValueError("Set six increasing CMT widths in settings.py")
    if (not 1 <= UE <= 16 or EPISODES < 1 or not 0 <= VELOCITY[0] <= VELOCITY[1]
            or not np.isfinite([*VELOCITY, GRID_M, MAIN_POWER_DBM, SMALL_POWER_DBM]).all()
            or (PREBEAM_SNR_DB is not None and not np.isfinite(PREBEAM_SNR_DB))):
        raise ValueError("Check UE, episode, speed, grid and power settings")
    tracks = find_tracks()
    policy, status = load_policy()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "simulation_results" / f"ue{UE}_v{VELOCITY[0]}_{VELOCITY[1]}_{timestamp}"
    out.mkdir(parents=True)
    targets = None if PREBEAM_SNR_DB is None else [PREBEAM_SNR_DB]
    totals = {}
    with (out / "frames.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track", "step", "width", "prebeam_snr_db", "SE", "linear_mean_snr",
                         "linear_mean_sinr", "main_budget_dbm", "small_budget_dbm",
                         "single_antenna_median_gain_db", "method"])
        for path in tracks:
            print(f"轨迹 {path.relative_to(ROOT)}", flush=True)
            for row in replay(path, grid_step=GRID_M, prebeam_targets=targets,
                              bs=MAIN_POWER_DBM, ap=SMALL_POWER_DBM, widths=WIDTHS,
                              benchmark=True, policy=policy, frames=FRAMES):
                writer.writerow([path.relative_to(ROOT), *row])
                totals.setdefault((row[-1], row[1]), []).append(row[3])
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "width", "frames", "min_se", "mean_se", "max_se",
                         "frames_ge120", "status"])
        for (method, width), values in totals.items():
            low, mean, high = (round(float(f(values)), 3)
                               for f in (np.min, np.mean, np.max))
            writer.writerow([method, width, len(values), low, mean, high,
                             sum(v >= 120 for v in values), "完成"])
            print(f"{method} {width}: min={low:.3f} mean={mean:.3f} max={high:.3f} bit/s/Hz")
        if policy is None:
            writer.writerow(["TD3-CMT", "", 0, "", "", "", "", status])
            print(f"TD3-CMT：{status}")
    (out / "config.json").write_text(json.dumps({
        "ue": UE, "velocity_m_s": VELOCITY, "total_aps": N_AP, "layout": LAYOUT,
        "dt": DT, "grid_m": GRID_M, "small_rf": 8, "nlos": True, "reradiation": False,
        "widths": WIDTHS, "frames_per_track": FRAMES, "prebeam_snr_db": PREBEAM_SNR_DB,
        "main_power_dbm": MAIN_POWER_DBM, "small_power_dbm": SMALL_POWER_DBM,
        "tracks": [str(p.relative_to(ROOT)) for p in tracks], "td3_status": status,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
