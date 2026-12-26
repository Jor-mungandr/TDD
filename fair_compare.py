"""Fair comparison on the run_simulation.py footing.

All methods (six fixed global-CMT widths, joint SLNR, TD3-CMT) are evaluated
on the SAME trajectories, the SAME number of causal frames (run_simulation.FRAMES),
the SAME CMT width set (the checkpoint's metadata), and the SAME power budget.
Results are spectral efficiency in bit/s/Hz, i.e. the run_simulation.py unit
(no 0.8 factor).  Nothing in the existing pipeline is modified.
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

from channels import np
from offline_cmt_causal_light import prepare_replay, replay
from run_simulation import (FRAMES, GRID_M, MAIN_POWER_DBM,
                            SMALL_POWER_DBM, UE, VELOCITY)
from settings import DT, LAYOUT, N_AP, W as SETTINGS_W

ROOT = Path(__file__).resolve().parent


def latest_model():
    ready = sorted(
        (ROOT / "experiments" / f"AP{N_AP}_UE{UE}").glob("train_*/READY"),
        key=lambda q: q.stat().st_mtime, reverse=True,
    )
    if not ready:
        raise FileNotFoundError("No completed training model")
    weights = sorted(p for p in ready[0].parent.glob("model*.pt")
                     if p.with_suffix(".json").is_file())
    if not weights:
        raise FileNotFoundError(f"No model*.pt with JSON sidecar in {ready[0].parent}")
    return weights[0]


def load_policy(path):
    from fine_td3 import actor, torch

    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    net = actor(metadata["ue"])
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    net.eval()

    @torch.no_grad()
    def predict(state):
        return net(torch.from_numpy(state)).numpy()

    return predict, metadata


def track_ok(path, meta, frames):
    """Validate against the CHECKPOINT's configuration, not today's settings.py."""
    try:
        with np.load(path) as t:
            return (int(t["num_users"]) == meta["ue"]
                    and int(t["total_aps"]) == N_AP
                    and str(t["layout"]) == LAYOUT
                    and np.isclose(t["dt"], DT)
                    and np.allclose([t["v_min"], t["v_max"]], meta["v"])
                    and t["user_pos_seq"].shape[1:] == (meta["ue"], 3)
                    and len(t["user_pos_seq"]) >= frames + 1
                    and t["user_vel_seq"].shape == t["user_pos_seq"].shape)
    except (KeyError, ValueError, OSError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--folder", type=Path, default=None,
                   help="Defaults to the folder matching the checkpoint's speed range")
    p.add_argument("--episodes", type=int, default=0, help="0 = all matching tracks")
    p.add_argument("--frames", type=int, default=FRAMES,
                   help="Causal frames per track, shared by every method")
    p.add_argument("--prebeam", type=float, default=None,
                   help="Nominal single-antenna SNR target in dB; omit for the fixed 15/10 dBm budgets")
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()

    model = (a.model or latest_model()).resolve()
    policy, meta = load_policy(model)
    widths = tuple(meta["widths"])
    folder = (a.folder or ROOT /
              f"gen_trajectories_nu{meta['ue']}_nap{N_AP-1}_v{meta['v'][0]}_v{meta['v'][-1]}").resolve()
    if list(meta["v"]) != list(VELOCITY) or list(widths) != list(SETTINGS_W):
        print("注意：当前 settings.py / run_simulation.py 配置与检查点不一致，"
              "本次对比以检查点元数据为准（速度 %s，展宽 %s）" % (meta["v"], list(widths)),
              flush=True)
    frames = a.frames
    if frames < 1:
        p.error("--frames must be positive")
    tracks = sorted(t for t in folder.glob("trajectory_ep_*.npz") if track_ok(t, meta, frames))
    if a.episodes:
        tracks = tracks[:a.episodes]
    if not tracks:
        raise FileNotFoundError(f"No matching trajectories in {folder}")

    # Identical env/basis tables for every track and every method.
    setup = prepare_replay(meta["ue"], MAIN_POWER_DBM, SMALL_POWER_DBM,
                           GRID_M, widths, policy_enabled=True)
    targets = None if a.prebeam is None else [a.prebeam]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = (a.output or ROOT / "simulation_results" / f"fair_{stamp}").resolve()
    out.mkdir(parents=True)

    header = ["track", "step", "width", "prebeam_snr_db", "SE", "linear_mean_snr",
              "linear_mean_sinr", "main_budget_dbm", "small_budget_dbm",
              "single_antenna_median_gain_db", "method"]
    totals = {}
    with (out / "frames.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for track in tracks:
            print(f"轨迹 {track.relative_to(ROOT)}", flush=True)
            for row in replay(track, grid_step=GRID_M, prebeam_targets=targets,
                              bs=MAIN_POWER_DBM, ap=SMALL_POWER_DBM, widths=widths,
                              benchmark=True, policy=policy, setup=setup, frames=frames):
                writer.writerow([str(track.relative_to(ROOT)), *row])
                totals.setdefault((row[-1], row[1]), []).append(float(row[3]))

    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "width", "frames", "min_se", "mean_se", "max_se",
                         "mean_gbps_x0.8", "frames_ge120", "status"])
        for (method, width), values in sorted(totals.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            low, mean, high = (round(float(f(values)), 3)
                               for f in (np.min, np.mean, np.max))
            writer.writerow([method, width, len(values), low, mean, high,
                             round(0.8 * mean, 3), sum(v >= 120 for v in values), "完成"])
            print(f"{method:12s} {str(width):>5s}  min={low:9.3f} mean={mean:9.3f} "
                  f"max={high:9.3f}  x0.8={0.8*mean:9.3f}", flush=True)

    (out / "config.json").write_text(json.dumps({
        "footing": "run_simulation.py / offline_cmt_causal_light.replay",
        "model": str(model.relative_to(ROOT)),
        "model_widths": list(widths), "settings_W": list(SETTINGS_W),
        "widths_match_settings": list(widths) == list(SETTINGS_W),
        "model_velocity": list(meta["v"]), "settings_velocity": list(VELOCITY),
        "tracks": [str(t.relative_to(ROOT)) for t in tracks],
        "frames_per_track": frames, "ue": meta["ue"], "dt": meta["dt"],
        "main_power_dbm": MAIN_POWER_DBM, "small_power_dbm": SMALL_POWER_DBM,
        "prebeam_snr_db": a.prebeam, "grid_m": GRID_M,
        "unit": "bit/s/Hz (no 0.8 factor)",
        "note": "prebeam_snr_db=None means one common fixed power budget for every track",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
