"""Check the 24-AP layout, actor dimensions and UE associations on saved tracks."""
from pathlib import Path
import argparse
import numpy as np
from scene import Scene140GHz
from settings import N_AP, N_SMALL, N_UE, LAYOUT, STATE_PER_UE, ACTION_DIM, DT


def check(path):
    from fine_td3 import actor, slots, torch
    with np.load(path) as f:
        assert f["layout"] == LAYOUT and f["num_aps"] == N_SMALL
        assert f["total_aps"] == N_AP and f["num_users"] == N_UE
        assert np.isclose(f["dt"], DT)
        pos = f["user_pos_seq"]
        assert pos.shape[1:] == (N_UE, 3)
        assert f["large_scale_pl_seq"].shape == (len(pos), N_UE, N_AP)
        assert np.isfinite(f["large_scale_pl_seq"]).all()
    scene = Scene140GHz(seed=42)
    nodes = np.vstack([scene.bs_pos, scene.ap_positions])
    assert len(np.unique(nodes, axis=0)) == N_AP
    assert np.allclose(nodes[0], [0, 0, 2.4])
    activity = []
    for frame in pos[:-1]:
        scene.ue_positions = frame
        scene._assign_served_users()
        for u, keys in scene.user_serving_devices.items():
            assert len(set(keys)) == 6 and "bs" in keys
            assert all(u in scene.device_served_users[key] for key in keys)
        counts = [len(a) for a in scene.device_served_users.values()]
        assert counts[0] == N_UE <= scene.n_rf_bs and max(counts[1:]) <= scene.n_rf_ap
        activity.append(np.array(counts) > 0)
    x = torch.zeros(N_UE * STATE_PER_UE)
    y = actor()(x).detach().numpy()
    assert y.shape == (ACTION_DIM,) and slots(y).shape == (N_AP,)
    print(f"State={x.numel()}, action={len(y)}, AP={N_AP}, UE={N_UE}")
    print(f"Active AP/frame={np.mean(np.sum(activity,axis=1)):.2f}, "
          f"main AP active frames={np.sum(np.array(activity)[:,0])}/{len(activity)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    check(parser.parse_args().trajectory)
