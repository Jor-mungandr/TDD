from offline_compare import digital, ROOT, OUT
from pathlib import Path
from channels import np, physical, reset, device_design
from types import SimpleNamespace
from settings import V_MIN, V_MAX
from unittest.mock import patch


def check():
    for side in (4, 8):
        c = SimpleNamespace(ue=16, bs=15, ap=10, v=[V_MIN, V_MAX], small_side=side)
        e, b = physical(c)
        reset(e, 42)
        for i, dk in enumerate(e.device_keys[:2]):
            users = e.scene.device_served_users[dk]
            m = side**2 if i else 256
            assert len(users) > 0
            actual = digital(e, dk, users, b[i][21])
            with patch.object(e, "_build_rf_matrix", return_value=np.eye(m)):
                reference = device_design(e, dk, users, b[i][[21]])[3][0]
            error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
            print(side, dk, error)
            assert error < 1e-6
    a = np.load(ROOT / "trajectory_ep_0000.npz")
    old = list(Path("smoke_check").glob("gen*/trajectory_ep_0000.npz"))
    if old:
        np.testing.assert_array_equal(
            a["user_pos_seq"], np.load(old[0])["user_pos_seq"]
        )
    import pandas as pd

    df = pd.read_csv(OUT / "frames.csv")
    assert len(df) == 5 * 199 * 24
    assert not df.duplicated(
        ["episode", "frame", "center", "side", "k", "method"]
    ).any()
    baseline = df.query('episode==0 and center==0 and method=="Hybrid_0.08"')
    np.testing.assert_allclose(baseline.SE.mean(), 37.077765456368475 / 0.8, rtol=1e-6)
    print("Verified frame count, paired keys and baseline.")


if __name__ == "__main__":
    check()
