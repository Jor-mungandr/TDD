"""Regenerate the paired comparison figure and per-track differences."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

out = Path("offline_center")
df = pd.read_csv(out / "episodes.csv")
df["case"] = list(zip(df.center, df.side, df.k))
cases = [(0, 4, 0), (1, 4, 0), (1, 4, 4), (1, 4, 5), (1, 8, 4), (1, 8, 5)]
labels = [
    "角点 · 原关联",
    "中心 · 原关联",
    "中心 + 4 小 AP",
    "中心 + 5 小 AP",
    "中心 + 4 小 AP",
    "中心 + 5 小 AP",
]
methods = ["Hybrid_0.001", "Hybrid_0.08", "Hybrid_0.2", "Digital_0.08"]
names = ["混合窄零陷 0.001", "混合 0.08", "混合宽零陷 0.2", "全数字 0.08"]


def series(case, method):
    a = (
        df[(df.case == case) & (df.method == method)]
        .set_index("episode")
        .SE.sort_index()
    )
    assert len(a) == 5
    return a


plt.rcParams.update(
    {"font.sans-serif": ["Microsoft YaHei", "SimHei"], "axes.unicode_minus": False}
)
fig, ax = plt.subplots(figsize=(11, 5.6))
y = np.arange(6)
for j, (mode, name, color) in enumerate(
    zip(methods, names, ["#7893ad", "#0061a8", "#039a84", "#ce5418"])
):
    v = np.stack([series(case, mode) for case in cases])
    ax.errorbar(
        v.mean(1),
        y + (j - 1.5) * 0.19,
        xerr=v.std(1, ddof=1),
        fmt="o",
        color=color,
        capsize=3,
        label=name,
    )
    if j in (1, 3):
        for i, row in enumerate(v):
            ax.text(
                row.mean() + row.std(ddof=1) + 0.45,
                i + (j - 1.5) * 0.19,
                f"{row.mean():.2f}",
                va="center",
                fontsize=9,
                color=color,
            )
ax.set_yticks(y, [f"{label}   {s}×{s}" for label, (_, s, _) in zip(labels, cases)])
ax.invert_yaxis()
ax.set_xlim(40, 73)
ax.set_xlabel("系统总频谱效率（bit/s/Hz）")
ax.grid(axis="x", alpha=0.2)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
fig.suptitle(
    "24 AP、16 UE 同轨迹对照    |    均值与轨迹间标准差（5 条轨迹）", fontsize=14
)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out / "comparison.png", dpi=180)
pairs = {}
for mode in methods:
    v = [series(case, mode) for case in cases]
    for name, i, j in [
        ("move", 1, 0),
        ("association5", 3, 1),
        ("expand5", 5, 3),
        ("add5_4x4", 3, 2),
        ("add5_8x8", 5, 4),
        ("combined", 5, 0),
    ]:
        pairs[mode + "_" + name] = v[i] - v[j]
pairs["digital_vs_hybrid_8x8_k5"] = series(cases[-1], methods[3]) - series(
    cases[-1], methods[1]
)
pd.DataFrame(pairs).to_csv(out / "paired.csv")
