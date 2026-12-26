import numpy as np
from scipy.optimize import linear_sum_assignment
from settings import N_AP, N_UE
import matplotlib.pyplot as plt
from settings import GRID_X, GRID_Y

# --- 加入以下两行，全局解决中文乱码与负号显示问题 ---
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "SimSun",
]  # 优先使用黑体或微软雅黑
plt.rcParams["axes.unicode_minus"] = False  # 正常显示坐标轴上的负号 (-)


class Scene140GHz:
    """
    140 GHz 室内网格协作 AP 场景建模类。

    参数:
        scenario_mode (int|str): 网格中的设备总数（含 BS）。
            第 0 个设备恒为 BS（大 AP），其余为普通 AP。
        num_users (int): 室内用户 (UE) 数量
        user_dist (str): 用户分布模式: 'fixed' / 'random' / 'gaussian'
        seed (int, optional): 随机数种子, 用于确保仿真可复现
        assign_mode (str): 用户-设备关联策略，当前仅 'ue_centric'
    """

    def __init__(
        self,
        scenario_mode=N_AP,
        num_users=N_UE,
        user_dist="random",
        seed=None,
        assign_mode="ue_centric", small_count=5, centered=True,
    ):
        self.scenario_mode = scenario_mode
        self.num_users = num_users
        self.user_dist = user_dist
        self.seed = seed

        if self.seed is not None:
            np.random.seed(self.seed)
        if assign_mode != "ue_centric":
            raise ValueError(
                f"不支持的关联策略: {assign_mode}，当前仅支持 'ue_centric'"
            )
        self.assign_mode = assign_mode
        self.topk_per_ue = 2
        self.n_rf_ap = 4
        self.n_rf_bs = 16

        # --- 统一基础空间边界设置 (长10m x 宽10m x 高3m；无玻璃/穿墙面) ---
        self.room_bounds = {"x": [-5.0, 5.0], "y": [-5.0, 5.0], "z": [0.0, 3.0]}

        # Preserve all 23 small sites, optionally relocate only the main AP.
        self.positions = np.array([
            (x, y, 2.4)
            for y in np.linspace(4.8, -4.8, GRID_Y)
            for x in np.linspace(4.8, -4.8, GRID_X)
        ])

        # --- 初始化场景与用户 ---
        if centered:
            self.positions[0, :2] = 0
        self.small_count = small_count
        self.absorption = 0.055 * np.log(10) / 10
        self.ap_positions = None
        self.ue_positions = None
        self.device_served_users = None  # 将在 reset 时填充
        self.user_serving_devices = None  # 反向映射
        self._setup_scenario()
        self.reset()

    def _setup_scenario(self):
        if int(self.scenario_mode) != N_AP:
            raise ValueError(f"This grid requires {N_AP} APs including the main AP")
        self.bs_pos = self.positions[0].copy()
        self.ap_positions = self.positions[1:].copy()

    def _assign_ue_centric(self):
        if self.small_count == 0:
            return self._assign_legacy()
        if self.small_count not in (4, 5) or self.num_users > self.n_rf_bs:
            raise ValueError("Require 4 or 5 small APs and at most 16 users")
        # Inverse LOS power gain up to the common free-space constant.
        d = np.linalg.norm(self.ue_positions[:, None] - self.ap_positions, axis=2)
        loss = d**2 * np.exp(self.absorption * d)
        assigned = np.zeros_like(d, dtype=bool)
        slots = np.repeat(np.arange(d.shape[1]), self.n_rf_ap)
        offset = np.arange(len(slots)) % self.n_rf_ap
        for _ in range(self.small_count):
            load = assigned.sum(0)[slots] + offset
            cost = loss[:, slots] * (1 + load)
            cost[:, load >= self.n_rf_ap] = np.inf
            cost[assigned[:, slots]] = np.inf
            users, chosen = linear_sum_assignment(cost)
            assigned[users, slots[chosen]] = True
        self.device_served_users = {"bs": list(range(self.num_users))}
        self.user_serving_devices = {u: ["bs"] for u in range(self.num_users)}
        for i, mask in enumerate(assigned.T):
            key = f"ap_{i}"
            self.device_served_users[key] = np.flatnonzero(mask).tolist()
            for u in self.device_served_users[key]:
                self.user_serving_devices[u].append(key)

    def _assign_legacy(self):
        """
        UE-为中心的 AP-UE 关联策略：
        1. 每个 UE 选择距离最近的 topk_per_ue 个 AP 作为服务AP
        2. BS 与小型 AP 一同参与最近邻选择
        3. 每个 AP 最多服务 n_rf_ap 个 UE（按距离裁剪，保留最近的）
        4. 被 AP 裁剪掉的 UE 由 BS 兜底接管
        5. BS 最多服务 n_rf_bs 个 UE（超出部分仅作为干扰源）
        6. 构建 user_serving_devices 反向映射
        """
        num_ap = self.ap_positions.shape[0] if self.ap_positions is not None else 0
        ap_keys = [f"ap_{i}" for i in range(num_ap)]
        all_dev_keys = ["bs"] + ap_keys

        self.device_served_users = {dk: [] for dk in all_dev_keys}
        self.user_serving_devices = {u: [] for u in range(self.num_users)}

        # Step1: 每个 UE 选 topk_per_ue 个最近的服务设备（BS 与 AP 平等竞争）
        # UE0 不再强制绑定 BS，所有 UE 一视同仁
        for u in range(self.num_users):
            dev_distances = []
            dev_distances.append(
                (np.linalg.norm(self.ue_positions[u] - self.bs_pos), "bs")
            )
            for i, ap_pos in enumerate(self.ap_positions):
                d = np.linalg.norm(self.ue_positions[u] - ap_pos)
                dev_distances.append((d, f"ap_{i}"))
            dev_distances.sort(key=lambda x: x[0])
            selected = [dk for _, dk in dev_distances[: self.topk_per_ue]]
            for dk in selected:
                self.device_served_users[dk].append(u)

                self.user_serving_devices[u].append(dk)

        overflow_to_bs = []
        for ap_key in ap_keys:
            served = self.device_served_users[ap_key]
            if len(served) <= self.n_rf_ap:
                continue
            scored = []
            for u in served:
                d = np.linalg.norm(
                    self.ue_positions[u] - self.ap_positions[int(ap_key.split("_")[1])]
                )
                scored.append((d, u))
            scored.sort(key=lambda x: x[0])
            keep = {u for _, u in scored[: self.n_rf_ap]}
            removed = [u for _, u in scored[self.n_rf_ap :]]
            self.device_served_users[ap_key] = [u for u in served if u in keep]
            for u in removed:
                self.user_serving_devices[u] = [
                    dk for dk in self.user_serving_devices[u] if dk != ap_key
                ]
            overflow_to_bs.extend(removed)

        for u in overflow_to_bs:
            if u not in self.device_served_users["bs"]:
                self.device_served_users["bs"].append(u)
                self.user_serving_devices[u].append("bs")

        bs_served = self.device_served_users["bs"]
        if len(bs_served) > self.n_rf_bs:
            scored_bs = []
            for u in bs_served:
                d = np.linalg.norm(self.ue_positions[u] - self.bs_pos)
                scored_bs.append((d, u))
            scored_bs.sort(key=lambda x: x[0])
            keep_bs = {u for _, u in scored_bs[: self.n_rf_bs]}
            self.device_served_users["bs"] = [u for u in bs_served if u in keep_bs]
            for u in bs_served:
                if u not in keep_bs:
                    self.user_serving_devices[u] = [
                        dk for dk in self.user_serving_devices[u] if dk != "bs"
                    ]

        all_assigned = set()
        for dk in all_dev_keys:
            all_assigned.update(self.device_served_users[dk])
        unassigned = set(range(self.num_users)) - all_assigned
        if unassigned:
            print(
                f"[UE-centric] UE {sorted(unassigned)} 未被任何设备服务，仅作为干扰源"
            )

    def _assign_served_users(self):
        """构建设备‑用户服务映射；每步调用以跟随用户移动动态更新。"""
        self._assign_ue_centric()

    def reset(self, seed=None):
        """重置室内用户位置"""
        if seed is not None:
            self.seed = seed
            np.random.seed(self.seed)

        if self.user_dist == "fixed":
            self.ue_positions = self._dist_fixed()
        elif self.user_dist == "random":
            self.ue_positions = self._dist_random()
        elif self.user_dist == "gaussian":
            self.ue_positions = self._dist_gaussian()
        else:
            raise ValueError(
                f"不支持的用户分布模式: {self.user_dist}，请选择 'fixed', 'random' 或 'gaussian'"
            )
        self._assign_served_users()

    def _dist_fixed(self):
        """用户分布：固定位置生成"""
        # 如果是标准数量，使用预设的典型坐标
        if self.num_users == 3:
            return np.array(
                [
                    [4.5, 4.8, 1.1],  # 靠窗重度干扰
                    [4.5, 4.0, 1.1],  # 居中
                    [4.0, 4.8, 1.1],  # 右下
                ]
            )
        if self.num_users == 4:
            return np.array(
                [
                    [4.5, 4.8, 1.1],  # 靠窗重度干扰
                    [4.5, 4.0, 1.1],  # 居中
                    [4.0, 4.8, 1.1],  # 右下
                    [4.0, 3.0, 1.1],  # 左下高信噪比
                ]
            )
        if self.num_users == 5:
            return np.array(
                [
                    [4.5, 4.8, 1.1],  # 靠窗重度干扰
                    [4.5, 4.0, 1.1],  # 居中
                    [4.0, 4.8, 1.1],  # 右下
                    [4.0, 3.0, 1.1],  # 左下高信噪比
                    [-3.0, 1.0, 1.1],  # 右下
                ]
            )
        elif self.num_users == 6:
            return np.array(
                [
                    [4.5, 4.8, 1.1],  # 靠窗重度干扰
                    [4.5, 4.5, 1.1],  # 居中
                    [4.3, 4.8, 1.1],  # 右下
                    [4.0, 2.0, 1.1],  # 左下高信噪比
                    [-3.0, 1.0, 1.1],  # 右下
                    [-4.0, -4.0, 1.1],  # 左下高信噪比
                ]
            )
        elif self.num_users == 7:
            return np.array(
                [
                    [4.5, 4.8, 1.1],  # 靠窗重度干扰
                    [4.5, 4.5, 1.1],  # 居中
                    [4.3, 4.8, 1.1],  # 右下
                    [4.0, 2.0, 1.1],  # 左下高信噪比
                    [-3.0, 0.0, 1.1],  # 右下
                    [-3.0, -4.0, 1.1],  # 左下高信噪比
                    [-4.0, -4.0, 1.1],  # 左下高信噪比
                ]
            )
        else:
            # 当请求用户数非预设时，在室内容积内规则网格生成
            x_vals = np.linspace(-3.5, 3.5, self.num_users)
            y_vals = np.linspace(-3.5, 3.5, self.num_users)
            z_vals = np.full(self.num_users, 1.1)
            return np.column_stack((x_vals, np.random.permutation(y_vals), z_vals))

    def _dist_random(self):
        """用户分布：室内均匀随机分布 (Uniform)"""
        # 考虑墙体安全边距 0.5m，用户高度固定在 1.0 ~ 1.2m 之间（桌面设备/持机高度）
        x = np.random.uniform(-4.5, 4.5, self.num_users)
        y = np.random.uniform(-4.5, 4.5, self.num_users)
        z = np.random.uniform(1.0, 1.2, self.num_users)
        return np.column_stack((x, y, z))

    def _dist_gaussian(self):
        """用户分布：高斯聚集分布 (Gaussian) - 模拟热点办公区域聚集"""
        # 假设会议桌或中心办公区位于 (0, 1)，标准差为 1.5m
        center_x, center_y = 0.0, 1.0
        sigma = 1.5

        x = np.random.normal(center_x, sigma, self.num_users)
        y = np.random.normal(center_y, sigma, self.num_users)
        z = np.random.normal(1.1, 0.05, self.num_users)  # 高度在 1.1m 附近极小震荡

        # 裁剪边界，确保用户不会“穿墙”
        x = np.clip(x, -4.5, 4.5)
        y = np.clip(y, -4.5, 4.5)
        z = np.clip(z, 0.8, 1.5)
        return np.column_stack((x, y, z))

    def visualize(self):
        """可视化当前的 3D 干扰与通信场景"""
        fig = plt.figure(figsize=(11, 8), dpi=100)
        ax = fig.add_subplot(111, projection="3d")

        # --- 1. 绘制房间边界框架 ---
        rx, ry, rz = self.room_bounds["x"], self.room_bounds["y"], self.room_bounds["z"]
        # 顶点
        p = np.array(
            [
                [rx[0], ry[0], rz[0]],
                [rx[1], ry[0], rz[0]],
                [rx[1], ry[1], rz[0]],
                [rx[0], ry[1], rz[0]],
                [rx[0], ry[0], rz[1]],
                [rx[1], ry[0], rz[1]],
                [rx[1], ry[1], rz[1]],
                [rx[0], ry[1], rz[1]],
            ]
        )
        # 12条框架线
        lines = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]
        for idx1, idx2 in lines:
            ax.plot(
                [p[idx1, 0], p[idx2, 0]],
                [p[idx1, 1], p[idx2, 1]],
                [p[idx1, 2], p[idx2, 2]],
                color="gray",
                linestyle="-",
                linewidth=1,
                alpha=0.6,
            )

        # --- 2. 绘制网格设备：BS 为大 AP ---
        ax.scatter(
            self.bs_pos[0],
            self.bs_pos[1],
            self.bs_pos[2],
            c="red",
            marker="^",
            s=140,
            label="BS (large AP)",
        )
        ax.text(
            self.bs_pos[0] - 0.2,
            self.bs_pos[1] + 0.2,
            self.bs_pos[2] + 0.3,
            "BS",
            color="red",
            fontsize=12,
        )

        # --- 3. 绘制普通室内 AP ---
        for i, ap in enumerate(self.ap_positions):
            ax.scatter(
                ap[0],
                ap[1],
                ap[2],
                c="blue",
                marker="s",
                s=100,
                label="Indoor AP" if i == 0 else "",
            )
            ax.text(
                ap[0] - 0.6,
                ap[1] - 0.5,
                ap[2] + 0.3,
                f"AP {i + 1}",
                color="blue",
                fontsize=12,
            )

        # --- 4. 绘制室内用户 (UEs) 及地面投影线 ---
        for i, ue in enumerate(self.ue_positions):
            ax.scatter(
                ue[0],
                ue[1],
                ue[2],
                c="green",
                marker="o",
                s=60,
                label="Indoor UE" if i == 0 else "",
            )
            ax.text(
                ue[0] + 0.3,
                ue[1],
                ue[2] + 0.15,
                f"UE {i + 1}",
                color="darkgreen",
                fontsize=9,
            )
            # 地面投影辅助线
            ax.plot(
                [ue[0], ue[0]],
                [ue[1], ue[1]],
                [0, ue[2]],
                color="lightgray",
                linestyle="--",
                linewidth=1,
            )

        # --- 图表整体布局调整 ---
        ax.set_title(
            f"140 GHz 网格协作 AP 场景 - 设备数: {self.scenario_mode} | 分布: {self.user_dist.upper()}",
            fontsize=14,
            pad=20,
        )
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z / 高度 (m)")
        ax.set_xlim(rx[0] - 1, rx[1] + 1)
        ax.set_ylim(ry[0] - 1, ry[1] + 1)
        ax.set_zlim(rz[0], rz[1] + 1)
        ax.view_init(elev=25, azim=-35)
        ax.legend(loc="upper left")
        ax.grid(True)
        plt.tight_layout()
        plt.show()
