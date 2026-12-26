import numpy as np
import scipy.linalg as la
import time
import os


class HybridCMTDictionaryManager:
    def __init__(
        self,
        scenario,
        evaluator,
        N_RF,
        grid_step=0.5,
        delta_u=0.2,
        delta_v=0.2,
        use_spherical_wave=False,
    ):
        """
        混合架构【超轻量级极速字典】(统一系统架构版)
        - 彻底抛弃双层字典，仅离线存储 M_T x 1 导向矢量 (纯相位模拟波束)。
        - 废弃离线 EVD 特征分解，将算力焦点转移到在线 N_RF 基带空间的轻量投影。
        - 内置 w_final_cache，支持混合预编码的状态驱动懒加载。
        - use_interpolation: 是否启用邻域插值平滑波束切换 (默认 False，使用最近邻)
        """
        self.scenario = scenario
        self.evaluator = evaluator
        self.N_RF = N_RF
        self.delta_u = delta_u
        self.delta_v = delta_v
        self.use_spherical_wave = use_spherical_wave
        self.grid_step = grid_step
        self.x_grid = self._bounded_grid(self.scenario.L)
        self.y_grid = self._bounded_grid(self.scenario.W)

        # 1. 唯一需要落盘存储的层：存 M_T x 1 纯物理波束 (即模拟端 F_RF 的候选矢量)
        self.steering_dict = {}

        # 2. 状态驱动波束缓存库 (仅存在于运行时内存，记录最终的混合波束或基带权重)
        self.w_final_cache = {}

        # 3. 预先生成一次性的锥化矩阵 (全局共用)
        self.T_UPA = self._generate_sinc_taper_matrix()

        # 4. 离线预计算缓存：不同展宽对 (delta_u, delta_v) 下的 T_UPA/SVD
        self.beamwidth_candidates = np.zeros((0, 2), dtype=float)
        self.rank_candidates = []
        self.tupa_cache = {}

    def _bounded_grid(self, length):
        grid = np.arange(0, length, self.grid_step)
        return np.r_[grid[grid < length - 1e-12], float(length)]

    def _generate_sinc_taper_matrix(self, delta_u=None, delta_v=None):
        M_h, M_v = self.evaluator.M_h, self.evaluator.M_v
        delta_u = self.delta_u if delta_u is None else delta_u
        delta_v = self.delta_v if delta_v is None else delta_v
        m, m_prime = np.meshgrid(np.arange(M_h), np.arange(M_h), indexing="ij")
        n, n_prime = np.meshgrid(np.arange(M_v), np.arange(M_v), indexing="ij")
        arg_y = 1.0 * (m - m_prime) * delta_u
        arg_z = 1.0 * (n - n_prime) * delta_v
        T_M = np.sinc(arg_y)
        T_N = np.sinc(arg_z)
        return np.kron(T_M, T_N)

    def precompute_tupa_for_beamwidths(self, beamwidths, ranks=None):
        """离线预计算多个 beamwidth 候选对下的 T_UPA 及其 SVD。"""
        beamwidths = np.asarray(beamwidths, dtype=float)
        if beamwidths.ndim == 1:
            if beamwidths.size == 2:
                beamwidths = beamwidths.reshape(1, 2)
            else:
                beamwidths = np.stack([beamwidths, beamwidths], axis=1)
        if beamwidths.ndim != 2 or beamwidths.shape[1] != 2:
            raise ValueError("beamwidths must be shape (N, 2) or a 2-vector")

        unique_bw = np.unique(beamwidths, axis=0)
        self.beamwidth_candidates = unique_bw
        self.rank_candidates = (
            [] if ranks is None else sorted(set(int(r) for r in ranks if r > 0))
        )
        self.tupa_cache = {}

        for bw_u, bw_v in self.beamwidth_candidates:
            T = self._generate_sinc_taper_matrix(
                delta_u=self.delta_u * bw_u, delta_v=self.delta_v * bw_v
            )
            U, S, Vh = np.linalg.svd(T, full_matrices=False)
            cache_entry = {"T_UPA": T, "U": U, "S": S, "Vh": Vh, "rank_bases": {}}
            if self.rank_candidates:
                for r in self.rank_candidates:
                    r = min(r, T.shape[0])
                    cache_entry["rank_bases"][r] = (U[:, :r], S[:r], Vh[:r, :])
            self.tupa_cache[(bw_u, bw_v)] = cache_entry

    def get_nearest_beamwidth(self, beamwidth):
        if len(self.beamwidth_candidates) == 0:
            return np.asarray(beamwidth, dtype=float)

        beamwidth = np.asarray(beamwidth, dtype=float)
        if beamwidth.ndim == 0:
            beamwidth = np.array([beamwidth, beamwidth], dtype=float)
        elif beamwidth.ndim == 1 and beamwidth.size == 2:
            pass
        else:
            raise ValueError("beamwidth must be scalar or pair")

        diffs = self.beamwidth_candidates - beamwidth.reshape(1, 2)
        dist = np.linalg.norm(diffs, axis=1)
        idx = int(np.argmin(dist))
        return self.beamwidth_candidates[idx].tolist()

    def get_tupa_basis(self, beamwidth, rank):
        beamwidth = np.asarray(beamwidth, dtype=float)
        if beamwidth.ndim != 1 or beamwidth.size != 2:
            raise ValueError("beamwidth must be shape (2,) when using exact lookup")

        key = (float(beamwidth[0]), float(beamwidth[1]))
        if key not in self.tupa_cache:
            raise KeyError(f"Beamwidth pair {key} not precomputed in tupa_cache")
        entry = self.tupa_cache[key]
        rank = min(int(rank), entry["U"].shape[1])
        if rank not in entry["rank_bases"]:
            U, S, Vh = entry["U"], entry["S"], entry["Vh"]
            entry["rank_bases"][rank] = (U[:, :rank], S[:rank], Vh[:rank, :])
        return entry["rank_bases"][rank]

    def _get_exact_near_field_steering_vector(self, ap_coord, target_coord):
        dx = target_coord[0] - ap_coord[0]
        dy = target_coord[1] - ap_coord[1]
        dz = target_coord[2] - ap_coord[2]
        d_3d = np.sqrt(dx**2 + dy**2 + dz**2)

        m_indices = np.arange(self.evaluator.M_h) - (self.evaluator.M_h - 1) / 2
        n_indices = np.arange(self.evaluator.M_v) - (self.evaluator.M_v - 1) / 2
        M_grid, N_grid = np.meshgrid(m_indices, n_indices)

        delta_x = M_grid.flatten() * self.evaluator.x_spacing
        delta_z = N_grid.flatten() * self.evaluator.x_spacing
        d_mn = np.sqrt(
            d_3d**2 + delta_x**2 + delta_z**2 - 2 * (dx * delta_x + dz * delta_z)
        )
        a_bk = np.exp(-1j * (2 * np.pi / self.evaluator.wavelength) * d_mn)
        return (a_bk / np.sqrt(self.evaluator.M_T)).reshape(-1, 1)

    def _get_far_field_plane_wave_steering_vector(self, ap_coord, target_coord):
        """
        远场平面波导向矢量：公共相位 + 方向相位（与论文式 (1) 一致）。
        阵元位于 x-z 平面，故方向相位只取 u 的 x/z 分量；不含多普勒。
        """
        ap_coord = np.asarray(ap_coord, dtype=float)
        target_coord = np.asarray(target_coord, dtype=float)
        diff = target_coord - ap_coord
        d_3d = float(np.linalg.norm(diff))
        u = diff / max(d_3d, 1e-12)

        m_indices = np.arange(self.evaluator.M_h) - (self.evaluator.M_h - 1) / 2.0
        n_indices = np.arange(self.evaluator.M_v) - (self.evaluator.M_v - 1) / 2.0
        M_grid, N_grid = np.meshgrid(m_indices, n_indices)
        delta_x = M_grid.flatten() * self.evaluator.x_spacing
        delta_z = N_grid.flatten() * self.evaluator.x_spacing

        lam = self.evaluator.wavelength
        common_phase = np.exp(-1j * 2.0 * np.pi * d_3d / lam)
        elem_phase = np.exp(1j * 2.0 * np.pi * (delta_x * u[0] + delta_z * u[2]) / lam)
        a_bk = common_phase * elem_phase
        return (a_bk / np.sqrt(self.evaluator.M_T)).reshape(-1, 1)

    def build_full_dictionary(self):
        mode_name = "近场球面波" if self.use_spherical_wave else "远场平面波"
        print(f"\n[离线阶段] 开始生成混合架构极速字典 (单层轻量版) | 模式: {mode_name}")
        start_time = time.time()

        for b_id, ap_coord in enumerate(self.scenario.ap_thz_coords):
            self.steering_dict[b_id] = np.zeros(
                (len(self.x_grid), len(self.y_grid), self.evaluator.M_T, 1),
                dtype=complex,
            )

            for i, x in enumerate(self.x_grid):
                for j, y in enumerate(self.y_grid):
                    grid_coord = np.array([x, y, self.scenario.ue_height])

                    if self.use_spherical_wave:
                        a_steer = self._get_exact_near_field_steering_vector(
                            ap_coord, grid_coord
                        )
                    else:
                        a_steer = self._get_far_field_plane_wave_steering_vector(
                            ap_coord, grid_coord
                        )

                    # 仅保留物理导向矢量，作为模拟端 F_RF 的拼装素材
                    self.steering_dict[b_id][i, j, :, :] = a_steer

        print(f"[离线阶段] 字典生成完毕！耗时: {time.time() - start_time:.2f} 秒")

    def get_analog_beam(self, ap_id, target_x, target_y):
        """
        在线极速提取：根据 use_interpolation 参数返回模拟波束
        - 方案 A (False): 最近邻查表 (硬件级强行对齐，有跳变风险)
        - 方案 B (True): 矢量双线性插值 (从物理底层抹平网格盲区)
        """

        # 原有的最近邻逻辑
        x_idx = (np.abs(self.x_grid - target_x)).argmin()
        y_idx = (np.abs(self.y_grid - target_y)).argmin()
        return self.steering_dict[ap_id][x_idx, y_idx, :, 0].reshape(-1, 1)

    def get_tapered_cov(self, ap_id, target_x, target_y):
        """
        在线极速合成：基带的展宽协方差直接依赖于底层的 get_analog_beam。
        底层的 a_steer 平滑了，R_bb 自然就平滑了，且完全避免了矩阵插值运算！
        """
        a_steer = self.get_analog_beam(ap_id, target_x, target_y)
        # 一次外积 + 一次哈达玛积，速度飙升至极致
        return (a_steer @ a_steer.conj().T) * self.T_UPA

    def save_to_file(self, filename_prefix="hybrid_cmt_dict", save_tupa=False):
        if not self.steering_dict:
            return
        try:
            env_L, env_W = self.scenario.L, self.scenario.W
            size_tag = f"L{env_L:.1f}_W{env_W:.1f}"
        except AttributeError:
            size_tag = "custom"
        wave_tag = "Spherical" if self.use_spherical_wave else "Plane"
        ap_count = len(self.steering_dict)

        # BS 字典只有 1 个设备，不加后缀；AP 字典加 AP 数量后缀
        if ap_count > 1:
            filename_full = f"{filename_prefix}_AP{ap_count}"
        else:
            filename_full = filename_prefix

        save_data = {
            "x_grid": self.x_grid,
            "y_grid": self.y_grid,
            "wave_model": wave_tag,
            "ap_count": ap_count,
        }

        for k in self.steering_dict.keys():
            save_data[f"steer_ap_{k}"] = self.steering_dict[k]

        if save_tupa and self.tupa_cache:
            save_data["beamwidth_candidates"] = self.beamwidth_candidates
            save_data["rank_candidates"] = np.asarray(self.rank_candidates, dtype=int)
            for idx, bw in enumerate(self.beamwidth_candidates):
                bw_tuple = tuple(bw)
                entry = self.tupa_cache[bw_tuple]
                save_data[f"T_UPA_bw_{idx}"] = entry["T_UPA"]
                save_data[f"U_bw_{idx}"] = entry["U"]
                save_data[f"S_bw_{idx}"] = entry["S"]
                save_data[f"Vh_bw_{idx}"] = entry["Vh"]

        np.savez_compressed(filename_full, **save_data)
        print(f"[CMT] 字典已保存: {filename_full} ({size_tag}, 设备数={ap_count})")

    def load_from_file(self, filename="hybrid_cmt_dict.npz"):
        actual_file = filename
        if not os.path.exists(filename):
            dirname = os.path.dirname(filename)
            basename = os.path.basename(filename)
            if dirname:
                files_in_dir = os.listdir(dirname)
            else:
                files_in_dir = os.listdir(".")
            for f in files_in_dir:
                if f.startswith(basename.replace(".npz", "")):
                    actual_file = os.path.join(dirname, f) if dirname else f
                    break
            if not os.path.exists(actual_file):
                raise FileNotFoundError(
                    f"找不到字典文件: {filename} (已尝试自动查找: {actual_file})"
                )
            print(f"[文件系统] 自动定位到: {actual_file}")

        print(f"\n[文件系统] 正在从 {actual_file} 加载混合轻量字典...")
        start_time = time.time()
        data = np.load(actual_file, allow_pickle=False)

        # 波前模型一致性校验：旧的球面波缓存不能用于当前远场配置
        expected_wave = "Plane" if not self.use_spherical_wave else "Spherical"
        cached_wave = (
            str(data["wave_model"]) if "wave_model" in data.files else "unknown"
        )
        if cached_wave != expected_wave:
            raise ValueError(
                f"Cached dictionary wave model is '{cached_wave}', but current "
                f"configuration requires '{expected_wave}'. Rebuild required."
            )

        self.steering_dict = {}
        self.w_final_cache = {}
        self.tupa_cache = {}

        if "x_grid" in data.files and "y_grid" in data.files:
            self.x_grid = data["x_grid"]
            self.y_grid = data["y_grid"]

        if "beamwidth_candidates" in data.files:
            self.beamwidth_candidates = data["beamwidth_candidates"].astype(float)
        if "rank_candidates" in data.files:
            self.rank_candidates = [int(x) for x in data["rank_candidates"]]

        for key in data.files:
            if key.startswith("steer_ap_"):
                ap_id = int(key.split("_")[-1])
                self.steering_dict[ap_id] = data[key].copy()

        # ============加载T‑UPA缓存【核心改动】============
        for idx, bw in enumerate(self.beamwidth_candidates):
            key_T = f"T_UPA_bw_{idx}"
            key_U = f"U_bw_{idx}"
            key_S = f"S_bw_{idx}"
            key_Vh = f"Vh_bw_{idx}"

            if (
                key_T in data.files
                and key_U in data.files
                and key_S in data.files
                and key_Vh in data.files
            ):
                # ✅新版本缓存：直接读取离线预计算好的SVD结果，**不再执行SVD**
                T = data[key_T].copy()
                U = data[key_U].copy()
                S = data[key_S].copy()
                Vh = data[key_Vh].copy()
                self.tupa_cache[tuple(bw)] = {
                    "T_UPA": T,
                    "U": U,
                    "S": S,
                    "Vh": Vh,
                    "rank_bases": {},  # rank_bases依然运行时动态按需生成，不持久化
                }
            else:
                # 🟡向后兼容：旧npz只存T_UPA，现场重新SVD
                if key_T in data.files:
                    print(f"⚠️ bw={bw} 检测为旧版缓存，缺失U/S/Vh，现场重新SVD！")
                    T = data[key_T].copy()
                    U, S, Vh = np.linalg.svd(T, full_matrices=False)
                    self.tupa_cache[tuple(bw)] = {
                        "T_UPA": T,
                        "U": U,
                        "S": S,
                        "Vh": Vh,
                        "rank_bases": {},
                    }

        print(f"[文件系统] 加载完毕！耗时: {time.time() - start_time:.3f} 秒")
