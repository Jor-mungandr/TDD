from settings import DT
import numpy as np
from scene import Scene140GHz
from channel_model import UserMobility


class THzFarFieldChannel:
    """
    四角协作 AP 场景的太赫兹远场信道（BS 只是一个配置更大的 AP）。

    Model parts:
    - Far-field planar array response with a common phase: equation (1)
    - Mobility-induced channel aging via position displacement only
      (no element-wise Doppler phase)
    - THz path loss and molecular absorption noise channel: equations (6)-(9)
    - Link blockage: equations (10)-(12)
    - Coherent multi-AP SINR and molecular absorption noise: equations (16), (17)

    所有设备均在房间内，不存在穿玻璃 / O2I 链路；BS 与 AP 使用完全相同的
    信道模型，仅在 RF 链数、天线数和发射功率上不同。
    """

    def __init__(
        self,
        scene,
        N_RF=4,
        N_RF_bs=8,
        N_RF_ap=4,
        f_c=140e9,
        bandwidth=0.8e9,
        M_h=4,
        M_v=4,
        G_tx_dB=5.0,
        G_rx_dB=5.0,
        K_fT=None,
        humidity=50.0,
        xi_block=0.05,
        stochastic_blockage=False,
        M_bs_h=16,
        M_bs_v=16,
        reset_vel_interval=20,
        seed=None,
        nlos_enabled=False,
        nlos_num_rays=2,
        nlos_angular_spread_deg=10.0,
        nlos_k_factor_db=6.0,
        nlos_scatter_dist_range=(1.0, 3.0),
        coherent_mui=True,
        element_gain=True,
    ):
        # 相干联合传输下，同一干扰用户的多个服务 AP 发送同一个符号 s_i。
        # 到达目标 UE 时这些分量先做复数幅度叠加（可能相长/相消），再取模平方；
        # 不同干扰用户符号独立，才按功率相加。False 可回退到旧的逐设备非相干口径。
        self.element_gain = bool(element_gain)
        self.coherent_mui = bool(coherent_mui)
        self.reset_vel_interval = reset_vel_interval
        self.scene = scene
        self.rng = np.random.RandomState(seed)

        self.N_RF = int(N_RF)
        self.N_RF_bs = int(N_RF_bs if N_RF_bs is not None else N_RF)
        self.N_RF_ap = int(N_RF_ap if N_RF_ap is not None else N_RF)
        self.f_c = f_c
        self.bandwidth = bandwidth
        self.c = 3e8
        self.wavelength = self.c / self.f_c

        self.M_h = M_h
        self.M_v = M_v
        self.M_total = M_h * M_v
        self.M_bs = M_bs_h * M_bs_v
        self.d_h = self.wavelength / 2.0
        self.d_v = self.wavelength / 2.0
        self.aperture_h = (M_h - 1) * self.d_h
        self.aperture_v = (M_v - 1) * self.d_v
        aperture_diag = np.sqrt(self.aperture_h**2 + self.aperture_v**2)
        self.near_field_distance = 2.0 * aperture_diag**2 / self.wavelength

        self.G_tx = 10 ** (G_tx_dB / 10.0)
        self.G_rx = 10 ** (G_rx_dB / 10.0)
        self.K_fT = (
            self._estimate_absorption_coeff(humidity) if K_fT is None else float(K_fT)
        )

        self.xi_block = xi_block
        self.stochastic_blockage = stochastic_blockage

        self.M_bs_h = M_bs_h
        self.M_bs_v = M_bs_v
        self.M_bs = M_bs_h * M_bs_v

        self.NF_dB = 10.0
        self.NF_linear = 10 ** (self.NF_dB / 10.0)
        self.N_0 = 10 ** ((-174.0 - 30.0) / 10.0)
        self.noise_power = self.N_0 * self.bandwidth * self.NF_linear

        self.mobility = None
        self.prev_user_positions = None
        self.dt = DT
        self.time_slot = 0
        self.user_channels = {}

        # --- NLOS / 角度扩展 (geometry-based, 与近场球面波一致) ---
        # Rician 合成: h = sqrt(K/(K+1))*h_LoS + sqrt(1/(K+1))*h_NLOS,
        # 总功率与纯 LoS 一致, 只引入角度色散。
        self.nlos_enabled = bool(nlos_enabled)
        self.nlos_num_rays = max(1, int(nlos_num_rays))
        self.nlos_angular_spread_deg = float(nlos_angular_spread_deg)
        self.nlos_k_linear = float(10.0 ** (float(nlos_k_factor_db) / 10.0))
        self.nlos_scatter_dist_range = (
            float(nlos_scatter_dist_range[0]),
            float(nlos_scatter_dist_range[1]),
        )
        # 散射体在世界坐标中静止(每个 episode 生成一次), 用户移动时角度自然漂移
        self._nlos_scatterers = {}

    def get_rf_count(self, device_key):
        """按设备返回射频链数。BS 和 AP 可以分别配置。"""
        if device_key == "bs":
            return self.N_RF_bs
        return self.N_RF_ap

    def _estimate_absorption_coeff(self, humidity):
        """
        Approximate molecular absorption coefficient K(f_T) in 1/m.
        Replace this with HITRAN/ITU data if exact environmental data is used.
        """
        abs_db_per_m = 0.05 + 0.005 * (humidity / 50.0)
        return abs_db_per_m * np.log(10.0) / 10.0

    def set_mobility(self, mobility_model="constant", seed=None, velocity_hold_steps=5):
        self.mobility = UserMobility(
            self.scene.num_users,
            mobility_model,
            seed,
            velocity_hold_steps=velocity_hold_steps,
        )
        self.prev_user_positions = None

    def init_mobility_from_positions(
        self, ue_positions, mobility_model="constant", seed=None, velocity_hold_steps=5
    ):
        self.mobility = UserMobility(
            num_users=len(ue_positions),
            mobility_model=mobility_model,
            seed=seed,
            velocity_hold_steps=velocity_hold_steps,
        )
        self.prev_user_positions = np.asarray(ue_positions).copy()
        """边界不对"""
        # 传入房间边界
        rb = self.scene.room_bounds
        x_min, x_max = rb["x"][0], rb["x"][1]
        y_min, y_max = rb["y"][0], rb["y"][1]
        z_min, z_max = rb["z"][0], rb["z"][1]
        self.mobility.set_scenario_bounds(x_min, x_max, y_min, y_max, z_min, z_max)

        # ✅关键：把本episode初始用户绝对坐标喂给mobility
        self.mobility.set_start_pos(ue_positions)

    def _ap_element_positions(self, ap_coord):
        m_idx = np.arange(self.M_h) - (self.M_h - 1) / 2.0
        n_idx = np.arange(self.M_v) - (self.M_v - 1) / 2.0
        m_grid, n_grid = np.meshgrid(m_idx, n_idx)

        elem_x = m_grid.reshape(-1) * self.d_h
        elem_y = np.zeros(self.M_total)
        elem_z = n_grid.reshape(-1) * self.d_v

        return np.column_stack(
            [
                ap_coord[0] + elem_x,
                ap_coord[1] + elem_y,
                ap_coord[2] + elem_z,
            ]
        )

    def _bs_element_positions(self, bs_coord):
        """BS UPA 各阵元的世界坐标 (M_bs_h × M_bs_v, 半波长间距)"""
        m_idx = np.arange(self.M_bs_h) - (self.M_bs_h - 1) / 2.0
        n_idx = np.arange(self.M_bs_v) - (self.M_bs_v - 1) / 2.0
        m_grid, n_grid = np.meshgrid(m_idx, n_idx)

        d_bs = self.wavelength / 2.0
        elem_x = m_grid.reshape(-1) * d_bs
        elem_y = np.zeros(self.M_bs)
        elem_z = n_grid.reshape(-1) * d_bs

        return np.column_stack(
            [
                bs_coord[0] + elem_x,
                bs_coord[1] + elem_y,
                bs_coord[2] + elem_z,
            ]
        )

    def far_field_array_response(self, ap_coord, user_coord, is_bs=False):
        """
        Far-field planar array response with the common phase retained.
        The response has unit norm; distance-dependent attenuation is
        handled by path-loss coefficients. Mobility is modeled only through
        the displaced user position (channel aging), not via a Doppler phase.
        """
        ap_coord = np.asarray(ap_coord, dtype=float)
        user_coord = np.asarray(user_coord, dtype=float)
        d_center = float(np.linalg.norm(user_coord - ap_coord))
        u = (user_coord - ap_coord) / max(d_center, 1e-12)

        elem_positions = (
            self._bs_element_positions(ap_coord)
            if is_bs
            else self._ap_element_positions(ap_coord)
        )
        elem_offset = elem_positions - ap_coord
        proj = elem_offset @ u
        common_phase = np.exp(-1j * 2.0 * np.pi * d_center / self.wavelength)
        elem_phase = np.exp(1j * 2.0 * np.pi * proj / self.wavelength)

        n_elem = self.M_bs if is_bs else self.M_total
        # Unit-norm steering vector, consistent with (1) in the paper and CMT.py
        b_bk = (common_phase * elem_phase / np.sqrt(n_elem)).reshape(-1, 1)
        distances = np.full(n_elem, d_center, dtype=float)
        return b_bk, distances, d_center

    def spherical_wave_array_response(
        self, ap_coord, user_coord, user_velocity=None, is_bs=False
    ):
        """Deprecated alias of far_field_array_response; velocity is ignored."""
        return self.far_field_array_response(ap_coord, user_coord, is_bs=is_bs)

    def compute_thz_path_coefficients(self, distance):
        """Return the attenuated signal and a zero legacy reradiation coefficient."""
        d = np.maximum(distance, 1e-12)
        spreading = (
            self.c * np.sqrt(self.G_tx * self.G_rx) / (4.0 * np.pi * self.f_c * d)
        )
        absorption_amp = np.exp(-0.5 * self.K_fT * d)
        return spreading * absorption_amp, np.zeros_like(absorption_amp)

    def compute_path_loss(self, distance):
        pl, _ = self.compute_thz_path_coefficients(distance)
        return pl

    def compute_path_loss_db(self, distance):
        pl = np.maximum(np.abs(self.compute_path_loss(distance)), 1e-30)
        return -20.0 * np.log10(pl)

    def check_near_field(self, distance):
        ratio = distance / self.near_field_distance
        return ratio < 1.0, ratio

    def sample_blockage(self, distance):
        prob_unblocked = float(np.exp(-self.xi_block * distance))
        if not self.stochastic_blockage:
            return 1.0, prob_unblocked
        return float(self.rng.binomial(1, prob_unblocked)), prob_unblocked

    # ------------------------------------------------------------------
    # NLOS / 角度扩展
    # ------------------------------------------------------------------
    def reset_nlos_scatterers(self):
        """清空散射体缓存, 使新 episode 重新采样(保证同 seed 可复现)。"""
        self._nlos_scatterers = {}

    def _nearest_device_position(self, user_coord):
        """取离用户最近的设备(BS 或 AP)作为角度扩展的参考方向锚点。"""
        candidates = [np.asarray(self.scene.bs_pos, dtype=float)]
        if self.scene.ap_positions is not None:
            candidates.extend(
                [np.asarray(p, dtype=float) for p in self.scene.ap_positions]
            )
        dists = [float(np.linalg.norm(user_coord - c)) for c in candidates]
        return candidates[int(np.argmin(dists))]

    def _sample_scatterers_for_user(self, user_idx, user_coord):
        """
        为每个用户生成静止散射体(世界坐标, 每个 episode 只生成一次)。
        以"用户 -> 最近设备"的 LoS 方向为锚, 方位/俯仰各加 N(0, sigma_AS) 扰动。
        """
        if not self.nlos_enabled:
            return None
        if user_idx in self._nlos_scatterers:
            return self._nlos_scatterers[user_idx]

        anchor_pos = self._nearest_device_position(user_coord)
        to_anchor = anchor_pos - user_coord
        norm = float(np.linalg.norm(to_anchor))
        base = to_anchor / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])

        ref = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(base, ref))) > 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        e1 = np.cross(base, ref)
        e1 /= max(float(np.linalg.norm(e1)), 1e-12)
        e2 = np.cross(base, e1)

        sigma = np.deg2rad(self.nlos_angular_spread_deg)
        rb = self.scene.room_bounds
        scatterers = []
        for _ in range(self.nlos_num_rays):
            d_phi = float(self.rng.normal(0.0, sigma))
            d_theta = float(self.rng.normal(0.0, sigma))
            direction = (
                np.cos(d_theta) * (np.cos(d_phi) * base + np.sin(d_phi) * e1)
                + np.sin(d_theta) * e2
            )
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            r = float(self.rng.uniform(*self.nlos_scatter_dist_range))
            pos = user_coord + r * direction
            pos[0] = np.clip(pos[0], rb["x"][0] + 0.1, rb["x"][1] - 0.1)
            pos[1] = np.clip(pos[1], rb["y"][0] + 0.1, rb["y"][1] - 0.1)
            pos[2] = np.clip(pos[2], rb["z"][0] + 0.1, rb["z"][1] - 0.1)
            scatterers.append(pos)

        self._nlos_scatterers[user_idx] = scatterers
        return scatterers

    def _compose_ray_response(
        self, device_coord, user_coord, scatterers, b_los, d_los, is_bs=False
    ):
        """
        Rician 合成 LoS 主径 + 多条 NLOS 反射径。
        每条反射径: 设备 -> 散射体 -> 用户, 阵元响应采用远场平面波
        (公共相位 + 方向相位), 不含逐阵元多普勒相位。
        返回剥离路损后的合成阵列响应。
        """
        if (not self.nlos_enabled) or (not scatterers):
            return b_los, {"nlos_paths": 0}

        k = self.nlos_k_linear
        los_weight = float(np.sqrt(k / (k + 1.0)))
        nlos_weight = float(np.sqrt(1.0 / (k + 1.0)))
        pl_los = max(float(np.abs(self.compute_path_loss(d_los))), 1e-30)

        device_coord = np.asarray(device_coord, dtype=float)
        elem_positions = (
            self._bs_element_positions(device_coord)
            if is_bs
            else self._ap_element_positions(device_coord)
        )
        elem_offset = elem_positions - device_coord

        acc = np.zeros_like(b_los, dtype=complex)
        ray_paths = []
        for scatterer in scatterers:
            scatterer = np.asarray(scatterer, dtype=float)
            d_depart = float(np.linalg.norm(scatterer - device_coord))
            u_depart = (scatterer - device_coord) / max(d_depart, 1e-12)
            arrival = np.asarray(user_coord, dtype=float) - scatterer
            d_arrive = float(np.linalg.norm(arrival))

            # 反射径总相位 = 发射阵元到散射体 + 散射体到用户（与 LoS 相对相位一致）
            common_phase = np.exp(
                -1j * 2.0 * np.pi * (d_depart + d_arrive) / self.wavelength
            )
            elem_phase = np.exp(
                1j * 2.0 * np.pi * (elem_offset @ u_depart) / self.wavelength
            )
            n_elem = self.M_bs if is_bs else self.M_total
            ray = (common_phase * elem_phase / np.sqrt(n_elem)).reshape(-1, 1)

            total_len = d_depart + d_arrive
            pl_ray = float(np.abs(self.compute_path_loss(total_len)))
            acc += (pl_ray / pl_los) * ray
            ray_paths.append(total_len)

        acc /= np.sqrt(len(scatterers))
        b_comp = los_weight * b_los + nlos_weight * acc
        return b_comp, {
            "nlos_paths": len(scatterers),
            "k_factor_db": float(10.0 * np.log10(k)),
            "angular_spread_deg": self.nlos_angular_spread_deg,
            "ray_path_lengths": ray_paths,
        }

    def generate_all_channels(self, advance=True, v_min=0.2, v_max=0.6):
        # 【已弃用】速度换挡统一由 env_v._apply_speed_regime() 控制，
        # 那里会按 speed_switch_period 周期缩放基准速度 _vel_base。
        # 此处每 reset_vel_interval 重采速度的旧逻辑会覆盖 regime 设置，已禁用。
        # if self.mobility is not None and (self.time_slot % self.reset_vel_interval == 0):
        #     self.mobility.reset(v_min=v_min, v_max=v_max)
        ue_positions = np.asarray(self.scene.ue_positions, dtype=float)
        ap_positions = np.asarray(self.scene.ap_positions, dtype=float)

        if self.mobility is None:
            velocities = np.zeros_like(ue_positions)
            ue_current = ue_positions.copy()
        elif advance:
            # step直接拿到：速度、当前真实绝对坐标
            velocities, ue_current = self.mobility.step(self.dt, v_min, v_max)
            # print("DEBUG channel step:")
            # print("  dt =", self.dt)
            # print("  velocities =", velocities)
            # print("  ue_current =", ue_current)
        else:
            # advance=False，不推进移动，直接取mobility内部当前坐标
            velocities = np.zeros_like(ue_positions)
            ue_current = self.mobility.current_abs_pos.copy()

        self.user_channels = {}
        for k, user_coord in enumerate(ue_current):
            self.user_channels[k] = {
                "h": {},
                "h_tilde": {},
                "h_small": {},
                "pos": user_coord.copy(),
                "velocity": velocities[k].copy(),
                "d_center": {},
                "is_near_field": {},
                "env_state": {},
            }

            for b_id, ap_coord in enumerate(ap_positions):
                b_bk, distances, d_center = self.far_field_array_response(
                    ap_coord, user_coord
                )
                pl_bk, pl_tilde_bk = self.compute_thz_path_coefficients(d_center)
                if self.element_gain:  # unit-norm array response; G_tx is per element
                    pl_bk *= np.sqrt(self.M_total)
                    pl_tilde_bk *= np.sqrt(self.M_total)
                psi, prob_unblocked = self.sample_blockage(d_center)
                is_near, near_ratio = self.check_near_field(d_center)

                scatterers = self._sample_scatterers_for_user(k, user_coord)
                b_bk, nlos_meta = self._compose_ray_response(
                    ap_coord, user_coord, scatterers, b_bk, d_center, is_bs=False
                )

                device_idx = getattr(self, "dev_index_map", {}).get(b_id, b_id)
                self.user_channels[k]["h"][device_idx] = psi * pl_bk * b_bk
                self.user_channels[k]["h_tilde"][device_idx] = psi * pl_tilde_bk * b_bk
                self.user_channels[k]["h_small"][b_id] = b_bk
                self.user_channels[k]["d_center"][b_id] = d_center
                self.user_channels[k]["is_near_field"][b_id] = is_near
                self.user_channels[k]["env_state"][b_id] = {
                    "psi": psi,
                    "prob_unblocked": prob_unblocked,
                    "pl": pl_bk,
                    "pl_tilde": pl_tilde_bk,
                    "distances": distances,
                    "d_center": d_center,
                    "near_field_ratio": near_ratio,
                    "nlos": nlos_meta,
                }

            # --- BS（大 AP）→ 用户信道；与其余 AP 完全同一套模型 ---
            bs_pos = np.asarray(self.scene.bs_pos, dtype=float)

            # 1. 远场平面波相位（与 AP 完全一致，无逐阵元多普勒）
            b_bs, distances_bs, d_center_bs = self.far_field_array_response(
                bs_pos, user_coord, is_bs=True
            )

            # 2. 路径损耗与阻塞
            pl_bs, pl_tilde_bs = self.compute_thz_path_coefficients(d_center_bs)
            if self.element_gain:  # unit-norm array response; G_tx is per element
                pl_bs *= np.sqrt(self.M_bs)
                pl_tilde_bs *= np.sqrt(self.M_bs)
            psi_bs, _ = self.sample_blockage(d_center_bs)

            # 3. NLOS/角度扩展（与 AP 同一套散射体, 几何一致）
            scatterers = self._sample_scatterers_for_user(k, user_coord)
            b_bs, nlos_meta_bs = self._compose_ray_response(
                bs_pos, user_coord, scatterers, b_bs, d_center_bs, is_bs=True
            )

            # 4. 合成信道：BS 仅天线数和 RF 链数不同，无穿窗/玻璃因子
            device_idx = getattr(self, "dev_index_map", {}).get("bs", "bs")
            self.user_channels[k]["h"][device_idx] = psi_bs * pl_bs * b_bs
            self.user_channels[k]["h_tilde"][device_idx] = psi_bs * pl_tilde_bs * b_bs

            # 存储环境信息（仅调试）
            self.user_channels[k]["d_center"]["bs"] = d_center_bs
            self.user_channels[k]["is_near_field"]["bs"] = self.check_near_field(
                d_center_bs
            )[0]
            self.user_channels[k]["env_state"]["bs"] = {
                "psi": psi_bs,
                "pl": pl_bs,
                "pl_tilde": pl_tilde_bs,
                "distances": distances_bs,
                "distance": d_center_bs,
                "prob_unblocked": float(np.exp(-self.xi_block * d_center_bs)),
                "nlos": nlos_meta_bs,
                "note": "Far-field planar array response, no Doppler phase",
            }

        self.prev_user_positions = ue_current.copy()
        self.time_slot += 1
        return self.user_channels

    def calculate_sinr(self, target_user_k, bs_params, coherent_mui=None):
        """公式 (16): 相干多 AP SINR。

        期望信号: 所有服务设备发送同一符号 s_k, 复幅度相干叠加后取模平方。
        多用户干扰: 同一干扰用户 i 的各服务设备同样发送同一符号 s_i, 因此
                    必须【按干扰用户分组】, 组内先相干叠加 (可相长/相消),
                    组间 (不同 s_i 相互独立) 再按功率相加。
        分子吸收噪声: 各链路分子再辐射是相互独立的随机过程, 保持非相干累加。
        """
        if not self.user_channels:
            self.generate_all_channels()
        # print(target_user_k)
        # print(self.scene.ue_positions)
        num_users = len(self.scene.ue_positions)
        ch_k = self.user_channels[target_user_k]
        # print('h', ch_k["h"])
        # 确保 dev_index_map 存在
        if not hasattr(self, "dev_index_map") or self.dev_index_map is None:
            raise AttributeError("dev_index_map not set.")

        desired_amp_sum = 0.0 + 0j
        for tx_id, tx in bs_params.items():
            if tx["alpha"].get(target_user_k, 0) == 1:
                dev_idx = self.dev_index_map[tx_id]
                h_bk = ch_k["h"][dev_idx]
                amp_single = (h_bk.conj().T @ tx["F"] @ tx["w"][target_user_k])[0, 0]
                desired_amp_sum += amp_single
        desired_power = np.abs(desired_amp_sum) ** 2

        coherent = self.coherent_mui if coherent_mui is None else bool(coherent_mui)
        mui_power = 0.0
        for user_i in range(num_users):
            if user_i == target_user_k:
                continue
            # 组 = 干扰用户 i 的所有服务设备, 它们发同一个符号 s_i
            amps_i = []
            for tx_id, tx in bs_params.items():
                if tx["alpha"].get(user_i, 0) == 1:
                    dev_idx = self.dev_index_map[tx_id]
                    h_bk = ch_k["h"][dev_idx]
                    amps_i.append(
                        complex((h_bk.conj().T @ tx["F"] @ tx["w"][user_i])[0, 0])
                    )
            if not amps_i:
                continue
            if coherent:
                mui_power += np.abs(sum(amps_i)) ** 2
            else:
                mui_power += sum(np.abs(a) ** 2 for a in amps_i)

        denominator = mui_power + self.noise_power
        denominator = max(float(denominator), 1e-30)
        sinr = float(desired_power / denominator)
        detail = {
            "P_desired": float(desired_power),
            "P_mui": float(mui_power),
            "mui_coherent": bool(coherent),
            "P_molecular": 0.0,
            "noise_power": float(self.noise_power),
            "sinr_db": 10.0 * np.log10(max(sinr, 1e-30)),
        }
        # print(detail)
        return sinr, detail

    def calculate_spectral_efficiency(self, sinr):
        return float(np.log2(1.0 + max(float(sinr), 0.0)))

    def calculate_sum_rate(self, bs_params):
        """
        计算全局和速率: 所有用户的频谱效率之和。
        BS 与 AP 作为统一发射机, 由 bs_params 中的 alpha 自然决定
        哪个用户由哪个发射机服务。
        """
        user_rates = []
        details = []
        for k in range(len(self.scene.ue_positions)):
            sinr, detail = self.calculate_sinr(k, bs_params)
            user_rates.append(self.calculate_spectral_efficiency(sinr))
            details.append(detail)
        return float(np.sum(user_rates)), user_rates, details

    def compare_ideal_actual_rate(self, bs_params):
        """
        比较排除 BS 设备与包含全部设备（BS + 普通 AP）时的和速率。
        BS 只是四角设备中的大 AP，不再代表室外/穿窗干扰源。
        """
        # 排除 BS: 仅普通 AP 发射机
        ap_only_params = {k: v for k, v in bs_params.items() if k != "bs"}
        ideal_sum_rate, ideal_user_rates, _ = self.calculate_sum_rate(ap_only_params)
        # 有 BS 干扰: 全部发射机
        actual_sum_rate, actual_user_rates, actual_details = self.calculate_sum_rate(
            bs_params
        )

        if ideal_sum_rate > 1e-12:
            rate_loss_percent = (
                (ideal_sum_rate - actual_sum_rate) / ideal_sum_rate * 100.0
            )
        else:
            rate_loss_percent = 0.0

        return {
            "ideal_sum_rate": ideal_sum_rate,
            "actual_sum_rate": actual_sum_rate,
            "rate_loss_percent": rate_loss_percent,
            "ideal_user_rates": ideal_user_rates,
            "actual_user_rates": actual_user_rates,
            "actual_details": actual_details,
        }

    def safe_mrt_precoder(self, h, fallback_index=0):
        norm = np.linalg.norm(h)
        if norm > 1e-30:
            return h.conj() / norm
        w = np.zeros_like(h, dtype=complex)
        w[fallback_index % h.shape[0], 0] = 1.0
        return w

    def channel_summary(self):
        print("=" * 72)
        print("THz far-field channel summary")
        print("=" * 72)
        print(f"Carrier: {self.f_c / 1e9:.1f} GHz")
        print(f"Wavelength: {self.wavelength * 1e3:.3f} mm")
        print(f"K(f_T): {self.K_fT:.6g} 1/m")
        print(f"AP UPA: {self.M_h} x {self.M_v} = {self.M_total}")
        print(f"BS UPA: {self.M_bs_h} x {self.M_bs_v} = {self.M_bs}")
        print(f"Fraunhofer distance (debug only): {self.near_field_distance:.3f} m")

        print("-" * 72)
        for k, ch in self.user_channels.items():
            pos = ch["pos"]
            speed = np.linalg.norm(ch["velocity"])
            print(
                f"UE{k}: pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m, "
                f"speed={speed:.2f} m/s"
            )
            for b_id, d in ch["d_center"].items():
                env = ch["env_state"][b_id]
                label = "BS (large AP)" if b_id == "bs" else f"AP{b_id}"
                print(
                    f"  {label}: d={d:.2f} m, PL={self.compute_path_loss_db(d):.2f} dB, "
                    f"psi={env['psi']:.0f}, p_unblocked={env['prob_unblocked']:.3f}, far-field"
                )
        print("=" * 72)


# Backward-compatible alias: older scripts import the previous class name.
THzSphericalWaveChannel = THzFarFieldChannel
