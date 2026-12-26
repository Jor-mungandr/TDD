import numpy as np
from settings import CMT_GRID_STEP, N_AP, N_UE
import warnings
from types import SimpleNamespace
from scene import Scene140GHz
from channel_model import UserMobility
from CMT import HybridCMTDictionaryManager
from thz_channel_replacement import THzFarFieldChannel


class THzPrecodingEnv:
    """
    140 GHz 太赫兹通信预编码优化强化学习环境

    状态空间 (Observation):
        - 以房间中心为原点归一化后的用户相对坐标
        - 归一化的大尺度衰落

    动作空间 (Action):
        - 展宽索引 (beamwidth_u / beamwidth_v)
        - 低秩截断秩 (rank)
        - 干扰用户数 (topk)
        - 每个 RF 链的波束索引 (beam_index_x / beam_index_y)
        注：模拟波束 F_RF 由动作直接输出的波束索引查预计算字典得到，不再按用户位置填充

    奖励函数 (Reward):
        R = α * R_sum - β * Σ max(0, R_min - R_k) + γ * R_min_total
        其中:
            R_sum      : 系统和速率 (鼓励整体吞吐量)
            R_min      : 每用户最低速率保障 (违反则惩罚)
            R_min_total: 所有用户都满足最低速率时的额外奖励

    参数:
        scenario_mode (int|str): 网格设备总数（含 BS）
        num_users (int): 用户数量
        user_dist (str): 用户分布模式
        mobility_model (str): 移动模型
        R_min_per_user (float): 每用户最低速率要求 (bps/Hz)
        alpha (float): 和速率奖励权重
        beta (float): 速率违反惩罚权重
        gamma (float): 全部满足最低速率的额外奖励
        max_steps (int): 单 episode 最大步数
    """

    def __init__(
        self,
        scenario_mode=N_AP,
        num_users=N_UE,
        user_dist="fixed",
        mobility_model="indoor_walk",
        R_min_per_user=0.7,
        alpha=1.0,
        beta=5.0,
        gamma=2.0,
        max_steps=100,
        seed=None,
        bs_only_ue_indices=None,
        lambda_c=1.0,  # 归一化复杂度惩罚权重 (C_norm∈[0,1])
        reward_scale=0.1,
        use_cmt_cache: bool = True,
        bs_cache_path: str = "cmt_bs_dict.npz",
        ap_cache_path: str = "cmt_ap_dict.npz",
        external_channel_seed=None,
        external_trajectory=None,
        n_rf_bs: int = 16,
        n_rf_ap: int = 4,
        tx_power_bs_dbm: float = 40.0,
        tx_power_ap_dbm: float = 10.0,
        observation_mode: str = "legacy",
        observation_history: int = 2,
        velocity_hold_steps: int = 5,
        rf_fill_mode: str = "neighbor",
        continuous_traj: bool = True,
        fixed_rank_ap: int = 4,
        fixed_rank_bs: int = 16,
        assign_by_distance: bool = True,
        v_min: float = 0.1,
        v_max: float = 0.15,
        reward_mode: str = "absolute",
        ref_beamwidth_idx: int = 2,
        ref_mode: str = "fixed",
        speed_regime_enabled: bool = True,
        speed_switch_period: int = 50,
        speed_regimes: tuple = (0.5, 1.0, 2.0),
        speed_regime_mode: str = "random",
        signal_beam_broadening: bool = False,
        nlos_enabled: bool = True,
        nlos_num_rays: int = 2,
        nlos_angular_spread_deg: float = 10.0,
        nlos_k_factor_db: float = 6.0,
        mmse_regularization: float = 0.0,
        global_beamwidth_action: bool = False,
        interference_scale: float = 1.0,
        interference_scale_by_device: dict = None,
        cross_leak_weight: float = 1.0,
        element_gain: bool = True,
        correct_grid_phase: bool = True,
        phase_period_ms=None,
        paper_widths=False, small_count=5, centered=True, small_side=4,
        cmt_grid_step: float = CMT_GRID_STEP,
    ):
        # [GLOBAL-BW] 默认 False=每设备 1 维展宽动作(共 num_devices 维, 保留 BS/AP 异质性)。
        # True=1 维全局档位(所有 BS/AP 共用同一个 bw), 实测效果更差, 仅作对照。
        self.global_beamwidth_action = bool(global_beamwidth_action)
        self.v_min = v_min
        self.v_max = v_max
        self.mmse_regularization = float(mmse_regularization)
        # 【有效噪声温度校准】与 baseline_main_cmt_reverted.py 的 --interference-scale 同口径：
        #   R_k = sigma2*F^H F + gamma*sum(干扰项) + eps*I
        # 等价于把设计端假定的噪声标定为 sigma2/gamma；功率归一化会消掉整体标量，
        # 因此只改变波束的干扰抑制方向，不改变发射功率。默认 1.0 时逐位等价于原实现。
        # 命名注意：self.gamma 已是奖励权重、main_td3 的 --gamma 是折扣因子，
        # 这里统一用 interference_scale，避免覆盖既有语义。
        self.set_interference_scale(
            interference_scale, interference_scale_by_device, cross_leak_weight
        )
        self.tx_power_bs_lin = 10.0 ** ((tx_power_bs_dbm - 30.0) / 10.0)
        self.tx_power_ap_lin = 10.0 ** ((tx_power_ap_dbm - 30.0) / 10.0)

        self.cmt_grid_step = self._positive_float(cmt_grid_step, "cmt_grid_step")
        # The shipped on-disk dictionaries were generated with 0.5 m spacing.
        self.use_cmt_cache = use_cmt_cache and not centered and small_side == 4 and self.cmt_grid_step == 0.5
        self.bs_cache_path = bs_cache_path
        self.ap_cache_path = ap_cache_path

        self.external_trajectory = external_trajectory
        self.traj_ptr = 0
        self.external_channel_seed = external_channel_seed

        if self.external_trajectory is not None:
            self.external_trajectory = np.asarray(
                self.external_trajectory, dtype=np.float32
            )
            assert len(self.external_trajectory.shape) == 3
            assert self.external_trajectory.shape[1] == num_users
            self.traj_max_len = self.external_trajectory.shape[0]
            print(
                f"🔵环境进入外部固定轨迹评估模式，轨迹长度 {self.traj_max_len}, channel_seed={self.external_channel_seed}"
            )

        # --- 奖励权重 ---
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.R_min_per_user = R_min_per_user
        self.max_steps = max_steps
        self.lambda_c = lambda_c
        self.reward_scale = reward_scale
        # [TD3-PATCH 2026-12-07] Reward 归一化: 以训练期 R_sum 的指数滑动均值为基准,
        # 把奖励改成围绕 0 的相对量 (Q 值量级稳定, 避免 Critic 发散)。
        # 旧实现 raw_reward≈600 (R_sum 直接进奖励), Q 目标过大、学习率稍大即发散。
        self.reward_baseline = None  # R_sum 滑动均值 (EMA), None=未初始化
        self.reward_baseline_ema = 0.9
        # [TD3-PATCH 2026-11-24] 奖励模式: 'absolute'=绝对 sum_rate - QoS缺口惩罚 + 达标奖励(默认);
        # 'advantage'=相对固定参照 beamwidth 的边际增益(消融诊断用)
        if reward_mode not in ("absolute", "advantage"):
            raise ValueError(
                f"reward_mode 必须是 absolute/advantage，收到: {reward_mode}"
            )
        self.reward_mode = reward_mode
        # advantage 模式的参照 beamwidth 索引 (默认 idx=2, bw=0.05; 仅 advantage 模式使用)
        self.ref_beamwidth_idx = int(ref_beamwidth_idx)
        # 参照策略: fixed=用 ref_beamwidth_idx；low/high=自动取档位最小/最大值。
        # 训练目标若要直接"超越 baseline4_high"，用 ref_mode='high'。
        if ref_mode not in ("fixed", "low", "high"):
            raise ValueError(f"ref_mode 必须是 fixed/low/high，收到: {ref_mode}")
        self.ref_mode = ref_mode
        self.fixed_rank_ap = max(1, int(fixed_rank_ap))
        self.fixed_rank_bs = max(1, int(fixed_rank_bs))
        self.assign_by_distance = assign_by_distance

        # --- 场景与信道 ---_
        self.scenario_mode = scenario_mode

        self.num_users = num_users
        self.user_dist = user_dist
        self.mobility_model = mobility_model
        self.velocity_hold_steps = max(1, int(velocity_hold_steps))

        # --- 速度换挡机制 (制造帧间角漂移异质性, 供 beamwidth 自适应实验) ---
        # 每 speed_switch_period 步切换一次速度倍率(倍速/半速), 仅在训练/轨迹
        # 生成模式生效; external_trajectory 模式位置来自预存轨迹, 速度无效。
        self.speed_regime_enabled = bool(speed_regime_enabled)
        self.speed_switch_period = max(1, int(speed_switch_period))
        self.speed_regimes = tuple(float(m) for m in speed_regimes)
        self.speed_regime_mode = str(speed_regime_mode).lower()
        if self.speed_regime_mode not in ("cycle", "random"):
            raise ValueError(
                f"speed_regime_mode 必须是 cycle/random，收到: {speed_regime_mode}"
            )
        self._vel_base = None
        self._last_regime_period_idx = -1
        self._last_regime_mult = 1.0
        self._regime_rng = np.random.RandomState(
            (seed if seed is not None else 0) + 9973
        )
        # 信号端波束展宽开关(route B): True 时主波束由单点查表改为
        # 以目标为中心、覆盖半径 r=(bw/2)*距离 的升余弦邻域相干合成。
        self.signal_beam_broadening = bool(signal_beam_broadening)
        # 闲置射频链填充策略（与 baseline 对齐）: mute(静默)/neighbor(邻近波束)/orthogonal(近似正交波束)
        if rf_fill_mode not in ("mute", "neighbor", "orthogonal"):
            raise ValueError(
                f"rf_fill_mode 必须是 mute/neighbor/orthogonal，收到: {rf_fill_mode}"
            )
        self.rf_fill_mode = rf_fill_mode
        self.precoder_mode = "mmse"
        self.continuous_traj = continuous_traj
        self.use_sinr_feedback = True
        self.first_reset = True
        self.seed = seed
        self._seed = seed
        self._missing_pl_warnings = set()
        self._beam_grid_warnings = set()
        self.observation_mode = str(observation_mode).lower()
        self.observation_history = max(1, int(observation_history))
        self.position_history = []
        self.pl_history = []

        valid_observation_modes = {
            "legacy",
            "mobility",
            "mobility_history",
            "mobility_full",
            "mobility_speed",
            "mobility_angle",
        }
        if self.observation_mode not in valid_observation_modes:
            raise ValueError(
                "observation_mode must be one of: "
                "legacy, mobility, mobility_history, mobility_full, "
                "mobility_speed, mobility_angle"
            )
        self.state_dim = self._compute_state_dim()

        # 恒定只由 BS 服务的 UE 索引
        self.bs_only_ue_indices = np.asarray(
            bs_only_ue_indices if bs_only_ue_indices is not None else [0],
            dtype=np.int32,
        )

        # 初始化场景
        self.scene = Scene140GHz(
            scenario_mode=scenario_mode,
            num_users=num_users,
            user_dist=user_dist,
            seed=seed,
            assign_mode="ue_centric", small_count=small_count, centered=centered,
        )
        self.num_aps = len(self.scene.ap_positions)
        #  self.scene.visualize()

        # 初始化信道模型：BS 和 AP 可配置不同的射频链数
        self.phase_period_ms = phase_period_ms
        self.correct_grid_phase = bool(correct_grid_phase)
        self.channel = THzFarFieldChannel(
            self.scene,
            humidity=50, M_h=small_side, M_v=small_side,
            element_gain=element_gain,
            reset_vel_interval=50,
            seed=seed,
            N_RF_bs=n_rf_bs,
            N_RF_ap=n_rf_ap,
            stochastic_blockage=False,
            nlos_enabled=nlos_enabled,
            nlos_num_rays=nlos_num_rays,
            nlos_angular_spread_deg=nlos_angular_spread_deg,
            nlos_k_factor_db=nlos_k_factor_db,
        )
        self.scene.absorption = self.channel.K_fT
        self.channel.init_mobility_from_positions(
            self.scene.ue_positions,
            mobility_model=mobility_model,
            seed=seed,
            velocity_hold_steps=self.velocity_hold_steps,
        )

        # --- 维度信息 ---
        self.M_total_ap = self.channel.M_total  # 每个 AP 的天线数
        self.M_total_bs = self.channel.M_bs  # 每个 BS 的天线数

        # 设备数量: 网格室内设备，其中 1 个是大 AP（记作 BS）+ self.num_aps 个普通 AP
        self.num_devices = self.num_aps + 1
        self.device_keys = ["bs"] + [f"ap_{i}" for i in range(self.num_aps)]

        # 离线资源参数
        # 展宽候选列表：单位 = 方向余弦 u=sin(theta) 空间的【全宽】(rad)
        # 与 delta_u/delta_v=0.5 配套：T 的 sinc 自变量系数 delta = 0.5*bw 恰为半宽，
        # 故 W_full = 2*delta = bw，即列表数值直接就是真实展宽，不再有 0.4 倍的隐藏缩放。
        self.paper_widths = paper_widths
        self.beamwidth_values = (
            [0.01, 0.03, 0.05, 0.10, 0.15, 0.30]
            if paper_widths
            else [0.01, 0.05, 0.13, 0.3]
        )
        # self.beamwidth_values = np.concatenate([
        #     np.linspace(0.01, 0.10, 9),   # 细粒度区：0.01, 0.03, ..., 0.10
        #     np.linspace(0.12, 0.3, 5),   # 中等区：0.12, 0.15, 0.18, 0.20
        #     np.linspace(0.35, 1.0, 6),   # 粗粒度区：0.35, 0.40, ..., 1.00
        # ])
        u_grid, v_grid = np.meshgrid(
            self.beamwidth_values, self.beamwidth_values, indexing="ij"
        )
        self.beamwidth_candidates = np.vstack([u_grid.ravel(), v_grid.ravel()]).T

        # AP/BS 的低秩候选列表：rank 上限为 N_RF（RF 链数）
        # 原因：CMT 投影 T 的有效信息维度受限于 tapered_rf 的列空间（最多 N_RF 维），
        # rank > N_RF 时 projected = tapered_rf^H @ T @ tapered_rf 与 rank=N_RF 完全等价
        self.rank_candidates_ap = sorted(
            {
                1,
                min(2, self.channel.N_RF_ap),
                min(4, self.channel.N_RF_ap),
                self.channel.N_RF_ap,
            }
        )
        self.rank_candidates_bs = sorted(
            {
                1,
                min(2, self.channel.N_RF_bs),
                min(4, self.channel.N_RF_bs),
                min(8, self.channel.N_RF_bs),
                self.channel.N_RF_bs,
            }
        )

        print("rank_ap", self.rank_candidates_ap)
        print("rank_bs", self.rank_candidates_bs)

        # 预计算全局理论最大复杂度 C_total_max, 用于将 C_total 归一化到 [0, 1]
        # rank 已固定, 每个设备贡献: fixed_rank × max_topk_candidate
        self.C_total_max = 0.0
        for dk in self.device_keys:
            r_fixed = self.fixed_rank_bs if dk == "bs" else self.fixed_rank_ap
            n_rf = self.channel.get_rf_count(dk)
            tk_max = min(max(1, self.num_users), max(1, n_rf - 1))
            self.C_total_max += float(r_fixed * tk_max)
        print(
            f"fixed_rank: AP={self.fixed_rank_ap}, BS={self.fixed_rank_bs} | C_total_max = {self.C_total_max:.1f}"
        )
        print(
            f"[干扰缩放] gamma={self.interference_scale:g} "
            f"(bs={self.interference_scale_by_device['bs']:g}, "
            f"ap={self.interference_scale_by_device['ap']:g}) | "
            f"cross_leak_weight={self.cross_leak_weight:g} | 1.0/1.0 = 原行为"
        )

        # topk 固定为每个设备的最大可能值, 不再由 DRL 学习。
        self.fixed_interference_topk = {}
        for dk in self.device_keys:
            n_rf = self.channel.get_rf_count(dk)
            self.fixed_interference_topk[dk] = min(
                max(1, self.num_users), max(1, n_rf - 1)
            )
        print(f"fixed_interference_topk = {self.fixed_interference_topk}")

        # 将 CMT/信道的设备索引统一为整数列索引：
        # APs -> 0..num_aps-1, BS -> num_aps (最后一列)
        self.cmt_device_index_map = {
            f"ap_{ap_id}": ap_id for ap_id in range(self.num_aps)
        }
        self.cmt_device_index_map["bs"] = self.num_aps

        # [GLOBAL-BW] 默认=每设备 1 维展宽动作(保留 BS/AP 异质性), action_dim=num_devices。
        # global_beamwidth_action=True 切到 1 维全局档位(所有 BS/AP 共用 bw, 联合空间 59049→9),
        # 实测方案1收敛到错误档位(bw=0.5 占68%, 错过最优0.3)且丢失设备异质性, 效果更差, 仅作对照。
        # rank/topk 仍固定; 环境接收 [-1,1] 档位中心值, step()/评估口径不变。
        self.action_dim_per_bs = 1
        self.action_dim_per_ap = 1
        self.action_dim = 1 if self.global_beamwidth_action else self.num_devices
        if self.paper_widths:
            if self.global_beamwidth_action or self.reward_mode != "advantage":
                raise ValueError(
                    "paper mode requires per-AP actions and advantage reward"
                )
            self.action_dim_per_bs = self.action_dim_per_ap = 2
            self.action_dim = 2 * self.num_devices

        # 状态维度: 归一化相对位置 + 归一化大尺度损耗
        self.state_dim = self._compute_state_dim()

        # 【固定参数覆盖模式】evaluate 时 set_fixed_params() 设置后，step() 忽略 DRL action
        self._override_device_params = None

        import os

        # --------处理BS builder--------
        self.bs_dict_builder, self.ap_dict_builder = self._init_dict_builders()
        bs_ok = False
        if self.use_cmt_cache and os.path.exists(self.bs_cache_path):
            try:
                self.bs_dict_builder.load_from_file(self.bs_cache_path)
                if self._cache_covers_current_beamwidths(self.bs_dict_builder):
                    print(
                        f"✅ BS CMT字典加载成功，file:{self.bs_cache_path}，跳过T‑UPA与SVD计算"
                    )
                    bs_ok = True
                else:
                    print(
                        f"⚠️ BS缓存波束宽度对与当前 beamwidth_values 不一致（陈旧缓存），将重新预计算并覆盖"
                    )
            except Exception as e:
                print(f"⚠️ BS缓存加载失败，异常:{str(e)}，将重新完整预计算")
        if not bs_ok:
            # 缓存不存在/加载失败，执行完整预计算。
            # 注意：load_from_file 会先清空 steering_dict 再逐项读取，若 npz 成员损坏，
            # 异常会在清空之后抛出，导致基础导向矢量字典为空（后续 _lookup_analog_beam
            # 会 KeyError）。因此这里必须先重建基础字典，再做 T_UPA 预计算。
            self.bs_dict_builder.build_full_dictionary()
            self.bs_dict_builder.precompute_tupa_for_beamwidths(
                self.beamwidth_candidates, ranks=self.rank_candidates_bs
            )
            if self.use_cmt_cache:
                self.bs_dict_builder.save_to_file(
                    filename_prefix="cmt_bs_dict", save_tupa=True
                )
                print(f"💾 BS完成预计算，已保存缓存文件 cmt_bs_dict.npz")

        # --------处理AP builder--------
        ap_ok = False
        if self.use_cmt_cache:
            # 优先查找匹配当前 AP 数量的缓存文件（如 cmt_ap_dict_AP4.npz）
            ap_cache_candidates = [
                f"cmt_ap_dict_AP{self.num_aps}.npz",  # 带正确后缀
                self.ap_cache_path,  # 默认名称（向后兼容）
            ]

            for cache_file in ap_cache_candidates:
                if os.path.exists(cache_file):
                    try:
                        self.ap_dict_builder.load_from_file(cache_file)
                        # 验证缓存的 AP 数量是否匹配
                        cached_ap_count = len(self.ap_dict_builder.steering_dict)
                        if (
                            cached_ap_count == self.num_aps
                            and self._cache_covers_current_beamwidths(
                                self.ap_dict_builder
                            )
                        ):
                            print(
                                f"✅ AP CMT字典加载成功，file:{cache_file}，跳过T‑UPA与SVD计算"
                            )
                            ap_ok = True
                            break
                        else:
                            print(
                                f"⚠️ AP缓存不匹配（缓存{cached_ap_count}个设备，当前{self.num_aps}个），跳过: {cache_file}"
                            )
                    except Exception as e:
                        print(f"⚠️ AP缓存加载失败: {cache_file}，异常: {str(e)}")

            if not ap_ok:
                print(f"⚠️ 未找到匹配的 AP 缓存，将重新预计算")
        if not ap_ok:
            # 同 BS：加载失败可能已清空 steering_dict，先重建基础字典再预计算。
            self.ap_dict_builder.build_full_dictionary()
            self.ap_dict_builder.precompute_tupa_for_beamwidths(
                self.beamwidth_candidates, ranks=self.rank_candidates_ap
            )
            if self.use_cmt_cache:
                self.ap_dict_builder.save_to_file(
                    filename_prefix="cmt_ap_dict", save_tupa=True
                )
                print(f"💾 AP完成预计算，已保存缓存文件 cmt_ap_dict.npz")

        # --- 内部状态 ---
        self.current_step = 0
        self.current_channels = None
        self.current_sinr_linear = None
        self.current_rates = None
        self.done = False

        self.user_pos_all = np.zeros((self.num_users, 3), dtype=np.float32)
        # 2. 大尺度损耗：每行 = [AP0_PL, AP1_PL,...APn-1_PL, BS_PL]  shape [K, num_aps+1]
        # 列顺序：APs 在前 (0..num_aps-1)，BS 在最后 (num_aps)
        self.large_scale_pl = np.zeros(
            (self.num_users, self.num_aps + 1), dtype=np.float32
        )
        # 3. 用户与设备关联 (argmin path loss on [APs + BS])
        self.ap_ue_association = np.zeros(self.num_users, dtype=np.int32)
        self.associated_device_pl_db = np.zeros(self.num_users, dtype=np.float32)
        # 4. 用户SINR dB [K,]
        self.user_sinr_db = np.zeros(self.num_users, dtype=np.float32)

        # 初始化信道。设备索引映射必须先交给信道，避免每步再转换字典键。
        self.channel.dev_index_map = self.cmt_device_index_map
        self._generate_channels(advance=False)

    def _get_ap_id(self, device_key):
        """返回设备在对应 builder 的 steering_dict 中的键（BS为0，AP序号从0开始）"""
        if device_key == "bs":
            return 0
        else:
            return int(device_key.split("_")[1])

    def _compute_state_dim(self):
        if getattr(self, "paper_widths", False):
            return self.num_users * (7 + 2 * self.num_devices)
        """计算状态向量维度，并为可选速度/角度/SINR反馈特征增加对应维度。"""
        num_aps = getattr(self, "num_aps", 1)
        pos_dim = self.num_users * 3
        pl_dim = self.num_users * (num_aps + 1)
        sinr_dim = self.num_users

        if self.observation_mode == "legacy":
            return pos_dim + pl_dim + sinr_dim

        history_len = max(1, self.observation_history)
        base_dim = (
            pos_dim + history_len * pos_dim + pl_dim + history_len * pl_dim + sinr_dim
        )
        if self.observation_mode == "mobility_speed":
            return base_dim + 3 * self.num_users
        if self.observation_mode == "mobility_angle":
            return base_dim + 2 * self.num_users
        if self.observation_mode == "mobility_history":
            return pos_dim + pl_dim + history_len * (pos_dim + pl_dim) + sinr_dim
        if self.observation_mode == "mobility_full":
            return pos_dim + pl_dim + 2 * history_len * (pos_dim + pl_dim) + sinr_dim
        return base_dim

    def _init_dict_builders(self):
        """初始化 BS 与 AP 的 CMT 离线字典构建器。"""
        room_bounds = self.scene.room_bounds
        offset_x = -room_bounds["x"][0]
        offset_y = -room_bounds["y"][0]

        bs_coord = np.asarray(self.scene.bs_pos, dtype=float).copy() + np.array(
            [offset_x, offset_y, 0.0]
        )
        ap_coords = np.asarray(self.scene.ap_positions, dtype=float).copy() + np.array(
            [offset_x, offset_y, 0.0]
        )

        ap_scenario = SimpleNamespace(
            L=room_bounds["x"][1] - room_bounds["x"][0],
            W=room_bounds["y"][1] - room_bounds["y"][0],
            ue_height=float(self.scene.ue_positions[0, 2])
            if self.scene.ue_positions is not None
            else 1.1,
            ap_thz_coords=ap_coords,
            num_users=self.num_users,
            num_thz_aps=self.num_aps,
        )

        bs_scenario = SimpleNamespace(
            L=room_bounds["x"][1] - room_bounds["x"][0],
            W=room_bounds["y"][1] - room_bounds["y"][0],
            ue_height=float(self.scene.ue_positions[0, 2])
            if self.scene.ue_positions is not None
            else 1.1,
            ap_thz_coords=np.asarray([bs_coord]),
            num_users=self.num_users,
            num_thz_aps=1,
        )

        ap_evaluator = SimpleNamespace(
            M_h=self.channel.M_h,
            M_v=self.channel.M_v,
            M_T=self.channel.M_total,
            x_spacing=self.channel.wavelength / 2.0,
            wavelength=self.channel.wavelength,
            noise_power=self.channel.noise_power,
            N_RF=self.channel.N_RF_ap,
        )

        bs_evaluator = SimpleNamespace(
            M_h=self.channel.M_bs_h,
            M_v=self.channel.M_bs_v,
            M_T=self.channel.M_bs,
            x_spacing=self.channel.wavelength / 2.0,
            wavelength=self.channel.wavelength,
            noise_power=self.channel.noise_power,
            N_RF=self.channel.N_RF_bs,
        )

        ap_builder = HybridCMTDictionaryManager(
            ap_scenario,
            ap_evaluator,
            N_RF=self.channel.N_RF_ap,
            grid_step=self.cmt_grid_step,
            delta_u=0.5,
            delta_v=0.5,
            use_spherical_wave=False,
        )

        bs_builder = HybridCMTDictionaryManager(
            bs_scenario,
            bs_evaluator,
            N_RF=self.channel.N_RF_bs,
            grid_step=self.cmt_grid_step,
            delta_u=0.5,
            delta_v=0.5,
            use_spherical_wave=False,
        )

        return bs_builder, ap_builder

    def _cache_covers_current_beamwidths(self, builder):
        """校验已加载缓存的波束宽度对是否覆盖当前 beamwidth_values 的全部组合。

        防止磁盘上的陈旧 .npz（由旧 beamwidth_values 生成）与当前代码不一致，
        导致 get_tupa_basis 抛出 KeyError。返回 False 时调用方会重新预计算并覆盖缓存。
        """
        cached = getattr(builder, "beamwidth_candidates", None)
        if cached is None or len(cached) == 0:
            return False
        cached_set = {
            tuple(np.round(pair, 9)) for pair in np.asarray(cached, dtype=float)
        }
        needed_set = {
            tuple(np.round(pair, 9))
            for pair in np.asarray(self.beamwidth_candidates, dtype=float)
        }
        return needed_set.issubset(cached_set)

    def _lookup_svd_basis(self, device_key, beamwidth_idx_u, beamwidth_idx_v, rank):
        """使用离散 beamwidth 索引直接获取 CMT 预计算的 T_UPA/SVD 基。"""
        builder = self._get_dict_builder(device_key)
        bw_u = float(self.beamwidth_values[beamwidth_idx_u])
        bw_v = float(self.beamwidth_values[beamwidth_idx_v])
        # Meshgrid flattens x fastest. Vertical factor is outermost.
        pair = (bw_v, bw_u) if self.paper_widths else (bw_u, bw_v)
        U, S, Vh = builder.get_tupa_basis(pair, rank)
        return U, S, Vh

    def _select_effective_interferers(
        self, device_key, target_user, topk, min_relative_threat=0.00
    ):
        """
        选择需要做零陷的干扰用户 —— 与 Baseline _cmt_interferers 完全对齐。

        干扰池 = 所有设备的所有被服务用户 \\ {target_user}（全集，不做 topk 截断）。
        理由：TopK 可能漏掉大量弱干扰源——单个弱但集体功率可观。
        当前用户数不多（4-9），计算量增加可接受，用全集与 Baseline/SLNR/BD 的干扰范围对齐。
        """
        pool = set()
        for dk in self.device_keys:
            users = self.scene.device_served_users.get(dk, [])
            pool.update(int(u) for u in users if 0 <= int(u) < self.num_users)
        pool.discard(target_user)
        return list(pool)

    def _get_device_M_total(self, device_key):
        return self.channel.M_bs if device_key == "bs" else self.channel.M_total

    def _get_device_rank_candidates(self, device_key):
        return (
            self.rank_candidates_bs if device_key == "bs" else self.rank_candidates_ap
        )

    @staticmethod
    def _positive_float(value, name):
        v = float(value)
        if not np.isfinite(v) or v <= 0.0:
            raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        return v

    def set_interference_scale(self, value=1.0, by_device=None, cross_leak_weight=None):
        """设置设计端有效噪声温度校准系数，可在训练过程中动态调整（课程学习）。

        value              全局 gamma，默认 1.0 = 未校准（与旧实现逐位相同）
        by_device          可选覆盖，支持 {'bs': g, 'ap': g} 或完整 device_key
        cross_leak_weight  仅跨设备干扰用户的额外权重，默认 1.0 = 关闭
        """
        g = self._positive_float(value, "interference_scale")
        cw = (
            getattr(self, "cross_leak_weight", 1.0)
            if cross_leak_weight is None
            else self._positive_float(cross_leak_weight, "cross_leak_weight")
        )
        exact = {
            str(k): self._positive_float(v, f"interference_scale[{k}]")
            for k, v in (by_device or {}).items()
        }
        self.interference_scale = g
        self.interference_scale_by_device = {
            "bs": exact.get("bs", g),
            "ap": exact.get("ap", g),
        }
        self.interference_scale_exact = exact
        self.cross_leak_weight = cw
        # gamma>1 会大幅放大 R 的条件数；本类用 np.linalg.pinv 求解。
        # 【2026-12-07】实测 gamma=512 时 reg=0 数值崩溃、reg=1e-8 仍会
        # 截断有效方向(损失约 0.6 Gbps)，须用 1e-6 才与 baseline 同口径。
        cur_reg = float(getattr(self, "mmse_regularization", 0.0))
        if g > 1.0 or cw != 1.0:
            if cur_reg <= 0.0:
                print(
                    "[干扰缩放][警告] gamma>1 或 cross_leak_weight!=1 但 "
                    "mmse_regularization=0：请设 1e-6，否则 pinv 病态截断会掉点"
                )
            elif cur_reg < 1e-6:
                print(
                    f"[干扰缩放][警告] mmse_regularization={cur_reg:g} 偏小；"
                    f"gamma>1 时建议 1e-6 (与 baseline 同口径)，"
                    f"否则 pinv 仍会截断有效方向"
                )
        return self

    def _interference_scale_for(self, device_key):
        """取该设备使用的 gamma：完整 device_key 覆盖 > 角色(bs/ap) > 全局。"""
        exact = self.interference_scale_exact
        if device_key in exact:
            return exact[device_key]
        role = "bs" if device_key == "bs" else "ap"
        if role in exact:
            return exact[role]
        return self.interference_scale_by_device[role]

    def _compute_lowrank_covariance(
        self,
        device_key,
        target_user,
        F_RF,
        beamwidth_idx_u,
        beamwidth_idx_v,
        rank,
        topk,
    ):
        """
        根据低秩近似公式计算数字基带域的干扰协方差矩阵 (CMT 核心)
        与 baseline _make_cmt_device_params (120-144行) 完全对齐：
        - 先从噪声协方差开始
        - 再叠加干扰项
        返回：(协方差矩阵, 实际有效干扰源数量)
        """
        U, S, Vh = self._lookup_svd_basis(
            device_key, beamwidth_idx_u, beamwidth_idx_v, rank
        )
        U_r = U[:, :rank]
        S_r = S[:rank]
        sqrt_S_r = np.sqrt(S_r)
        dev_idx = self.cmt_device_index_map[device_key]
        builder = self._get_dict_builder(device_key)
        ap_id = self._get_ap_id(device_key)

        selected_interferers = self._select_effective_interferers(
            device_key, target_user, topk
        )
        # print(f'selected_interferers,{selected_interferers}')
        nr = F_RF.shape[1]

        # 与 baseline 对齐：先从噪声协方差开始
        # 【有效噪声校准】gamma 只并入干扰项的标量系数，噪声项与
        # self.mmse_regularization 都不缩放；gamma=1/cross=1 时与旧实现逐位相同。
        covariance = self.channel.noise_power * (F_RF.conj().T @ F_RF)
        gamma = self._interference_scale_for(device_key)
        cross_w = self.cross_leak_weight
        local_served = set(
            int(u) for u in self.scene.device_served_users.get(device_key, [])
        )

        # 遍历每个干扰用户，构造干扰协方差
        for interferer_k in selected_interferers:
            pl_db = self.large_scale_pl[interferer_k, dev_idx]
            # 与 baseline 对齐：直接计算功率（而不是先幅度再平方）
            relative_power = 10.0 ** (-pl_db / 10.0)
            x_idx, y_idx = self._position_to_beam_indices(
                device_key, self.user_pos_all[interferer_k]
            )
            steering_vector = builder.steering_dict[ap_id][x_idx, y_idx, :, 0]

            h_interf = steering_vector.reshape(-1, 1)

            # 哈达玛积等效：diag(h^*) · F_RF
            tapered_rf = h_interf.conj() * F_RF

            # 基带 CMT 干扰协方差 (利用结合律避免构造 M×M 的 T 矩阵):
            #   tapered_rf^H @ (U_r @ diag(S_r) @ U_r^H) @ tapered_rf
            #   = (diag(sqrt(S_r)) @ U_r^H @ tapered_rf)^H @ (diag(sqrt(S_r)) @ U_r^H @ tapered_rf)
            #   = Z^H @ Z,  其中 Z = rank × N_RF
            Z = sqrt_S_r[:, None] * (U_r.conj().T @ tapered_rf)
            projected_cov = Z.conj().T @ Z
            # 与 baseline 对齐：乘以 relative_power
            # gamma 并入标量系数（零额外矩阵运算）：本设备用户用 gamma，
            # 跨设备用户再乘 cross_leak_weight（消融用；默认 1.0 关闭）
            weight = gamma if int(interferer_k) in local_served else gamma * cross_w
            covariance += projected_cov * (weight * relative_power)
        # print('covariance:', covariance)
        return covariance, len(selected_interferers)

    def _solve_mmse_precoder(
        self,
        effective_channels,
        device_key,
        F_RF,
        beamwidth_idx_u,
        beamwidth_idx_v,
        rank,
        topk,
        served_list,
    ):
        """
        使用 CMT-MMSE 闭式公式求解数字基带权向量。
        与 bse 的求解方式对齐：
        - 无条件使用 np.linalg.pinv（病态矩阵下不会发 LinAlgWarning）
        - 正则化强度由 self.mmse_regularization 控制（默认 0，裸伪逆；设正值可加正则）
        - 只对 served_list 中的用户计算协方差
        返回：(权值字典, 该设备实际总干扰源数量)
        """
        n_rf = F_RF.shape[1]
        w = {user: np.zeros((n_rf, 1), dtype=complex) for user in range(self.num_users)}
        total_actual_interf = 0
        # 正则化强度由 self.mmse_regularization 控制。
        # 注意两种语境不要混：
        #   gamma=1 (未校准) 时建议 0 或极小值(1e-10)，才保留 CMT 协方差在
        #     小展宽下的近奇异结构，使 R_sum(bw) 呈倒 U；较大的 1e-8 会抹平它。
        #   gamma>1 (有效噪声温度校准) 时 R 被放大数百倍、条件数恶化，
        #     必须设 1e-6 才与 baseline --cmt-covariance-regularization 同口径；
        #     此时 1e-8 会被 pinv 截断有效方向，实测掉约 0.6 Gbps。
        # main_td3.py 的 interference_env_kwargs() 会在 gamma!=1 时自动设 1e-6。
        regularization = self.mmse_regularization

        for k in served_list:
            h_eff = effective_channels[k]
            R, actual_cnt = self._compute_lowrank_covariance(
                device_key, k, F_RF, beamwidth_idx_u, beamwidth_idx_v, rank, topk
            )
            total_actual_interf += actual_cnt
            R = np.asarray(R, dtype=complex)
            R = 0.5 * (R + R.conj().T)
            R = R + regularization * np.eye(R.shape[0], dtype=complex)

            w_k = np.linalg.pinv(R) @ h_eff
            w[k] = w_k.reshape(-1, 1)
        return w, total_actual_interf

    def _blend_signal_beam(self, device_key, x_idx, y_idx, dist, bw_u, bw_v):
        """【route B 信号端展宽】把方向余弦域的均匀展宽解析地写成阵元域 sinc 窗。

        物理依据：角度域均匀展宽 ⇔ 阵列流形上的 sinc taper，与 CMT 里
        `_generate_sinc_taper_matrix` 的 kron(T_M, T_N) 定义一致。于是
            a_broad(m,n) = a(θ0)(m,n) · sinc(m·bw_u/2) · sinc(n·bw_v/2)
        展宽越大 → 主瓣越宽、峰值阵元增益越低，天然形成「窄波束高增益但怕
        位置失配 / 宽波束低增益但抗老化」的权衡，最优展宽才会随移动速度漂移。

        【为什么不用邻域格点查表】旧实现在 steering_dict 的 0.5m 网格上按
        rx=(bw/2)*dist 取邻域做升余弦相干合成；bw≤0.1 时 rx<网格步长，
        邻域只剩中心格点、W≡1，展宽波束逐位退化成单点查表 —— 这就是
        `signal_beam_broadening=True` 过去几乎无效的根因。解析窗不依赖网格
        分辨率，任意 bw 都连续生效。

        dist 参数保留以兼容调用方签名；解析展宽不需要物理距离。
        返回单位范数列向量。
        """
        builder = self._get_dict_builder(device_key)
        ev = builder.evaluator
        beam = self._lookup_analog_beam(device_key, x_idx, y_idx)
        m = np.arange(ev.M_h) - (ev.M_h - 1) / 2.0
        n = np.arange(ev.M_v) - (ev.M_v - 1) / 2.0
        # 与 CMT._generate_sinc_taper_matrix 的 kron(T_M, T_N) 排列一致
        win = np.kron(
            np.sinc(m * float(bw_u) / 2.0), np.sinc(n * float(bw_v) / 2.0)
        ).astype(float)
        b = np.asarray(beam).reshape(-1) * win
        nrm = np.linalg.norm(b)
        if nrm < 1e-12:
            return np.asarray(beam).reshape(-1, 1)
        return (b / nrm).reshape(-1, 1)

    def _build_rf_matrix(self, device_key, served, bw_u_idx=None, bw_v_idx=None):
        """按用户位置查表构造 F_RF。
        默认主波束为单点导向矢量(不做角域展宽)。当 signal_beam_broadening=True
        且传入 bw 索引时, 主波束改为 route B 的邻域相干展宽波束(覆盖半径随 bw 变)。
        闲置链路填充与 rf_fill_mode 语义保持不变(与 baseline 对齐)。
        """
        n_ant = self._get_device_M_total(device_key)
        n_rf = self.channel.get_rf_count(device_key)
        builder = self._get_dict_builder(device_key)
        ap_id = self._get_ap_id(device_key)

        F_rf = np.zeros((n_ant, n_rf), dtype=complex)
        used_beam_pos = set()

        # 是否启用信号端展宽
        use_broad = bool(
            self.signal_beam_broadening
            and bw_u_idx is not None
            and bw_v_idx is not None
        )
        if use_broad:
            dev_coord = np.asarray(
                builder.scenario.ap_thz_coords[ap_id], dtype=np.float64
            )
            bw_u = float(self.beamwidth_values[bw_u_idx])
            bw_v = float(self.beamwidth_values[bw_v_idx])

        # Step1：填充主波束 (单点查表波束 或 route B 展宽波束)
        for rf_idx, user in enumerate(served[:n_rf]):
            x_idx, y_idx = self._position_to_beam_indices(
                device_key, self.user_pos_all[user]
            )
            if use_broad:
                # 【修复】dev_coord 是房间局部坐标(已减 room_bounds 原点)，而 user_pos_all
                # 是世界坐标，二者不能直接相减。先将用户转换到与 dev_coord 相同的局部坐标，
                # 再求物理距离；否则 dist 会被 room_bounds 原点偏移污染(如 [-5,5] 房间会偏 ~7m)。
                bounds = self.scene.room_bounds
                user_local = np.asarray(
                    self.user_pos_all[user], dtype=np.float64
                ) - np.array([bounds["x"][0], bounds["y"][0], 0.0], dtype=np.float64)
                dist = float(np.linalg.norm(dev_coord - user_local))
                beam = self._blend_signal_beam(
                    device_key, x_idx, y_idx, dist, bw_u, bw_v
                )
            else:
                beam = self._lookup_analog_beam(device_key, x_idx, y_idx)
            F_rf[:, rf_idx : rf_idx + 1] = beam
            used_beam_pos.add((x_idx, y_idx))

        filled_cnt = min(len(served), n_rf)
        if filled_cnt >= n_rf or self.rf_fill_mode == "mute":
            return F_rf

        # Step2：填充剩余闲置射频链路
        if self.rf_fill_mode == "neighbor":
            if len(used_beam_pos) == 0:
                return F_rf
            ref_x, ref_y = next(iter(used_beam_pos))
            max_x = builder.steering_dict[ap_id].shape[0] - 1
            max_y = builder.steering_dict[ap_id].shape[1] - 1

            for fill_rf in range(filled_cnt, n_rf):
                neighbor_candidates = [
                    (ref_x + 1, ref_y),
                    (ref_x - 1, ref_y),
                    (ref_x, ref_y + 1),
                    (ref_x, ref_y - 1),
                ]
                valid = []
                for nx, ny in neighbor_candidates:
                    if (
                        0 <= nx <= max_x
                        and 0 <= ny <= max_y
                        and (nx, ny) not in used_beam_pos
                    ):
                        valid.append((nx, ny))
                if len(valid) == 0:
                    valid.append((0, 0))
                nx, ny = valid[0]
                F_rf[:, fill_rf : fill_rf + 1] = self._lookup_analog_beam(
                    device_key, nx, ny
                )
                used_beam_pos.add((nx, ny))

        elif self.rf_fill_mode == "orthogonal":
            all_x, all_y = np.meshgrid(
                np.arange(builder.steering_dict[ap_id].shape[0]),
                np.arange(builder.steering_dict[ap_id].shape[1]),
            )
            all_x = all_x.flatten()
            all_y = all_y.flatten()

            for fill_rf in range(filled_cnt, n_rf):
                best_beam = None
                min_max_corr = 1e9
                for x, y in zip(all_x, all_y):
                    cand_beam = builder.steering_dict[ap_id][x, y, :, 0].reshape(-1, 1)
                    max_corr = 0.0
                    for col in range(fill_rf):
                        col_beam = F_rf[:, col : col + 1]
                        corr = np.abs(cand_beam.conj().T @ col_beam)[0, 0]
                        norm_prod = np.linalg.norm(cand_beam) * np.linalg.norm(col_beam)
                        if norm_prod > 1e-12:
                            corr /= norm_prod
                        max_corr = max(max_corr, corr)
                    if max_corr < min_max_corr:
                        min_max_corr = max_corr
                        best_beam = cand_beam
                if best_beam is not None:
                    F_rf[:, fill_rf : fill_rf + 1] = best_beam
        return F_rf

    def grid_phase_factor(self, device_key, user, ix, iy):
        """Replace only the codebook centre phase at decision time.
        The analog beam and its direction stay quantized. A common phase
        cancels in the interference outer product, so only rotate the target.
        """
        if not self.correct_grid_phase:
            return 1.0
        builder = self._get_dict_builder(device_key)
        ap = builder.scenario.ap_thz_coords[self._get_ap_id(device_key)]
        grid = np.array(
            [builder.x_grid[ix], builder.y_grid[iy], builder.scenario.ue_height]
        )
        d_grid = np.linalg.norm(grid - ap)
        key = "bs" if device_key == "bs" else self.cmt_device_index_map[device_key]
        # Geometric distance at t, never read channel/position at t+1.
        d_now = self.current_channels[user]["d_center"][key]
        return np.exp(-2j * np.pi * (d_now - d_grid) / self.channel.wavelength)

    def _build_bs_params_from_device_actions(self, device_actions):
        """
        将 DRL 动作转换为 bs_params 格式。
        【修复②】：功率归一化改为"保留比例、总功率缩放"，
                  与修复后的 baseline CMT 完全对齐。
        """
        bs_params = {}

        for device_key_raw, params in device_actions.items():
            if isinstance(device_key_raw, int):
                inv_map = {v: k for k, v in self.cmt_device_index_map.items()}
                device_key = inv_map.get(device_key_raw, str(device_key_raw))
            else:
                device_key = device_key_raw

            dev_idx = self.cmt_device_index_map[device_key]
            builder = self._get_dict_builder(device_key)
            ap_id = self._get_ap_id(device_key)

            served_list = self.scene.device_served_users.get(device_key, [])
            served_list = [int(u) for u in served_list if 0 <= int(u) < self.num_users]
            # print(f"{device_key} served_list: {served_list}")
            F_RF = self._build_rf_matrix(
                device_key,
                served_list,
                params["beamwidth_idx_u"],
                params["beamwidth_idx_v"],
            )
            # print("F_RF:", F_RF)

            # 有效信道（合成信道）
            effective_channels = {}
            for k in range(self.num_users):
                pl_db = self.large_scale_pl[k, dev_idx]
                large_scale_amplitude = np.sqrt(10 ** (-pl_db / 10.0))
                x_idx, y_idx = self._position_to_beam_indices(
                    device_key, self.user_pos_all[k]
                )
                steering_vector = builder.steering_dict[ap_id][x_idx, y_idx, :, 0]
                # 有限 CSI 设计口径：只用量化后的位置字典导向矢量 + 大尺度路损，
                # 刻意不含 NLOS 小尺度相位/多普勒等瞬时信道信息；SINR 评价端
                # (channel.calculate_sinr) 仍使用含 NLOS 的真实 h，二者不一致是预期的。
                h_limited_csi = large_scale_amplitude * steering_vector.reshape(-1, 1)
                if self.correct_grid_phase:
                    h_limited_csi *= self.grid_phase_factor(device_key, k, x_idx, y_idx)
                effective_channels[k] = F_RF.conj().T @ h_limited_csi
            # print(f'[DEBUG _build_bs_params] device={device_key}, step={self.current_step}, user_pos_all={self.user_pos_all.flatten().round(2)}, served_list={served_list}')

            w, actual_interf_total = self._solve_mmse_precoder(
                effective_channels,
                device_key,
                F_RF,
                params["beamwidth_idx_u"],
                params["beamwidth_idx_v"],
                params["truncation_rank"],
                params["interference_topk"],
                served_list,
            )

            alpha = {
                k: 1 if k in served_list else 0 for k in range(self.scene.num_users)
            }

            # BS / AP 差异化发射功率
            if device_key == "bs":
                p_total_lin = self.tx_power_bs_lin
            else:
                p_total_lin = self.tx_power_ap_lin

            # 【修复②】保留比例、总功率缩放
            # 计算所有被服务用户的总发射功率
            total_power = 0.0
            for k in served_list:
                if k in w:
                    beam_full = F_RF @ w[k]
                    total_power += np.linalg.norm(beam_full) ** 2

            if total_power > 1e-24:
                power_scale = np.sqrt(p_total_lin / total_power)
            else:
                power_scale = 0.0

            # 与 baseline 对齐：只为 served 用户分配 w
            for k in served_list:
                if k in w:
                    w[k] = w[k] * power_scale
            #  print(f" w{w}")
            bs_params[device_key] = {
                "alpha": alpha,
                "F": F_RF,
                "w": w,
                "actual_interf_count": actual_interf_total,
            }
        # print(f"bs_params keys: {list(bs_params.keys())}")
        # print(f"bs_params['bs'] keys: {list(bs_params['bs'].keys())}")
        # print(f"bs_params['bs']['alpha']: {bs_params['bs']['alpha']}")
        # print(f"bs_params['bs']['w'] keys: {list(bs_params['bs']['w'].keys())}")
        # print(bs_params)
        return bs_params

    # =================================================================
    # 【固定参数覆盖模式】evaluate 时设置，后续 step(action) 将忽略 action
    # =================================================================
    def set_fixed_params(self, device_params):
        self._override_device_params = device_params
        if device_params is not None:
            keys = list(device_params.keys())
            print(f"FIXED_PARAMS: 已启用覆盖模式, 设备: {keys}")
            for dk in keys:
                p = device_params[dk]
                print(
                    f"  {dk}: bw_u_idx={p['beamwidth_idx_u']}, bw_v_idx={p['beamwidth_idx_v']}, rank={p['truncation_rank']}, topk={p['interference_topk']}"
                )
        else:
            print("FIXED_PARAMS: 已取消覆盖模式, 恢复 DRL action")

    def _parse_action(self, action):
        """
        将智能体输出的动作向量解析为各设备的混合预编码参数。
        如果 set_fixed_params() 已设置覆盖，则直接返回固定参数。

        参数:
            action (ndarray): 一维动作向量, 维度 = action_dim
        返回:
            bs_params (dict): 混合预编码参数字典
        """
        # 【覆盖模式】直接返回固定参数，忽略传入的 action
        if self._override_device_params is not None:
            device_actions = {}
            for device_key in self.device_keys:
                cfg = self._override_device_params.get(device_key, {})
                device_actions[device_key] = {
                    "beamwidth_idx_u": int(cfg["beamwidth_idx_u"]),
                    "beamwidth_idx_v": int(cfg["beamwidth_idx_v"]),
                    "truncation_rank": int(cfg["truncation_rank"]),
                    "interference_topk": int(cfg["interference_topk"]),
                }
            return device_actions, self._build_bs_params_from_device_actions(
                device_actions
            )

        action = np.asarray(action, dtype=float).flatten()
        expected_len = self.action_dim
        if action.size != expected_len:
            raise ValueError(
                f"动作向量长度错误: 期望 {expected_len}, 实际 {action.size}"
            )

        device_actions = {}
        if self.paper_widths:
            for i, dk in enumerate(self.device_keys):
                device_actions[dk] = dict(
                    beamwidth_idx_u=self._map_beamwidth_index(action[2 * i]),
                    beamwidth_idx_v=self._map_beamwidth_index(action[2 * i + 1]),
                    truncation_rank=self.fixed_rank_bs
                    if dk == "bs"
                    else self.fixed_rank_ap,
                    interference_topk=self.fixed_interference_topk[dk],
                )
            return device_actions, self._build_bs_params_from_device_actions(
                device_actions
            )

        if self.global_beamwidth_action:
            # [GLOBAL-BW 2026-11-24] 方案1: 单一全局展宽档位广播给所有设备。
            # 只有 1 维动作, 所有 BS/AP 的 beamwidth_idx_u/v 取同一个值。
            beamwidth_idx = self._map_beamwidth_index(action[0])
            for device_key in self.device_keys:
                fixed_rank = (
                    self.fixed_rank_bs if device_key == "bs" else self.fixed_rank_ap
                )
                device_actions[device_key] = {
                    "beamwidth_idx_u": beamwidth_idx,
                    "beamwidth_idx_v": beamwidth_idx,
                    "truncation_rank": fixed_rank,
                    "interference_topk": self.fixed_interference_topk[device_key],
                }
        else:
            # 旧版: 每个设备 1 维动作 (对照用)。
            idx = 0
            for device_key in self.device_keys:
                raw_beamwidth = action[idx]
                idx += 1
                beamwidth_idx = self._map_beamwidth_index(raw_beamwidth)

                fixed_rank = (
                    self.fixed_rank_bs if device_key == "bs" else self.fixed_rank_ap
                )
                device_actions[device_key] = {
                    "beamwidth_idx_u": beamwidth_idx,
                    "beamwidth_idx_v": beamwidth_idx,
                    "truncation_rank": fixed_rank,
                    "interference_topk": self.fixed_interference_topk[device_key],
                }
        return device_actions, self._build_bs_params_from_device_actions(device_actions)

    # =================================================================
    # 【公平性验证】直接输入固定 CMT 参数求性能（不经过 DRL action 映射）
    # =================================================================
    def evaluate_fixed_params(self, fixed_params):
        """
        跳过 DRL action → _parse_action 映射, 直接使用固定 CMT 参数计算 SINR/速率/奖励。

        用途: 与 baseline_main_cmt_reverted.py 做交叉验证 —— 给两者完全相同的
              beamwidth_idx/rank/topk, 比对输出的和速率是否一致, 确认 DRL 中的
              CMT + SINR 计算与 baseline 无差异。

        参数:
            fixed_params (dict): {
                '<device_key>': {
                    'beamwidth_idx_u': int,
                    'beamwidth_idx_v': int,
                    'truncation_rank': int,
                    'interference_topk': int,
                },
                ...
            }
        返回:
            result (dict): {
                'sinr_linear': ndarray (num_users,),
                'sinr_db':     ndarray (num_users,),
                'rates':       ndarray (num_users,),
                'sum_rate':    float,
                'reward':      float,
                'reward_info': dict,
            }
        """
        # ---- 1. 构建 device_actions（与 _parse_action 输出格式一致）----
        device_actions = {}
        for device_key in self.device_keys:
            cfg = fixed_params.get(device_key, {})
            device_actions[device_key] = {
                "beamwidth_idx_u": int(cfg["beamwidth_idx_u"]),
                "beamwidth_idx_v": int(cfg["beamwidth_idx_v"]),
                "truncation_rank": int(cfg["truncation_rank"]),
                "interference_topk": int(cfg["interference_topk"]),
            }

        # ---- 2. 构建 bs_params（与 step() 完全一致）----
        bs_params = self._build_bs_params_from_device_actions(device_actions)

        # ---- 3. 计算 SINR（与 step() 完全一致）----
        sinr_values = np.zeros(self.num_users)
        sinr_details = []
        for k in range(self.num_users):
            sinr_k, detail_k = self.channel.calculate_sinr(k, bs_params)
            sinr_values[k] = sinr_k
            sinr_details.append(detail_k)

        # ---- 4. 计算速率（与 step() 完全一致）----
        rates = np.zeros(self.num_users)
        for k in range(self.num_users):
            rates[k] = (
                self.channel.bandwidth
                * self.channel.calculate_spectral_efficiency(sinr_values[k])
                / 1e9
            )
        sum_rate = np.sum(rates)

        # ---- 5. 计算奖励（与 step() 完全一致）----
        reward, reward_info = self._compute_reward(
            sinr_values, rates, device_actions, bs_params
        )

        return {
            "sinr_linear": sinr_values.copy(),
            "sinr_db": np.array([d["sinr_db"] for d in sinr_details]),
            "rates": rates.copy(),
            "sum_rate": float(sum_rate),
            "reward": float(reward),
            "reward_info": reward_info,
        }

    def _resolve_ref_beamwidth_idx(self):
        """解析参照展宽档位索引。low/high 自动跟随 beamwidth_values 的极值。"""
        nb = len(self.beamwidth_values)
        if self.ref_mode == "low":
            return 0
        if self.ref_mode == "high":
            return nb - 1
        return int(np.clip(self.ref_beamwidth_idx, 0, nb - 1))

    def _build_reference_bs_params(self):
        """用【t 帧】CSI 构造固定参照展宽的预编码。

        advantage 奖励要求参照与 agent 处在完全相同的时序口径：
        agent 在 t 帧设计、t+1 帧评价；参照也必须在 t 帧设计、t+1 帧评价。
        旧实现在信道推进之后才用新 CSI 重算参照，等于让参照多拿一帧 CSI
        （没有老化失配），系统性高估参照、压低甚至反转 advantage 信号。
        """
        idx = self._resolve_ref_beamwidth_idx()
        params = {}
        for dk in self.device_keys:
            params[dk] = {
                "beamwidth_idx_u": idx,
                "beamwidth_idx_v": idx,
                "truncation_rank": self.fixed_rank_bs
                if dk == "bs"
                else self.fixed_rank_ap,
                "interference_topk": self.fixed_interference_topk[dk],
            }
        return self._build_bs_params_from_device_actions(params)

    def _compute_reference_sum_rate(self, ref_bs_params=None):
        """计算参照(固定 beamwidth)的 sum_rate, 用于 advantage 奖励。

        ref_bs_params 非空时直接评价【t 帧已构造好】的参照预编码，保证与 agent
        同为「t 帧设计 / t+1 帧评价」；为空时回退到当前 CSI 现场构造（旧口径）。
        """
        if ref_bs_params is None:
            ref_bs_params = self._build_reference_bs_params()
        sinr = np.zeros(self.num_users)
        for k in range(self.num_users):
            sinr[k], _ = self.channel.calculate_sinr(k, ref_bs_params)
        rates = np.array(
            [
                self.channel.bandwidth
                * self.channel.calculate_spectral_efficiency(s)
                / 1e9
                for s in sinr
            ]
        )
        return float(np.sum(rates))

    def _compute_reward(
        self, sinr_values, rates, device_actions, bs_params, ref_bs_params=None
    ):
        R_sum = np.sum(rates)

        # 每用户速率缺口惩罚（保留）
        rate_gaps = np.maximum(0, self.R_min_per_user - rates)
        penalty = np.sum(rate_gaps)

        # 【修改】密集奖励：每个用户的速率都给予奖励
        # 而不是只有全部满足时才给奖励
        meet_reward = np.sum(np.minimum(rates, self.R_min_per_user))
        bonus = self.gamma * meet_reward / self.num_users

        if self.reward_mode == "advantage":
            # 优势奖励: 只衡量相对固定参照的边际增益, 消掉不可控的几何/衰落主导项。
            # 在 beamwidth 无关的状态 (spread≈0) 奖励≈0, 不产生噪声梯度;
            # 在 beamwidth 重要的状态, 奖励信号清晰。
            # 参照预编码在 t 帧已构造好，此处与 agent 一起用 t+1 帧真实信道评价。
            ref_R_sum = self._compute_reference_sum_rate(ref_bs_params)
            raw_reward = self.alpha * (R_sum - ref_R_sum)
        else:
            # 复杂度惩罚（保留）
            ref_R_sum = 0.0
            raw_reward = self.alpha * R_sum - self.beta * penalty + bonus

        # [TD3-PATCH 2026-12-07 v2] 彻底去量纲: 奖励只保留「相对 QoS 目标的速率缺口」,
        # 去掉绝对 R_sum 与固定 bonus (旧实现 reward≈600, Q 目标过大导致发散)。
        # reward = -(penalty 相对量) + (R_sum 相对 EMA 的边际增益), 围绕 0 波动。
        if self.reward_baseline is None:
            self.reward_baseline = R_sum
        else:
            self.reward_baseline = (
                self.reward_baseline_ema * self.reward_baseline
                + (1.0 - self.reward_baseline_ema) * R_sum
            )
        # 相对 QoS 的缺口 (每用户平均, 去量纲): 0 = 全部达标, >0 = 有缺口
        gap_rel = np.mean(rate_gaps) / self.R_min_per_user
        # R_sum 相对 EMA 的边际增益 (去量纲): 策略改动带来的瞬时提升
        gain_rel = (R_sum - self.reward_baseline) / max(
            self.R_min_per_user * self.num_users, 1e-6
        )
        if not self.paper_widths:
            raw_reward = -self.beta * gap_rel + self.alpha * gain_rel

        reward = raw_reward * self.reward_scale

        reward_info = {
            "R_sum": R_sum,
            "penalty": penalty,
            "bonus": bonus,
            "raw_reward": raw_reward,
            "ref_R_sum": ref_R_sum,
            "all_meet_min_rate": np.all(rate_gaps < 1e-6),
            "rates": rates.copy(),
            "rate_gaps": rate_gaps.copy(),
        }
        return reward, reward_info

    # =================================================================
    #  Gymnasium 标准接口
    # =================================================================
    def _clamp_positions_to_room(self, positions):
        """把用户坐标钳制到房间边界内，避免 UE 越界导致链路缺失（inf dB → 除零）。

        四角设备全部在房间内，已无玻璃窗/穿墙边界；对三轴统一按 room_bounds
        钳制，并对边界留 1e-6 内缩，规避浮点等值恰好压在边界上的极端情况。
        """
        bounds = self.scene.room_bounds
        pos = np.asarray(positions, dtype=np.float64).copy()
        eps = 1e-6
        lower = np.array(
            [bounds["x"][0], bounds["y"][0], bounds["z"][0]], dtype=np.float64
        )
        upper = np.array(
            [bounds["x"][1], bounds["y"][1], bounds["z"][1]], dtype=np.float64
        )
        return np.clip(pos, lower + eps, upper - eps).astype(np.float32)

    def _generate_channels(self, advance=True, v_min=0.2, v_max=0.6):
        """
        更新用户位置并生成当前时隙的信道数据。

        Parameters
        ----------
        advance : bool
            是否推进状态：
            - True:  指向下一个时隙（用于step推进）
            - False: 停留在当前时隙（用于reset初始化）

        Note
        ----
        两种工作模式：

        1. 外部轨迹模式（评估）:
           - 从预先生成的轨迹文件读取用户位置
           - 每次advance=True时traj_ptr递增，读取下一帧位置
           - 信道生成使用advance=False（小尺度衰落不推进）

        2. 训练模式（mobility推进）:
           - 通过物理移动模型实时计算用户位置
           - 每次advance=True时调用mobility.step()推进位置
           - 信道生成时advance参数传递给衰落推进
        """
        # ========== 外部轨迹模式：读取预存轨迹 ==========
        if self.external_trajectory is not None:
            # 推进轨迹指针，指向下一帧位置
            if advance:
                self.traj_ptr += 1
            # 防止指针越界（最后一行原地踏步）
            ptr = min(self.traj_ptr, self.traj_max_len - 1)

            # 从轨迹中读取用户位置（可能越界，需要钳制）
            self.scene.ue_positions = self._clamp_positions_to_room(
                self.external_trajectory[ptr]
            )

            # 同步mobility的绝对坐标：
            # generate_all_channels(advance=False)内部会读取mobility.current_abs_pos
            # 若不同步，信道生成会使用旧的初始位置，导致结果错误
            if self.channel.mobility is not None:
                self.channel.mobility.current_abs_pos = self.scene.ue_positions.copy()
                self.channel.mobility.set_start_pos(self.scene.ue_positions.copy())

            # 生成当前时隙信道（不推进小尺度衰落，保持与轨迹时间戳一致）
            self.current_channels = self.channel.generate_all_channels(
                advance=False, v_min=self.v_min, v_max=self.v_max
            )

        # ========== 训练模式：mobility推进位置 ==========
        else:
            # 【修复 Double-Step Bug】
            # generate_all_channels(advance=True) 内部会调用 mobility.step() 推进位置,
            # 不应再在外层显式调用 mobility.step(), 否则位置推进两倍速.
            # 信道生成后从 self.current_channels 中提取真实位置同步 scene/mobility.

            # 生成信道（advance控制是否推进小尺度衰落）
            self.current_channels = self.channel.generate_all_channels(
                advance=advance, v_min=self.v_min, v_max=self.v_max
            )

            if advance:
                # 从已生成的信道中提取各用户真实坐标, 与 mobility 保持同步
                ch_positions = np.array(
                    [self.current_channels[k]["pos"] for k in range(self.num_users)],
                    dtype=np.float32,
                )
                self.scene.ue_positions = self._clamp_positions_to_room(ch_positions)
                self.channel.mobility.current_abs_pos = self.scene.ue_positions.copy()

        # 每步重新执行 AP-UE 距离关联（用户移动后服务关系动态变化）
        self.scene._assign_served_users()

        # 更新全局观测信息（PL、关联等）
        self._update_obs_globals()
        # 记录观测历史（用于DRL状态构建）
        self._record_observation_history()

    #  print("before mobility step:")
    #  #print("  scene.ue_positions =", self.scene.ue_positions.copy())
    #  print("  mobility.current_abs_pos =", self.channel.mobility.current_abs_pos.copy())
    # # print("  mobility.velocities =", self.channel.mobility.velocities.copy())

    # print("after mobility step:")
    # print("  scene.ue_positions =", self.scene.ue_positions.copy())
    # print("  mobility.current_abs_pos =", self.channel.mobility.current_abs_pos.copy())
    # print("  mobility.velocities =", self.channel.mobility.velocities.copy())

    def _update_obs_globals(self):
        for k in range(self.num_users):
            user_channel = self.current_channels[k]
            self.user_pos_all[k] = user_channel["pos"]

            # --- APs 列 0..num_aps-1 ---
            for b_id in range(self.num_aps):
                pl = self._get_path_loss_db(user_channel, b_id, k)
                self.large_scale_pl[k, b_id] = pl

            # --- 最后一列：BS 的大尺度损耗 (索引 = num_aps) ---
            bs_col = self.num_aps
            self.large_scale_pl[k, bs_col] = self._get_path_loss_db(
                user_channel, "bs", k
            )

            # ✅ 关联选择：与 baseline 统一，使用 scene.device_served_users (ue_centric + topk=2 多连接)
            if k in self.bs_only_ue_indices:
                associated_index = self.num_aps  # BS 存放在最后一列
            else:
                serving_devices = self.scene.device_served_users
                if serving_devices is not None:
                    associated_index = None
                    for dk_idx, dk in enumerate(self.device_keys):
                        if k in serving_devices.get(dk, []):
                            associated_index = dk_idx
                            break
                    if associated_index is None:
                        associated_index = int(np.argmin(self.large_scale_pl[k]))
                else:
                    associated_index = int(np.argmin(self.large_scale_pl[k]))
            self.ap_ue_association[k] = associated_index
            self.associated_device_pl_db[k] = self.large_scale_pl[k, associated_index]

        if self.current_sinr_linear is not None:
            self.user_sinr_db = np.array(
                [10.0 * np.log10(max(val, 1e-20)) for val in self.current_sinr_linear],
                dtype=np.float32,
            )
        else:
            self.user_sinr_db = np.ones(self.num_users, dtype=np.float32) * -200.0

    def _get_path_loss_db(self, user_channel, device_key, user_index):
        """读取路径损耗；缺失链路标记为不可用并发出一次警告。"""
        env_state = user_channel.get("env_state", {})
        device_state = env_state.get(device_key)
        warning_key = (user_index, device_key)
        if not isinstance(device_state, dict) or "pl" not in device_state:
            if warning_key not in self._missing_pl_warnings:
                warnings.warn(
                    f"UE{user_index} 缺少设备 {device_key!r} 的大尺度损耗，"
                    "该链路将按不可用链路处理 (inf dB)。",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._missing_pl_warnings.add(warning_key)
            return np.inf

        pl_linear = device_state["pl"]
        if not np.isfinite(pl_linear) or pl_linear <= 0:
            if warning_key not in self._missing_pl_warnings:
                warnings.warn(
                    f"UE{user_index} 设备 {device_key!r} 的大尺度损耗值无效，"
                    "该链路将按不可用链路处理 (inf dB)。",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._missing_pl_warnings.add(warning_key)
            return np.inf
        return -20.0 * np.log10(float(pl_linear))

    def set_observation_mode(self, mode="legacy", history_window=None):
        """切换观测模式，可选加入当前速度或移动方向。"""
        mode = str(mode).lower()
        valid_observation_modes = {
            "legacy",
            "mobility",
            "mobility_history",
            "mobility_full",
            "mobility_speed",
            "mobility_angle",
        }
        if mode not in valid_observation_modes:
            raise ValueError(
                "mode must be one of: legacy, mobility, "
                "mobility_history, mobility_full, mobility_speed, "
                "mobility_angle"
            )
        self.observation_mode = mode
        if history_window is not None:
            self.observation_history = max(1, int(history_window))
        self.state_dim = self._compute_state_dim()

    def _get_current_motion_features(self):
        """返回归一化的三维速度和水平移动方向。"""
        velocities = np.asarray(self.channel.mobility.velocities, dtype=np.float32)
        horizontal_velocity = velocities[:, :2]
        speeds = np.linalg.norm(horizontal_velocity, axis=1)
        normalized_velocities = np.clip(velocities / 0.4, -1.0, 1.0)

        directions = horizontal_velocity / np.maximum(speeds[:, None], 1e-8)
        directions[speeds <= 1e-8] = 0.0
        return normalized_velocities.astype(np.float32), directions.astype(np.float32)

    def _record_observation_history(self):
        """保存当前时刻位置和大尺度衰落，固定保留最近 observation_history 帧。"""
        self.position_history.append(self.user_pos_all.copy())
        self.pl_history.append(self.large_scale_pl.copy())
        max_hist = max(1, self.observation_history)
        if len(self.position_history) > max_hist + 1:
            self.position_history = self.position_history[-(max_hist + 1) :]
            self.pl_history = self.pl_history[-(max_hist + 1) :]

    def _get_observation(self):
        if self.paper_widths:
            prev = -2 if len(self.position_history) > 1 else -1

            def features(q, pl):
                return np.r_[
                    (q / [5.0, 5.0, 1.5] - [0.0, 0.0, 1.0]).flatten(),
                    (pl / 100.0 - 1.0).flatten(),
                ]

            rho = (
                np.zeros(self.num_users)
                if self.current_sinr_linear is None
                else 10 * np.log10(np.maximum(self.current_sinr_linear, 1e-12)) / 40
            )
            return np.clip(
                np.r_[
                    features(self.user_pos_all, self.large_scale_pl),
                    features(self.position_history[prev], self.pl_history[prev]),
                    rho,
                ],
                -1,
                1,
            ).astype(np.float32)
        """
        构建状态观测向量
        """
        obs_parts = []

        bounds = self.scene.room_bounds
        room_center = np.array(
            [
                (bounds["x"][0] + bounds["x"][1]) / 2.0,
                (bounds["y"][0] + bounds["y"][1]) / 2.0,
                (bounds["z"][0] + bounds["z"][1]) / 2.0,
            ]
        )
        room_half_size = np.array(
            [
                (bounds["x"][1] - bounds["x"][0]) / 2.0,
                (bounds["y"][1] - bounds["y"][0]) / 2.0,
                (bounds["z"][1] - bounds["z"][0]) / 2.0,
            ]
        )

        # 传统观测：现状保留不变
        if self.observation_mode == "legacy":
            relative_positions = (self.user_pos_all - room_center) / room_half_size
            obs_parts.append(relative_positions.flatten())
            normalized_pl = np.clip(self.large_scale_pl, 0.0, 200.0) / 100.0 - 1.0
            obs_parts.append(normalized_pl.flatten())
            obs = np.concatenate(obs_parts)
            sinr_db = self.user_sinr_db.copy()
            normalized_sinr = np.clip(sinr_db, -20.0, 40.0) / 30.0
            obs = np.concatenate([obs, normalized_sinr])
            return obs.astype(np.float32)

        # motion-aware 观测：当前帧 + 各历史时刻相对当前帧的差分。
        current_relative_positions = (self.user_pos_all - room_center) / room_half_size
        current_normalized_pl = np.clip(self.large_scale_pl, 0.0, 200.0) / 100.0 - 1.0

        past_positions = self.position_history[:-1][-self.observation_history :]
        obs_parts.append(current_relative_positions.flatten())
        position_differences = []
        for past_pos in reversed(past_positions):
            past_relative_position = (past_pos - room_center) / room_half_size
            position_differences.append(
                current_relative_positions - past_relative_position
            )

        past_pls = self.pl_history[:-1][-self.observation_history :]
        obs_parts.append(current_normalized_pl.flatten())
        pl_differences = []
        for past_pl in reversed(past_pls):
            past_normalized_pl = np.clip(past_pl, 0.0, 200.0) / 100.0 - 1.0
            pl_differences.append(current_normalized_pl - past_normalized_pl)

        if self.observation_mode in {"mobility_history", "mobility_full"}:
            for past_pos in reversed(past_positions):
                obs_parts.append(((past_pos - room_center) / room_half_size).flatten())
            for _ in range(self.observation_history - len(past_positions)):
                obs_parts.append(np.zeros_like(current_relative_positions).flatten())
            for past_pl in reversed(past_pls):
                obs_parts.append((np.clip(past_pl, 0.0, 200.0) / 100.0 - 1.0).flatten())
            for _ in range(self.observation_history - len(past_pls)):
                obs_parts.append(np.zeros_like(current_normalized_pl).flatten())

        if self.observation_mode in {
            "mobility",
            "mobility_full",
            "mobility_speed",
            "mobility_angle",
        }:
            # 【修复】：去掉了这里原本重复嵌套的 if 判断
            for difference in position_differences:
                obs_parts.append(difference.flatten())
            for _ in range(self.observation_history - len(position_differences)):
                obs_parts.append(np.zeros_like(current_relative_positions).flatten())
            for difference in pl_differences:
                obs_parts.append(difference.flatten())
            for _ in range(self.observation_history - len(pl_differences)):
                obs_parts.append(np.zeros_like(current_normalized_pl).flatten())

        if self.observation_mode in {"mobility_speed", "mobility_angle"}:
            normalized_velocities, directions = self._get_current_motion_features()
            if self.observation_mode == "mobility_speed":
                obs_parts.append(normalized_velocities.flatten())
            else:
                obs_parts.append(directions.flatten())

        obs = np.concatenate([part.reshape(-1) for part in obs_parts])

        sinr_db = self.user_sinr_db.copy()
        normalized_sinr = np.clip(sinr_db, -20.0, 40.0) / 30.0
        obs = np.concatenate([obs, normalized_sinr])

        return obs.astype(np.float32)

    def reset(self, seed=None):
        """
        重置环境, 返回初始观测

        continuous_traj=True 时：
            - 首次reset正常初始化位置和mobility
            - 后续reset只重置计数器，UE继续沿当前轨迹移动（不跳回原点）
            - 这消除了episode间起始位置差异，使收敛曲线平滑

        参数:
            seed (int, optional): 随机种子
        返回:
            obs (ndarray): 初始观测
            info (dict): 附加信息
        """
        if seed is not None:
            self._seed = seed

        # =========continuous_traj模式（仅训练模式）：非首次reset只重置计数器=========
        if (
            self.external_trajectory is None
            and self.continuous_traj
            and not self.first_reset
        ):
            self.current_step = 0
            self.current_sinr_linear = None
            self.current_rates = np.zeros(self.num_users, dtype=np.float32)
            self.done = False
            self.position_history = []
            self.pl_history = []
            self._record_observation_history()
            self._generate_channels(advance=False)
            self._update_obs_globals()

            obs = self._get_observation()
            info = {"step": 0, "ue_positions": self.scene.ue_positions.copy()}
            return obs, info

        self.first_reset = False

        # 重建场景
        self.scene.reset(seed=self._seed)

        # =========外部轨迹模式：跳过mobility初始化，使用外部轨迹提供的位置、信道种子=========
        if self.external_trajectory is not None:
            self.traj_ptr = 0
            # 范围钳制：外部轨迹首帧同样钳回房间边界内
            self.scene.ue_positions = self._clamp_positions_to_room(
                self.external_trajectory[0]
            )
            if self.channel.mobility is not None:
                self.channel.mobility.set_start_pos(self.scene.ue_positions.copy())
                self.channel.mobility.current_abs_pos = self.scene.ue_positions.copy()
            # 使用外部传入的信道种子
            if self.external_channel_seed is not None:
                self.channel.rng = np.random.RandomState(self.external_channel_seed)
            self.channel.time_slot = 0
            self.channel.reset_nlos_scatterers()
            self.current_channels = self.channel.generate_all_channels(advance=False)
            self._update_obs_globals()
        else:
            # 训练模式：正常初始化mobility
            self.channel.scene = self.scene
            self.channel.rng = np.random.RandomState(self._seed)
            self.channel.time_slot = 0
            self.channel.reset_nlos_scatterers()
            self.channel.init_mobility_from_positions(
                self.scene.ue_positions,
                mobility_model=self.mobility_model,
                seed=self._seed,
                velocity_hold_steps=self.velocity_hold_steps,
            )
            self.channel.mobility.reset(
                seed=self._seed, v_min=self.v_min, v_max=self.v_max
            )
            # 快照基准速度, 供速度换挡缩放使用
            self._vel_base = self.channel.mobility.velocities.copy()
            self._last_regime_period_idx = -1
            self._last_regime_mult = 1.0
            self.channel.dev_index_map = self.cmt_device_index_map
            self._generate_channels(advance=False)

        # 重置内部状态
        self.current_step = 0
        self.current_sinr_linear = None
        self.current_rates = np.zeros(self.num_users, dtype=np.float32)
        self.done = False
        self.position_history = []
        self.pl_history = []
        self._record_observation_history()

        obs = self._get_observation()
        info = {
            "step": 0,
            "ue_positions": self.scene.ue_positions.copy(),
        }
        return obs, info

    def _apply_speed_regime(self):
        """
        【速度换挡】按 current_step 周期把 mobility 基准速度整体乘以 speed_regimes 中的
        一个倍率(循环 cycle / 随机 random), 让用户位移在半速↔高速间跳变, 从而制造
        帧间 AOA 角漂移的强异质性, 使 beamwidth 自适应出现可乘之机。

        仅在训练/轨迹生成模式(非 external_trajectory)生效。返回当前生效倍率, 未启用返回 None。
        """
        if not self.speed_regime_enabled or self.external_trajectory is not None:
            return None
        mob = getattr(self.channel, "mobility", None)
        if mob is None or self._vel_base is None:
            return None

        period_idx = self.current_step // self.speed_switch_period
        if period_idx == self._last_regime_period_idx:
            return self._last_regime_mult

        if self.speed_regime_mode == "random":
            mult = float(self._regime_rng.choice(self.speed_regimes))
        else:
            mult = float(self.speed_regimes[period_idx % len(self.speed_regimes)])

        self._last_regime_period_idx = period_idx
        self._last_regime_mult = mult

        mob.velocities[:] = self._vel_base * mult
        return mult

    def baseline_step(self, bs_params):
        """
        【极简基线接口，仅用于评估MMSE/WMMSE/CMT等传统算法】
        """
        # print('bs_params:', bs_params)
        self.current_step += 1
        ##修改时序，使用下一时刻的信道信息计算当前性能
        done = False

        # ===== 信道推进：与 baseline_step 对齐，独立于 truncated =====
        # 物理信道的推进只受限于"是否还有下一帧"，
        # 绝不能被 RL 的截断标志 (truncated) 强行叫停！
        if self.external_trajectory is not None:
            should_advance = self.traj_ptr < self.traj_max_len - 1
        else:
            should_advance = True

        if should_advance:
            if self.phase_period_ms is not None:
                from phase_tracking import rotate_precoders

                rotate_precoders(self, self.phase_period_ms, bs_params)
            self._apply_speed_regime()
            self._generate_channels(advance=True, v_min=self.v_min, v_max=self.v_max)

        truncated = self.current_step >= self.max_steps
        obs = self._get_observation()

        # ===== 2. 计算各用户 SINR =====
        sinr_values = np.zeros(self.num_users)
        sinr_details = []
        for k in range(self.num_users):
            sinr_k, detail_k = self.channel.calculate_sinr(k, bs_params)
            sinr_values[k] = sinr_k
            sinr_details.append(detail_k)

        self.current_sinr_linear = sinr_values
        if self.paper_widths:
            obs = self._get_observation()

        # 只计算速率
        rates = np.zeros(self.num_users, dtype=np.float32)
        for k in range(self.num_users):
            rates[k] = (
                self.channel.bandwidth
                * self.channel.calculate_spectral_efficiency(sinr_values[k])
                / 1e9
            )
        self.current_rates = rates

        next_obs = self._get_observation()

        info = {
            "step": self.current_step,
            "sinr_linear": sinr_values.copy(),
            "sinr_db": np.array([d["sinr_db"] for d in sinr_details]),
            "rates": rates.copy(),
            "ue_positions": self.user_pos_all.copy(),
            "ap_ue_association": self.ap_ue_association.copy(),
            "associated_device_keys": [
                self.device_keys[i] for i in self.ap_ue_association
            ],
        }

        return next_obs, rates, sinr_values, done, truncated, info

    def step(self, action):
        """
        执行一步交互

        流程:
            1. 解析动作 → 预编码向量
            2. 基于当前 CSI + 预编码 → 计算各用户 SINR
            3. 计算各用户速率 + 系统和速率
            4. 计算奖励
            5. 推进到下一时隙 (速度更新 + 信道重生成)
            6. 返回 (obs, reward, done, truncated, info)

        参数:
            action (ndarray): 预编码向量 (维度 = action_dim)
        返回:
            obs (ndarray): 下一状态观测
            reward (float): 标量奖励
            done (bool): 是否终止
            truncated (bool): 是否截断
            info (dict): 详细信息
        """
        self.current_step += 1

        # ===== 1. 解析动作 → 预编码参数 =====
        device_params, bs_params = self._parse_action(action)
        # advantage 参照必须与 agent 在同一帧(t)设计，随后一起用 t+1 帧信道评价；
        # 否则参照会拿到更新一帧的 CSI，把边际增益信号系统性压低。
        ref_bs_params = (
            self._build_reference_bs_params()
            if self.reward_mode == "advantage"
            else None
        )
        # print('device_params:', {dk: {k: v for k, v in dv.items() if k in ('beamwidth_idx_u', 'beamwidth_idx_v')} for dk, dv in device_params.items()})
        # print('bs_params:', bs_params)
        ##修改时序，使用下一时刻的信道信息计算当前性能
        if self.external_trajectory is not None:
            should_advance = self.traj_ptr < self.traj_max_len - 1
        else:
            should_advance = True
        if should_advance:
            if self.phase_period_ms is not None:
                from phase_tracking import rotate_precoders

                rotate_precoders(self, self.phase_period_ms, bs_params, ref_bs_params)
            self._apply_speed_regime()
            self._generate_channels(advance=True)

        truncated = self.current_step >= self.max_steps
        done = False

        # 当前时隙的 reward/info 已经完成，再推进并生成下一状态。

        obs = self._get_observation()

        # ===== 2. 计算各用户 SINR =====
        sinr_values = np.zeros(self.num_users)
        sinr_details = []
        for k in range(self.num_users):
            sinr_k, detail_k = self.channel.calculate_sinr(k, bs_params)
            sinr_values[k] = sinr_k
            sinr_details.append(detail_k)

        self.current_sinr_linear = sinr_values
        if self.paper_widths:
            obs = self._get_observation()

        # ===== 3. 计算各用户速率 =====
        rates = np.zeros(self.num_users)
        for k in range(self.num_users):
            rates[k] = (
                self.channel.bandwidth
                * self.channel.calculate_spectral_efficiency(sinr_values[k])
                / 1e9
            )
        self.current_rates = rates
        sum_rate = np.sum(rates)

        # ===== 4. 计算奖励 =====
        # ===== 4. 计算奖励 =====
        reward, reward_info = self._compute_reward(
            sinr_values, rates, device_params, bs_params, ref_bs_params=ref_bs_params
        )

        # 终止条件

        info = {
            "step": self.current_step,
            "sinr_linear": sinr_values.copy(),
            "sinr_db": np.array([d["sinr_db"] for d in sinr_details]),
            "rates": rates.copy(),
            "sum_rate": sum_rate,
            "reward_detail": reward_info,
            "ue_positions": self.user_pos_all.copy(),
            "ap_ue_association": self.ap_ue_association.copy(),
            "associated_device_keys": [
                self.device_keys[i] for i in self.ap_ue_association
            ],
            "associated_device_pl_db": self.associated_device_pl_db.copy(),
            "device_params": {  # 实际使用的离散 CMT 参数
                dk: {
                    "beamwidth_idx_u": device_params[dk]["beamwidth_idx_u"],
                    "beamwidth_idx_v": device_params[dk]["beamwidth_idx_v"],
                    "beamwidth_u": self.beamwidth_values[
                        device_params[dk]["beamwidth_idx_u"]
                    ],
                    "beamwidth_v": self.beamwidth_values[
                        device_params[dk]["beamwidth_idx_v"]
                    ],
                    "truncation_rank": device_params[dk]["truncation_rank"],
                    "interference_topk": device_params[dk]["interference_topk"],
                    "actual_interf_count": bs_params[dk].get("actual_interf_count", 0),
                }
                for dk in device_params
            },
        }
        # print('pos',self.user_pos_all)

        return obs, reward, done, truncated, info

    # =================================================================
    #  辅助方法
    # =================================================================
    def _map_beamwidth_index(self, raw_idx):
        """将连续动作确定性映射到 beamwidth 候选索引。"""
        return self._continuous_to_index(raw_idx, len(self.beamwidth_values))

    def _map_truncation_rank(self, device_key, raw_rank):
        """连续值映射到设备特定的 rank 候选集合中。"""
        rank_candidates = self._get_device_rank_candidates(device_key)
        if len(rank_candidates) == 0:
            return 1

        # 【核心修复】：移除 np.tanh
        normalized = float(np.clip(0.5 * (float(raw_rank) + 1.0), 0.0, 1.0))

        max_index = len(rank_candidates) - 1
        idx = int(np.clip(np.round(normalized * max_index), 0, max_index))
        return int(rank_candidates[idx])

    def _map_interference_topk(self, raw_ratio, device_key=None):
        """连续值映射到允许为 0 的 topK 干扰用户数，受设备 RF 链数限制。"""
        normalized = float(np.clip(0.5 * (float(raw_ratio) + 1.0), 0.0, 1.0))
        max_interferers = max(1, self.num_users)
        if device_key is not None:
            n_rf = self.channel.get_rf_count(device_key)
            # 至少保留 1 个自由度给期望信号
            max_interferers = min(max_interferers, max(1, n_rf - 1))
        topk = int(np.clip(np.round(normalized * max_interferers), 0, max_interferers))
        return topk

    def _map_beam_index_x(self, device_key, raw_index):
        """将连续动作确定性映射到 CMT x_grid 波束索引。"""
        builder = self._get_dict_builder(device_key)
        return self._continuous_to_index(raw_index, len(builder.x_grid))

    def _map_beam_index_y(self, device_key, raw_index):
        """将连续动作确定性映射到 CMT y_grid 波束索引。"""
        builder = self._get_dict_builder(device_key)
        return self._continuous_to_index(raw_index, len(builder.y_grid))

    def _continuous_to_index(self, raw_value, size):
        """将连续动作 [-1, 1] 确定性线性映射到离散索引 [0, size-1]。

        不含任何随机性：探索由 Agent 层的 expl_noise 负责，
        环境量化必须确定性，否则评估不可复现且性能被稀释。
        """
        normalized = (float(raw_value) + 1.0) / 2.0  # [-1, 1] → [0, 1]
        index = int(np.floor(normalized * size))
        return int(np.clip(index, 0, size - 1))

    def _position_to_beam_indices(self, device_key, position):
        """将世界坐标转换为字典坐标后查找最近波束网格索引。"""
        bounds = self.scene.room_bounds
        local_x = float(position[0] - bounds["x"][0])
        local_y = float(position[1] - bounds["y"][0])
        builder = self._get_dict_builder(device_key)
        for axis, value, grid in (
            ("x", local_x, builder.x_grid),
            ("y", local_y, builder.y_grid),
        ):
            if value < grid[0] or value > grid[-1]:
                warning_key = (device_key, axis)
                if warning_key not in self._beam_grid_warnings:
                    warnings.warn(
                        f"设备 {device_key!r} 的用户 {axis} 坐标 {value:.3f} "
                        f"超出波束网格 [{grid[0]:.3f}, {grid[-1]:.3f}]，"
                        "将使用边界网格索引。",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._beam_grid_warnings.add(warning_key)

        local_x = float(np.clip(local_x, builder.x_grid[0], builder.x_grid[-1]))
        local_y = float(np.clip(local_y, builder.y_grid[0], builder.y_grid[-1]))
        x_idx = int(np.abs(builder.x_grid - local_x).argmin())
        y_idx = int(np.abs(builder.y_grid - local_y).argmin())
        return x_idx, y_idx

    def _get_cmt_device_index(self, device_key):
        return self.cmt_device_index_map[device_key]

    def _get_dict_builder(self, device_key):
        if device_key == "bs":
            return self.bs_dict_builder
        return self.ap_dict_builder

    def _lookup_analog_beam(self, device_key, x_idx, y_idx):
        builder = self._get_dict_builder(device_key)
        x_idx = int(np.clip(x_idx, 0, len(builder.x_grid) - 1))
        y_idx = int(np.clip(y_idx, 0, len(builder.y_grid) - 1))
        ap_id = self._get_ap_id(device_key)
        return builder.steering_dict[ap_id][x_idx, y_idx, :, 0].reshape(-1, 1)

    def get_action_dim(self):
        """返回动作空间维度"""
        return self.action_dim

    def get_state_dim(self):
        """返回状态空间维度"""
        return self.state_dim

    def get_num_aps(self):
        """返回 AP 数量"""
        return self.num_aps

    def get_num_users(self):
        """返回用户数量"""
        return self.num_users

    def get_M_total(self):
        """返回每个 AP 的天线数"""
        return self.M_total_ap

    def get_per_agent_obs_dims(self):
        """返回每个智能体的观测维度列表 (每个 AP 一个智能体, 共享全局观测)"""
        return self.state_dim

    def get_per_agent_act_dims(self):
        """返回每个智能体的动作维度列表 (每个 AP 控制自己的预编码)"""
        return self.action_dim

    def split_obs_for_agents(self, obs):
        """将全局观测拆分为各智能体的观测列表 (每个 AP 获取完整观测)"""
        return [obs.copy() for _ in range(self.num_aps)]

    def combine_actions(self, acts_all):
        """将各智能体的动作拼接为全局动作向量"""
        return np.concatenate(acts_all)

    def render_info(self, info):
        print(f"  Step {info['step']}:")
        print(f"  Sum‑Rate: {info['sum_rate']:.3f} bps/Hz")
        for k in range(self.num_users):
            r = info["rates"][k]
            s = info["sinr_db"][k]
            meet = "✓" if r >= self.R_min_per_user else "✗"
            print(f"    UE{k}: SINR={s:.1f}dB, Rate={r:.3f}bps/Hz {meet}")
        rd = info["reward_detail"]
        print(
            f"  Reward: α*R_sum={self.alpha * rd['R_sum']:.3f}, "
            f"Penalty={-self.beta * rd['penalty']:.3f}, "
            f"Bonus={rd['bonus']:.3f}, "
            f"C_total(相对复杂度)={rd['C_total']:.2f}"
        )


# =====================================================================
#  测试入口
# =====================================================================
