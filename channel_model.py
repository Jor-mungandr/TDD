import numpy as np


class UserMobility:
    """
    路径2版本：mobility内部直接维护当前绝对世界坐标 current_abs_pos
    移除 _position_offsets 累计偏移；内部完成弹性碰撞反弹
    所有运动模型速率约束物理幅值：0.1 ~ 0.4 m/s
    新增 local_roam：每个用户仅在自己初始位置半径0.5m范围内局部漫游
    新增 mixed：前半用户局部漫游，后半用户沿直线走到房间边界后原路返回
    新增 linear：每个用户随机方向匀速直线行走，遇墙弹性反弹，无z轴运动
    """

    def __init__(
        self,
        num_users,
        mobility_model="constant",
        seed=None,
        local_roam_radius=0.5,
        velocity_hold_steps=5,
    ):
        self.num_users = num_users
        self.mobility_model = mobility_model.lower()
        self.rng = np.random.RandomState(seed)
        self.local_roam_radius = local_roam_radius  # local_roam模式的活动半径
        self.velocity_hold_steps = max(1, int(velocity_hold_steps))
        self._steps_since_velocity_update = 0

        # 房间边界，后续由外部set_scenario_bounds填入
        self.x_min = None
        self.x_max = None
        self.y_min = None
        self.y_max = None
        self.z_min = None
        self.z_max = None

        self.current_abs_pos = np.zeros((num_users, 3))
        self.velocities = np.zeros((self.num_users, 3))

        # local_roam模式：保存每个用户的漫游中心点（本episode初始位置）
        self.roam_centers = np.zeros((num_users, 3))
        self.mixed_split = num_users // 2
        self.mixed_outbound_distance = 1.0  # 无房间边界时的回退距离
        self.mixed_targets = np.zeros((num_users, 3))
        self.mixed_outbound = np.ones(num_users, dtype=bool)

        self._init_velocities(v_min=0.1, v_max=0.4)

    def set_scenario_bounds(self, x_min, x_max, y_min, y_max, z_min, z_max):
        """设置房间外层大边界"""
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.z_min = z_min
        self.z_max = z_max

    def set_start_pos(self, start_positions):
        """
        ✅每一个新episode必须调用：传入本episode用户初始绝对世界坐标 (num_users,3)
        在 reset()之后调用
        local_roam模式下：将该初始位置记录为每个用户漫游中心点
        """
        self.current_abs_pos = np.asarray(start_positions, dtype=np.float64).copy()
        self._enforce_scene_bounds()
        self.roam_centers = self.current_abs_pos.copy()
        if self.mobility_model == "mixed":
            directions = self.rng.uniform(-1.0, 1.0, (self.num_users, 2))
            directions /= np.maximum(
                np.linalg.norm(directions, axis=1, keepdims=True), 1e-10
            )
            self.mixed_targets = self.current_abs_pos.copy()
            if self.x_min is not None:
                # 沿固定方向求射线与矩形房间边界的第一次交点。
                distances = np.full(self.num_users, np.inf)
                positive_x = directions[:, 0] > 1e-10
                negative_x = directions[:, 0] < -1e-10
                positive_y = directions[:, 1] > 1e-10
                negative_y = directions[:, 1] < -1e-10
                distances[positive_x] = np.minimum(
                    distances[positive_x],
                    (self.x_max - self.current_abs_pos[positive_x, 0])
                    / directions[positive_x, 0],
                )
                distances[negative_x] = np.minimum(
                    distances[negative_x],
                    (self.x_min - self.current_abs_pos[negative_x, 0])
                    / directions[negative_x, 0],
                )
                distances[positive_y] = np.minimum(
                    distances[positive_y],
                    (self.y_max - self.current_abs_pos[positive_y, 1])
                    / directions[positive_y, 1],
                )
                distances[negative_y] = np.minimum(
                    distances[negative_y],
                    (self.y_min - self.current_abs_pos[negative_y, 1])
                    / directions[negative_y, 1],
                )
                distances = np.maximum(distances - 1e-3, 0.0)
                self.mixed_targets[:, :2] += directions * distances[:, None]
            else:
                self.mixed_targets[:, :2] += directions * self.mixed_outbound_distance
            self.mixed_outbound[:] = True
            self.velocities[self.mixed_split :] = self._directions_to_velocity(
                self.current_abs_pos[self.mixed_split :],
                self.mixed_targets[self.mixed_split :],
                0.25,
            )

    def _clip_speed(self, v_arr, v_min, v_max):
        """工具函数：对速度向量做幅值钳位，保证速率 ∈ [v_min, v_max]"""
        sp = np.linalg.norm(v_arr, axis=1, keepdims=True)
        sp = np.maximum(sp, 1e-10)
        mask_low = sp < v_min
        mask_high = sp > v_max
        v_clipped = v_arr.copy()
        v_clipped = np.where(mask_low, v_clipped / sp * v_min, v_clipped)
        v_clipped = np.where(mask_high, v_clipped / sp * v_max, v_clipped)
        return v_clipped

    def _init_velocities(self, v_min=None, v_max=None):
        if v_min is None:
            v_min = 0.2
        if v_max is None:
            v_max = 0.6

        if self.mobility_model == "static":
            self.velocities = np.zeros((self.num_users, 3))

        elif self.mobility_model == "constant":
            speeds = self.rng.uniform(v_min, v_max, self.num_users)
            azimuths = self.rng.uniform(0, 2 * np.pi, self.num_users)
            elevations = self.rng.uniform(-0.05, 0.05, self.num_users)
            self.velocities[:, 0] = speeds * np.cos(elevations) * np.cos(azimuths)
            self.velocities[:, 1] = speeds * np.cos(elevations) * np.sin(azimuths)
            self.velocities[:, 2] = 0.01 * np.sin(elevations)
            self.velocities = self._clip_speed(self.velocities, v_min, v_max)

        elif self.mobility_model == "linear":
            speeds = self.rng.uniform(v_min, v_max, self.num_users)
            azimuths = self.rng.uniform(0, 2 * np.pi, self.num_users)
            self.velocities[:, 0] = speeds * np.cos(azimuths)
            self.velocities[:, 1] = speeds * np.sin(azimuths)
            self.velocities[:, 2] = 0.0
            self.velocities = self._clip_speed(self.velocities, v_min, v_max)

        elif self.mobility_model == "random_walk":
            tmp_vel = self.rng.uniform(-0.4, 0.4, (self.num_users, 3))
            tmp_vel[:, 2] *= 0.01
            self.velocities = self._clip_speed(tmp_vel, v_min, v_max)

        elif self.mobility_model in {"indoor_walk", "local_roam", "mixed"}:
            speeds = self.rng.uniform(v_min, v_max, self.num_users)
            azimuths = self.rng.uniform(0, 2 * np.pi, self.num_users)
            self.velocities[:, 0] = speeds * np.cos(azimuths)
            self.velocities[:, 1] = speeds * np.sin(azimuths)
            self.velocities[:, 2] = self.rng.normal(0, 0.002, self.num_users)
            self.velocities = self._clip_speed(self.velocities, v_min, v_max)

        else:
            raise ValueError(f"不支持的移动模型: {self.mobility_model}")

    def _directions_to_velocity(self, positions, targets, speed):
        direction = targets - positions
        direction[:, 2] = 0.0
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-10)
        return direction * speed

    def _enforce_scene_bounds(self):
        """硬性保证用户位置在场景边界内，并反射朝向墙外的速度分量。"""
        if self.x_min is None:
            return

        lower = np.array([self.x_min, self.y_min, self.z_min], dtype=np.float64)
        upper = np.array([self.x_max, self.y_max, self.z_max], dtype=np.float64)
        self.current_abs_pos = np.clip(self.current_abs_pos, lower, upper)

        at_lower = self.current_abs_pos <= lower + 1e-10
        at_upper = self.current_abs_pos >= upper - 1e-10
        outward_lower = at_lower & (self.velocities < 0.0)
        outward_upper = at_upper & (self.velocities > 0.0)
        self.velocities[outward_lower | outward_upper] *= -1.0

    def reset(self, seed=None, v_min=None, v_max=None):
        """
        重置速度；注意：**不设置初始位置！初始位置由外部调用 set_start_pos() 传入**
        每一个新episode调用顺序：
            mob.reset(v_min=0.2, v_max=0.6)
            mob.set_start_pos(episode_init_pos)
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.velocities = np.zeros((self.num_users, 3))
        self._steps_since_velocity_update = 0
        self._init_velocities(v_min=v_min, v_max=v_max)

    def _update_local_roam_velocity(self, mask, v_min, v_max):
        """仅在保持周期结束时改变局部漫游用户的方向。"""
        if self._steps_since_velocity_update < self.velocity_hold_steps:
            return
        angle_perturb = self.rng.normal(0, 0.05, self.num_users)
        current_speed = np.linalg.norm(self.velocities[:, :2], axis=1)
        current_angle = np.arctan2(self.velocities[:, 1], self.velocities[:, 0])
        new_angle = current_angle + angle_perturb
        self.velocities[mask, 0] = current_speed[mask] * np.cos(new_angle[mask])
        self.velocities[mask, 1] = current_speed[mask] * np.sin(new_angle[mask])
        self.velocities = self._clip_speed(self.velocities, v_min, v_max)
        self._steps_since_velocity_update = 0

    def _apply_local_roam_constraint(self, mask=None):
        """local_roam内层0.5m半径约束：越界则径向反弹速度"""
        delta_pos = self.current_abs_pos - self.roam_centers
        dist = np.linalg.norm(delta_pos, axis=1, keepdims=True)
        # 判断是否超出局部漫游半径
        out_mask = (dist > self.local_roam_radius).squeeze()
        if mask is not None:
            out_mask &= mask
        if np.any(out_mask):
            # 径向单位向量
            radial_dir = delta_pos[out_mask] / np.maximum(dist[out_mask], 1e-10)
            # 径向分量反向，切向分量保留（弹性反弹）
            v_out = self.velocities[out_mask]
            v_radial = np.sum(v_out * radial_dir, axis=-1, keepdims=True) * radial_dir
            v_tangent = v_out - v_radial
            v_out_new = -v_radial + v_tangent
            self.velocities[out_mask] = v_out_new
            # 把位置拉回边界上，防止飘出圈外
            self.current_abs_pos[out_mask] = (
                self.roam_centers[out_mask] + radial_dir * self.local_roam_radius
            )

    def _step_mixed(self, dt, v_min, v_max):
        local_mask = np.arange(self.num_users) < self.mixed_split
        if np.any(local_mask):
            self._update_local_roam_velocity(local_mask, v_min, v_max)
            self.current_abs_pos[local_mask] += self.velocities[local_mask] * dt
            self._apply_local_roam_constraint(local_mask)

        for user_idx in range(self.mixed_split, self.num_users):
            target = (
                self.mixed_targets[user_idx]
                if self.mixed_outbound[user_idx]
                else self.roam_centers[user_idx]
            )
            delta = target - self.current_abs_pos[user_idx]
            distance = np.linalg.norm(delta[:2])
            step_distance = np.linalg.norm(self.velocities[user_idx, :2]) * dt
            if distance <= max(step_distance, 1e-10):
                self.current_abs_pos[user_idx] = target
                self.mixed_outbound[user_idx] = not self.mixed_outbound[user_idx]
                target = (
                    self.mixed_targets[user_idx]
                    if self.mixed_outbound[user_idx]
                    else self.roam_centers[user_idx]
                )
            self.velocities[user_idx] = self._directions_to_velocity(
                self.current_abs_pos[user_idx : user_idx + 1],
                target[None, :],
                0.25,
            )[0]
            self.current_abs_pos[user_idx] += self.velocities[user_idx] * dt

        self._enforce_scene_bounds()
        self._steps_since_velocity_update += 1
        return self.velocities.copy(), self.current_abs_pos.copy()

    def step(self, dt=1, v_min=0.2, v_max=0.6):
        """
        返回：(velocities副本, 当前绝对坐标副本)
        内部完成：位移更新 + 弹性边界碰撞反弹
        local_roam：先执行运动，再做内层0.5m半径反弹；再做外层房间墙体反弹
        """
        if self.mobility_model == "mixed":
            return self._step_mixed(dt, v_min, v_max)

        if self.x_min is None or self.x_max is None:
            # --------无外层房间边界分支--------
            if self.mobility_model == "static":
                pass
            elif self.mobility_model in ("constant", "linear"):
                self.current_abs_pos += self.velocities * dt

            elif self.mobility_model == "random_walk":
                perturbation = self.rng.normal(0.0, 0.04, (self.num_users, 3))
                perturbation[:, 2] *= 0.01
                self.velocities += perturbation
                self.velocities = self._clip_speed(self.velocities, v_min, v_max)
                self.current_abs_pos += self.velocities * dt

            elif self.mobility_model == "indoor_walk":
                angle_perturb = self.rng.normal(0, 0.05, self.num_users)
                current_speed = np.linalg.norm(self.velocities[:, :2], axis=1)
                current_angle = np.arctan2(self.velocities[:, 1], self.velocities[:, 0])
                new_angle = current_angle + angle_perturb
                self.velocities[:, 0] = current_speed * np.cos(new_angle)
                self.velocities[:, 1] = current_speed * np.sin(new_angle)
                self.velocities = self._clip_speed(self.velocities, v_min, v_max)
                self.current_abs_pos += self.velocities * dt

            elif self.mobility_model == "local_roam":
                self._update_local_roam_velocity(
                    np.ones(self.num_users, dtype=bool), v_min, v_max
                )
                self.current_abs_pos += self.velocities * dt
                # 施加局部0.5m半径约束
                self._apply_local_roam_constraint()

            self._enforce_scene_bounds()
            self._steps_since_velocity_update += 1
            return self.velocities.copy(), self.current_abs_pos.copy()

        # --------有外层房间边界分支--------
        delta = self.velocities * dt
        pred_next_pos = self.current_abs_pos + delta

        # X/Y/Z外层墙体弹性反弹
        mask_x_low = pred_next_pos[:, 0] < self.x_min
        mask_x_high = pred_next_pos[:, 0] > self.x_max
        self.velocities[mask_x_low, 0] *= -1.0
        self.velocities[mask_x_high, 0] *= -1.0

        mask_y_low = pred_next_pos[:, 1] < self.y_min
        mask_y_high = pred_next_pos[:, 1] > self.y_max
        self.velocities[mask_y_low, 1] *= -1.0
        self.velocities[mask_y_high, 1] *= -1.0

        mask_z_low = pred_next_pos[:, 2] < self.z_min
        mask_z_high = pred_next_pos[:, 2] > self.z_max
        self.velocities[mask_z_low, 2] *= -1.0
        self.velocities[mask_z_high, 2] *= -1.0

        delta = self.velocities * dt
        self.current_abs_pos += delta

        # 运动模型每一步扰动
        if self.mobility_model == "random_walk":
            perturbation = self.rng.normal(0.0, 0.04, (self.num_users, 3))
            perturbation[:, 2] *= 0.01
            self.velocities += perturbation
            self.velocities = self._clip_speed(self.velocities, v_min, v_max)

        elif self.mobility_model == "indoor_walk":
            angle_perturb = self.rng.normal(0, 0.05, self.num_users)
            current_speed = np.linalg.norm(self.velocities[:, :2], axis=1)
            current_angle = np.arctan2(self.velocities[:, 1], self.velocities[:, 0])
            new_angle = current_angle + angle_perturb
            self.velocities[:, 0] = current_speed * np.cos(new_angle)
            self.velocities[:, 1] = current_speed * np.sin(new_angle)
            self.velocities = self._clip_speed(self.velocities, v_min, v_max)

        elif self.mobility_model == "local_roam":
            self._update_local_roam_velocity(
                np.ones(self.num_users, dtype=bool), v_min, v_max
            )
            # 内层0.5m局部圈约束
            self._apply_local_roam_constraint()

        self._enforce_scene_bounds()
        self._steps_since_velocity_update += 1
        return self.velocities.copy(), self.current_abs_pos.copy()

    def get_doppler_phases(
        self, user_idx, tx_coord, rx_coord_prev, rx_coord_curr, wavelength, dt
    ):
        """原有多普勒函数保留不动"""
        v = self.velocities[user_idx]
        direction = rx_coord_curr - tx_coord
        d = np.linalg.norm(direction)
        if d < 1e-10:
            return 1.0 + 0j
        e_r = direction / d
        f_d = np.dot(v, e_r) / wavelength
        doppler_phase = np.exp(-1j * 2 * np.pi * f_d * dt)
        return doppler_phase
