# -*- coding: utf-8 -*-
"""
最基础的人工势场法（Artificial Potential Field, APF）局部规划器

只保留经典的两项：

    F = F_att + F_rep

- 引力：F_att = k_att * min(d_goal, att_switch) * u_goal
- 斥力：F_rep = Σ k_rep * (1/d_s - 1/d0) / d_s² * (-u_obs)
        其中 d_s = max(d - robot_radius, d_min)，d0 = influence_radius

约定
----
- 目标点、激光点都在 base_footprint 坐标系（机器人正前方 +x，左侧 +y）；
- 机器人当前位姿视为 (0, 0, 0)；
- 输出为差速底盘速度 (v, w)。

针对 TurtleBot4 的两个特殊处理：
1. 动态障碍（激光有、地图没有）的斥力方向默认逆时针旋转 90°；
2. 有斥力时按障碍表面距离减速，并保持一个最小前进速度，不做原地转向；
3. 近距离且合力几乎指向车尾时，先沿车头反方向后退约 0.1 m，再继续避障。
"""

import math

import numpy as np


def normalize_angle(angle):
    """把角度归一化到 [-pi, pi]。"""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _norm(v):
    return float(math.hypot(float(v[0]), float(v[1])))


class APF:
    """最基础的人工势场法（不依赖 ROS，方便离线测试）。"""

    def __init__(self):
        # ---------------- 引力 ----------------
        self.k_att = 2.0          # 引力系数：调高，避免斥力主导合力方向
        self.att_switch = 1.5     # 距离大于该值后引力不再增大

        # ---------------- 斥力 ----------------
        self.k_rep = 0.005        # 斥力系数：调小以增加柔顺性
        self.influence_radius = 0.20   # 相对机器人表面的斥力影响范围
        self.robot_radius = 0.24       # 机器人半径（节点会覆盖为 0.22）
        self.d_min = 0.05              # 表面距离下限，防止 1/d 发散
        self.rep_max = 4.0             # 单点斥力上限（数值保护）
        self.rep_total_max = 3.0       # 总斥力上限（数值保护）

        # 动态障碍斥力方向校正：正值逆时针旋转
        self.rep_rotate_deg = 90.0

        # 绕行切向速度：有斥力时在速度方向上叠加的切向分量系数
        self.k_tan_vel = 0.80

        # ---------------- 运动学限制 ----------------
        self.max_speed = 0.30          # m/s
        self.max_yawrate = 0.8         # rad/s
        self.k_psi = 2.2               # 航向误差 -> 角速度
        self.psi_filter_alpha = 0.50   # 航向低通，减小轨迹左右折
        self.goal_tolerance = 0.20     # 到点判定
        self.avoid_speed = 0.08        # 有斥力时的最小前进速度 m/s
        self.obstacle_speed = 0.15     # 有斥力时的最高线速度 m/s（遇到障碍减速）
        self.accel = 0.8               # m/s^2
        self.alpha = 2.5               # rad/s^2，正常跟踪时的角加速度
        self.alpha_avoid = 1.8         # rad/s^2，受斥力/合力避障时的角加速度
        self.sensor_range = 2.5        # 只用该距离内的激光点

        # 近距离、合力方向与车头夹角过大时，先短暂后退再转向
        self.backoff_trigger_angle = 150.0  # deg，合力与车头夹角阈值
        self.backoff_trigger_dist = 0.10    # m，障碍表面距离阈值
        self.backoff_distance = 0.10        # m，后退距离
        self.backoff_speed = 0.08           # m/s，后退速度
        self.backoff_cooldown = 1.0         # s，两次后退之间的冷却

        self.reset()

    # ------------------------------------------------------------------
    # 外部接口
    # ------------------------------------------------------------------
    def config(self, **kwargs):
        """运行时更新参数（由 ROS 节点读取 ros2 param 后调用）。"""
        for key, value in kwargs.items():
            if hasattr(self, key) and value is not None:
                setattr(self, key, type(getattr(self, key))(value))

    def reset(self):
        """新目标/新路径时清空内部速度状态。"""
        self.v = 0.0
        self.w = 0.0
        self.tan_sign = 0
        self.psi_filt = None
        self.last_F = np.zeros(2)
        self.last_Fa = np.zeros(2)
        self.last_Fr = np.zeros(2)
        self.last_Ft = np.zeros(2)
        self.last_Fr_raw = np.zeros(2)
        self.backoff_remaining = 0.0
        self.backoff_cooldown_left = 0.0
        self.backoff_active = False

    def plan(self, goal, points, dt=0.1, progress=None):
        """
        计算一个控制周期的速度。

        参数
        ----
        goal     : (gx, gy)        前视点，base_footprint 坐标系
        points   : [(x, y), ...]   激光动态障碍点，base_footprint 坐标系
        dt       : float           控制周期
        progress : float | None    兼容全局路径跟踪接口，基础 APF 不使用

        返回
        ----
        (v, w, debug)
        """
        goal = np.asarray(goal, dtype=float).reshape(2)
        pts = self._prepare(points)
        dg = _norm(goal)

        if not np.isfinite(dg) or dg < 1e-9:
            self.v = self.w = 0.0
            return 0.0, 0.0, self._debug(goal, pts, dg, np.zeros(2),
                                         np.zeros(2), np.zeros(2))

        if dg <= self.goal_tolerance:
            self.v = self.w = 0.0
            dbg = self._debug(goal, pts, dg, np.zeros(2),
                              np.zeros(2), np.zeros(2))
            dbg['arrived'] = True
            return 0.0, 0.0, dbg

        Fa, Fr, info = self._forces(goal, pts)
        F = Fa + Fr

        rep_active = _norm(Fr) > 1e-6
        if not rep_active:
            self.tan_sign = 0
        v, w = self._control(F, dg, pts, dt, rep_active)

        self.last_F = np.asarray(F, dtype=float).copy()
        self.last_Fa = np.asarray(Fa, dtype=float).copy()
        self.last_Fr = np.asarray(Fr, dtype=float).copy()
        self.last_Ft = np.zeros(2)

        dbg = self._debug(goal, pts, dg, F, Fa, Fr)
        dbg['v'] = float(v)
        dbg['w'] = float(w)
        return v, w, dbg

    # ------------------------------------------------------------------
    # 激光预处理
    # ------------------------------------------------------------------
    def _prepare(self, points):
        if points is None:
            return np.zeros((0, 2))
        p = np.asarray(points, dtype=float)
        if p.size == 0:
            return np.zeros((0, 2))
        p = p.reshape(-1, 2)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) == 0:
            return p

        d = np.hypot(p[:, 0], p[:, 1])
        p = p[(d > 1e-3) & (d < self.sensor_range)]
        if len(p) == 0:
            return p

        # 每 15° 一个扇区，只保留最近点，避免稠密激光点放大斥力
        ang = np.arctan2(p[:, 1], p[:, 0])
        n_bins = 24
        bins = np.floor((ang + math.pi) / (2.0 * math.pi / n_bins)).astype(int)
        bins = np.clip(bins, 0, n_bins - 1)
        d = np.hypot(p[:, 0], p[:, 1])
        keep = []
        for b in range(n_bins):
            idx = np.nonzero(bins == b)[0]
            if idx.size:
                keep.append(int(idx[np.argmin(d[idx])]))
        return p[keep]

    # ------------------------------------------------------------------
    # 引力 + 斥力
    # ------------------------------------------------------------------
    def _forces(self, goal, pts):
        dg = _norm(goal)
        ua = goal / dg
        a_mag = self.k_att * min(dg, self.att_switch)
        Fa = ua * a_mag

        Fr = np.zeros(2)
        min_d = float('inf')
        near = None

        if len(pts) > 0:
            d = np.hypot(pts[:, 0], pts[:, 1])
            min_d = float(d.min())
            near = pts[int(np.argmin(d))]

            # 表面距离
            d_surf = np.maximum(d - self.robot_radius, self.d_min)
            # 360° 有效斥力：所有方向进入影响范围的动态障碍都产生斥力
            mask = d_surf < self.influence_radius
            if mask.any():
                p = pts[mask]
                dm = d[mask]
                de = d_surf[mask]
                near = p[int(np.argmin(dm))]

                mag = (self.k_rep *
                       (1.0 / de - 1.0 / self.influence_radius) / (de * de))
                mag = np.minimum(mag, self.rep_max)
                Fr = (-p / dm[:, None] * mag[:, None]).sum(axis=0)

                frn = _norm(Fr)
                if frn > self.rep_total_max:
                    Fr *= self.rep_total_max / frn

                # 保存原始斥力，供 RViz 对比
                self.last_Fr_raw = Fr.copy()

                # 动态障碍斥力方向逆时针旋转（默认 90°）
                if abs(self.rep_rotate_deg) > 1e-9:
                    th = math.radians(self.rep_rotate_deg)
                    c, s = math.cos(th), math.sin(th)
                    Fr = np.array([c * Fr[0] - s * Fr[1],
                                   s * Fr[0] + c * Fr[1]])
            else:
                self.last_Fr_raw = np.zeros(2)
        else:
            self.last_Fr_raw = np.zeros(2)

        return Fa, Fr, {'dg': dg, 'min_d': min_d, 'near': near}

    # ------------------------------------------------------------------
    # 合力 -> 速度
    # ------------------------------------------------------------------
    def _control(self, F, dg, pts, dt, rep_active):
        F = np.asarray(F, dtype=float).copy()
        F_force = F.copy()

        # 冷却计时：两次后退之间至少间隔 backoff_cooldown
        if self.backoff_cooldown_left > 0.0:
            self.backoff_cooldown_left = max(
                0.0, self.backoff_cooldown_left - dt)

        # 已经在后退：继续沿车头反方向退完剩余距离
        if self.backoff_remaining > 0.0:
            return self._backoff_step(dt)

        # 很近且合力几乎指向车尾时，直接转向容易蹭到障碍；
        # 先后退约 0.1 m 拉开空间，再恢复正常 APF。
        if (self.backoff_cooldown_left <= 0.0 and rep_active and
                self._should_backoff(F_force, pts)):
            self.backoff_remaining = max(0.0, self.backoff_distance)
            self.backoff_active = True
            self.psi_filt = 0.0
            return self._backoff_step(dt)

        # 有斥力时叠加切向速度分量：差速底盘不能横移，
        # 所以把切向分量并入“期望速度方向”，再用前进速度沿该方向绕行。
        if rep_active:
            raw = np.asarray(getattr(self, 'last_Fr_raw', np.zeros(2)),
                             dtype=float)
            rn = _norm(raw)
            if rn > 1e-9:
                u_obs = -raw / rn       # 机器人 -> 障碍
                goal_dir = F / max(_norm(F), 1e-9)
                cross = u_obs[0] * goal_dir[1] - u_obs[1] * goal_dir[0]
                if self.tan_sign == 0:
                    self.tan_sign = 1 if cross >= 0.0 else -1
                tangent = float(self.tan_sign) * np.array(
                    [-u_obs[1], u_obs[0]])
                F = F + self.k_tan_vel * max(_norm(F), 1e-6) * tangent

        # 不做倒车：合力朝后时只保留横向分量
        if F[0] < 0.0 and dg > 0.35:
            F[0] = 0.0
        if _norm(F) < 1e-9:
            F = np.array([1.0, 0.0])

        psi = math.atan2(F[1], F[0])
        psi = normalize_angle(psi)

        # 航向低通：合力方向变化时不立刻大角度转向，而是平滑跟随
        if self.psi_filt is None:
            self.psi_filt = psi
        else:
            dpsi = normalize_angle(psi - self.psi_filt)
            self.psi_filt = normalize_angle(
                self.psi_filt + self.psi_filter_alpha * dpsi)
        psi = self.psi_filt

        # 不原地转向：航向误差大时仍继续前进
        v_t = self.max_speed * max(0.20, math.cos(psi))
        if dg < 0.60:
            v_t *= max(0.25, dg / 0.60)
        if rep_active:
            # 遇到障碍时减速：表面距离接近影响边界时最高 obstacle_speed，
            # 越贴近障碍越慢，最低保持 avoid_speed，避免停车/原地转。
            v_cap = self.obstacle_speed
            if len(pts) > 0:
                d_surf = float(np.hypot(pts[:, 0], pts[:, 1]).min()
                               - self.robot_radius)
                d_surf = max(0.0, d_surf)
                ratio = min(1.0, d_surf / max(self.influence_radius, 1e-6))
                v_cap = (self.avoid_speed +
                         (self.obstacle_speed - self.avoid_speed) * ratio)
            v_t = min(v_t, v_cap)
            v_t = max(v_t, self.avoid_speed)

        w_t = self.k_psi * psi

        w_t = max(-self.max_yawrate, min(self.max_yawrate, w_t))
        v_t = max(0.0, min(self.max_speed, v_t))

        # 加速度限幅；避障受合力影响时用更小的角加速度，转向更柔和
        alpha = self.alpha_avoid if rep_active else self.alpha
        if v_t > self.v:
            self.v = min(v_t, self.v + self.accel * dt)
        else:
            self.v = max(v_t, self.v - self.accel * dt)
        if w_t > self.w:
            self.w = min(w_t, self.w + alpha * dt)
        else:
            self.w = max(w_t, self.w - alpha * dt)

        return self.v, self.w

    def _should_backoff(self, F, pts):
        """判断是否需要先短暂后退：近障碍 + 合力几乎朝车尾 + 后方可退。"""
        if pts is None or len(pts) == 0:
            return False
        d = np.hypot(pts[:, 0], pts[:, 1])
        surf = d - self.robot_radius
        close = surf <= self.backoff_trigger_dist
        if not close.any():
            return False

        psi = math.atan2(float(F[1]), float(F[0]))
        if abs(psi) < math.radians(self.backoff_trigger_angle):
            return False

        # 至少有一个近距离障碍在车头前方，后退才是远离它。
        # 障碍只在车后时后退会更危险，不触发。
        front = close & (pts[:, 0] > 0.03)
        if not front.any():
            return False

        # 后方（约 50° 锥角内）也要有足够空间，避免倒车撞到别的东西。
        rear = (pts[:, 0] < -0.02) & (
            d < self.robot_radius + self.backoff_distance + 0.05)
        if rear.any():
            rear_ang = np.abs(np.arctan2(pts[rear, 1], -pts[rear, 0]))
            if (rear_ang < math.radians(50.0)).any():
                return False
        return True

    def _backoff_step(self, dt):
        """执行后退：目标速度为负，航向保持直行。"""
        target_v = -abs(self.backoff_speed)
        target_w = 0.0
        alpha = self.alpha_avoid

        if target_v > self.v:
            self.v = min(target_v, self.v + self.accel * dt)
        else:
            self.v = max(target_v, self.v - self.accel * dt)
        if target_w > self.w:
            self.w = min(target_w, self.w + alpha * dt)
        else:
            self.w = max(target_w, self.w - alpha * dt)

        # 只累计真正向后的位移，避免把刹车阶段算进 0.1 m
        if self.v < 0.0:
            self.backoff_remaining = max(
                0.0, self.backoff_remaining - abs(self.v) * dt)

        if self.backoff_remaining <= 1e-6:
            self.backoff_remaining = 0.0
            self.backoff_active = False
            self.backoff_cooldown_left = self.backoff_cooldown
            self.psi_filt = 0.0
        return self.v, self.w

    def _front_clear(self, pts):
        if len(pts) == 0:
            return self.sensor_range
        m = (pts[:, 0] > 0.0) & (np.abs(pts[:, 1]) < 0.45)
        if not m.any():
            return self.sensor_range
        return float(np.hypot(pts[m, 0], pts[m, 1]).min())

    # ------------------------------------------------------------------
    # 调试信息
    # ------------------------------------------------------------------
    def _debug(self, goal, pts, dg, F, Fa, Fr):
        min_d = float('inf')
        if len(pts) > 0:
            min_d = float(np.hypot(pts[:, 0], pts[:, 1]).min())
        return {
            'mode': 'apf',
            'dg': float(dg),
            'min_d': min_d,
            'side': 0,
            'gap': False,
            'gap_ang': 0.0,
            'v': float(self.v),
            'w': float(self.w),
            'backoff': bool(self.backoff_active),
            'backoff_remaining': float(self.backoff_remaining),
            'F': np.asarray(F, dtype=float).copy(),
            'Fa': np.asarray(Fa, dtype=float).copy(),
            'Fr': np.asarray(Fr, dtype=float).copy(),
            'Ft': np.zeros(2),
            'Fr_raw': getattr(self, 'last_Fr_raw', np.zeros(2)).copy(),
        }
