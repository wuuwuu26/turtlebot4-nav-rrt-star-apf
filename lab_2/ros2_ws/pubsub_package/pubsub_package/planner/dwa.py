# -*- coding: utf-8 -*-

"""
动态窗口法（Dynamic Window Approach, DWA）局部路径规划器

输入：
  pose        = (x, y, yaw)      当前位姿（本框架中目标已变换到 base_footprint，pose 恒为 0）
  velocity    = (v, w)           当前速度
  goal        = (gx, gy)         局部目标点（base_footprint 坐标系）
  points_cloud= [(x, y), ...]    激光障碍点（base_footprint 坐标系）

输出：
  (v, w)      本周期下发给底盘的速度指令

实现要点：
  1. 根据当前速度和加速度限制构造动态窗口（Dynamic Window）；
  2. 在窗口内采样 (v, w)，前向仿真 predict_time 秒得到预测轨迹；
  3. 用三个代价函数评价轨迹：
       - 方位角代价：轨迹末端朝向与"指向目标"的夹角；
       - 距离代价：轨迹上离障碍物的最小距离；
       - 速度代价：鼓励保持较高前进速度；
  4. 选择总代价最小的 (v, w)；没有可行解时输出 (0, 0) 停车。
"""

import math

import numpy as np


def normalize_angle(angle):
    """把角度归一化到 [-pi, pi]"""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class DWA:
    """
    动态窗口算法类，包含使用动态窗口算法完成局部运动规划所需要用到的函数
    """

    def __init__(self):
        """
        初始化一些全局参数（config() 会用实际机器人参数覆盖其中一部分）
        """
        # 速度 / 角速度限制
        self.max_speed = 0.5          # 最大线速度 m/s
        self.min_speed = 0.0          # 最小线速度（不后退）
        self.max_yawrate = 0.5        # 最大角速度 rad/s

        # 加速度限制（用于构造动态窗口）
        self.max_accel = 1.0          # 线加速度 m/s^2
        self.max_dyawrate = 2.0       # 角加速度 rad/s^2

        # 采样分辨率
        self.v_reso = 0.05
        self.yawrate_reso = 0.05

        # 前向仿真
        self.dt = 0.1
        self.predict_time = 1.5

        # 机器人半径与障碍物安全距离
        self.robot_radius = 0.2
        self.obstacle_margin = 0.05

        # 代价函数权重
        self.to_goal_cost_gain = 2.0
        self.speed_cost_gain = 1.0
        self.obstacle_cost_gain = 3.0

        # 目标判定距离
        self.goal_tolerance = 0.1

    def config(self, max_speed, max_yawrate, base):
        """
        用实际机器人参数配置规划器

        :param max_speed: 最大线速度
        :param max_yawrate: 最大角速度
        :param base: 机器人半径（框架里传入 robot_size）
        """
        self.max_speed = float(max_speed)
        self.max_yawrate = float(max_yawrate)
        self.robot_radius = float(base)

    # ------------------------------------------------------------------
    def _dynamic_window(self, v, w):
        """根据当前速度和加速度限制得到 (v_min, v_max, w_min, w_max)"""
        v_min = max(self.min_speed, v - self.max_accel * self.dt)
        v_max = min(self.max_speed, v + self.max_accel * self.dt)
        w_min = max(-self.max_yawrate, w - self.max_dyawrate * self.dt)
        w_max = min(self.max_yawrate, w + self.max_dyawrate * self.dt)
        if v_max < v_min:
            v_max = v_min
        if w_max < w_min:
            w_max = w_min
        return v_min, v_max, w_min, w_max

    def _predict(self, x, y, yaw, v, w):
        """按匀速圆周运动模型前向仿真一条轨迹"""
        traj = []
        t = 0.0
        while t <= self.predict_time + 1e-9:
            x += v * math.cos(yaw) * self.dt
            y += v * math.sin(yaw) * self.dt
            yaw += w * self.dt
            yaw = normalize_angle(yaw)
            traj.append((x, y))
            t += self.dt
        return np.asarray(traj, dtype=float), x, y, yaw

    @staticmethod
    def _min_obstacle_distance(traj, obstacles):
        """轨迹上所有点到障碍物点集的最近距离"""
        if obstacles.size == 0:
            return float("inf")
        diff = traj[:, None, :] - obstacles[None, :, :]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        return float(np.min(dist))

    def _ray_clearance(self, heading, obstacles, length=None):
        """
        从机器人当前位置沿 heading 方向"打一条射线"，
        返回这段射线上离障碍物的最小距离（越大越空旷）
        """
        if obstacles.size == 0:
            return float("inf")
        length = length if length is not None else max(1.0, 2.0 * self.max_speed * self.predict_time)
        steps = max(2, int(length / 0.1) + 1)
        t = np.linspace(0.0, length, steps)
        pts = np.column_stack((np.cos(heading) * t, np.sin(heading) * t))
        diff = pts[:, None, :] - obstacles[None, :, :]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        return float(np.min(dist))

    def _escape_yawrate(self, goal_angle, obstacles):
        """
        卡住时（没有安全的前进轨迹）的恢复行为：
        在 ±180° 内选一个"最空旷、又尽量朝向目标"的朝向，
        输出一个原地转向的角速度。
        """
        best_heading = 0.0
        best_score = -float("inf")
        for dtheta in np.arange(-math.pi, math.pi + 1e-9, math.pi / 12.0):
            dtheta = float(dtheta)
            if abs(dtheta) < math.pi / 12.0:
                continue  # 正前方已经被挡住，不用再试
            heading = dtheta  # 本函数在 base_footprint 下，当前朝向就是 0
            clearance = self._ray_clearance(heading, obstacles)
            # 越空旷越好；偏转越小越好；朝目标方向稍加权
            goal_diff = abs(normalize_angle(heading - goal_angle))
            score = clearance - 0.15 * abs(heading) - 0.2 * goal_diff
            if score > best_score:
                best_score = score
                best_heading = heading
        # 转到选定朝向（限幅到最大角速度）
        return max(-self.max_yawrate, min(self.max_yawrate, best_heading))

    # ------------------------------------------------------------------
    def planning(self, pose, velocity, goal, points_cloud):
        """
        计算一个控制周期的最优速度

        :param pose: (x, y, yaw)
        :param velocity: (v, w)
        :param goal: (gx, gy)，base_footprint 坐标系
        :param points_cloud: 障碍点列表，base_footprint 坐标系
        :return: (v, w)
        """
        x, y, yaw = [float(v) for v in pose]
        v0, w0 = [float(v) for v in velocity]
        gx, gy = float(goal[0]), float(goal[1])

        obstacles = np.asarray(points_cloud, dtype=float).reshape(-1, 2)
        if obstacles.size > 0:
            # 去掉框架里用作占位的 (100, 100) 之类远点
            keep = np.hypot(obstacles[:, 0], obstacles[:, 1]) < 50.0
            obstacles = obstacles[keep]
        else:
            obstacles = np.empty((0, 2), dtype=float)

        # 目标就在脚下：停车
        if math.hypot(gx - x, gy - y) < self.goal_tolerance:
            return 0.0, 0.0

        v_min, v_max, w_min, w_max = self._dynamic_window(v0, w0)

        safe_dist = self.robot_radius + self.obstacle_margin
        best_v, best_w = 0.0, 0.0
        best_cost = float("inf")

        for v in np.arange(v_min, v_max + 1e-9, self.v_reso):
            for w in np.arange(w_min, w_max + 1e-9, self.yawrate_reso):
                traj, ex, ey, eyaw = self._predict(x, y, yaw, v, w)

                # 碰撞检查：轨迹上任意一点离障碍物太近则丢弃
                min_dist = self._min_obstacle_distance(traj, obstacles)
                if min_dist <= safe_dist:
                    continue

                # 1) 方位角代价：末端朝向与目标方向的夹角
                target_angle = math.atan2(gy - ey, gx - ex)
                angle_cost = abs(normalize_angle(target_angle - eyaw))

                # 2) 速度代价：越接近最大速度越好
                speed_cost = (self.max_speed - v) / max(self.max_speed, 1e-6)

                # 3) 障碍物代价：离障碍越近代价越大
                if math.isfinite(min_dist):
                    obstacle_cost = self.robot_radius / min_dist
                else:
                    obstacle_cost = 0.0

                cost = (self.to_goal_cost_gain * angle_cost
                        + self.speed_cost_gain * speed_cost
                        + self.obstacle_cost_gain * obstacle_cost)

                if cost < best_cost:
                    best_cost = cost
                    best_v, best_w = float(v), float(w)

        # 所有前进轨迹都不可行（前方被挡）：原地转向更空旷的方向，避免"停死"
        if not math.isfinite(best_cost) or best_v < 1e-3:
            goal_angle = math.atan2(gy - y, gx - x)
            w_escape = self._escape_yawrate(goal_angle, obstacles)
            if abs(w_escape) > 1e-3:
                return 0.0, float(w_escape)
            return 0.0, 0.0
        return best_v, best_w
