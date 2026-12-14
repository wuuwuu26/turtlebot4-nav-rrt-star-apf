#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验 3：全局 RRT* 路径 + 局部人工势场法（APF）避障

与实验 2 的框架一致：
  - global_pub（实验 2 的 RRT*）发布 /course_agv/global_path；
  - local_pub 沿全局路径取前视点作为 APF 的局部目标；
  - 激光障碍点产生斥力，目标点产生引力，合力方向决定速度；
  - 中途人为加入障碍物时，APF 的斥力/切向力会绕开，再回到全局路径。

APF 的“引力目标”是全局路径上的前视点，因此全局路径仍然决定大方向；
局部避障只负责在当前激光视野内绕开障碍。
"""

import math
import time
from threading import Lock, Thread

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy, ReliabilityPolicy,
                       qos_profile_sensor_data)
from tf2_ros import TransformListener, Buffer, TransformException
from tf2_geometry_msgs import PoseStamped
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import binary_dilation

from nav_msgs.msg import Path, OccupancyGrid
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from std_srvs.srv import Empty
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray

from pubsub_package.planner.apf import APF


class LocalPlanner(Node):
    def __init__(self, real):
        super().__init__('local_planner')
        self.real = real

        # 可在线调整的参数
        self.declare_parameter('max_speed', 0.30)
        self.declare_parameter('max_yawrate', 0.8)
        self.declare_parameter('lookahead', 0.40)
        self.declare_parameter('laser_range', 1.80)
        self.declare_parameter('robot_radius', 0.22)
        self.declare_parameter('influence_radius', 0.20)
        self.declare_parameter('k_att', 2.0)
        self.declare_parameter('k_rep', 0.005)
        self.declare_parameter('k_tan_vel', 0.80)
        self.declare_parameter('obstacle_speed', 0.15)
        self.declare_parameter('alpha_avoid', 1.80)
        self.declare_parameter('backoff_distance', 0.10)
        self.declare_parameter('backoff_speed', 0.08)
        self.declare_parameter('backoff_trigger_angle', 150.0)
        self.declare_parameter('backoff_trigger_dist', 0.10)
        self.declare_parameter('backoff_cooldown', 1.00)
        self.declare_parameter('psi_filter_alpha', 0.50)
        self.declare_parameter('rep_rotate_deg', 90.0)
        self.declare_parameter('loc_cov_limit', 0.80)
        self.declare_parameter('require_initial_pose', True)

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vw = 0.0

        self.path = Path()
        self.arrive = 0.20
        self.lookahead = 0.40
        self.threshold = 1.80
        self.robot_size = 0.22
        self.V_X = 0.30
        self.V_W = 0.80

        self.ob = [(100.0, 100.0)]      # 激光障碍点（base_footprint）
        self.plan_ob = np.array(self.ob)
        self.goal_dis = float('inf')    # 到全局路径终点的距离

        # 定位质量：AMCL 的 x/y 协方差之和，过大时停车，避免在错误位姿下避障
        self.loc_cov_limit = 0.80
        self.amcl_cov = 0.0

        # 静态地图：用于把“地图里已经存在的障碍”从 APF 斥力中剔除；
        # 这些障碍由全局 RRT* 负责，不需要局部再避一次。
        self.map_info = None
        self.map_data = None
        self.static_mask = None

        self.apf = APF()
        self._sync_params()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.path_sub = self.create_subscription(
            Path, '/course_agv/global_path', self.path_callback, 1)
        self.goal_watch_sub = self.create_subscription(
            PoseStamped, '/course_agv/goal', self.goal_watch_callback, 1)
        map_qos = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, map_qos)
        self.initialpose_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/initialpose', self.initialpose_callback, 10)
        self.amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.amcl_callback, 10)
        self.stop_srv = self.create_service(
            Empty, '/course_agv/stop', self.stop_callback)
        self.midpose_pub = self.create_publisher(PoseStamped, '/course_agv/mid_goal', 1)

        if self.real:
            self.laser_sub = self.create_subscription(
                LaserScan, '/scan', self.laser_callback, qos_profile_sensor_data)
            self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        else:
            self.laser_sub = self.create_subscription(
                LaserScan, '/course_agv/laser/scan', self.laser_callback,
                qos_profile_sensor_data)
            self.vel_pub = self.create_publisher(Twist, '/course_agv/velocity', 1)

        self.planning_thread = None
        self.lock = Lock()
        self.laser_lock = Lock()

        # 安全：没有收到 /initialpose 时不接受全局路径，防止未定位就导航
        self.require_initial_pose = bool(
            self.get_parameter('require_initial_pose').value)
        self.localized = not self.require_initial_pose
        self.cancel_requested = False
        # 全局持续重规划会不断发路径；只有用户点了新目标才重新接受路径，
        # 这样初始位姿/stop 取消后不会被旧目标的路径重新拉起。
        self.accept_paths = False

        self.traj_pub = self.create_publisher(Path, '/course_agv/trajectory', 1)
        self.force_pub = self.create_publisher(MarkerArray, '/course_agv/apf_force', 1)
        self.traj = Path()
        self.traj.header.frame_id = 'map'

        # 到点后触发重定位
        self.nomotion_client = self.create_client(Empty, '/request_nomotion_update')
        self.reloc_client = self.create_client(Empty, '/course_agv/relocalize')

        self.get_logger().info('APF local planner ready (global path + local APF)')

    # ------------------------------------------------------------------
    # 参数
    # ------------------------------------------------------------------
    def _sync_params(self):
        gp = self.get_parameter
        self.V_X = float(gp('max_speed').value)
        self.V_W = float(gp('max_yawrate').value)
        self.lookahead = float(gp('lookahead').value)
        self.threshold = float(gp('laser_range').value)
        self.robot_size = float(gp('robot_radius').value)
        self.loc_cov_limit = float(gp('loc_cov_limit').value)
        self.apf.config(
            max_speed=self.V_X,
            max_yawrate=self.V_W,
            robot_radius=self.robot_size,
            influence_radius=float(gp('influence_radius').value),
            k_att=float(gp('k_att').value),
            k_rep=float(gp('k_rep').value),
            k_tan_vel=float(gp('k_tan_vel').value),
            obstacle_speed=float(gp('obstacle_speed').value),
            alpha_avoid=float(gp('alpha_avoid').value),
            backoff_distance=float(gp('backoff_distance').value),
            backoff_speed=float(gp('backoff_speed').value),
            backoff_trigger_angle=float(gp('backoff_trigger_angle').value),
            backoff_trigger_dist=float(gp('backoff_trigger_dist').value),
            backoff_cooldown=float(gp('backoff_cooldown').value),
            psi_filter_alpha=float(gp('psi_filter_alpha').value),
            rep_rotate_deg=float(gp('rep_rotate_deg').value),
            sensor_range=max(2.0, self.threshold + 0.5),
            goal_tolerance=0.05,
        )

    # ------------------------------------------------------------------
    # 路径 / 激光回调
    # ------------------------------------------------------------------
    def goal_watch_callback(self, msg):
        self.accept_paths = True

    def path_callback(self, msg):
        start = False
        running = self.planning_thread is not None
        self.lock.acquire()
        try:
            if not self.localized:
                # 安全保护：没有初始位姿时，AMCL 可能仍给出 map->base 的默认位姿，
                # 此时直接导航会朝错误方向运动。忽略路径，等用户重新点目标。
                self.path = Path()
                self.goal_dis = float('inf')
                self.publish_velocity(zero=True)
                self.get_logger().warn(
                    '尚未收到 /initialpose，忽略本次全局路径；'
                    '请先用 2D Pose Estimate 定位后重新点目标',
                    throttle_duration_sec=2.0)
            elif not self.accept_paths:
                # 已经通过 initialpose/stop 取消；全局可能还在重规划旧目标，
                # 这些旧路径必须忽略，直到用户点新目标。
                self.path = Path()
                self.goal_dis = float('inf')
                self.publish_velocity(zero=True)
                self.get_logger().warn(
                    '当前导航已取消，忽略旧目标路径；请重新点目标',
                    throttle_duration_sec=2.0)
            else:
                self.path = msg
                self.cancel_requested = False
                if not running:
                    # 新的一次导航：清空轨迹/APF 状态并启动跟踪线程
                    self.apf.reset()
                    self.goal_dis = float('inf')
                    self.update_global_pose(init=True)
                    self._clear_markers()
                    start = True
                else:
                    # 全局持续重规划：保留 APF/轨迹状态，只换路径，
                    # 下一周期重新找最近路径点和前视点。
                    self.goal_index = 1
        finally:
            self.lock.release()

        if start:
            self.planning_thread = Thread(target=self.plan_thread_func)
            self.planning_thread.start()

    def map_callback(self, msg):
        w, h = msg.info.width, msg.info.height
        data = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
        # 占据 + 未知都当作“静态/已知障碍”，全局规划已经处理
        static = (data >= 50) | (data < 0)
        # 膨胀 2 格（0.10 m），容忍定位/地图匹配误差
        self.static_mask = binary_dilation(static, iterations=2)
        self.map_data = data
        self.map_info = msg.info
        self.get_logger().info(
            f'收到地图 {w}x{h}，静态障碍已从局部 APF 斥力中剔除')

    def amcl_callback(self, msg):
        c = msg.pose.covariance
        self.amcl_cov = float(c[0] + c[7])

    def initialpose_callback(self, msg):
        # 重新给初始位姿时，当前导航立即作废：
        # 停车、清空路径，等用户重新点目标后再重新规划。
        self.localized = True
        self.accept_paths = False
        self.cancel_requested = True
        self.publish_velocity(zero=True)
        self.get_logger().warn(
            '收到新的初始位姿：停止当前导航并清空路径，请重新点目标')

        if self.planning_thread is None:
            self.lock.acquire()
            try:
                self.path = Path()
                self.goal_dis = float('inf')
                self.cancel_requested = False
            finally:
                self.lock.release()

    def stop_callback(self, req, resp):
        self.cancel_requested = True
        self.accept_paths = False
        self.publish_velocity(zero=True)
        self.get_logger().warn('收到 /course_agv/stop，停止导航')

        # 如果当前没有规划线程，直接清空路径
        if self.planning_thread is None:
            self.lock.acquire()
            try:
                self.path = Path()
                self.goal_dis = float('inf')
                self.cancel_requested = False
            finally:
                self.lock.release()
        return resp

    def laser_callback(self, msg):
        self.laser_lock.acquire()
        try:
            self.ob = [(100.0, 100.0)]
            angle_min = msg.angle_min
            angle_increment = msg.angle_increment
            # 必须过滤 range_min 以下的无效回波（TurtleBot4 的 RPLIDAR
            # 会给出 0.12 m 左右的自遮挡/无效点，若当成障碍会让 APF 原地打转）
            rmin = max(float(msg.range_min), 0.05)
            for i, r in enumerate(msg.ranges):
                if math.isfinite(r) and rmin < r < self.threshold:
                    a = angle_min + angle_increment * i
                    self.ob.append((math.cos(a) * r, math.sin(a) * r))
        finally:
            self.laser_lock.release()

    def update_obstacle(self):
        self.laser_lock.acquire()
        try:
            self.plan_ob = np.array(self.ob)
        finally:
            self.laser_lock.release()

    def _dynamic_points(self, pts):
        """剔除落在静态地图障碍上的激光点，只留下新出现的障碍。"""
        p = np.asarray(pts, dtype=float)
        if p.size == 0 or self.static_mask is None or self.map_info is None:
            return p
        p = p.reshape(-1, 2)
        d = np.hypot(p[:, 0], p[:, 1])
        keep_range = d < 10.0

        c, s = math.cos(self.yaw), math.sin(self.yaw)
        mx = self.x + c * p[:, 0] - s * p[:, 1]
        my = self.y + s * p[:, 0] + c * p[:, 1]

        info = self.map_info
        res = info.resolution
        ox = info.origin.position.x
        oy = info.origin.position.y
        cols = np.floor((mx - ox) / res).astype(np.int32)
        rows = np.floor((my - oy) / res).astype(np.int32)
        inb = ((cols >= 0) & (cols < info.width) &
               (rows >= 0) & (rows < info.height))

        dynamic = np.zeros(len(p), dtype=bool)
        if inb.any():
            dynamic[inb] = ~self.static_mask[rows[inb], cols[inb]]
        return p[dynamic & keep_range]

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def plan_thread_func(self):
        self.get_logger().info('Running planning thread!')
        while True:
            cancelled = False
            self.lock.acquire()
            try:
                if self.cancel_requested:
                    self.publish_velocity(zero=True)
                    self.path = Path()
                    self.goal_dis = float('inf')
                    self.cancel_requested = False
                    cancelled = True
                else:
                    self._sync_params()
                    self.plan_once()
            except Exception as e:
                self.get_logger().error(f'plan_once error: {e}')
            finally:
                self.lock.release()

            if cancelled:
                self.get_logger().warn('Navigation cancelled by /course_agv/stop')
                break

            # 局部控制/避障 60 Hz
            time.sleep(1.0 / 60.0)

            if self.goal_dis < self.arrive:
                self.lock.acquire()
                try:
                    self.publish_velocity(zero=True)
                    self.get_logger().info('Arrived at goal!')
                    self._trigger_relocalize()
                finally:
                    self.lock.release()
                break

        self.planning_thread = None
        self.get_logger().info('Exiting planning thread!')
        self.get_logger().info('----------------------------------------------------')

    def plan_once(self):
        self.plan_s = (0.0, 0.0, 0.0, self.vx, self.vw)
        ok = self.update_global_pose(init=False)
        self.update_obstacle()

        if not ok or not hasattr(self, 'plan_goal'):
            self.publish_velocity(zero=True)
            return

        # 定位质量保护：AMCL 协方差过大时不要在错误位姿上避障
        if self.loc_cov_limit > 0.0 and self.amcl_cov > self.loc_cov_limit:
            self.publish_velocity(zero=True)
            self.get_logger().warn(
                f'定位协方差过大 ({self.amcl_cov:.2f} > {self.loc_cov_limit:.2f})，'
                '停车；请重新 2D Pose Estimate 或 relocalize',
                throttle_duration_sec=2.0)
            return

        # 地图里已有的障碍交给全局 RRT*，局部 APF 只处理新出现的障碍。
        # APF 每个周期都运行；斥力只在 d < influence_radius 时出现。
        pts_dynamic = self._dynamic_points(self.plan_ob)
        dt = 1.0 / 60.0
        v, w, dbg = self.apf.plan(self.plan_goal, pts_dynamic, dt=dt,
                                  progress=self.goal_dis)
        self._publish_markers(dbg)

        self.vx = max(min(v, self.V_X), -self.V_X)
        self.vw = max(min(w, self.V_W), -self.V_W)
        dg_local = math.hypot(self.plan_goal[0], self.plan_goal[1])

        self.get_logger().info(
            f'mode={dbg["mode"]:6s} dg_local={dg_local:.2f} '
            f'min_dyn={dbg["min_d"]:.2f} '
            f'v={self.vx:.2f} w={self.vw:.2f}',
            throttle_duration_sec=0.5)
        self.publish_velocity(zero=False)

    def update_global_pose(self, init=False):
        try:
            trans = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', rclpy.time.Time(),
                rclpy.duration.Duration(seconds=1.0))
        except TransformException as e:
            self.get_logger().error(f'TF map->base_footprint 错误: {e}',
                                    throttle_duration_sec=2.0)
            return False

        self.x = trans.transform.translation.x
        self.y = trans.transform.translation.y
        rotation = R.from_quat([
            trans.transform.rotation.x,
            trans.transform.rotation.y,
            trans.transform.rotation.z,
            trans.transform.rotation.w,
        ])
        _, _, self.yaw = rotation.as_euler('xyz', degrees=False)

        if init:
            self.goal_index = 1
            self.traj.poses = []

        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = self.x
        pose.pose.position.y = self.y
        self.traj.poses.append(pose)
        if len(self.traj.poses) > 3000:
            self.traj.poses = self.traj.poses[-3000:]
        self.traj.header.stamp = self.get_clock().now().to_msg()
        self.traj_pub.publish(self.traj)

        if len(self.path.poses) < 2:
            return False

        self.goal_index = min(getattr(self, 'goal_index', 1), len(self.path.poses) - 1)

        # 更新最近路径点
        for ind in range(len(self.path.poses) - 1, 0, -1):
            p = self.path.poses[ind].pose.position
            dis = math.hypot(p.x - self.x, p.y - self.y)
            if dis < self.robot_size:
                self.goal_index = min(max(ind + 1, self.goal_index),
                                      len(self.path.poses) - 1)

        # 沿路径向前累计 lookahead
        look = self.goal_index
        acc = 0.0
        while look < len(self.path.poses) - 1 and acc < self.lookahead:
            p1 = self.path.poses[look].pose.position
            p2 = self.path.poses[look + 1].pose.position
            acc += math.hypot(p2.x - p1.x, p2.y - p1.y)
            look += 1

        goal = self.path.poses[look]
        self.midpose_pub.publish(goal)

        try:
            lgoal = self.tf_buffer.transform(goal, 'base_footprint')
            self.plan_goal = (lgoal.pose.position.x, lgoal.pose.position.y)
        except Exception as e:
            self.get_logger().error(f'TF transform 错误: {e}',
                                    throttle_duration_sec=2.0)
            return False

        self.goal_dis = math.hypot(
            self.x - self.path.poses[-1].pose.position.x,
            self.y - self.path.poses[-1].pose.position.y)
        return True

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------
    def publish_velocity(self, zero=False):
        if zero:
            self.vx = 0.0
            self.vw = 0.0
        cmd = Twist()
        cmd.linear.x = float(self.vx)
        cmd.angular.z = float(self.vw)
        self.vel_pub.publish(cmd)

    # ------------------------------------------------------------------
    # APF 力箭头（RViz MarkerArray）
    # ------------------------------------------------------------------
    def _arrow(self, marker_id, vec, rgba, length_scale, z):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'apf'
        m.id = int(marker_id)
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.position.x = float(self.x)
        m.pose.position.y = float(self.y)
        m.pose.position.z = float(z)

        n = float(np.hypot(vec[0], vec[1]))
        if not np.isfinite(n) or n < 1e-6:
            m.action = Marker.DELETE
            return m

        ang = self.yaw + math.atan2(float(vec[1]), float(vec[0]))
        m.pose.orientation.z = math.sin(ang / 2.0)
        m.pose.orientation.w = math.cos(ang / 2.0)
        m.scale.x = float(min(1.2, 0.20 + length_scale * n))
        m.scale.y = 0.07
        m.scale.z = 0.07
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def _publish_markers(self, dbg):
        arr = MarkerArray()
        arr.markers.append(self._arrow(0, dbg['F'], (0.1, 1.0, 0.1, 0.95), 0.25, 0.10))
        arr.markers.append(self._arrow(1, dbg['Fa'], (0.2, 0.4, 1.0, 0.85), 0.18, 0.13))
        arr.markers.append(self._arrow(2, dbg['Fr'], (1.0, 0.15, 0.15, 0.85), 0.18, 0.16))
        arr.markers.append(self._arrow(3, dbg['Ft'], (1.0, 0.6, 0.0, 0.85), 0.18, 0.19))
        raw = dbg.get('Fr_raw', np.zeros(2))
        arr.markers.append(self._arrow(4, raw, (1.0, 0.0, 1.0, 0.85), 0.18, 0.22))
        self.force_pub.publish(arr)

    def _clear_markers(self):
        arr = MarkerArray()
        for i in range(5):
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'apf'
            m.id = i
            m.action = Marker.DELETE
            arr.markers.append(m)
        self.force_pub.publish(arr)

    def _trigger_relocalize(self):
        if self.reloc_client.service_is_ready():
            self.reloc_client.call_async(Empty.Request())
            self.get_logger().info('触发扫描匹配重定位 /course_agv/relocalize')
        elif self.nomotion_client.service_is_ready():
            self.nomotion_client.call_async(Empty.Request())
            self.get_logger().info('触发 AMCL 静态更新 /request_nomotion_update')
        else:
            self.get_logger().warn('没有可用的重定位服务')


def main(args=None):
    rclpy.init(args=args)
    real = True
    local_planner = LocalPlanner(real)
    try:
        rclpy.spin(local_planner)
    except KeyboardInterrupt:
        pass
    finally:
        local_planner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
