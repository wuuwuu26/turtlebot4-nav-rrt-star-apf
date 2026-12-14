#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy, ReliabilityPolicy,
                       qos_profile_sensor_data)
from tf2_ros import TransformListener, Buffer
from nav_msgs.srv import GetMap
from nav_msgs.msg import Path, OccupancyGrid
from tf2_geometry_msgs import PoseStamped
from sensor_msgs.msg import LaserScan
from scipy.spatial import cKDTree

import numpy as np
import time
import math
from collections import deque
from threading import Lock, Thread

# import your own planner
from pubsub_package.planner.rrt_star import RRT_star as planner


class GlobalPlanner(Node):
    def __init__(self):
        super().__init__('global_planner')
        self.map = None
        # 安全距离参数：可在运行时用 ros2 param set /global_planner plan_robot_radius 0.25 调整
        # 规划间隙固定为 0.14 m，允许进入更窄的通道
        self.declare_parameter('plan_robot_radius', 0.11)
        self.declare_parameter('plan_safe_dist', 0.03)
        self.declare_parameter('replan_period', 0.30)
        self.declare_parameter('goal_tolerance', 0.25)
        self.declare_parameter('plan_max_time', 1.00)
        self.declare_parameter('use_dynamic_obstacles', True)
        self.declare_parameter('dyn_obstacle_ttl', 8.0)
        self.declare_parameter('dyn_obstacle_range', 1.5)
        self.declare_parameter('dyn_scan_rotate_deg', 0.0)
        # 规划矩形：默认取静态地图 free 栅格的包围盒，并内缩 margin
        self.declare_parameter('use_free_bbox', True)
        self.declare_parameter('free_bbox_margin', 0.10)
        self.declare_parameter('plan_min_x', -999.0)
        self.declare_parameter('plan_max_x', -999.0)
        self.declare_parameter('plan_min_y', -999.0)
        self.declare_parameter('plan_max_y', -999.0)
        self.plan_robot_radius = float(self.get_parameter('plan_robot_radius').value)
        self.plan_safe_dist = float(self.get_parameter('plan_safe_dist').value)

        self.dyn_lock = Lock()
        self.dyn_scans = deque(maxlen=120)
        self.current_path = []       # [(x,y), ...]
        self.path_valid = False

        self.goal = None
        self.goal_lock = Lock()
        self.map_lock = Lock()
        self.replan_thread = Thread(target=self.replan_loop, daemon=True)
        self.replan_thread.start()
        self.plan_ox = []  # obstacle
        self.plan_oy = []
        self.plan_sx = 0.0  # start pose
        self.plan_sy = 0.0
        self.plan_gx = 0.0  # goal pose
        self.plan_gy = 0.0
        self.pose_valid = False
        self.plan_rx = []  # plan
        self.plan_ry = []

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # /map 是 transient local（latched）；用同样的 QoS，global_pub 在 map_server
        # 之后启动也能收到地图，不再依赖启动顺序。
        map_qos = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, map_qos)
        self.goal_sub = self.create_subscription(PoseStamped, '/course_agv/goal', self.goal_callback, 1)
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.path_pub = self.create_publisher(Path, '/course_agv/global_path', 1)
        # self.plan_srv = self.create_service(Plan, '/course_agv/global_plan', self.replan)

        # self.update_map()

    def update_map(self):
        # # client = self.create_client(GetMap, '/static_map')
        # while not client.wait_for_service(timeout_sec=1.0):
        #     self.get_logger().info('Waiting for /static_map service...')
        try:
            request = GetMap.Request()
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            if future.result():
                self.map_callback(future.result().map)
            else:
                self.get_logger().error('Failed to get map')
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')

    def map_callback(self, msg):
        with self.map_lock:
            self.map = msg

    def scan_callback(self, msg):
        """把最近激光点转到 map 系，作为全局规划的临时障碍层。"""
        if not bool(self.get_parameter('use_dynamic_obstacles').value):
            return

        r = np.asarray(msg.ranges, dtype=float)
        if r.size == 0:
            return
        rmax = float(self.get_parameter('dyn_obstacle_range').value)
        rmin = max(float(msg.range_min), 0.05)
        angles = msg.angle_min + np.arange(r.size) * msg.angle_increment
        valid = np.isfinite(r) & (r > rmin) & (r < rmax)
        if valid.sum() < 10:
            return

        r = r[valid][::3]
        a = angles[valid][::3]
        x = r * np.cos(a)
        y = r * np.sin(a)

        # scan frame -> base_footprint（用最新静态 TF）
        try:
            t_bs = self.tf_buffer.lookup_transform(
                'base_footprint', msg.header.frame_id, rclpy.time.Time(),
                rclpy.duration.Duration(seconds=0.1))
        except Exception:
            return
        yaw = math.atan2(
            2.0 * (t_bs.transform.rotation.w * t_bs.transform.rotation.z +
                   t_bs.transform.rotation.x * t_bs.transform.rotation.y),
            1.0 - 2.0 * (t_bs.transform.rotation.y ** 2 +
                         t_bs.transform.rotation.z ** 2))
        tx = t_bs.transform.translation.x
        ty = t_bs.transform.translation.y
        c, s = math.cos(yaw), math.sin(yaw)
        bx = c * x - s * y + tx
        by = s * x + c * y + ty

        # 可选：补偿激光读入偏角
        corr = math.radians(float(self.get_parameter('dyn_scan_rotate_deg').value))
        if abs(corr) > 1e-9:
            cc, ss = math.cos(corr), math.sin(corr)
            bx, by = cc * bx - ss * by, ss * bx + cc * by

        # base_footprint -> map
        try:
            t_mb = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', rclpy.time.Time(),
                rclpy.duration.Duration(seconds=0.1))
        except Exception:
            return
        yaw = math.atan2(
            2.0 * (t_mb.transform.rotation.w * t_mb.transform.rotation.z +
                   t_mb.transform.rotation.x * t_mb.transform.rotation.y),
            1.0 - 2.0 * (t_mb.transform.rotation.y ** 2 +
                         t_mb.transform.rotation.z ** 2))
        tx = t_mb.transform.translation.x
        ty = t_mb.transform.translation.y
        c, s = math.cos(yaw), math.sin(yaw)
        mx = c * bx - s * by + tx
        my = s * bx + c * by + ty

        with self.dyn_lock:
            self.dyn_scans.append((time.monotonic(),
                                   np.column_stack((mx, my))))

    def _dynamic_points(self):
        if not bool(self.get_parameter('use_dynamic_obstacles').value):
            return np.zeros((0, 2))
        ttl = float(self.get_parameter('dyn_obstacle_ttl').value)
        now = time.monotonic()
        with self.dyn_lock:
            while self.dyn_scans and now - self.dyn_scans[0][0] > ttl:
                self.dyn_scans.popleft()
            pts = [p for _, p in self.dyn_scans]
        if not pts:
            return np.zeros((0, 2))
        pts = np.vstack(pts)

        # 只保留当前机器人 1.5 m 内的激光点；更远的点不参与全局 RRT*。
        # 扫描时已按 dyn_obstacle_range 过滤一次，这里再按当前位姿过滤，
        # 避免机器人移动后 TTL 内的旧点仍在远处阻挡规划。
        near = float(self.get_parameter('dyn_obstacle_range').value)
        if self.pose_valid and near > 0.0:
            dx = pts[:, 0] - self.plan_sx
            dy = pts[:, 1] - self.plan_sy
            pts = pts[(dx * dx + dy * dy) <= near * near]
            if len(pts) == 0:
                return np.zeros((0, 2))

        # 只保留落在静态地图 free 栅格里的点；静态墙/未知不参与临时障碍层
        with self.map_lock:
            map_msg = self.map
        if map_msg is not None:
            w, h = map_msg.info.width, map_msg.info.height
            data = np.asarray(map_msg.data, dtype=np.int16).reshape((h, w))
            res = map_msg.info.resolution
            ox = map_msg.info.origin.position.x
            oy = map_msg.info.origin.position.y
            cols = np.floor((pts[:, 0] - ox) / res).astype(np.int32)
            rows = np.floor((pts[:, 1] - oy) / res).astype(np.int32)
            inb = ((cols >= 0) & (cols < w) & (rows >= 0) & (rows < h))
            keep = np.zeros(len(pts), dtype=bool)
            if inb.any():
                keep[inb] = data[rows[inb], cols[inb]] == 0
            pts = pts[keep]
            if len(pts) == 0:
                return np.zeros((0, 2))

        # 0.05 m 体素去重，限制数量
        key = np.round(pts / 0.05).astype(np.int32)
        _, idx = np.unique(key, axis=0, return_index=True)
        pts = pts[idx]
        if len(pts) > 4000:
            pts = pts[::max(1, len(pts) // 4000)]
        return pts

    def goal_callback(self, msg):
        with self.map_lock:
            has_map = self.map is not None
        if not has_map:
            self.get_logger().warn('地图尚未收到，忽略本次目标（请稍后重新点目标）')
            return
        with self.goal_lock:
            self.goal = (float(msg.pose.position.x), float(msg.pose.position.y))
        self.path_valid = False
        self.get_logger().info(
            f'收到新目标 ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})，开始持续重规划')

    def replan_loop(self):
        """按 replan_period 从机器人当前位置持续重规划到目标。"""
        while rclpy.ok():
            period = float(self.get_parameter('replan_period').value)
            with self.goal_lock:
                goal = self.goal

            if goal is None:
                time.sleep(max(0.05, period))
                continue

            # 先更新当前位置；到达目标后停止重规划，避免到点后反复发路径
            if not self.update_global_pose():
                time.sleep(max(0.05, period))
                continue
            dg = math.hypot(goal[0] - self.plan_sx, goal[1] - self.plan_sy)
            if dg < float(self.get_parameter('goal_tolerance').value):
                with self.goal_lock:
                    self.goal = None
                self.get_logger().info('已到达目标，停止持续重规划')
                time.sleep(max(0.05, period))
                continue

            dyn = self._dynamic_points()
            need_replan = (not self.path_valid or
                           not self.current_path or
                           self._path_blocked(self.current_path, dyn))
            if need_replan:
                try:
                    self.replan()
                except Exception as e:
                    self.get_logger().error(f'持续重规划错误: {e}')
            else:
                self.get_logger().info(
                    '当前路径未被阻挡，跳过重规划',
                    throttle_duration_sec=5.0)
            time.sleep(max(0.05, period))

    def _path_blocked(self, path, dyn_points):
        """当前路径是否被动态障碍点挡住。"""
        if len(path) < 2:
            return True
        if dyn_points is None or len(dyn_points) == 0:
            return False

        samples = []
        for a, b in zip(path[:-1], path[1:]):
            ax, ay = float(a[0]), float(a[1])
            bx, by = float(b[0]), float(b[1])
            n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05) + 1)
            for t in np.linspace(0.0, 1.0, n):
                samples.append((ax + (bx - ax) * t, ay + (by - ay) * t))
        if not samples:
            return True

        tree = cKDTree(np.asarray(dyn_points, dtype=float))
        d, _ = tree.query(np.asarray(samples, dtype=float))
        clearance = self.plan_robot_radius + self.plan_safe_dist
        return bool(np.min(d) < clearance - 0.02)

    def replan(self):
        with self.goal_lock:
            goal = self.goal
        if goal is None:
            return
        self.plan_gx, self.plan_gy = goal

        if not self.init_planner():
            return
        if not self.update_global_pose():
            return

        res = False
        # 持续重规划时只试 2 次，避免单次阻塞过久；失败就保留上一条路径
        for _ in range(2):
            is_found, path = self.planner.plan(
                self.plan_sx, self.plan_sy, self.plan_gx, self.plan_gy)
            if is_found:
                plan_path = self.insert_midpoints(path)
                self.plan_rx = np.array(plan_path)[:, 0]
                self.plan_ry = np.array(plan_path)[:, 1]
                self.current_path = plan_path
                self.path_valid = True
                self.publish_path()
                res = True
                self.get_logger().info('Path found (continuous replan)',
                                       throttle_duration_sec=2.0)
                break

        if not res:
            self.get_logger().warn('Path not found，保留上一条路径',
                                   throttle_duration_sec=2.0)



    def insert_midpoints(self, path):
        plan_path = []
        for i in range(len(path) - 1):
            plan_path.append(path[i])
            x, y = path[i]
            dx = path[i + 1][0] - x
            dy = path[i + 1][1] - y
            angle = math.atan2(dy, dx)
            dist = math.hypot(dx, dy)
            step_size = self.plan_robot_radius
            steps = int(round(dist / step_size))
            for _ in range(steps - 1):
                x += step_size * math.cos(angle)
                y += step_size * math.sin(angle)
                plan_path.append((x, y))
        plan_path.append(path[-1])
        return plan_path

    def init_planner(self):
        # 每次规划前读取最新参数，支持运行时调整安全距离
        self.plan_robot_radius = float(self.get_parameter('plan_robot_radius').value)
        self.plan_safe_dist = float(self.get_parameter('plan_safe_dist').value)

        with self.map_lock:
            map_msg = self.map
        if map_msg is None:
            self.get_logger().warn('地图尚未收到，跳过本次重规划',
                                   throttle_duration_sec=2.0)
            return False

        map_data = np.array(map_msg.data).reshape(
            (map_msg.info.height, -1)).transpose()  # 实物

        res = map_msg.info.resolution
        ox0 = map_msg.info.origin.position.x
        oy0 = map_msg.info.origin.position.y
        minx = ox0
        maxx = ox0 + map_data.shape[0] * res
        miny = oy0
        maxy = oy0 + map_data.shape[1] * res

        # 用 free 栅格的包围盒作为规划矩形，避免路径跑出场地
        if bool(self.get_parameter('use_free_bbox').value):
            free = map_data == 0
            if free.any():
                ix, iy = np.nonzero(free)
                margin = float(self.get_parameter('free_bbox_margin').value)
                minx = ox0 + ix.min() * res + margin
                maxx = ox0 + ix.max() * res - margin
                miny = oy0 + iy.min() * res + margin
                maxy = oy0 + iy.max() * res - margin

        # 手工指定的矩形优先
        pminx = float(self.get_parameter('plan_min_x').value)
        pmaxx = float(self.get_parameter('plan_max_x').value)
        pminy = float(self.get_parameter('plan_min_y').value)
        pmaxy = float(self.get_parameter('plan_max_y').value)
        if (pminx > -900.0 and pmaxx > -900.0 and
                pminy > -900.0 and pmaxy > -900.0 and
                pmaxx > pminx and pmaxy > pminy):
            minx, maxx, miny, maxy = pminx, pmaxx, pminy, pmaxy

        self.get_logger().info(
            f'规划矩形: x[{minx:.2f},{maxx:.2f}] y[{miny:.2f},{maxy:.2f}]',
            throttle_duration_sec=5.0)

        ox, oy = np.nonzero(map_data != 0)  # 实物

        self.plan_ox = ox * map_msg.info.resolution + map_msg.info.origin.position.x
        self.plan_oy = oy * map_msg.info.resolution + map_msg.info.origin.position.y
        obstacles = list(zip(self.plan_ox, self.plan_oy))

        # 把最近激光动态障碍也加入 RRT* 的障碍点集
        dyn = self._dynamic_points()
        if len(dyn) > 0:
            obstacles.extend(dyn.tolist())
            self.get_logger().info(
                f'全局规划加入动态障碍点 {len(dyn)} 个',
                throttle_duration_sec=5.0)

        obstacles.append((-9999, -9999))
        self.planner = planner(
            minx=minx, maxx=maxx, miny=miny, maxy=maxy, obstacles=obstacles,
            robot_size=self.plan_robot_radius, safe_dist=self.plan_safe_dist,
            max_time=float(self.get_parameter('plan_max_time').value))
        return True

    def update_global_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', rclpy.time.Time(),
                rclpy.duration.Duration(seconds=1.0))
            self.plan_sx = trans.transform.translation.x
            self.plan_sy = trans.transform.translation.y
            self.pose_valid = True
            return True
        except Exception as e:
            self.get_logger().error(f'TF error: {e}', throttle_duration_sec=2.0)
            return False

    def publish_path(self):
        path = Path()
        path.header.stamp = rclpy.time.Time().to_msg()
        path.header.frame_id = 'map'
        for i in range(len(self.plan_rx)):
            pose = PoseStamped()
            pose.header.stamp = rclpy.time.Time().to_msg()
            pose.header.frame_id = 'map'
            pose.pose.position.x = self.plan_rx[i]
            pose.pose.position.y = self.plan_ry[i]
            pose.pose.position.z = 0.01
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.path_pub.publish(path)
        


def main(args=None):
    rclpy.init(args=args)
    global_planner = GlobalPlanner()
    rclpy.spin(global_planner)
    global_planner.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
