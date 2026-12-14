#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
到点重定位节点（scan-to-map relocalizer）

提供 /course_agv/relocalize (std_srvs/Empty) 服务：
  在当前 AMCL 位姿附近做网格搜索，让激光点云尽量贴合地图的障碍栅格，
  找到最贴合的位姿后发布 /initialpose，让 AMCL 重置到该校准位姿。

用法：
  python3 relocalizer.py
  ros2 service call /course_agv/relocalize std_srvs/srv/Empty
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener
from scipy.ndimage import distance_transform_edt


def normalize_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Relocalizer(Node):
    def __init__(self):
        super().__init__("relocalizer")
        map_qos = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.map_msg = None
        self.dist = None
        self.origin = (0.0, 0.0)
        self.res = 0.05
        self.w = 0
        self.h = 0
        self.scan = None

        self.create_subscription(OccupancyGrid, "/map", self.on_map, map_qos)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_service(Empty, "/course_agv/relocalize", self.on_relocalize)
        self.get_logger().info("relocalizer ready")

    def on_map(self, msg):
        w, h = msg.info.width, msg.info.height
        arr = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
        occ = arr >= 50
        self.dist = distance_transform_edt(~occ) * msg.info.resolution
        self.origin = (msg.info.origin.position.x, msg.info.origin.position.y)
        self.res = msg.info.resolution
        self.w, self.h = w, h
        self.map_msg = msg

    def on_scan(self, msg):
        self.scan = msg

    def score(self, pose, pts):
        if self.dist is None:
            return 1e9
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        mx = c * pts[:, 0] - s * pts[:, 1] + x
        my = s * pts[:, 0] + c * pts[:, 1] + y
        cols = ((mx - self.origin[0]) / self.res).astype(np.int32)
        rows = ((my - self.origin[1]) / self.res).astype(np.int32)
        ok = (cols >= 0) & (cols < self.w) & (rows >= 0) & (rows < self.h)
        if ok.sum() < 20:
            return 1e9
        return float(np.mean(self.dist[rows[ok], cols[ok]]))

    def on_relocalize(self, req, resp):
        try:
            if self.map_msg is None or self.scan is None:
                self.get_logger().warn("还没有地图或激光，跳过")
                return resp

            scan = self.scan
            r = np.asarray(scan.ranges, dtype=float)
            a = scan.angle_min + np.arange(len(r)) * scan.angle_increment
            rmin = max(scan.range_min, 0.05)
            rmax = min(scan.range_max, 8.0)
            m = np.isfinite(r) & (r > rmin) & (r < rmax)
            if m.sum() < 20:
                self.get_logger().warn("有效激光点太少，跳过")
                return resp
            r = r[m][::4]
            a = a[m][::4]
            laser_pts = np.column_stack((r * np.cos(a), r * np.sin(a)))

            # 激光点转到 base_footprint
            t_bl = self.tf_buffer.lookup_transform("base_footprint", scan.header.frame_id,
                                                   rclpy.time.Time())
            yaw_l = yaw_from_quat(t_bl.transform.rotation)
            c, s = math.cos(yaw_l), math.sin(yaw_l)
            bx = t_bl.transform.translation.x
            by = t_bl.transform.translation.y
            base_pts = np.column_stack((
                c * laser_pts[:, 0] - s * laser_pts[:, 1] + bx,
                s * laser_pts[:, 0] + c * laser_pts[:, 1] + by,
            ))

            # 当前位姿
            t_mb = self.tf_buffer.lookup_transform("map", "base_footprint",
                                                   rclpy.time.Time())
            x = t_mb.transform.translation.x
            y = t_mb.transform.translation.y
            yaw = yaw_from_quat(t_mb.transform.rotation)
            cur = (x, y, yaw)
            cur_score = self.score(cur, base_pts)

            best, best_score = cur, cur_score
            # 粗搜索
            for dx in np.arange(-0.40, 0.401, 0.10):
                for dy in np.arange(-0.40, 0.401, 0.10):
                    for dt in np.arange(-0.20, 0.201, 0.04):
                        s = self.score((x + dx, y + dy, yaw + dt), base_pts)
                        if s < best_score:
                            best_score, best = s, (x + dx, y + dy, yaw + dt)
            # 细搜索
            bxx, byy, byaw = best
            for dx in np.arange(-0.08, 0.081, 0.02):
                for dy in np.arange(-0.08, 0.081, 0.02):
                    for dt in np.arange(-0.04, 0.041, 0.01):
                        s = self.score((bxx + dx, byy + dy, byaw + dt), base_pts)
                        if s < best_score:
                            best_score, best = s, (bxx + dx, byy + dy, byaw + dt)

            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = "map"
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.pose.position.x = float(best[0])
            msg.pose.pose.position.y = float(best[1])
            msg.pose.pose.orientation.z = math.sin(best[2] / 2.0)
            msg.pose.pose.orientation.w = math.cos(best[2] / 2.0)
            cov = [0.0] * 36
            cov[0] = 0.02
            cov[7] = 0.02
            cov[35] = 0.01
            msg.pose.covariance = cov
            self.pub.publish(msg)

            self.get_logger().info(
                f"relocalized: d=({best[0] - x:+.2f},{best[1] - y:+.2f}) "
                f"dyaw={math.degrees(normalize_angle(best[2] - yaw)):+.1f} deg, "
                f"score {cur_score:.3f} -> {best_score:.3f} m")
        except Exception as e:
            self.get_logger().error(f"relocalize error: {e}")
        return resp


def main():
    rclpy.init()
    node = Relocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
