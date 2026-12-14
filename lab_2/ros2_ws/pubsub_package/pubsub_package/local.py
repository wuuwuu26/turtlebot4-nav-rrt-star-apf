#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from tf2_ros import TransformListener, Buffer, TransformException
from tf2_geometry_msgs import do_transform_pose,PoseStamped
from scipy.spatial.transform import Rotation as R  # 从scipy导入Rotation类
import math
import time
import numpy as np
from nav_msgs.msg import Path
from geometry_msgs.msg import  Twist
from std_srvs.srv import Empty
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan
from threading import Lock, Thread
# import planner
# Import your own planner
from pubsub_package.planner.dwa import DWA

class LocalPlanner(Node):
    def __init__(self, real):
        super().__init__('local_planner')
        self.real = real
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vw = 0.0
        self.path = Path()
        self.arrive = 0.2  # Standard for arrival
        self.lookahead = 0.4  # 前视距离（纯追踪，补偿转向滞后）
        self.threshold = 1.5  # Laser threshold
        self.robot_size = 0.2
        self.V_X = 0.25
        self.V_W = 0.8
        self.ob = [(100.0, 100.0)]      # 激光障碍点（base_footprint）
        self.plan_ob = np.array(self.ob)
        self.goal_dis = float('inf')    # 到路径终点的距离

        self.planner = DWA()  # Initialize planner
        self.planner.config(max_speed=self.V_X, max_yawrate=self.V_W, base=self.robot_size)
        # 第 2 次课：False，只跟踪全局路径（简单控制器）
        # 第 3 次课：True，使用 DWA 局部规划
        self.use_dwa = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.path_sub = self.create_subscription(Path, '/course_agv/global_path', self.path_callback, 1)
        self.midpose_pub = self.create_publisher(PoseStamped, '/course_agv/mid_goal', 1)
        if self.real:
            self.laser_sub = self.create_subscription(LaserScan, '/scan', self.laser_callback, qos_profile_sensor_data)  # Real robot
            self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)  # Real robot
        else:
            self.laser_sub = self.create_subscription(LaserScan, '/course_agv/laser/scan', self.laser_callback, qos_profile_sensor_data)  # Simulation
            self.vel_pub = self.create_publisher(Twist, '/course_agv/velocity', 1)  # Simulation

        self.planning_thread = None
        self.lock = Lock()
        self.laser_lock = Lock()

        self.traj_pub = self.create_publisher(Path, '/course_agv/trajectory', 1)
        self.traj = Path()
        self.traj.header.frame_id = 'map'

        # 到达目标时触发 AMCL 静态重定位（用当前激光重新匹配地图）
        self.nomotion_client = self.create_client(Empty, '/request_nomotion_update')
        # 优先使用扫描匹配重定位节点（更彻底）
        self.reloc_client = self.create_client(Empty, '/course_agv/relocalize')

    def path_callback(self, msg):
        self.lock.acquire()
        self.path = msg
        self.update_global_pose(init=True)
        self.lock.release()
        if self.planning_thread is None:
            self.planning_thread = Thread(target=self.plan_thread_func)
            self.planning_thread.start()

    def plan_thread_func(self):
        self.get_logger().info("Running planning thread!")
        while True:
            self.lock.acquire()
            try:
                self.plan_once()
            except Exception as e:
                self.get_logger().error(f"plan_once error: {e}")
            finally:
                self.lock.release()
            # 约 10 Hz 的控制周期
            time.sleep(0.1)
            if self.goal_dis < self.arrive:
                self.lock.acquire()
                self.publish_velocity(zero=True)
                self.lock.release()
                self.get_logger().info("Arrived at goal!")
                # 到达目标后自动校准：优先扫描匹配重定位，其次 AMCL 静态更新
                if self.reloc_client.service_is_ready():
                    self.reloc_client.call_async(Empty.Request())
                    self.get_logger().info("Triggered scan-to-map relocalization")
                elif self.nomotion_client.service_is_ready():
                    self.nomotion_client.call_async(Empty.Request())
                    self.get_logger().info("Triggered AMCL nomotion relocalization")
                else:
                    self.get_logger().warn("No relocalization service available")
                break
        self.planning_thread = None
        self.get_logger().info("Exiting planning thread!")
        self.get_logger().info("----------------------------------------------------")

    def plan_once(self):
        self.plan_s = (0.0, 0.0, 0.0, self.vx, self.vw)
        self.update_global_pose(init=False)
        self.update_obstacle()

        if not hasattr(self, 'plan_goal'):
            self.publish_velocity(zero=True)
            return

        # 第 2 次课：只基于全局规划器导航 —— 简单路径跟踪
        # 第 3 次课：use_dwa=True，改用 DWA 局部规划
        if self.use_dwa:
            u = self.planner.planning(
                pose=self.plan_s[:3],
                velocity=self.plan_s[3:],
                goal=self.plan_goal,
                points_cloud=self.plan_ob.tolist(),
            )
            self.vx = max(min(u[0], self.V_X), -self.V_X)
            self.vw = max(min(u[1], self.V_W), -self.V_W)
        else:
            # 用“窗口内最近路径段的切线”作为航向误差（Stanley），
            # 避免纯前视点造成的“切内弯”；窗口限制防止最近点跳段导致打转
            dx = self.plan_goal[0] - self.plan_s[0]
            dy = self.plan_goal[1] - self.plan_s[1]
            alpha = math.atan2(dy, dx)
            psi = alpha
            e = 0.0
            n = len(self.path.poses)
            if n >= 2:
                lo = max(0, self.goal_index - 10)
                hi = min(n - 1, self.goal_index + 20)
                best_i, best_d = lo, float('inf')
                for i in range(lo, hi + 1):
                    p = self.path.poses[i].pose.position
                    d = (p.x - self.x) ** 2 + (p.y - self.y) ** 2
                    if d < best_d:
                        best_d, best_i = d, i
                i0 = max(0, best_i - 1)
                i1 = min(n - 1, best_i + 1)
                p0 = self.path.poses[i0].pose.position
                p1 = self.path.poses[i1].pose.position
                tx = p1.x - p0.x
                ty = p1.y - p0.y
                tn = math.hypot(tx, ty)
                if tn > 1e-9:
                    tx /= tn
                    ty /= tn
                    pn = self.path.poses[best_i].pose.position
                    psi = math.atan2(ty, tx) - self.yaw
                    psi = (psi + math.pi) % (2.0 * math.pi) - math.pi
                    e = tx * (self.y - pn.y) - ty * (self.x - pn.x)

            if abs(psi) > 0.6:
                # 航向偏差过大（>约34°）：原地转向
                v = 0.0
                w = 2.0 * psi
            else:
                # 转弯时降速
                speed_scale = max(0.15, 1.0 - 1.5 * abs(psi))
                v = self.V_X * speed_scale * max(0.3, math.cos(psi))
                # 切线航向 + Stanley 横向误差
                w = 2.0 * psi - math.atan2(1.0 * e, v + 0.1)

            self.vx = max(min(v, self.V_X), -self.V_X)
            self.vw = max(min(w, self.V_W), -self.V_W)

        # 第 2 次课：只基于全局规划器导航，不做实时避障/停车保护
        self.get_logger().info(f"v: {self.vx:.3f}, w: {self.vw:.3f}")
        self.publish_velocity(zero=False)




    def update_global_pose(self, init=False):
        try:
            # 根据是否为真实环境选择不同的坐标系
            source_frame = 'map' 
            target_frame = 'base_footprint'

            # 尝试获取坐标变换
            trans = self.tf_buffer.lookup_transform(
                'map' , 
                'base_footprint'              , 
                rclpy.time.Time(),
                rclpy.duration.Duration(seconds=1.0)  # 超时时间设置为1秒
            )

            # 更新位置信息
            self.x = trans.transform.translation.x
            self.y = trans.transform.translation.y

            # 使用scipy将四元数转换为欧拉角
            rotation = R.from_quat([
                trans.transform.rotation.x,
                trans.transform.rotation.y,
                trans.transform.rotation.z,
                trans.transform.rotation.w
            ])
            # 提取欧拉角，单位为弧度
            roll, pitch, yaw = rotation.as_euler('xyz', degrees=False)
            self.yaw = yaw  # 这里只需要yaw角度

        except TransformException as e:
            # 捕获变换异常并记录错误日志
            self.get_logger().error(f"TF 错误: {e}")

        if init:
            self.goal_index = 1
            self.traj.poses = []

        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = self.x
        pose.pose.position.y = self.y
        self.traj.poses.append(pose)
        self.traj_pub.publish(self.traj)

        if len(self.path.poses) < 2:
            return
        self.goal_index = min(getattr(self, 'goal_index', 1), len(self.path.poses) - 1)
        for ind in range(len(self.path.poses) - 1, 0, -1):
            p = self.path.poses[ind].pose.position
            dis = math.hypot(p.x - self.x, p.y - self.y)
            if dis < self.robot_size:
                self.goal_index = min(max(ind + 1, self.goal_index), len(self.path.poses) - 1)
        # 前视纯追踪：从当前路点沿路径向前累计 lookahead 距离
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
            # print(goal)
            lgoal = self.tf_buffer.transform(goal, 'base_footprint') # 超时时间设置为1秒)
            # lgoal = do_transform_pose(goal, trans) 
            # print("lgoal")
            # print("lgoal.pose.position.x:",lgoal.pose.position.x)
            self.plan_goal = (lgoal.pose.position.x, lgoal.pose.position.y)
        except Exception as e:
            self.get_logger().error(f"TF transformation error: {e}")
        self.goal_dis = math.hypot(self.x - self.path.poses[-1].pose.position.x,
                                   self.y - self.path.poses[-1].pose.position.y)

    def laser_callback(self, msg):
        self.laser_lock.acquire()
        self.ob = [(100, 100)]
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment
        for i, r in enumerate(msg.ranges):
            a = angle_min + angle_increment * i
            if r < self.threshold:
                self.ob.append((math.cos(a) * r, math.sin(a) * r))
        self.laser_lock.release()

    def update_obstacle(self):
        self.laser_lock.acquire()
        self.plan_ob = np.array(self.ob)
        self.laser_lock.release()

    def publish_velocity(self, zero=False):
        if zero:
            self.vx = 0.0
            self.vw = 0.0
        cmd = Twist()
        cmd.linear.x = float(self.vx)
        cmd.angular.z = float(self.vw)
        self.vel_pub.publish(cmd)


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def main(args=None):
    rclpy.init(args=args)
    real = True  # Set to your desired value
    local_planner = LocalPlanner(real)
    rclpy.spin(local_planner)
    local_planner.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
