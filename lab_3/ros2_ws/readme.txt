实验 3：全局 RRT* 路径 + 局部人工势场法（APF）避障

与实验 2 的框架相同，仍然是 global_pub + local_pub：
  - global_pub：直接使用实验 2 的 RRT*，订阅 /map 和 /course_agv/goal，
    发布 /course_agv/global_path；
  - local_pub：沿全局路径取前视点作为 APF 的局部目标，订阅 /scan，
    用引力 + 激光斥力 + 切向力计算 /cmd_vel。

中途人为加入障碍物时：
  - 全局路径不变（静态地图规划的）；
  - APF 用激光看到新障碍物后产生斥力/切向力，绕开障碍；
  - 绕过之后前视点仍然在全局路径上，机器人会回到全局路径继续走。

1、进入 ros2_ws，编译：
   colcon build
   source install/setup.bash

2、启动定位（地图路径按实际保存位置修改）：
   ros2 launch turtlebot4_navigation localization.launch.py map:=/home/wth/map.yaml

3、启动全局规划（在点目标前启动）：
   ros2 run pubsub_package global_pub
   global_pub 会以 replan_period=0.3 s 的周期，基于机器人当前位姿
   持续重新规划到目标；实际更新频率受 RRT* 单次耗时限制（约 2~3 s）。
   只把机器人当前 1.5 m 内的激光动态障碍加入 RRT* 障碍点集；
   更远的点不参与规划。临时障碍移走后超过 TTL 自动消失。
   不修改 map_server 的静态 /map。
   当前路径没有被动态障碍挡住时，不重新规划、不发布新路径，避免路径抖动。
   全局规划范围默认限制在静态地图 free 区域的矩形包围盒内，并内缩 margin，
   路径不会跑出场地；也可以手工设置 plan_min/max_x/y。

4、启动局部 APF 规划：
   ros2 run pubsub_package local_pub

5、启动 RViz：
   ros2 launch turtlebot4_viz view_robot.launch.py
   把 2D Goal Pose 的 Topic 从 /goal_pose 改成 /course_agv/goal（方法同实验 2），
   先用 2D Pose Estimate 给初始位姿，再点目标。

   安全保护：local_pub 启动后必须先收到一次 /initialpose 才接受全局路径。
   如果没定位就点目标，它会忽略该路径并在终端提示，不会让机器人按错误位姿运动；
   定位后重新点一次目标即可。

   重新发布 2D Pose Estimate 会立即停车、清空当前路径并退出本次规划，
   机器人会停住等待；重新点目标后才重新全局规划 + 局部 APF。

   任何时候想停止导航：
   ros2 service call /course_agv/stop std_srvs/srv/Empty
   或者直接在 local_pub 终端按 Ctrl+C。

6、局部避障验证：
   机器人沿全局路径运动时，在它前方 1~2 m 处放一个箱子/让人员走过，
   local_pub 会用 /scan 检测到障碍，APF 输出绕行速度；
   RViz 里能看到：
     - 绿色 /course_agv/global_path：全局规划路径
     - 红色 /course_agv/trajectory：实际轨迹
     - /course_agv/apf_force：合力/引力/斥力/切向力箭头；
       洋红色是旋转前的原始斥力，红色是 rep_rotate_deg 旋转后的斥力

7、录制 ros2 bag（报告素材）：
   chmod +x tools/record_bag.sh
   bash tools/record_bag.sh nav lab3_nav_run1
   # Ctrl+C 停止，bag 在 ~/bags/lab3_nav_run1/

在线调参：
   ros2 param set /global_planner plan_robot_radius 0.11
   ros2 param set /global_planner plan_safe_dist 0.03
   ros2 param set /local_planner max_speed 0.30
   ros2 param set /local_planner robot_radius 0.22
   ros2 param set /local_planner influence_radius 0.20
   ros2 param set /local_planner k_att 2.0
   ros2 param set /local_planner k_rep 0.005
   ros2 param set /local_planner k_tan_vel 0.80
   ros2 param set /local_planner obstacle_speed 0.15
   ros2 param set /local_planner alpha_avoid 1.80
   ros2 param set /local_planner backoff_distance 0.10
   ros2 param set /local_planner backoff_speed 0.08
   ros2 param set /local_planner backoff_trigger_angle 150.0
   ros2 param set /local_planner backoff_trigger_dist 0.10
   ros2 param set /local_planner backoff_cooldown 1.0
   ros2 param set /local_planner psi_filter_alpha 0.50
   ros2 param set /local_planner rep_rotate_deg 90.0
   ros2 param set /local_planner laser_range 1.8
   ros2 param set /local_planner loc_cov_limit 0.80
   ros2 param set /global_planner replan_period 0.30
   ros2 param set /global_planner plan_max_time 1.0
   ros2 param set /global_planner goal_tolerance 0.25
   ros2 param set /global_planner use_dynamic_obstacles true
   ros2 param set /global_planner dyn_obstacle_ttl 8.0
   ros2 param set /global_planner dyn_obstacle_range 1.5
   ros2 param set /global_planner dyn_scan_rotate_deg 0.0
   ros2 param set /global_planner use_free_bbox true
   ros2 param set /global_planner free_bbox_margin 0.10
   # 需要手工矩形时再设置下面四个，否则留 -999
   # ros2 param set /global_planner plan_min_x ...
   # ros2 param set /global_planner plan_max_x ...
   # ros2 param set /global_planner plan_min_y ...
   # ros2 param set /global_planner plan_max_y ...

   局部策略：最基础 APF，只算 F_att + F_rep。
   按机器人表面到障碍的距离 d_s = d - 0.22：
   d_s >= 0.20 m 时斥力立刻为 0；
   d_s < 0.20 m 时斥力按 1/d_s² 增大。
   k_att = 2.0，k_rep = 0.005；引力调高，避免合力方向被斥力主导。
   全局规划间隙固定为 0.11 + 0.03 = 0.14 m，允许进入更窄的通道。
   航向做 0.50 的低通；不限制最大偏转角。
   受合力避障时角加速度用 alpha_avoid = 1.8 rad/s²（正常跟踪为 2.5），
   转向更柔和，减少障碍物附近突然甩头。
   动态障碍斥力默认逆时针旋转 90°，可在 RViz 看洋红/红箭头。
   有斥力时在期望速度方向叠加切向分量 k_tan_vel * |F| * t，
   让机器人沿障碍切线绕行；差速底盘不能横移，切向分量体现在前进方向。
   有斥力时同时减速：障碍在影响边界时最高 obstacle_speed = 0.15 m/s，
   越贴近越慢，最低保持 avoid_speed = 0.08 m/s，避免停车或原地转。
   近距离且合力与车头方向夹角超过 150° 时，先沿车头反方向直线后退
   约 0.10 m（backoff_speed = 0.08 m/s，冷却 1 s），拉开空间后再继续 APF 转向。
   后退前会检查车后 50° 锥角、约 0.37 m 内是否有障碍；后方被挡则不后退。
   不再有临时绕行点、空隙引导、贴墙跟随。
   局部控制/避障循环 60 Hz；max_speed 上限已提高到 0.30 m/s。
   第一次验证避障可先临时降到 0.12~0.15，确认绕行正常后再恢复 0.30。
