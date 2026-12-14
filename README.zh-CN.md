# TurtleBot4 导航：RRT\* 全局规划 + APF 动态避障

[English](README.md) | **中文**

TurtleBot4 机器人导航实验代码与报告（ROS 2 Humble）。三个实验逐步构建了一套完整的移动机器人导航系统：

**全局路径规划（RRT\*） → 简单路径跟踪 → 人工势场法（APF）动态避障 → ros2 bag 数据记录与分析**

## 目录结构

```
.
├── lab_1/                          实验 1：环境安装与机器人操作
│   ├── 机器人学2强化训练与实践（环境安装与机器人操作指南）.pdf
│   └── turtlebot4_discovery/       TurtleBot4 发现服务器（Fast DDS）配置脚本
│       ├── configure_discovery.sh      一键配置脚本（IP、Discovery Server、路由）
│       ├── setup.bash                  ROS 环境变量
│       ├── fastdds_discovery_super_client.xml
│       ├── ip_route.sh / ip_route.service   开机自动添加 RPi4 路由
│       └── navigation_launch.py / localization_launch.py   Nav2 启动文件
│
├── lab_2/                          实验 2：全局 RRT* 路径规划
│   ├── 任务要求.txt
│   ├── 代码说明.md                 详细的设计与调参说明
│   ├── 实验报告.html / .pdf
│   ├── ros2_ws/                    ROS 2 工作空间
│   │   ├── pubsub_package/pubsub_package/
│   │   │   ├── global.py           全局规划节点：订阅 /map + 目标，发布 /course_agv/global_path
│   │   │   ├── local.py            路径跟踪节点：前视 + Stanley，发布 /cmd_vel
│   │   │   └── planner/
│   │   │       └── rrt_star.py     RRT*（goal bias / choose-parent / rewire / shortcut）
│   │   └── tools/                  离线测试、bag 录制与分析脚本
│   ├── 跟踪诊断_20261124/          跟踪误差分析（横向/航向偏差）与图表
│   ├── 新地图_20261124/            建图结果（map.yaml / map.pgm）
│   └── 示例_bag输出/               bag 分析报告示例
│
└── lab_3/                          实验 3：全局 RRT* + 人工势场法（APF）动态避障
    ├── 任务要求.txt
    ├── 代码说明.md
    ├── ros2_ws/
    │   ├── pubsub_package/pubsub_package/
    │   │   ├── global.py           持续重规划 + 激光动态障碍进入全局规划
    │   │   ├── local.py            前视点 + APF，60 Hz 局部控制
    │   │   └── planner/
    │   │       ├── rrt_star.py     沿用实验 2
    │   │       └── apf.py          人工势场法（引力 + 斥力 + 切向速度）
    │   └── tools/
    │       ├── test_apf.py         APF 纯局部场景仿真
    │       ├── test_apf_path.py    全局路径 + APF 动态避障仿真
    │       └── relocalizer.py      到点自动重定位
    └── 仿真检验_全局路径.png
```

## 各实验要点

### 实验 1：环境与机器人操作
- 在 Ubuntu 22.04 + ROS 2 Humble 下配置 PC 与 TurtleBot4（RPi4）之间的 DDS 通信；
- `configure_discovery.sh` 自动生成 Discovery Server 配置、IP 路由 systemd 服务，并写入 `~/.bashrc`。

### 实验 2：全局 RRT* 规划
| 模块 | 算法 | 关键点 |
|---|---|---|
| 全局 | RRT* | 15% goal bias、步长 0.4 m、邻域 0.9 m 内 choose-parent 与 rewire、视线 shortcut |
| 跟踪 | 前视 + Stanley | 0.4 m 前视点，最近路径段切线作航向误差，横向误差修正；大偏角时原地转向 |

- 碰撞检测：障碍点 KD-Tree + 线段 0.05 m 采样，安全距离 `robot_size + safe_dist`；
- 起点/终点落入障碍时自动就近调整；
- 本实验不做局部避障，路径前方有临时障碍时机器人不会绕开（实验 3 用 APF 解决）；
- `tools/test_planners.py` 不依赖 ROS，可离线验证 RRT*；
- `tools/bag_report.py` / `plot_bag.py` 从 ros2 bag 生成规划耗时、路径长度、速度曲线等报告数据与图。

### 实验 3：全局 RRT* + 局部 APF
- 全局路径仍由 RRT* 基于静态地图规划，并以约 2–3 s 周期持续重规划；
- 机器人 1.5 m 内的激光点作为动态障碍加入全局规划（TTL 8 s），路径未被阻挡时跳过重规划；
- 局部 APF：沿全局路径取 0.4 m 前视点作为引力目标，激光障碍产生斥力，叠加切向速度绕行；
- 工程细节：静态/动态障碍分离、`/map` Transient Local QoS、未定位不接受路径、AMCL 协方差保护、`/course_agv/stop` 急停服务、APF 力可视化箭头。

## 运行方式

```bash
cd lab_3/ros2_ws
colcon build
source install/setup.bash

# 定位（地图路径按实际保存位置修改）
ros2 launch turtlebot4_navigation localization.launch.py map:=/home/wth/map.yaml

# 全局 RRT*
ros2 run pubsub_package global_pub

# 局部 APF（实验 2 为简单路径跟踪）
ros2 run pubsub_package local_pub

# RViz
ros2 launch turtlebot4_viz view_robot.launch.py
```

RViz 中把 **2D Goal Pose** 的 Topic 改为 `/course_agv/goal`，先用 **2D Pose Estimate** 给初始位姿，再点目标。

离线测试（无需 ROS / 机器人）：

```bash
python3 lab_3/ros2_ws/tools/test_apf.py
python3 lab_3/ros2_ws/tools/test_apf_path.py
```

## ros2 bag 录制与分析

```bash
bash tools/record_bag.sh nav lab3_nav_run1     # global / nav / all 三种模式
python3 tools/bag_report.py ~/bags/lab3_nav_run1 --out ~/bags/lab3_nav_run1/report.md
python3 tools/plot_bag.py ~/bags/lab3_nav_run1
```

## 环境

- Ubuntu 22.04，ROS 2 Humble
- Python 3.10（依赖 `numpy`、`scipy`）
- TurtleBot4 Lite（真机 + Gazebo/Ignition 仿真）
