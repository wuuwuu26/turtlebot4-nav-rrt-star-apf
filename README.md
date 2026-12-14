# TurtleBot4 Navigation: RRT\* Global Planning + APF Obstacle Avoidance

**English** | [中文](README.zh-CN.md)

Coursework and reports for mobile robot navigation on **TurtleBot4** (ROS 2 Humble). The three labs build up one complete navigation stack:

**Global planning (RRT\*) → Path following → Artificial Potential Field (APF) dynamic obstacle avoidance → ros2 bag recording and analysis**

## Repository layout

```
.
├── lab_1/                          Lab 1: environment setup and robot operation
│   ├── 机器人学2强化训练与实践（环境安装与机器人操作指南）.pdf   (setup guide, Chinese)
│   └── turtlebot4_discovery/       TurtleBot4 Fast DDS discovery server setup
│       ├── configure_discovery.sh      One-shot setup (IP, Discovery Server, routing)
│       ├── setup.bash                  ROS environment variables
│       ├── fastdds_discovery_super_client.xml
│       ├── ip_route.sh / ip_route.service   Adds the RPi4 route on boot
│       └── navigation_launch.py / localization_launch.py   Nav2 launch files
│
├── lab_2/                          Lab 2: global RRT* path planning
│   ├── 任务要求.txt                Assignment brief (Chinese)
│   ├── 代码说明.md                 Design and tuning notes (Chinese)
│   ├── 实验报告.html / .pdf        Lab report (Chinese)
│   ├── ros2_ws/                    ROS 2 workspace
│   │   ├── pubsub_package/pubsub_package/
│   │   │   ├── global.py           Global planner node: /map + goal -> /course_agv/global_path
│   │   │   ├── local.py            Path follower: lookahead + Stanley -> /cmd_vel
│   │   │   └── planner/
│   │   │       └── rrt_star.py     RRT* (goal bias / choose-parent / rewire / shortcut)
│   │   └── tools/                  Offline tests, bag recording and analysis scripts
│   ├── 跟踪诊断_20261124/          Tracking error analysis (lateral / heading) and plots
│   ├── 新地图_20261124/            Saved map (map.yaml / map.pgm)
│   └── 示例_bag输出/               Sample bag analysis output
│
└── lab_3/                          Lab 3: global RRT* + APF dynamic obstacle avoidance
    ├── 任务要求.txt                Assignment brief (Chinese)
    ├── 代码说明.md                 Design and tuning notes (Chinese)
    ├── ros2_ws/
    │   ├── pubsub_package/pubsub_package/
    │   │   ├── global.py           Continuous replanning + laser obstacles in the global planner
    │   │   ├── local.py            Lookahead target + APF, 60 Hz local control
    │   │   └── planner/
    │   │       ├── rrt_star.py     Same as Lab 2
    │   │       └── apf.py          Artificial Potential Field (attractive + repulsive + tangential)
    │   └── tools/
    │       ├── test_apf.py         APF-only scenario simulation
    │       ├── test_apf_path.py    Global path + APF dynamic avoidance simulation
    │       └── relocalizer.py      Auto relocalization on arrival
    └── 仿真检验_全局路径.png         Simulation check of the global path
```

## Labs at a glance

### Lab 1: environment and robot operation
- Sets up DDS communication between the PC and the TurtleBot4 (RPi4) on Ubuntu 22.04 + ROS 2 Humble;
- `configure_discovery.sh` generates the Discovery Server config, installs the IP-route systemd service and writes it into `~/.bashrc`.

### Lab 2: global RRT* planning
| Module | Algorithm | Key points |
|---|---|---|
| Global | RRT* | 15% goal bias, 0.4 m step, choose-parent and rewire within a 0.9 m neighbourhood, line-of-sight shortcut |
| Tracking | Lookahead + Stanley | 0.4 m lookahead point, heading error from the nearest path segment's tangent, lateral error correction, in-place turn on large heading error |

- Collision checking: KD-tree over obstacle points + 0.05 m line sampling, clearance `robot_size + safe_dist`;
- Start/goal inside an obstacle is moved to the nearest free point automatically;
- No local obstacle avoidance in this lab — a temporary obstacle blocks the robot (solved with APF in Lab 3);
- `tools/test_planners.py` verifies RRT* offline, without ROS;
- `tools/bag_report.py` / `plot_bag.py` turn a ros2 bag into planning time, path length and velocity plots.

### Lab 3: global RRT* + local APF
- The global path is still planned by RRT* on the static map and replanned every ~2–3 s;
- Laser points within 1.5 m become dynamic obstacles for the global planner (TTL 8 s); replanning is skipped while the current path is still clear;
- Local APF: a 0.4 m lookahead point on the global path is the attractive goal, laser obstacles generate repulsion, and a tangential component steers the robot around them;
- Engineering details: static/dynamic obstacle separation, Transient Local QoS on `/map`, no path accepted before localization, AMCL covariance guard, `/course_agv/stop` service, APF force markers in RViz.

## Running

```bash
cd lab_3/ros2_ws
colcon build
source install/setup.bash

# Localization (adjust the map path)
ros2 launch turtlebot4_navigation localization.launch.py map:=/home/wth/map.yaml

# Global RRT*
ros2 run pubsub_package global_pub

# Local APF (simple path follower in Lab 2)
ros2 run pubsub_package local_pub

# RViz
ros2 launch turtlebot4_viz view_robot.launch.py
```

In RViz, change the **2D Goal Pose** topic to `/course_agv/goal`, set the initial pose with **2D Pose Estimate**, then click a goal.

Offline tests (no ROS / robot needed):

```bash
python3 lab_3/ros2_ws/tools/test_apf.py
python3 lab_3/ros2_ws/tools/test_apf_path.py
```

## ros2 bag recording and analysis

```bash
bash tools/record_bag.sh nav lab3_nav_run1     # modes: global / nav / all
python3 tools/bag_report.py ~/bags/lab3_nav_run1 --out ~/bags/lab3_nav_run1/report.md
python3 tools/plot_bag.py ~/bags/lab3_nav_run1
```

## Environment

- Ubuntu 22.04, ROS 2 Humble
- Python 3.10 (`numpy`, `scipy`)
- TurtleBot4 Lite (real robot and Gazebo/Ignition simulation)
