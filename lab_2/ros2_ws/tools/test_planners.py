#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线测试 RRT* 与 DWA（不需要启动 ROS）

用法（在虚拟机里）：
    cd ~/lab2_ws
    PYTHONPATH=$PWD/src/pubsub_package python3 tools/test_planners.py
    # 可选：用真实保存的栅格地图测试 RRT*
    PYTHONPATH=$PWD/src/pubsub_package python3 tools/test_planners.py --map ~/map.yaml
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import KDTree

from pubsub_package.planner.rrt_star import RRT_star
from pubsub_package.planner.dwa import DWA, normalize_angle


# ----------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------
def line_points(x1, y1, x2, y2, step=0.05):
    """把一条线段离散成点，用来模拟墙"""
    n = max(2, int(math.hypot(x2 - x1, y2 - y1) / step) + 1)
    return [(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t) for t in np.linspace(0, 1, n)]


def box_points(cx, cy, r, step=0.05):
    """圆形障碍物离散成点"""
    pts = []
    for x in np.arange(cx - r, cx + r + 1e-9, step):
        for y in np.arange(cy - r, cy + r + 1e-9, step):
            if math.hypot(x - cx, y - cy) <= r:
                pts.append((x, y))
    return pts


def min_dist_to_obs(points, obstacles):
    if len(obstacles) == 0:
        return float('inf')
    tree = KDTree(np.asarray(obstacles))
    d, _ = tree.query(np.asarray(points))
    return float(np.min(d))


def check_path(path, obstacles, clearance, step=0.01):
    """对整条路径按 step 采样，返回 (是否安全, 最小距离)"""
    samples = []
    for (x1, y1), (x2, y2) in zip(path[:-1], path[1:]):
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / step) + 1)
        t = np.linspace(0, 1, n)
        samples.extend(zip(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    dmin = min_dist_to_obs(samples, obstacles)
    return dmin >= clearance - 0.02, dmin


# ----------------------------------------------------------------------
# 测试 1：RRT* 合成地图
# ----------------------------------------------------------------------
def test_rrt_star():
    print("=" * 60)
    print("测试 1：RRT* 合成地图")
    obstacles = []
    # 外墙
    obstacles += line_points(0.0, 0.0, 10.0, 0.0)
    obstacles += line_points(0.0, 8.0, 10.0, 8.0)
    obstacles += line_points(0.0, 0.0, 0.0, 8.0)
    obstacles += line_points(10.0, 0.0, 10.0, 8.0)
    # 中间隔墙，留 1 m 门洞（y 3.5~4.5）
    obstacles += line_points(5.0, 0.0, 5.0, 3.5)
    obstacles += line_points(5.0, 4.5, 5.0, 8.0)
    # 两个箱子
    obstacles += box_points(3.0, 5.5, 0.4)
    obstacles += box_points(7.5, 2.5, 0.4)

    planner = RRT_star(minx=0.0, maxx=10.0, miny=0.0, maxy=8.0,
                       obstacles=obstacles + [(-9999.0, -9999.0)],
                       robot_size=0.15, safe_dist=0.05,
                       step_size=0.4, goal_sample_rate=0.15,
                       max_iter=4000, max_time=3.0, seed=1)

    # 起点 -> 终点的直线会撞上 x=5 的隔墙（必须从 y≈4 的门洞绕过去）
    start = (1.0, 1.0)
    goal = (9.0, 2.0)
    t0 = time.time()
    ok, path = planner.plan(*start, *goal)
    dt = time.time() - t0

    print(f"  规划结果: {ok}, 用时 {dt:.2f} s, 路径点数 {len(path)}")
    assert ok, "RRT* 没找到路径"
    assert math.hypot(path[0][0] - start[0], path[0][1] - start[1]) < 1e-6, "路径起点不对"
    assert math.hypot(path[-1][0] - goal[0], path[-1][1] - goal[1]) < 1e-6, "路径终点不对"

    safe, dmin = check_path(path, obstacles, planner.clearance)
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:]))
    print(f"  路径长度 {length:.2f} m, 离障碍物最近 {dmin:.3f} m (要求 >= {planner.clearance:.2f})")
    assert safe, f"路径离障碍物太近: {dmin:.3f} m"
    print("  ✅ RRT* 通过")

    # 起终点被障碍物挡住的情况：应自动就近调整
    ok2, path2 = planner.plan(3.0, 5.5, 9.0, 7.0)   # 起点在箱子里
    print(f"  起点在障碍物内的用例: {ok2}, 调整后起点 {path2[0] if path2 else None}")
    assert ok2, "起点在障碍物内时应该能就近调整起点"
    return path


# ----------------------------------------------------------------------
# 测试 2：DWA 闭环仿真
# ----------------------------------------------------------------------
def run_dwa_case(name, start, goal, obstacles, steps=400):
    print("-" * 60)
    print(f"测试 2：DWA 闭环仿真 —— {name}")
    dwa = DWA()
    dwa.config(max_speed=0.5, max_yawrate=0.5, base=0.2)

    x, y, yaw = start
    v, w = 0.0, 0.0
    min_d = float('inf')
    obs = np.asarray(obstacles, dtype=float).reshape(-1, 2)
    obs = np.vstack([obs, [[100.0, 100.0]]])   # 与框架一致的占位点

    arrived = False
    for step in range(steps):
        # 目标 / 障碍物转换到 base_footprint 坐标系
        dx = goal[0] - x
        dy = goal[1] - y
        c, s = math.cos(-yaw), math.sin(-yaw)
        goal_local = (c * dx - s * dy, s * dx + c * dy)
        rel = obs - np.array([x, y])
        obs_local = np.column_stack((c * rel[:, 0] - s * rel[:, 1],
                                     s * rel[:, 0] + c * rel[:, 1]))

        v, w = dwa.planning((0.0, 0.0, 0.0), (v, w), goal_local, obs_local.tolist())

        x += v * math.cos(yaw) * 0.1
        y += v * math.sin(yaw) * 0.1
        yaw = normalize_angle(yaw + w * 0.1)

        # 每步都记录离障碍物的距离（排除占位点）
        d = min_dist_to_obs([(x, y)], obstacles)
        min_d = min(min_d, d)
        if d < 0.2 - 0.02:
            print(f"  ❌ 第 {step} 步撞上障碍: ({x:.2f}, {y:.2f}), 距离 {d:.3f}")
            assert False, "DWA 撞到障碍物"

        if math.hypot(goal[0] - x, goal[1] - y) < 0.3:
            arrived = True
            break

    dist = math.hypot(goal[0] - x, goal[1] - y)
    print(f"  步数 {step + 1}, 终点误差 {dist:.2f} m, 全程离障碍最近 {min_d:.3f} m")
    assert arrived, f"没到达目标，剩余 {dist:.2f} m"
    print(f"  ✅ DWA 通过（{name}）")


def test_dwa():
    # 场景 1：前方偏右一个圆柱障碍，需要绕过去
    obs = box_points(2.0, 0.6, 0.35)
    obs += line_points(0.0, 1.5, 5.0, 1.5)     # 一侧墙
    run_dwa_case("绕开前方障碍", start=(0.0, 0.0, 0.0), goal=(4.0, 0.0), obstacles=obs)

    # 场景 2：障碍物正对前方，考验减速/绕行
    obs = box_points(1.5, 0.0, 0.3)
    run_dwa_case("正前方障碍", start=(0.0, 0.0, 0.0), goal=(4.0, 0.0), obstacles=obs, steps=600)


# ----------------------------------------------------------------------
# 测试 3（可选）：用真实保存的栅格地图跑 RRT*
# ----------------------------------------------------------------------
def load_pgm(path):
    with open(path, 'rb') as f:
        data = f.read()
    # P5 头：P5\n<width> <height>\n<maxval>\n
    parts = data.split(b'\n', 3)
    assert parts[0].strip() == b'P5', "只支持 P5 格式的 pgm"
    w, h = [int(x) for x in parts[1].split()]
    maxval = int(parts[2])
    img = np.frombuffer(parts[3], dtype=np.uint8)[:w * h].reshape((h, w))
    return img, maxval


def test_real_map(yaml_path):
    import yaml
    print("=" * 60)
    print(f"测试 3：真实地图 {yaml_path}")
    with open(yaml_path, 'r') as f:
        meta = yaml.safe_load(f)
    pgm = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), meta['image'])
    img, maxval = load_pgm(pgm)
    h, w = img.shape
    res = float(meta['resolution'])
    ox, oy = meta['origin'][0], meta['origin'][1]
    print(f"  地图 {w}x{h}, 分辨率 {res}, origin=({ox}, {oy})")

    # pgm 约定：黑色(0)=占据，白色(255)=空闲，灰色(205)=未知
    occ = np.argwhere(img < 128)
    unknowns = np.argwhere((img > 128) & (img < 250))
    # 与 global.py 一致：未知栅格也当作障碍
    all_obs = np.vstack([occ, unknowns]) if len(unknowns) else occ
    obstacles = [(ox + c * res, oy + (h - 1 - r) * res) for r, c in all_obs]

    planner = RRT_star(minx=ox, maxx=ox + w * res, miny=oy, maxy=oy + h * res,
                       obstacles=obstacles, robot_size=0.15, safe_dist=res,
                       step_size=0.4, max_iter=6000, max_time=5.0, seed=2)
    # 找两个相距较远的空闲点
    free = np.argwhere(img > 250)
    free_xy = [(ox + c * res, oy + (h - 1 - r) * res) for r, c in free]
    if len(free_xy) < 2:
        print("  ⚠️ 地图里没有足够的空闲栅格，跳过")
        return
    start = free_xy[len(free_xy) // 10]
    goal = free_xy[len(free_xy) * 9 // 10]
    t0 = time.time()
    ok, path = planner.plan(*start, *goal)
    print(f"  起点 {tuple(round(v, 2) for v in start)} -> 终点 {tuple(round(v, 2) for v in goal)}")
    print(f"  规划结果 {ok}, 用时 {time.time() - t0:.2f} s, 路径点数 {len(path)}")
    if ok:
        safe, dmin = check_path(path, obstacles, planner.clearance, step=res)
        print(f"  离障碍物最近 {dmin:.3f} m (要求 >= {planner.clearance:.2f})")
        assert safe, "真实地图上路径离障碍物太近"
    print("  ✅ 真实地图测试结束")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', default=None, help='map.yaml 路径（可选，做真实地图测试）')
    args = parser.parse_args()

    test_rrt_star()
    test_dwa()
    if args.map:
        test_real_map(args.map)
    print("=" * 60)
    print("全部测试通过 ✅")


if __name__ == '__main__':
    main()
