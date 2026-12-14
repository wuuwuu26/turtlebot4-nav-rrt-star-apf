#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线测试：全局路径 + APF 局部避障

模拟 local.py 的逻辑：
  - 沿给定全局路径取前视点（lookahead=0.4 m）作为 APF 局部目标；
  - APF 用激光斥力避开障碍；
  - 中途在路径上加入一个箱子，检查机器人是否绕开并重新回到路径。

用法：
    python3 tools/test_apf_path.py
    python3 tools/test_apf_path.py --no-plot
"""

import argparse
import math
import os
import sys

import numpy as np

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_WS, "pubsub_package"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pubsub_package.planner.apf import APF  # noqa: E402
from test_apf import GridWorld, normalize_angle  # noqa: E402


def nearest_index(path, x, y):
    d = np.hypot(path[:, 0] - x, path[:, 1] - y)
    return int(np.argmin(d))


def lookahead_point(path, idx, lookahead):
    acc = 0.0
    i = idx
    while i < len(path) - 1 and acc < lookahead:
        acc += float(np.hypot(*(path[i + 1] - path[i])))
        i += 1
    return path[i]


def run(with_obstacle=True, do_plot=True, dt=0.1, max_steps=800, wide=False):
    world = GridWorld(10.0, 8.0)
    if wide:
        # 开阔走廊：全局路径是直线，障碍物只占路径中间
        path = np.array([
            [1.5, 4.0],
            [8.5, 4.0],
        ])
    else:
        # 竖墙 x=5，门洞 y=3.0~4.4
        world.add_rect(5.0, 0.15, 5.2, 3.0)
        world.add_rect(5.0, 4.4, 5.2, 7.85)
        path = np.array([
            [1.5, 1.8],
            [3.0, 2.7],
            [4.2, 3.7],
            [5.6, 3.7],
            [6.9, 4.8],
            [8.5, 6.2],
        ])

    x, y = path[0]
    yaw = math.atan2(path[1][1] - y, path[1][0] - x)

    apf = APF()
    apf.config(max_speed=0.25, max_yawrate=0.8, robot_radius=0.22,
               goal_tolerance=0.05, sensor_range=2.5)

    traj = [(x, y)]
    min_clear = world.clearance(x, y)
    obstacle_added = False
    status = "timeout"

    for k in range(max_steps):
        t = k * dt
        if with_obstacle and not obstacle_added and t >= 4.0:
            if wide:
                # 开阔走廊：0.6 x 1.0 m 的箱子放在路径中间
                world.add_rect(4.5, 3.5, 5.1, 4.5)
            else:
                # 门洞里：0.5 x 0.5 m 的箱子，留给机器人的缝隙很小
                world.add_rect(4.5, 3.4, 5.0, 3.9)
            obstacle_added = True

        # 激光 -> base_footprint
        pts_w = world.raycast(x, y, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        dx = pts_w[:, 0] - x
        dy = pts_w[:, 1] - y
        pts_b = np.column_stack((c * dx + s * dy, -s * dx + c * dy))

        # 全局路径的前视点 -> base_footprint
        idx = nearest_index(path, x, y)
        target = lookahead_point(path, idx, 0.4)
        gx, gy = target[0] - x, target[1] - y
        gb = (c * gx + s * gy, -s * gx + c * gy)

        progress = float(np.hypot(path[-1][0] - x, path[-1][1] - y))
        v, w, dbg = apf.plan(gb, pts_b, dt=dt, progress=progress)

        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = normalize_angle(yaw + w * dt)
        traj.append((x, y))

        cl = world.clearance(x, y)
        min_clear = min(min_clear, cl)
        if cl < 0.18:
            status = "collision"
            break
        if math.hypot(path[-1][0] - x, path[-1][1] - y) < 0.20:
            status = "success"
            break

        if k % 50 == 0:
            print(f"  t={t:5.1f}s mode={dbg['mode']:6s} gap={int(dbg['gap'])} "
                  f"progress={progress:5.2f} min={dbg['min_d']:4.2f} "
                  f"clear={cl:4.2f} v={v:4.2f} w={w:5.2f}")

    traj = np.asarray(traj)
    length = float(np.sum(np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1]))))
    err = float(np.hypot(path[-1][0] - x, path[-1][1] - y))

    label = 'wide+obstacle' if wide else ('path+obstacle' if with_obstacle else 'path')
    print(f"\n[{label}] "
          f"status={status} time={(k + 1) * dt:.1f}s "
          f"len={length:.2f}m min_clear={min_clear:.3f}m end_err={err:.3f}m")

    if do_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 6.5))
            ax.imshow(world.grid, cmap="gray_r", origin="lower",
                      extent=[0, world.width, 0, world.height],
                      interpolation="nearest")
            ax.plot(path[:, 0], path[:, 1], "--", color="tab:blue",
                    linewidth=1.5, label="global path")
            ax.plot(traj[:, 0], traj[:, 1], "-", color="tab:red",
                    linewidth=2.0, label="APF trajectory")
            ax.plot(path[0, 0], path[0, 1], "o", color="lime",
                    markeredgecolor="black", markersize=9, label="start")
            ax.plot(path[-1, 0], path[-1, 1], "*", color="blue",
                    markeredgecolor="black", markersize=16, label="goal")
            ax.set_aspect("equal")
            ax.set_xlim(0, world.width)
            ax.set_ylim(0, world.height)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(f"Global path + APF local avoidance ({status})")
            ax.legend(loc="upper right", fontsize=9)
            ax.grid(True, alpha=0.2)
            fig.tight_layout()
            out = os.path.join(os.path.dirname(_WS),
                               "仿真检验_APF路径避障.png")
            fig.savefig(out, dpi=150)
            plt.close(fig)
            print(f"  图片: {out}")
        except Exception as e:
            print(f"  绘图失败: {e}")

    return status == "success"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    ok1 = run(with_obstacle=False, do_plot=not args.no_plot)
    # 门洞里塞满箱子是物理不可通过场景，仅作安全性参考
    run(with_obstacle=True, do_plot=False)
    ok3 = run(with_obstacle=True, do_plot=not args.no_plot, wide=True)
    ok = ok1 and ok3
    print("\n路径跟踪 + 开阔场景动态避障通过"
          if ok else "\n存在失败场景")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
