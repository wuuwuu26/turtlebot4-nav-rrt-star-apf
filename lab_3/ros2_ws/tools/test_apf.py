#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
APF 局部规划器离线测试（不需要 ROS / 机器人）

自己搭一个 2D 栅格地图 + 射线激光仿真，让机器人从起点朝目标运动，
检查 APF 是否能绕开障碍、穿过门洞，并统计：
  - 是否到达、用时、路径长度
  - 全程离障碍物的最小距离
  - 是否发生碰撞

用法：
    python3 tools/test_apf.py                # 跑全部场景
    python3 tools/test_apf.py door           # 只跑门洞场景
    python3 tools/test_apf.py --no-plot      # 不生成图片

图片输出到 lab_3/仿真检验_APF_<场景>.png
"""

import argparse
import math
import os
import sys

import numpy as np

# 让脚本能直接 import 包里的 APF
_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_WS, "pubsub_package"))

from pubsub_package.planner.apf import APF  # noqa: E402

from scipy.ndimage import distance_transform_edt  # noqa: E402


def normalize_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class GridWorld:
    def __init__(self, width, height, res=0.05):
        self.w = int(round(width / res))
        self.h = int(round(height / res))
        self.res = res
        self.width = width
        self.height = height
        self.grid = np.zeros((self.h, self.w), dtype=bool)
        self._add_border()
        self._update_dist()

    def _add_border(self, thickness=0.15):
        self.add_rect(0, 0, self.width, thickness)
        self.add_rect(0, self.height - thickness, self.width, self.height)
        self.add_rect(0, 0, thickness, self.height)
        self.add_rect(self.width - thickness, 0, self.width, self.height)

    def add_rect(self, x0, y0, x1, y1):
        c0 = max(0, int(round(x0 / self.res)))
        c1 = min(self.w, int(round(x1 / self.res)))
        r0 = max(0, int(round(y0 / self.res)))
        r1 = min(self.h, int(round(y1 / self.res)))
        if c1 > c0 and r1 > r0:
            self.grid[r0:r1, c0:c1] = True
            self._update_dist()

    def _update_dist(self):
        self.dist = distance_transform_edt(~self.grid) * self.res

    def clearance(self, x, y):
        c = int(x / self.res)
        r = int(y / self.res)
        if c < 0 or c >= self.w or r < 0 or r >= self.h:
            return 0.0
        return float(self.dist[r, c])

    def raycast(self, x, y, yaw, n_rays=240, max_range=2.5, step=0.05):
        """返回世界坐标系下的激光命中点。"""
        angles = yaw + np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
        ts = np.arange(step, max_range + 1e-9, step)
        pts = np.empty((n_rays, 2), dtype=float)

        for i, a in enumerate(angles):
            xs = x + ts * math.cos(a)
            ys = y + ts * math.sin(a)
            cols = (xs / self.res).astype(np.int32)
            rows = (ys / self.res).astype(np.int32)
            ok = (cols >= 0) & (cols < self.w) & (rows >= 0) & (rows < self.h)
            d = max_range
            if ok.any():
                occ = np.zeros(ts.shape, dtype=bool)
                occ[ok] = self.grid[rows[ok], cols[ok]]
                if occ.any():
                    idx = int(np.argmax(occ))
                    d = min(max_range, (idx + 1) * step)
            pts[i] = (x + d * math.cos(a), y + d * math.sin(a))
        return pts


def make_scenario(name):
    """返回 (world, start(x,y,yaw), goal(x,y), 说明)。"""
    if name == "box":
        w = GridWorld(8.0, 7.0)
        w.add_rect(3.2, 2.6, 4.4, 4.4)
        return w, (1.2, 3.5, 0.0), (6.8, 3.5), "单个方形障碍，必须绕行"

    if name == "door":
        w = GridWorld(10.0, 8.0)
        # 竖墙 x=5.0，中间留 1.4 m 门洞
        w.add_rect(5.0, 0.15, 5.2, 2.9)
        w.add_rect(5.0, 4.3, 5.2, 7.85)
        return w, (1.5, 1.8, 0.0), (8.5, 6.2), "目标在墙后，需要贴墙找到门洞"

    if name == "narrow":
        w = GridWorld(10.0, 8.0)
        # 门洞只有 0.9 m
        w.add_rect(5.0, 0.15, 5.2, 3.5)
        w.add_rect(5.0, 4.4, 5.2, 7.85)
        return w, (1.5, 1.8, 0.0), (8.5, 6.2), "窄门洞 0.9 m"

    if name == "utrap":
        w = GridWorld(10.0, 8.0)
        # U 形障碍，开口朝左；目标在 U 的右侧
        w.add_rect(5.0, 2.5, 5.2, 5.5)      # 底部
        w.add_rect(5.0, 2.5, 7.2, 2.7)      # 下臂
        w.add_rect(5.0, 5.3, 7.2, 5.5)      # 上臂
        return w, (1.5, 4.0, 0.0), (8.5, 4.0), "U 形陷阱，考验局部极小值恢复"

    raise ValueError(f"未知场景: {name}")


def run_scenario(name, do_plot=True, max_steps=3000, dt=0.1):
    world, start, goal, desc = make_scenario(name)
    x, y, yaw = start

    apf = APF()
    apf.reset()

    path = [(x, y)]
    modes = []
    min_clear = world.clearance(x, y)
    status = "timeout"
    goal_tol = apf.goal_tolerance

    for k in range(max_steps):
        # 激光（世界坐标） -> base_footprint
        pts_w = world.raycast(x, y, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        dx = pts_w[:, 0] - x
        dy = pts_w[:, 1] - y
        pts_b = np.column_stack((c * dx + s * dy, -s * dx + c * dy))

        gx = goal[0] - x
        gy = goal[1] - y
        gb = (c * gx + s * gy, -s * gx + c * gy)

        v, w, dbg = apf.plan(gb, pts_b, dt=dt)
        modes.append(dbg["mode"])

        # 单轮差速运动学
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = normalize_angle(yaw + w * dt)
        path.append((x, y))

        cl = world.clearance(x, y)
        min_clear = min(min_clear, cl)

        if cl < 0.18:
            status = "collision"
            break

        if math.hypot(goal[0] - x, goal[1] - y) < goal_tol:
            status = "success"
            break

        if k % 50 == 0:
            def _fmt(vec):
                return f"({vec[0]:+.2f},{vec[1]:+.2f})"
            print(f"  t={k * dt:5.1f}s  x=({x:4.2f},{y:4.2f}) yaw={math.degrees(yaw):6.1f}  "
                  f"mode={dbg['mode']:6s} side={dbg['side']:+d} gap={int(dbg['gap'])}  "
                  f"dg={dbg['dg']:5.2f}  min_laser={dbg['min_d']:5.2f}  "
                  f"clear={cl:4.2f}  v={v:4.2f} w={w:5.2f}")
            print(f"        F={_fmt(dbg['F'])} Fa={_fmt(dbg['Fa'])} "
                  f"Fr={_fmt(dbg['Fr'])} Ft={_fmt(dbg['Ft'])}")

    path = np.asarray(path)
    plen = float(np.sum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))
    final_err = float(math.hypot(goal[0] - x, goal[1] - y))
    result = {
        "name": name,
        "desc": desc,
        "status": status,
        "steps": k + 1,
        "time": (k + 1) * dt,
        "path_len": plen,
        "min_clear": min_clear,
        "final_err": final_err,
        "start": start,
        "goal": goal,
        "path": path,
        "modes": modes,
        "world": world,
    }

    print(f"\n[{name}] {desc}")
    print(f"  结果: {status}  用时 {result['time']:.1f} s  路径 {plen:.2f} m  "
          f"最小离障 {min_clear:.3f} m  终点误差 {final_err:.3f} m")
    follow_ratio = sum(1 for m in modes if m == "follow") / max(1, len(modes))
    print(f"  APF/贴墙/恢复 占比: "
          f"{modes.count('apf') / len(modes):.0%} / "
          f"{modes.count('follow') / len(modes):.0%} / "
          f"{modes.count('escape') / len(modes):.0%}")

    if do_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            _plot(result, plt)
        except Exception as e:
            print(f"  绘图失败: {e}")

    return result


def _plot(result, plt):
    world = result["world"]
    path = result["path"]
    goal = result["goal"]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(world.grid, cmap="gray_r", origin="lower",
              extent=[0, world.width, 0, world.height], interpolation="nearest")
    ax.plot(path[:, 0], path[:, 1], "-", color="tab:red", linewidth=1.8,
            label="APF trajectory")
    ax.plot(path[0, 0], path[0, 1], "o", color="lime", markeredgecolor="black",
            markersize=9, label="start")
    ax.plot(goal[0], goal[1], "*", color="blue", markeredgecolor="black",
            markersize=16, label="goal")
    ax.set_aspect("equal")
    ax.set_xlim(0, world.width)
    ax.set_ylim(0, world.height)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"APF local planner: {result['name']} ({result['status']})")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    out = os.path.join(os.path.dirname(_WS), f"仿真检验_APF_{result['name']}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  图片: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="all",
                    choices=["all", "box", "door", "narrow", "utrap"])
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()

    names = ["box", "door", "narrow", "utrap"] if args.scenario == "all" else [args.scenario]
    results = []
    for name in names:
        results.append(run_scenario(name, do_plot=not args.no_plot,
                                    max_steps=args.steps))

    print("\n================ 汇总 ================")
    print(f"{'场景':8s} {'结果':10s} {'用时(s)':>8s} {'路径(m)':>8s} {'最小离障(m)':>11s} {'终点误差(m)':>11s}")
    for r in results:
        print(f"{r['name']:8s} {r['status']:10s} {r['time']:8.1f} "
              f"{r['path_len']:8.2f} {r['min_clear']:11.3f} {r['final_err']:11.3f}")

    ok = all(r["status"] == "success" for r in results)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
