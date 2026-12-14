#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RRT* 全局路径规划器

输入：地图边界、障碍物点集（栅格地图中的占据/未知栅格中心）、起点、目标点
输出：一条从起点到目标点的无碰撞折线路径

实现要点：
  1. 在自由空间随机采样，向采样点方向"生长"一条长度为 step_size 的边；
  2. 在半径 search_radius 内为新节点选择代价最小的父节点（choose parent）；
  3. 新节点加入后对邻域节点做 rewiring，把能通过新节点缩短代价的节点挂到新节点下面；
  4. 采样以 goal_sample_rate 的概率直接取目标点（goal bias），加速收敛；
  5. 找到可行路径后用贪心 shortcut 去掉多余的折点。
"""

import math
import random
import time

import numpy as np
from scipy.spatial import KDTree


class Node:
    def __init__(self, x, y, cost, parent):
        """
        Define the nodes of tree

        :param x: the x coordinate of node
        :param y: the y coordinate of node
        :param parent: the sequence number of the parent node (if none, set to -1)
        """
        self.x = x
        self.y = y
        self.cost = cost
        self.parent = parent


class RRT_star:
    def __init__(self, minx, maxx, miny, maxy, obstacles,
                 robot_size=0.15, safe_dist=0.05,
                 step_size=0.4, goal_sample_rate=0.15, max_iter=4000,
                 search_radius=0.9, goal_tolerance=0.35, max_time=3.0,
                 shortcut_lookahead=40, seed=None):
        """
        :param minx/maxx/miny/maxy: 地图范围（米）
        :param obstacles: [(x, y), ...] 障碍物点（栅格中心）
        :param robot_size: 机器人半径（膨胀半径的一部分）
        :param safe_dist: 额外安全距离（一般取一个栅格分辨率）
        :param step_size: 树每次生长的步长（米）
        :param goal_sample_rate: 直接采样目标点的概率
        :param max_iter: 最大迭代次数
        :param search_radius: 选父节点 / rewiring 的搜索半径
        :param goal_tolerance: 与目标距离小于该值时尝试直接连接目标
        :param max_time: 单次规划的时间上限（秒）
        :param shortcut_lookahead: 路径 shortcut 时每次最多向前看的节点数
        :param seed: 随机种子，None 表示每次不同
        """
        self.minx = float(minx)
        self.maxx = float(maxx)
        self.miny = float(miny)
        self.maxy = float(maxy)

        obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 2)
        if obstacles.size == 0:
            obstacles = np.array([[-9999.0, -9999.0]])
        self.obstacles = obstacles
        self.kd_tree = KDTree(self.obstacles)

        # 离障碍物的最小安全距离：机器人半径 + 膨胀量
        self.clearance = float(robot_size) + float(safe_dist)
        # 碰撞检测时沿线段采样的间隔（不超过一个栅格）
        self.sample_step = max(0.05, float(safe_dist))

        self.step_size = float(step_size)
        self.goal_sample_rate = float(goal_sample_rate)
        self.max_iter = int(max_iter)
        self.search_radius = float(search_radius)
        self.goal_tolerance = float(goal_tolerance)
        self.max_time = float(max_time)
        self.shortcut_lookahead = int(shortcut_lookahead)
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------
    # 碰撞检测
    # ------------------------------------------------------------------
    def _in_bounds(self, x, y):
        return (self.minx <= x <= self.maxx) and (self.miny <= y <= self.maxy)

    def _point_free(self, x, y):
        """点到最近障碍物的距离大于安全距离"""
        dist, _ = self.kd_tree.query((x, y))
        return dist >= self.clearance

    def _segment_free(self, x1, y1, x2, y2):
        """线段上所有采样点到障碍物的距离都大于安全距离"""
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1e-9:
            return self._point_free(x1, y1)
        n = max(2, int(math.ceil(length / self.sample_step)) + 1)
        t = np.linspace(0.0, 1.0, n)
        pts = np.column_stack((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
        dist, _ = self.kd_tree.query(pts)
        return bool(np.all(dist >= self.clearance))

    def _nearest_free_point(self, x, y, radius=None):
        """起点/终点落在障碍物里时，就近找一个自由点替代（半径内搜索）"""
        r = float(radius) if radius is not None else max(0.4, 2.0 * self.goal_tolerance)
        best = None
        best_d = float("inf")
        for dx in np.arange(-r, r + 1e-9, self.sample_step):
            for dy in np.arange(-r, r + 1e-9, self.sample_step):
                d = math.hypot(dx, dy)
                if d > r or d >= best_d:
                    continue
                px, py = x + dx, y + dy
                if self._in_bounds(px, py) and self._point_free(px, py):
                    best = (px, py)
                    best_d = d
        if best is None:
            return None, None
        return best

    def _sample_informed(self, sx, sy, gx, gy, c_best):
        """
        Informed RRT*：已找到长度为 c_best 的路径后，
        只在以起点、终点为焦点的椭圆内采样，加快收敛、改善路径
        """
        c_min = math.hypot(gx - sx, gy - sy)
        if c_best <= c_min + 1e-9:
            return gx, gy
        a = c_best / 2.0
        b = math.sqrt(max(c_best * c_best - c_min * c_min, 0.0)) / 2.0
        r = math.sqrt(self.rng.random())
        theta = self.rng.uniform(-math.pi, math.pi)
        px = r * math.cos(theta) * a
        py = r * math.sin(theta) * b
        ang = math.atan2(gy - sy, gx - sx)
        ca, sa = math.cos(ang), math.sin(ang)
        cx = (sx + gx) / 2.0
        cy = (sy + gy) / 2.0
        return cx + ca * px - sa * py, cy + sa * px + ca * py

    @staticmethod
    def _steer(fx, fy, tx, ty, step):
        dx = tx - fx
        dy = ty - fy
        d = math.hypot(dx, dy)
        if d <= step:
            return tx, ty
        return fx + dx / d * step, fy + dy / d * step

    # ------------------------------------------------------------------
    # 主函数
    # ------------------------------------------------------------------
    def plan(self, sx, sy, gx, gy):
        """
        :return: (is_found, path)，path 为 [(x, y), ...]，起点在前、目标点在最后
        """
        sx, sy, gx, gy = float(sx), float(sy), float(gx), float(gy)

        if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
            return False, []

        if not self._point_free(sx, sy):
            sx, sy = self._nearest_free_point(sx, sy)
            if sx is None:
                return False, []
        if not self._point_free(gx, gy):
            gx, gy = self._nearest_free_point(gx, gy)
            if gx is None:
                return False, []

        # 起点和目标直接可见时不用建树
        if self._segment_free(sx, sy, gx, gy):
            return True, [(sx, sy), (gx, gy)]

        cap = self.max_iter + 2
        xs = np.zeros(cap)
        ys = np.zeros(cap)
        costs = np.zeros(cap)
        parents = np.full(cap, -1, dtype=int)
        xs[0], ys[0] = sx, sy
        n = 1

        goal_parent = -1
        goal_cost = float("inf")
        goal_time = None
        t0 = time.time()
        radius2 = self.search_radius * self.search_radius

        for _ in range(self.max_iter):
            now = time.time()
            if now - t0 > self.max_time:
                break
            # 已经找到目标后，再花最多 1.0 s 做 Informed 优化
            if goal_time is not None and now - goal_time > 1.0:
                break

            # 1) 采样：找到第一条路径后用 Informed 椭圆采样，否则均匀采样
            if self.rng.random() < self.goal_sample_rate:
                rx, ry = gx, gy
            elif goal_parent >= 0:
                rx, ry = self._sample_informed(sx, sy, gx, gy, goal_cost)
                if not self._in_bounds(rx, ry):
                    rx = self.rng.uniform(self.minx, self.maxx)
                    ry = self.rng.uniform(self.miny, self.maxy)
            else:
                rx = self.rng.uniform(self.minx, self.maxx)
                ry = self.rng.uniform(self.miny, self.maxy)

            # 2) 找最近节点并生长
            d2 = (xs[:n] - rx) ** 2 + (ys[:n] - ry) ** 2
            i_near = int(np.argmin(d2))
            nx, ny = self._steer(xs[i_near], ys[i_near], rx, ry, self.step_size)

            if not self._in_bounds(nx, ny):
                continue
            if not self._point_free(nx, ny):
                continue
            if not self._segment_free(xs[i_near], ys[i_near], nx, ny):
                continue

            # 3) 在邻域内选代价最小的父节点
            d2n = (xs[:n] - nx) ** 2 + (ys[:n] - ny) ** 2
            near = np.nonzero(d2n <= radius2)[0]

            best_parent = i_near
            best_cost = costs[i_near] + math.sqrt(d2n[i_near])
            for j in near:
                j = int(j)
                c = costs[j] + math.sqrt(d2n[j])
                if c + 1e-9 < best_cost and self._segment_free(xs[j], ys[j], nx, ny):
                    best_parent = j
                    best_cost = c

            idx = n
            xs[idx], ys[idx] = nx, ny
            costs[idx] = best_cost
            parents[idx] = best_parent
            n += 1

            # 4) rewiring：把邻域节点的父节点改成新节点（如果更短）
            for j in near:
                j = int(j)
                c = best_cost + math.sqrt(d2n[j])
                if c + 1e-9 < costs[j] and self._segment_free(nx, ny, xs[j], ys[j]):
                    costs[j] = c
                    parents[j] = idx

            # 5) 离目标足够近时尝试直接连接
            dg = math.hypot(nx - gx, ny - gy)
            if dg <= self.goal_tolerance and best_cost + dg < goal_cost:
                if self._segment_free(nx, ny, gx, gy):
                    goal_cost = best_cost + dg
                    goal_parent = idx
                    if goal_time is None:
                        goal_time = now

        if goal_parent < 0:
            return False, []

        # 回溯路径
        path = [(gx, gy)]
        j = goal_parent
        while j != -1:
            path.append((float(xs[j]), float(ys[j])))
            j = int(parents[j])
        path.reverse()

        # 去掉多余的折点，再做贝塞尔圆角平滑（考虑机器人转弯）
        path = self._shortcut(path)
        path = self._smooth_path(path)
        return True, path

    def _shortcut(self, path):
        """贪心 shortcut：从一个点出发，沿路径尽量往后连，直到视线被挡"""
        if len(path) <= 2:
            return path
        result = [path[0]]
        i = 0
        last = len(path) - 1
        while i < last:
            j = min(last, i + self.shortcut_lookahead)
            while j > i + 1 and not self._segment_free(
                    path[i][0], path[i][1], path[j][0], path[j][1]):
                j -= 1
            result.append(path[j])
            i = j
        return result

    # ------------------------------------------------------------------
    # 路径平滑：二次贝塞尔圆角，减少机器人转弯时的跟踪偏差
    # ------------------------------------------------------------------
    def _smooth_path(self, path, radius=0.6):
        if len(path) < 3:
            return path
        # 如果平滑后碰撞，就逐步减小圆角半径
        for attempt in range(4):
            r = radius / (2.0 ** attempt)
            smoothed = self._bezier_round(path, r)
            if self._path_collision_free(smoothed):
                return smoothed
        return path

    @staticmethod
    def _bezier_round(path, r):
        """把每个内部折点替换成一段二次贝塞尔圆角"""
        out = [path[0]]
        for i in range(1, len(path) - 1):
            p0 = path[i - 1]
            p1 = path[i]
            p2 = path[i + 1]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 < 1e-6 or l2 < 1e-6:
                continue
            rr = min(r, 0.5 * l1, 0.5 * l2)
            ax = p1[0] - v1x / l1 * rr
            ay = p1[1] - v1y / l1 * rr
            bx = p1[0] + v2x / l2 * rr
            by = p1[1] + v2y / l2 * rr
            n = max(5, int(rr / 0.05))
            for t in np.linspace(0.0, 1.0, n):
                x = (1 - t) ** 2 * ax + 2 * (1 - t) * t * p1[0] + t * t * bx
                y = (1 - t) ** 2 * ay + 2 * (1 - t) * t * p1[1] + t * t * by
                out.append((x, y))
        out.append(path[-1])
        return out

    def _path_collision_free(self, path):
        for (x1, y1), (x2, y2) in zip(path[:-1], path[1:]):
            if not self._segment_free(x1, y1, x2, y2):
                return False
        return True
