#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取 ros2 bag，生成实验报告用的图：
  1. 地图 + 全局路径（+ /odom 轨迹）   -> report_map_paths.png
  2. /cmd_vel 线速度/角速度曲线        -> report_cmd_vel.png（有 /cmd_vel 时）

用法：
    python3 plot_bag.py ~/bags/lab2_global_xxx
    python3 plot_bag.py ~/bags/lab2_global_xxx --outdir ~/bags/lab2_global_xxx/report
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def open_bag(uri):
    storage = rosbag2_py.StorageOptions(uri=uri, storage_id="sqlite3")
    conv = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr")
    reader = rosbag2_py.SequentialReader()
    reader.open(storage, conv)
    return reader


def occupancy_to_rgb(msg):
    w, h = msg.info.width, msg.info.height
    data = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
    rgb = np.full((h, w, 3), 200, dtype=np.uint8)   # unknown = gray
    rgb[data == 0] = (255, 255, 255)                # free = white
    rgb[data >= 50] = (0, 0, 0)                     # occupied = black
    return rgb, msg.info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    outdir = args.outdir or os.path.join(args.bag, "report")
    os.makedirs(outdir, exist_ok=True)

    reader = open_bag(args.bag)
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_classes = {name: get_message(typ) for name, typ in topic_types.items()}

    map_msg = None
    paths = []
    odom = []
    vels = []

    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic not in msg_classes:
            continue
        msg = deserialize_message(data, msg_classes[topic])
        if topic == "/map" and map_msg is None:
            map_msg = msg
        elif topic == "/course_agv/global_path":
            pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
            if pts:
                paths.append((t, pts))
        elif topic == "/odom":
            odom.append((t, msg.pose.pose.position.x, msg.pose.pose.position.y))
        elif topic == "/cmd_vel":
            vels.append((t, msg.linear.x, msg.angular.z))

    # ---------- 图 1：地图 + 路径 ----------
    if map_msg is not None:
        rgb, info = occupancy_to_rgb(map_msg)
        res = info.resolution
        ox = info.origin.position.x
        oy = info.origin.position.y
        extent = [ox, ox + info.width * res, oy, oy + info.height * res]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(rgb, extent=extent, origin="lower", interpolation="nearest", zorder=0)
        for i, (_, pts) in enumerate(sorted(paths, key=lambda p: p[0])):
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "-", color="red", linewidth=2.0, zorder=3,
                    label="global path" if i == 0 else None)
            ax.plot(xs[0], ys[0], "o", color="lime", markersize=8,
                    markeredgecolor="black", zorder=4,
                    label="start" if i == 0 else None)
            ax.plot(xs[-1], ys[-1], "*", color="blue", markersize=12,
                    markeredgecolor="black", zorder=4,
                    label="goal" if i == 0 else None)
        if odom:
            ax.plot([p[1] for p in odom], [p[2] for p in odom], "-",
                    color="deepskyblue", linewidth=1.0, zorder=2, label="odom")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title("Map and global path")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=9)
        fig.tight_layout()
        p1 = os.path.join(outdir, "report_map_paths.png")
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        print("saved", p1)
    else:
        print("bag 里没有 /map，跳过地图图")

    # ---------- 图 2：速度曲线 ----------
    if vels:
        t0 = vels[0][0]
        ts = [(t - t0) / 1e9 for t, _, _ in vels]
        vs = [v for _, v, _ in vels]
        ws = [w for _, _, w in vels]
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(ts, vs, color="tab:blue")
        axes[0].set_ylabel("linear.x (m/s)")
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(ts, ws, color="tab:orange")
        axes[1].set_ylabel("angular.z (rad/s)")
        axes[1].set_xlabel("time (s)")
        axes[1].grid(True, alpha=0.3)
        fig.suptitle("cmd_vel over time")
        fig.tight_layout()
        p2 = os.path.join(outdir, "report_cmd_vel.png")
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        print("saved", p2)
    else:
        print("bag 里没有 /cmd_vel，跳过速度图")


if __name__ == "__main__":
    main()
