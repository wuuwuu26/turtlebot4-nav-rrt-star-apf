#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取 ros2 bag，生成实验报告需要的统计信息（Markdown + 终端输出）。

用法：
    python3 bag_report.py ~/bags/lab2_global_xxx
    python3 bag_report.py ~/bags/lab2_global_xxx --out ~/bags/lab2_global_xxx/report.md

统计内容：
  - 各话题消息数、时长、频率
  - 每个目标点的规划耗时（目标消息 -> 全局路径消息）
  - 路径点数、路径长度、终点误差
  - /cmd_vel 速度统计（如果录了）
  - /odom 行驶距离（如果录了）
  - /map 尺寸与分辨率
"""

import argparse
import math
import os
from collections import OrderedDict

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


def path_length(poses):
    total = 0.0
    for a, b in zip(poses[:-1], poses[1:]):
        pa, pb = a.pose.position, b.pose.position
        total += math.hypot(pa.x - pb.x, pa.y - pb.y)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", help="bag 目录")
    ap.add_argument("--out", default=None, help="Markdown 输出路径")
    args = ap.parse_args()

    reader = open_bag(args.bag)
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_classes = {name: get_message(typ) for name, typ in topic_types.items()}

    counts = OrderedDict((name, 0) for name in topic_types)
    first_t, last_t = {}, {}
    goals, paths, vels, odom = [], [], [], []
    map_info = None

    while reader.has_next():
        topic, data, t = reader.read_next()
        counts[topic] = counts.get(topic, 0) + 1
        first_t.setdefault(topic, t)
        last_t[topic] = t
        if topic not in msg_classes:
            continue
        msg = deserialize_message(data, msg_classes[topic])

        if topic == "/course_agv/goal":
            goals.append((t, msg.pose.position.x, msg.pose.position.y, msg.header.frame_id))
        elif topic == "/course_agv/global_path":
            poses = msg.poses
            if poses:
                paths.append({
                    "t": t,
                    "n": len(poses),
                    "len": path_length(poses),
                    "start": (poses[0].pose.position.x, poses[0].pose.position.y),
                    "end": (poses[-1].pose.position.x, poses[-1].pose.position.y),
                    "frame": msg.header.frame_id,
                })
        elif topic == "/cmd_vel":
            vels.append((t, msg.linear.x, msg.angular.z))
        elif topic == "/odom":
            odom.append((t, msg.pose.pose.position.x, msg.pose.pose.position.y))
        elif topic == "/map" and map_info is None:
            map_info = msg.info

    all_t = [t for t in list(first_t.values()) + list(last_t.values())]
    duration = (max(all_t) - min(all_t)) / 1e9 if all_t else 0.0

    lines = []
    add = lines.append

    add("# ros2 bag 实验报告数据")
    add("")
    add(f"- bag: `{os.path.abspath(args.bag)}`")
    add(f"- 总时长: **{duration:.2f} s**")
    add("")

    add("## 1. 话题统计")
    add("")
    add("| 话题 | 类型 | 消息数 | 时长 (s) | 平均频率 (Hz) |")
    add("|---|---|---:|---:|---:|")
    for name, cnt in counts.items():
        d = (last_t.get(name, 0) - first_t.get(name, 0)) / 1e9
        rate = (cnt - 1) / d if d > 1e-9 and cnt > 1 else 0.0
        add(f"| `{name}` | `{topic_types.get(name, '?')}` | {cnt} | {d:.2f} | {rate:.1f} |")
    add("")

    if map_info is not None:
        add("## 2. 地图")
        add("")
        add(f"- 尺寸: {map_info.width} × {map_info.height} 格")
        add(f"- 分辨率: {map_info.resolution:.3f} m/格")
        add(f"- 物理尺寸: {map_info.width * map_info.resolution:.2f} × "
            f"{map_info.height * map_info.resolution:.2f} m")
        add("")

    add("## 3. 全局规划")
    add("")
    if not goals:
        add("（bag 里没有 `/course_agv/goal`）")
    else:
        paths_sorted = sorted(paths, key=lambda p: p["t"])
        used = [False] * len(paths_sorted)
        add("| # | 目标 (x, y) | 规划耗时 (s) | 路径点数 | 路径长度 (m) | 终点误差 (m) |")
        add("|---:|---|---:|---:|---:|---:|")
        total_lat = []
        for i, g in enumerate(sorted(goals)):
            t_g, gx, gy = g[0], g[1], g[2]
            match = None
            for k, p in enumerate(paths_sorted):
                if not used[k] and p["t"] >= t_g:
                    match = k
                    break
            if match is None:
                add(f"| {i + 1} | ({gx:.2f}, {gy:.2f}) | – | – | – | – |")
                continue
            used[match] = True
            p = paths_sorted[match]
            lat = (p["t"] - t_g) / 1e9
            total_lat.append(lat)
            err = math.hypot(p["end"][0] - gx, p["end"][1] - gy)
            add(f"| {i + 1} | ({gx:.2f}, {gy:.2f}) | {lat:.3f} | {p['n']} | "
                f"{p['len']:.2f} | {err:.3f} |")
        add("")
        if total_lat:
            add(f"- 平均规划耗时: **{sum(total_lat) / len(total_lat):.3f} s**，"
                f"最大 {max(total_lat):.3f} s")
        add(f"- 关键点: 规划耗时是「收到目标 -> 收到全局路径」的 bag 时间差，"
            f"包含通信和算法耗时。")
    add("")

    if vels:
        add("## 4. 速度指令 /cmd_vel")
        add("")
        vs = [abs(v[1]) for v in vels]
        ws = [abs(v[2]) for v in vels]
        moving = [v for v in vs if v > 0.01]
        add(f"- 样本数: {len(vels)}")
        add(f"- 最大线速度: {max(vs):.3f} m/s，平均（运动时）: "
            f"{(sum(moving) / len(moving)) if moving else 0:.3f} m/s")
        add(f"- 最大角速度: {max(ws):.3f} rad/s")
        add("")

    if odom:
        dist = 0.0
        for a, b in zip(odom[:-1], odom[1:]):
            dist += math.hypot(b[1] - a[1], b[2] - a[2])
        add("## 5. 里程计 /odom")
        add("")
        add(f"- 样本数: {len(odom)}")
        add(f"- 累计行驶距离: **{dist:.2f} m**")
        add(f"- 起点: ({odom[0][1]:.2f}, {odom[0][2]:.2f})")
        add(f"- 终点: ({odom[-1][1]:.2f}, {odom[-1][2]:.2f})")
        add("")

    text = "\n".join(lines)
    print(text)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"\n[已写入] {args.out}")


if __name__ == "__main__":
    main()
