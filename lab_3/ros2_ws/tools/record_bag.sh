#!/bin/bash
# 录 ros2 bag（实验报告素材）
#
# 用法：
#   ./record_bag.sh global [名字]    只录全局规划（第 2 次课）
#   ./record_bag.sh nav    [名字]    全局 + 激光/定位/速度（第 3 次课/实车）
#   ./record_bag.sh all    [名字]    录全部话题（体积大）
#
# 例子：
#   ./record_bag.sh global lab2_global_run1
#   ./record_bag.sh nav
#
# 录完 Ctrl+C 停止，会生成 ~/bags/<名字> 目录。

set -u

MODE=${1:-global}
NAME=${2:-lab2_${MODE}_$(date +%Y%m%d_%H%M%S)}
OUT=${3:-$HOME/bags/$NAME}

case "$MODE" in
  global)
    TOPICS="/map /tf /tf_static /course_agv/goal /course_agv/global_path"
    ;;
  nav)
    TOPICS="/map /tf /tf_static /scan /odom /initialpose /amcl_pose /cmd_vel \
            /course_agv/goal /course_agv/global_path /course_agv/mid_goal /course_agv/trajectory"
    ;;
  all)
    TOPICS="-a"
    ;;
  *)
    echo "用法: $0 {global|nav|all} [名字] [输出目录]"
    exit 1
    ;;
esac

mkdir -p "$(dirname "$OUT")"

# 只录当前确实存在的话题（避免某个话题没发布时 ros2 bag 报错）
if [ "$MODE" != "all" ]; then
  AVAILABLE=$(ros2 topic list 2>/dev/null)
  FILTERED=""
  for t in $TOPICS; do
    if echo "$AVAILABLE" | grep -qx "$t"; then
      FILTERED="$FILTERED $t"
    else
      echo "[跳过] 当前没有这个话题: $t"
    fi
  done
  TOPICS=$FILTERED
fi

if [ -z "$TOPICS" ]; then
  echo "没有可录制的话题，退出。"
  exit 1
fi

echo "=================================================="
echo " 模式    : $MODE"
echo " 输出    : $OUT"
echo " 话题    : $TOPICS"
echo " 开始录制，按 Ctrl+C 停止"
echo "=================================================="

# exec 让 Ctrl+C 直接传给 ros2 bag
exec ros2 bag record -o "$OUT" $TOPICS
