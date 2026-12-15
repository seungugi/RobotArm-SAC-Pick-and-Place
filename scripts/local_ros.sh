#!/usr/bin/env bash
# Source in each Jetson runtime terminal; no external DDS networking.
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SAC_DIR="$PROJECT_ROOT/TermProject_12_SAC"
export YOLO_DIR="$PROJECT_ROOT/TermProject_12_YOLO"
export YOLO_MODEL="$YOLO_DIR/source_code/week07_vision_control/models/vision_obb_best.pt"
export CAMERA_CFG="$YOLO_DIR/calibration/camera.yaml"
source "$HOME/ros2_base/install/setup.bash" || return 1
source "$YOLO_DIR/.venv/bin/activate" || return 1
export ROS_DOMAIN_ID=12
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
if [[ -f "$PROJECT_ROOT/install/setup.bash" ]]; then source "$PROJECT_ROOT/install/setup.bash"; fi

# Use the code in this checkout, including when another workspace was sourced earlier.
export PYTHONPATH="$SAC_DIR/source_code/term_robot_control${PYTHONPATH:+:$PYTHONPATH}"
