"""Save the cube pose YOLO sees (board XY and yaw) for the MuJoCo twin (tools/sim_twin.py).

Averages the live YOLO detections for a few seconds with the same corner-to-XY code as the
policy node (camera.yaml, xy_offset_m included) and writes TermProject_12_SAC/logs/cube_pose.json.
Run with the YOLO launch running (root practice.md 5), cube on the board, hands out of view:

    source scripts/local_ros.sh
    python3 TermProject_12_SAC/tools/cube_pose.py
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped
from rclpy.qos import qos_profile_sensor_data

from term_robot_control.vision_adapter import Camera

OUT = Path(__file__).resolve().parents[1] / 'logs' / 'cube_pose.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seconds', type=float, default=2., help='averaging time (default 2 s)')
    parser.add_argument('--timeout', type=float, default=15., help='give up after this many seconds')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()

    camera = Camera(os.environ['CAMERA_CFG'])
    rclpy.init()
    node = rclpy.create_node('cube_pose')
    samples = []

    def on_corners(message):
        detection = camera.detection([(p.x, p.y) for p in message.polygon.points])
        if detection is not None:
            samples.append((float(detection.xy[0]), float(detection.xy[1]), float(detection.yaw)))

    node.create_subscription(PolygonStamped, '/vision/cube/corners', on_corners, qos_profile_sensor_data)
    start = time.monotonic()
    first = None
    try:
        while rclpy.ok() and time.monotonic() - start < args.timeout:
            rclpy.spin_once(node, timeout_sec=.05)
            if samples and first is None:
                first = time.monotonic()
            if first is not None and time.monotonic() - first >= args.seconds:
                break
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if len(samples) < 3:
        raise SystemExit('No steady cube detection: check the YOLO terminal and that the cube is in view')

    s = np.array(samples)
    x, y = float(np.median(s[:, 0])), float(np.median(s[:, 1]))
    # A cube looks the same every 90 deg: average the yaw on that period.
    angle = 4. * s[:, 2]
    yaw = float(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) / 4.)
    spread = float(np.max(np.hypot(s[:, 0] - x, s[:, 1] - y)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(x=x, y=y, yaw=yaw, samples=len(s), spread_m=spread,
                                        time=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    print(f'cube X {x * 1000:.1f} mm  Y {y * 1000:+.1f} mm  yaw {np.degrees(yaw):+.1f} deg  '
          f'({len(s)} detections, spread {spread * 1000:.1f} mm)')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
