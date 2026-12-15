#!/usr/bin/env python3
"""Monitor the cube OBB (pixels and board XY) without ROS or robot motion."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import time
import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "week07_vision_control"))
from week07_vision_control.vision_common import (
    board_text, draw_detections, load_board_mapper, load_config, load_model, open_source, predict, sample_frame,
)
from yolo_dataset_tool import DEFAULT_CONFIG, FullscreenView, window_closed


def parse_arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model", type=Path)
    p.add_argument("--camera", type=Path, default=ROOT.parent / "calibration" / "camera.yaml",
                   help="board calibration for the cube XY in the robot base frame (mm)")
    p.add_argument("--no-board", action="store_true", help="pixels only")
    p.add_argument("--source")
    p.add_argument("--sensor-id", type=int)
    p.add_argument("--device")
    p.add_argument("--confidence", type=float)
    p.add_argument("--max-frames", type=int, default=0, help="0: until Q/ESC")
    return p.parse_args()


def format_console_line(detections, config, fps, board=None):
    fields = [f"FPS={fps:.1f}"]
    for item in config.classes:
        d = detections.get(item["name"])
        if d is None:
            fields.append(f"{item['name']}=NOT_DETECTED")
        else:
            u, v = d["point"]
            text = f"{item['name']}=({u:.1f},{v:.1f}) box_conf={d['confidence']:.2f}"
            text += f" size={d['size_px']:.1f}px angle={d['angle']:.3f}rad w={d['width']:.1f} h={d['height']:.1f}"
            if board is not None:
                text += " board " + board_text(board, d)
            fields.append(text)
    return " | ".join(fields)


def main():
    os.environ["YOLO_AUTOINSTALL"] = "false"
    args = parse_arguments()
    config = load_config(args.config, ROOT)
    if args.device:
        config.data["inference"]["device"] = args.device
    for name, key in (("confidence", "confidence"),):
        value = getattr(args, name)
        if value is not None:
            if not 0 <= value <= 1:
                raise ValueError("Confidence는 [0, 1] 범위여야 합니다.")
            config.data["inference"][key] = value
    if args.max_frames < 0:
        raise ValueError("--max-frames는 0 이상이어야 합니다.")
    model = load_model(args.model.expanduser().resolve() if args.model else config.path_for("model"), config)
    board = None if args.no_board else load_board_mapper(args.camera)
    if board is not None and not board.confirmed:
        print(f"warning: {args.camera} is not confirmed; board XY may be wrong")
    capture = open_source(config, args.source, args.sensor_id)
    count, last_print = 0, 0.0
    try:
        view = FullscreenView("Week 7 YOLO monitor")
        while True:
            started = time.monotonic()
            ok, frame = capture.read()
            if not ok:
                source = args.source or str(config.data["camera"]["source"])
                if source != "csi" and not source.isdigit():
                    break
                raise RuntimeError("카메라 프레임을 읽을 수 없습니다.")
            frame = sample_frame(frame, config)
            detections = predict(model, frame, config)
            fps = 1 / max(time.monotonic()-started, 1e-6)
            status = format_console_line(detections, config, fps, board)
            prompt = "Q/ESC: finish | white text: cube centre on the board, robot base frame (camera.yaml)" if board else "Q/ESC: finish | coordinates: image pixels"
            view.show(draw_detections(frame, detections, config, board), prompt, status)
            if time.monotonic() - last_print >= .5:
                print("\r"+status+" "*15, end="", flush=True)
                last_print = time.monotonic()
            count += 1
            key = cv2.waitKey(1) & 0xff
            if key in (27, ord("q"), ord("Q")) or window_closed(view.window) or (args.max_frames and count >= args.max_frames):
                break
    finally:
        print()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
