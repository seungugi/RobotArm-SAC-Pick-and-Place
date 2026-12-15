"""Shared settings, image geometry, and prediction selection (no ROS imports)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
import yaml


@dataclass
class VisionConfig:
    path: Path
    root: Path
    data: dict

    @property
    def classes(self):
        return self.data["classes"]

    @property
    def names(self):
        return {index: item["name"] for index, item in enumerate(self.classes)}

    @property
    def size(self):
        camera = self.data["camera"]
        return int(camera["output_width"]), int(camera["output_height"])

    def resolve(self, value):
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.root / path).resolve()

    def path_for(self, key):
        return self.resolve(self.data["paths"][key])

    def contract(self):
        return {
            "classes": self.classes,
            "task": "obb",
            "label_geometry": "full_projected_cube_obb_v1",
            "image_size": list(self.size),
        }


def load_config(path, root=None):
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("classes"):
        raise ValueError("vision.yaml에 classes 목록이 필요합니다.")
    names = []
    for item in data["classes"]:
        name = item.get("name", "")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("클래스 이름은 영문 소문자로 시작하는 소문자/숫자/_ 문자열이어야 합니다.")
        if item.get("point_mode") != "obb":
            raise ValueError(f"{name}: point_mode must be obb")
        names.append(name)
    if names != ["cube"]:
        raise ValueError("Only one class named cube is supported.")
    if len(names) != len(set(names)):
        raise ValueError("클래스 이름이 중복되었습니다.")
    for key in ("capture_width", "capture_height", "output_width", "output_height", "framerate", "publish_hz"):
        if float(data["camera"][key]) <= 0:
            raise ValueError(f"camera.{key}는 양수여야 합니다.")
    if not 0 < float(data["training"]["validation_ratio"]) < 1:
        raise ValueError("validation_ratio는 0과 1 사이여야 합니다.")
    for key in ("confidence", "iou"):
        if not 0 <= float(data["inference"][key]) <= 1:
            raise ValueError(f"inference.{key}는 [0, 1] 범위여야 합니다.")
    # Installed ROS nodes pass their share directory explicitly; scripts pass week7/.
    return VisionConfig(path, Path(root).resolve() if root else path.parents[2], data)


def write_contract(path, config):
    Path(path).write_text(
        json.dumps(config.contract(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def check_contract(path, config):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"설정 기록이 없습니다: {path}. 새 데이터셋을 수집하거나 학습을 먼저 수행하세요.")
    if json.loads(path.read_text(encoding="utf-8")) != config.contract():
        raise ValueError("클래스 순서/이름/점 기준/영상 규격이 다릅니다. 별도의 데이터셋과 모델을 사용하세요.")


def model_contract_path(model_path):
    return Path(model_path).with_suffix(".vision.json")


def validate_model(model, config):
    names = model.names
    names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    if names != config.names or model.task != "obb":
        raise ValueError(f"Expected cube OBB model, got {names}, {model.task}")


def load_model(path, config):
    import os
    os.environ["YOLO_AUTOINSTALL"] = "false"
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"학습 모델이 없습니다: {path}. yolo_finetune.py를 먼저 실행하세요.")
    check_contract(model_contract_path(path), config)
    from ultralytics import YOLO
    model = YOLO(str(path), task="obb")
    # Exported models expose metadata only after predict() initializes the backend.
    if path.suffix == ".pt":
        validate_model(model, config)
    return model


def sample_frame(frame, config):
    """Use exactly the same stretched image geometry for labels and inference."""
    return cv2.resize(frame, config.size, interpolation=cv2.INTER_AREA)


def csi_pipeline(config, sensor_id=None):
    c = config.data["camera"]
    sensor_id = c["sensor_id"] if sensor_id is None else sensor_id
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        "video/x-raw(memory:NVMM), "
        f"width={c['capture_width']}, height={c['capture_height']}, "
        f"framerate={c['framerate']}/1, format=NV12 ! "
        "nvvidconv flip-method=0 ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )


def open_source(config, source=None, sensor_id=None):
    source = str(source if source is not None else config.data["camera"]["source"])
    if source.lower() == "csi":
        capture = cv2.VideoCapture(csi_pipeline(config, sensor_id), cv2.CAP_GSTREAMER)
    elif source.isdigit():
        capture = cv2.VideoCapture(int(source))
        for prop, key in ((cv2.CAP_PROP_FRAME_WIDTH, "capture_width"),
                          (cv2.CAP_PROP_FRAME_HEIGHT, "capture_height"),
                          (cv2.CAP_PROP_FPS, "framerate")):
            capture.set(prop, config.data["camera"][key])
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"영상 입력을 열 수 없습니다: {source}. CSI/GStreamer와 장치 점유를 확인하세요.")
    return capture


def as_numpy(value):
    if value is None:
        return np.empty((0,))
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def extract_detections(result, config):
    """Return best valid cube OBB in 640x480 image coordinates (not world yaw)."""
    obb = getattr(result, "obb", None)
    if obb is None or len(obb) == 0:
        return {}
    boxes = as_numpy(obb.xywhr)
    corners = as_numpy(obb.xyxyxyxy)
    confidence = as_numpy(obb.conf)
    classes = as_numpy(obb.cls)
    width, height = config.size
    for i in np.argsort(-confidence):
        x, y, w, h, angle = map(float, boxes[i])
        poly = np.asarray(corners[i], dtype=float).reshape(4, 2)
        c = float(confidence[i])
        if classes[i] != 0 or not np.isfinite([x,y,w,h,angle,c]).all() or not np.isfinite(poly).all():
            continue
        if c < config.data["inference"]["confidence"] or min(w,h) < 2 or not (0 <= x < width and 0 <= y < height):
            continue
        return {"cube": {"point": np.array([x,y]), "bbox": np.r_[poly.min(axis=0), poly.max(axis=0)],
                          "corners": poly, "width": w, "height": h, "angle": angle,
                          "size_px": math.sqrt(w*h), "confidence": c}}
    return {}


def predict(model, frame, config):
    s = config.data["inference"]
    result = model.predict(
        source=frame, imgsz=config.data["training"]["imgsz"],
        conf=s["confidence"], iou=s["iou"], device=s["device"],
        max_det=s["max_detections"], verbose=False,
    )[0]
    validate_model(model, config)
    return extract_detections(result, config)


def class_color(index):
    return ((0, 220, 0), (255, 120, 0), (0, 210, 255), (220, 0, 220))[index % 4]


class BoardMapper:
    """OBB corners (640x480 pixels) -> cube centre on the board, in the robot base frame (m).

    Same computation as the robot's policy_node (term_robot_control vision_adapter/top_camera):
    the four corners through calibration/camera.yaml pixel_to_board_xy, the centre of their
    minimum-area rectangle, plus xy_offset_m. The policy ignores a box whose board size is not
    0.25-4 cube widths or whose sides differ more than 2.5 times; `valid` says so.
    """

    CUBE_SIDE = .025

    def __init__(self, path):
        cfg = yaml.safe_load(Path(path).read_text()) or {}
        if list(cfg.get("image_size", [])) != [640, 480]:
            raise ValueError(f"{path}: image_size must be [640, 480]")
        self.path = Path(path)
        self.homography = np.asarray(cfg["pixel_to_board_xy"], dtype=float).reshape(3, 3)
        self.offset = np.asarray(cfg.get("xy_offset_m", [0., 0.]), dtype=float).reshape(2)
        self.confirmed = bool(cfg.get("confirmed", False))

    def cube_xy(self, corners):
        """Returns (xy in m, valid) or None when the corners cannot be mapped."""
        p = np.asarray(corners, dtype=float).reshape(-1, 2)
        if p.shape != (4, 2) or not np.isfinite(p).all():
            return None
        q = np.c_[p, np.ones(len(p))] @ self.homography.T
        if not np.isfinite(q).all() or np.any(np.abs(q[:, 2]) < 1e-10):
            return None
        xy = q[:, :2] / q[:, 2, None]
        center, (a, b), _ = cv2.minAreaRect(xy.astype(np.float32))
        inside = not (np.any(p < 0) or np.any(p > [639, 479]))
        size = math.sqrt(max(a * b, 0.)) / self.CUBE_SIDE
        valid = inside and .25 <= size <= 4. and min(a, b) > 0 and max(a, b) / min(a, b) <= 2.5
        return np.asarray(center, dtype=float) + self.offset, bool(valid)


def load_board_mapper(path):
    """BoardMapper for camera.yaml, or None when no path is given."""
    if not path:
        return None
    return BoardMapper(Path(path).expanduser())


def board_text(board, detection):
    """'X 270.3 Y -12.1 mm' for a detection, '' without a board mapper."""
    if board is None or detection is None:
        return ""
    result = board.cube_xy(detection["corners"])
    if result is None:
        return "X ? Y ? mm"
    xy, valid = result
    return f"X {1000*xy[0]:.1f} Y {1000*xy[1]:+.1f} mm" + ("" if valid else " (policy ignores)")


def draw_detections(frame, detections, config, board=None):
    display = frame.copy()
    sx, sy = frame.shape[1] / config.size[0], frame.shape[0] / config.size[1]
    for index, item in enumerate(config.classes):
        detection = detections.get(item["name"])
        if detection is None:
            continue
        poly = np.rint(detection["corners"] * [sx,sy]).astype(np.int32)
        u, v = np.rint(detection["point"] * [sx,sy]).astype(int)
        color = class_color(index)
        cv2.polylines(display, [poly], True, color, 2)
        cv2.drawMarker(display, (u,v), color, cv2.MARKER_CROSS, 16, 2)
        cv2.putText(display, f"cube {detection['confidence']:.2f} {math.degrees(detection['angle']):.1f}deg", (max(0,u-60),max(15,v-15)), cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
        text = board_text(board, detection)
        if text:
            # Board position in the robot base frame (camera.yaml), as the SAC policy receives it.
            origin = (max(0, u-60), min(display.shape[0]-5, int(poly[:, 1].max())+18))
            cv2.putText(display, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3)
            cv2.putText(display, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    return display
