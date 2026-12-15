#!/usr/bin/env python3
"""Collect single-cube OBB labels using four clicks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "week07_vision_control"))
from week07_vision_control.vision_common import (
    check_contract, class_color, load_config, open_source, sample_frame, write_contract,
)

DEFAULT_CONFIG = ROOT / "week07_vision_control/config/vision.yaml"


def fit_obb(points, width, height):
    """Four distinct convex clicks, any order -> cyclic minimum-area rectangle."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4,2) or not np.isfinite(pts).all():
        raise ValueError("Click four finite corners")
    hull = cv2.convexHull(pts)
    if len(hull) != 4 or cv2.contourArea(hull) < 16:
        raise ValueError("Four distinct convex corners required")
    rect = cv2.minAreaRect(pts)
    if min(rect[1]) < 3:
        raise ValueError("Box too small")
    corners = cv2.boxPoints(rect)
    if np.any(corners < -1e-4) or np.any(corners > np.array([width-1,height-1])+1e-4):
        raise ValueError("Box outside image; adjust points or skip frame")
    # Deterministic first corner (topmost, then leftmost), cyclic winding.
    center = corners.mean(axis=0)
    order = np.argsort(np.arctan2(corners[:,1]-center[1],corners[:,0]-center[0]))
    corners = corners[order]
    first = np.lexsort((corners[:,0], corners[:,1]))[0]
    return np.roll(corners, -first, axis=0)


def yolo_obb_label(points, width, height):
    corners = fit_obb(points, width, height)
    normalized = np.clip(corners / [width,height],0,1)
    return "0 " + " ".join(f"{v:.8f}" for v in normalized.ravel()) + "\n"


def validate_label_text(text, config):
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if not lines:
        return
    if len(lines) != 1 or len(lines[0]) != 9 or lines[0][0] != "0":
        raise ValueError("Expected one OBB: 0 x1 y1 x2 y2 x3 y3 x4 y4")
    numbers = np.asarray([float(v) for v in lines[0][1:]])
    if not np.isfinite(numbers).all() or np.any(numbers < 0) or np.any(numbers > 1):
        raise ValueError("Invalid normalized coordinates")
    pts = (numbers.reshape(4,2) * config.size).astype(np.float32)
    if not cv2.isContourConvex(pts) or cv2.contourArea(pts) < 16:
        raise ValueError("Invalid cyclic rectangle")
    fit_obb(pts, *config.size)


@dataclass(frozen=True)
class ViewTransform:
    source_width: int
    source_height: int
    width: int
    height: int

    @property
    def geometry(self):
        scale = min(self.width / self.source_width, self.height / self.source_height)
        w, h = round(self.source_width * scale), round(self.source_height * scale)
        return (self.width - w)//2, (self.height - h)//2, w, h

    def to_source(self, x, y, clamp=False):
        left, top, w, h = self.geometry
        if not clamp and not (left <= x < left+w and top <= y < top+h):
            return None
        return (
            max(0, min(self.source_width-1, int((x-left)*self.source_width/w))),
            max(0, min(self.source_height-1, int((y-top)*self.source_height/h))),
        )

    def render(self, frame):
        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        left, top, w, h = self.geometry
        canvas[top:top+h, left:left+w] = cv2.resize(frame, (w, h))
        return canvas


def desktop_size():
    try:
        result = subprocess.run(["xrandr", "--listmonitors"], capture_output=True, text=True, timeout=3, check=True)
        monitors = sorted(result.stdout.splitlines()[1:], key=lambda line: "*" not in line)
        for line in monitors:
            match = re.search(r"(\d+)/\d+x(\d+)/\d+\+", line)
            if match:
                return tuple(map(int, match.groups()))
    except (OSError, subprocess.SubprocessError):
        pass
    return 1280, 720


def window_closed(window):
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
        return visible == 0 if visible >= 0 else cv2.getWindowProperty(window, cv2.WND_PROP_FULLSCREEN) < 0
    except cv2.error:
        return True


class FullscreenView:
    def __init__(self, window="Week 7 Topcam"):
        self.window = window
        width, height = desktop_size()
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        cv2.resizeWindow(window, width, height)
        cv2.imshow(window, np.zeros((height, width, 3), np.uint8))
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(30)
        self.transform = ViewTransform(640, 480, width, height)

    def show(self, frame, prompt, detail=""):
        self.transform = ViewTransform(frame.shape[1], frame.shape[0], self.transform.width, self.transform.height)
        canvas = self.transform.render(frame)
        for y, text in ((27, prompt), (54, detail)):
            cv2.putText(canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4)
            cv2.putText(canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1)
        cv2.imshow(self.window, canvas)


def annotate_frame(frame, view, config):
    points = []
    drag = None
    message = ""
    h,w = frame.shape[:2]

    def mouse(event, x, y, flags, userdata):
        nonlocal drag
        if event == cv2.EVENT_RBUTTONDOWN:
            if points:
                points.pop()
            drag = None
            return
        point = view.transform.to_source(x, y, clamp=drag is not None)
        if point is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if points:
                distances = np.linalg.norm(np.asarray(points)-point,axis=1)
                i = int(np.argmin(distances))
                if distances[i] <= 5:
                    drag = i
                    return
            if len(points) < 4:
                points.append(point)
                drag = len(points)-1
        elif event == cv2.EVENT_MOUSEMOVE and drag is not None:
            points[drag] = point
        elif event == cv2.EVENT_LBUTTONUP and drag is not None:
            points[drag] = point
            drag = None

    cv2.setMouseCallback(view.window, mouse)
    try:
        while True:
            display = frame.copy()
            if len(points) == 4:
                try:
                    box = fit_obb(points,w,h)
                    cv2.polylines(display,[np.rint(box).astype(np.int32)],True,(0,220,0),2)
                    cv2.drawMarker(display,tuple(np.rint(box.mean(axis=0)).astype(int)),(0,220,0),cv2.MARKER_CROSS,14,2)
                    message = "Green box is saved | SPACE: confirm"
                except ValueError as error:
                    message = str(error)
            else:
                message = "Click four corners (any order)"
            for i,point in enumerate(points):
                cv2.circle(display,point,4,(0,255,255),-1)
                cv2.putText(display,str(i+1),(point[0]+5,point[1]-4),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            view.show(display,f"cube: {len(points)}/4 | SPACE: save | N: absent | ESC: cancel",message+" | R: reset | BACKSPACE/right-click: undo")
            key = cv2.waitKey(20) & 0xff
            if window_closed(view.window) or key in (27,ord("q"),ord("Q")):
                return None
            if key in (8,127):
                if points: points.pop()
                drag = None
            elif key in (ord("r"),ord("R")):
                points.clear(); drag = None
            elif key in (ord("n"),ord("N")):
                if not points:
                    return ""
                # R then N is an explicit negative, not an accidental deletion.
            elif key == 32 and drag is None and len(points) == 4:
                try:
                    return yolo_obb_label(points,w,h)
                except ValueError:
                    pass
    finally:
        if not window_closed(view.window):
            cv2.setMouseCallback(view.window, lambda *args: None)


def ensure_dataset(root, config):
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "vision.json"
    if metadata.exists():
        check_contract(metadata, config)
    elif any((root / "raw/images").glob("*.jpg")):
        raise ValueError("기존 데이터에 기준점 설정 기록이 없습니다. --dataset-dir로 새 폴더를 지정하세요.")
    else:
        write_contract(metadata, config)


def valid_samples(root):
    images = sorted((root / "raw/images").glob("*.jpg"))
    missing = [p.name for p in images if not (root / "raw/labels" / (p.stem+".txt")).is_file()]
    if missing:
        raise ValueError(f"라벨이 없는 이미지가 있습니다: {missing[:5]}")
    return images


def save_sample(frame, text, root, config, session_id=None):
    validate_label_text(text, config)
    ensure_dataset(root, config)
    for folder in ("raw/images", "raw/labels"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    session_id = session_id or uuid.uuid4().hex[:12]
    stem = f"session_{session_id}_" + time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns()%1_000_000_000:09d}"
    image, label = root / "raw/images" / (stem+".jpg"), root / "raw/labels" / (stem+".txt")
    if not cv2.imwrite(str(image), sample_frame(frame, config)):
        raise RuntimeError(f"이미지 저장 실패: {image}")
    try:
        label.write_text(text, encoding="utf-8")
    except Exception:
        image.unlink(missing_ok=True)
        raise
    return image


def delete_latest_sample(root):
    samples = valid_samples(root)
    if not samples:
        return None
    latest = max(samples, key=lambda p: p.stat().st_mtime_ns)
    latest.unlink()
    (root / "raw/labels" / (latest.stem+".txt")).unlink()
    return latest


def prepare_dataset(root, config):
    ensure_dataset(root, config)
    samples = valid_samples(root)
    if not samples:
        raise ValueError("학습용 이미지가 없습니다. 먼저 데이터를 수집하세요.")
    for image in samples:
        validate_label_text((root / "raw/labels" / (image.stem+".txt")).read_text(encoding="utf-8"), config)
    groups = {}
    for image in samples:
        match = re.match(r"session_([0-9a-f]{12})_", image.stem)
        if not match:
            raise ValueError("Unknown session ID; collect with the new tool")
        groups.setdefault(match.group(1), []).append(image)
    if len(groups) < 2:
        raise ValueError("Collect at least two separate sessions (Q and restart with different scenes)")
    positive_groups = {g for g, items in groups.items() if any((root/"raw/labels"/(i.stem+".txt")).read_text().strip() for i in items)}
    if len(positive_groups) < 2:
        raise ValueError("At least two sessions must contain labeled cubes")
    keys = sorted(groups)
    rng = random.Random(config.data["training"]["seed"])
    rng.shuffle(keys)
    target = len(samples)*config.data["training"]["validation_ratio"]
    # Keep sessions intact; ensure at least one positive session in each split.
    val_groups = {next(k for k in keys if k in positive_groups)}
    for k in keys:
        if k in val_groups or (k in positive_groups and len(positive_groups-val_groups)<=1):
            continue
        current = sum(len(groups[g]) for g in val_groups)
        if abs(current+len(groups[k])-target) < abs(current-target):
            val_groups.add(k)
    val = {i.name for g in val_groups for i in groups[g]}
    count = len(val)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            directory = root / kind / split
            directory.mkdir(parents=True, exist_ok=True)
            for old in directory.iterdir():
                if old.is_file() and old.suffix in (".jpg", ".txt", ".cache"):
                    old.unlink()
    for image in samples:
        split = "val" if image.name in val else "train"
        shutil.copy2(image, root / "images" / split / image.name)
        label = root / "raw/labels" / (image.stem+".txt")
        shutil.copy2(label, root / "labels" / split / label.name)
    # Ultralytics may cache sibling labels/train.cache and labels/val.cache.
    for split in ("train", "val"):
        (root / "labels" / (split+".cache")).unlink(missing_ok=True)
    data = {"path": root.resolve().as_posix(), "train": "images/train", "val": "images/val",
            "names": config.names}
    (root / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return len(samples)-count, count


def collect(args, root, config):
    ensure_dataset(root, config)
    session_id = uuid.uuid4().hex[:12]
    capture = open_source(config, args.source, args.sensor_id)
    try:
        view = FullscreenView()
        while True:
            ok, frame = capture.read()
            if not ok:
                source = str(args.source or config.data["camera"]["source"])
                if source.lower() != "csi" and not source.isdigit():
                    break
                raise RuntimeError("카메라 프레임을 읽을 수 없습니다.")
            frame = sample_frame(frame, config)
            view.show(frame, "SPACE: freeze/label | U: delete latest | Q/ESC: finish", f"saved={len(valid_samples(root))}")
            key = cv2.waitKey(20) & 0xff
            if window_closed(view.window) or key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("u"), ord("U")):
                print(f"Deleted: {delete_latest_sample(root)}")
            elif key == 32:
                frozen = frame.copy()
                text = annotate_frame(frozen, view, config)
                if text is not None:
                    print(f"Saved: {save_sample(frozen, text, root, config, session_id).name}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--sensor-id", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_arguments()
    config = load_config(args.config, ROOT)
    root = args.dataset_dir.expanduser().resolve() if args.dataset_dir else config.path_for("dataset")
    if not args.prepare_only:
        collect(args, root, config)
        if not valid_samples(root):
            print("저장한 이미지가 없어 정상 종료합니다.")
            return
    try:
        train, val = prepare_dataset(root, config)
    except ValueError as error:
        if args.prepare_only:
            raise
        print(f"Raw samples kept; split not ready: {error}")
        return
    print(f"Dataset: {root / 'dataset.yaml'} | train={train}, val={val}")


if __name__ == "__main__":
    main()
