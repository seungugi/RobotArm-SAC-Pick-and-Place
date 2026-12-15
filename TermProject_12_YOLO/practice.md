# [텀프로젝트] 단일 큐브 YOLO OBB — 검출 확인 안내서

YOLO는 학습하지 않는다. 들어 있는 학습된 모델(`source_code/week07_vision_control/models/vision_obb_best.pt`)이 큐브를 잘 찾는지와, 화면에 표시되는 큐브 좌표가 맞는지만 확인한다. Jetson에서 하며 로봇은 움직이지 않는다. 실제 로봇 적용은 상위 `../practice.md`를 따른다.

모든 명령은 **프로젝트 루트**(`TermProject_12_Tue_Advanced`)에서 실행한다.

## 1. 환경 준비 (처음 한 번)

### 1.1 가상환경 만들기

Jetson의 NVIDIA torch/CUDA와 ROS 2를 그대로 쓰도록 시스템 패키지를 물려받는 가상환경을 만든다.

```bash
if [ -d TermProject_12_YOLO/source_code ]; then
  test -f TermProject_12_YOLO/.venv/pyvenv.cfg || python3 -m venv --system-site-packages TermProject_12_YOLO/.venv
else
  echo "프로젝트 루트(TermProject_12_Tue_Advanced)에서 실행하세요"
fi
```

### 1.2 패키지 설치

Jetson의 NVIDIA torch 2.4 / CUDA 12.2 기준이다. `sudo` 없이 실행한다. 기존 NVIDIA torch, NumPy, 시스템 OpenCV는 바꾸지 않고, Ultralytics 8.3.253과 그 의존성, CUDA용 torchvision 0.19.0만 설치한다. torchvision 빌드는 시간이 걸린다. 한 단계라도 실패하면 그 자리에서 멈춘다.

```bash
(
set -e
cd TermProject_12_YOLO
source ~/ros2_base/install/setup.bash
source .venv/bin/activate

# 기존 torch, NumPy 버전을 고정한다.
python3 - <<'PY'
import sys
import torch
from importlib.metadata import version
from pathlib import Path
assert sys.prefix != sys.base_prefix, 'venv 활성화 필요'
assert torch.__version__.startswith('2.4.'), 'Jetson의 NVIDIA torch 2.4가 필요합니다'
assert torch.cuda.is_available(), 'NVIDIA torch의 CUDA 환경을 확인하세요'
Path('week7-constraints.txt').write_text(
    ''.join(f'{name}==={version(name)}\n' for name in ('torch', 'numpy'))
)
PY

# Ultralytics가 쓰는 패키지와 빌드 도구
python3 -m pip install -c week7-constraints.txt \
  'setuptools<81' wheel ninja \
  'matplotlib>=3.3.0' 'Pillow>=7.1.2' 'PyYAML>=5.3.1' \
  'requests>=2.23.0' 'scipy>=1.4.1' 'psutil>=5.8.0' \
  'polars>=0.20.0' 'ultralytics-thop>=2.0.18'

# torchvision 0.19.0을 현재 NVIDIA torch에 맞춰 CUDA로 빌드한다.
(
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
test -x "$CUDA_HOME/bin/nvcc"
mkdir -p build
VISION_BUILD_DIR=$(mktemp -d build/torchvision-0.19.0.XXXXXX)
git clone --depth 1 --branch v0.19.0 https://github.com/pytorch/vision.git "$VISION_BUILD_DIR"
cd "$VISION_BUILD_DIR"
FORCE_CUDA=1 MAX_JOBS=2 BUILD_VERSION=0.19.0 \
  python3 -m pip install --no-build-isolation --no-deps .
)

# YOLO. --no-deps: 시스템 OpenCV와 GPU 패키지가 자동으로 바뀌지 않게 한다.
python3 -m pip install --no-deps ultralytics==8.3.253
)
```

### 1.3 설치 확인

패키지마다 OK 또는 FAIL이 나온다. 버전 자리의 `-`는 버전 정보가 없는 모듈이라는 뜻이고 실패가 아니다.

```bash
(
cd TermProject_12_YOLO
source ~/ros2_base/install/setup.bash
source .venv/bin/activate
python3 - <<'PY'
import importlib
import sys

failed = []
for name in (
    'numpy', 'yaml', 'cv2', 'torch', 'torchvision', 'ultralytics',
    'matplotlib', 'PIL', 'scipy', 'requests', 'psutil', 'polars', 'thop',
    'rclpy', 'cv_bridge', 'ament_index_python', 'launch', 'launch_ros',
    'sensor_msgs.msg', 'geometry_msgs.msg', 'std_msgs.msg',
):
    try:
        module = importlib.import_module(name)
        print('OK  ', name, getattr(module, '__version__', '-'))
    except Exception as error:
        failed.append(name)
        print('FAIL', name, error)
sys.exit(bool(failed))
PY

python3 - <<'PY'
import cv2
import torch
import torchvision
from importlib.metadata import version

assert version('ultralytics') == '8.3.253', 'Ultralytics 버전을 확인한다.'
assert torch.cuda.is_available(), 'CUDA를 사용할 수 없다.'
boxes = torch.tensor([[0., 0., 10., 10.]], device='cuda')
torchvision.ops.nms(boxes, torch.ones(1, device='cuda'), 0.5)
print('GPU:', torch.cuda.get_device_name(0), '| CUDA NMS OK')
for line in cv2.getBuildInformation().splitlines():
    if 'GStreamer' in line or 'GUI:' in line:
        print(line)
PY
)
```

모든 패키지가 OK이고 GPU 이름이 나와야 한다. GStreamer는 YES(CSI 카메라에 필요), GUI는 NONE이 아니어야 한다(검출 화면에 필요).

## 2. 화면에서 검출과 큐브 좌표 확인

카메라를 쓰는 다른 프로그램(ROS 카메라 노드 등)은 먼저 끈다. 검출 창을 띄우므로 Jetson 화면(또는 `echo $DISPLAY`가 비어 있지 않은 터미널)에서 실행한다.

```bash
(
cd TermProject_12_YOLO/source_code
source ~/ros2_base/install/setup.bash
source ../.venv/bin/activate
python3 yolo_obb_live.py
)
```

화면에는 초록 회전 박스, 중심 십자, 신뢰도와 영상 회전각이 나오고, 박스 아래 흰 글씨로 **큐브 좌표 `X ... Y ... mm`** 가 나온다. 이 좌표는 `calibration/camera.yaml`로 계산한 로봇 기준 작업판 좌표다(+X는 로봇에서 멀어지는 쪽 = 화면 아래, +Y는 로봇의 왼쪽 = 화면 오른쪽). SAC 정책 노드가 받는 큐브 위치와 같은 계산이다. 상단 줄과 터미널에는 FPS, 중심 픽셀, 크기, 좌표가 함께 나온다. Q 또는 Esc로 끝낸다.

확인할 것:

1. 큐브를 빨간 점에 놓으면 `X 270 Y +0 mm` 근처가 나오는지. 몇 mm 차이는 큐브 높이 때문에 생기는 원근 오차와 보정 오차다.
2. 체커보드 한 칸(보정에서 60 mm로 가정)씩 옮길 때, 앞뒤로 옮기면 X만, 좌우로 옮기면 Y만 약 60씩 바뀌는지. 실제 한 칸이 60 mm가 아니면 좌표가 그 비율만큼 틀어지므로 자로 한 번 잰다.
3. 여러 위치와 회전, 손이나 그리퍼에 일부 가린 장면에서도 박스가 큐브를 감싸는지. 완전히 가리면 검출되지 않는 것이 정상이다.

좌표 뒤에 `(policy ignores)`가 붙으면 박스 크기나 모양이 큐브 같지 않아 정책이 그 검출을 쓰지 않는다는 뜻이다.

| 옵션 | 뜻 |
|---|---|
| `--confidence 0.45` | 검출 기준을 바꿔 비교 |
| `--source 0` / `--source 영상경로` | USB 카메라 / 영상 파일 (기본은 CSI 카메라) |
| `--no-board` | 좌표 없이 픽셀만 |
| `--camera 경로` | 다른 보정 파일 |

## 3. ROS 2로 검출 결과 확인 (선택)

실물 시험 때와 같은 경로(카메라 노드 → YOLO 노드 → 토픽)로 확인한다. 상위 `../practice.md` 4절의 빌드를 한 뒤, 5절 명령으로 카메라·YOLO를 실행한다. 노드 로그에 2초마다 `Detected: cube X ... Y ... mm`가 나온다. 다른 터미널에서 토픽을 본다.

```bash
source scripts/local_ros.sh
ros2 topic echo /vision/cube/detected
ros2 topic echo /vision/cube/corners
```

| Topic | 내용 |
|---|---|
| /top_cam | 카메라 영상 640×480 BGR |
| /vision/cube/detected | 검출 여부 (Bool) |
| /vision/cube/corners | 영상 시각과 OBB 네 꼭짓점(픽셀). 정책 노드가 쓰는 값. 미검출이면 빈 polygon |
| /vision/cube/obb | u, v, width, height, angle_rad, sqrt(width×height), confidence. 미검출이면 빈 배열 |
| /vision/cube/confidence | 신뢰도. 미검출이면 0 |
| /vision/cube/pixel, /vision/cube/bbox | 중심 픽셀, 축 정렬 상자. 미검출이면 발행하지 않는다 |
| /vision/debug_image | 회전 박스와 큐브 좌표를 그린 영상 |

`/vision/debug_image`는 `ros2 run rqt_image_view rqt_image_view /vision/debug_image`로 볼 수 있다(설치되어 있을 때).
