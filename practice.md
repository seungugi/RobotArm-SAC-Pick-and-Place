# SO-101 V5 실행 안내서

| 목적 | 따라갈 순서 |
|---|---|
| PC에서 동봉된 정책 보기 | 1절 → 2.1절에서 **Windows 또는 Linux 하나만** 선택 → 2.2절 조작법 |
| Jetson에서 실물 로봇팔 실행 | 2.3절부터 시작 → 3~4절 환경 준비와 빌드 → 5~7절 실물 실행 |
| 설치와 빌드를 마친 Jetson에서 다시 실행 | 5.2절 카메라 → 6절 드라이버 → 7절 정책 |

## 1. 프로젝트 폴더 열기

압축을 풀고 `practice.md`, `scripts`, `pyproject.toml`, `uv.lock`, `TermProject_12_SAC`, `TermProject_12_YOLO`가 함께 보이는 **`TermProject_12_Tue_Advanced` 폴더**에서 터미널을 연다. 명령은 이 폴더를 기준으로 작성했다. 아래 경로 예시는 홈 폴더에 압축을 푼 경우다. 다른 곳에 풀었다면 해당 폴더에서 바로 시작한다.

동봉한 V5 정책은 171만 스텝에서 저장했다. MuJoCo 재생에는 PC와 화면만 있으면 된다. PC에서 로봇팔에 명령을 전송하지 않으며 Jetson, ROS 2, USB 카메라, GPU, 재학습은 필요 없다.

## 2. PC에서 MuJoCo 실행 후 Jetson으로 옮기기

### 2.1 SAC 학습 환경 설치와 MuJoCo 실행

처음 설치할 때는 인터넷 연결이 필요하다. 설치 스크립트가 `uv`를 준비하고 Python 3.10과 패키지를 루트의 `.venv`에 설치한다. 마지막에 MuJoCo 환경과 상단 카메라를 확인한다. **`SAC environment ready`가 나오면 설치가 끝난다.** 다음부터는 프로젝트 폴더에서 재생 명령만 실행한다.

#### Windows · PowerShell

파일 탐색기에서 프로젝트 폴더를 연 뒤 주소창에 `powershell`을 입력하고 Enter를 누른다. 이미 PowerShell을 열었다면 `Set-Location -LiteralPath "$HOME\TermProject_12_Tue_Advanced"`로 이동할 수 있다.

**처음 한 번** 아래 세 줄을 실행한다. 마지막 줄은 현재 창에서 새로 설치한 `uv`를 찾도록 경로를 추가한다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_sac.ps1
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

**MuJoCo 반복 재생**을 시작한다.

```powershell
uv run python -m week12_sac.visualize --npz --seed 12
```

#### Linux · Bash (Ubuntu 또는 WSL)

프로젝트 폴더에서 터미널을 연다. 홈에 압축을 풀었다면 `cd "$HOME/TermProject_12_Tue_Advanced"`로 이동한다. WSL에서는 GUI 창을 표시할 수 있도록 WSLg 등을 준비한다. Windows와 WSL에서 모두 실행할 때는 각각 따로 압축을 풀어 `.venv`를 분리한다.

**처음 한 번** 아래 세 줄을 실행한다. `uv`가 없으면 `curl` 또는 `wget`이 필요하다. Ubuntu에서 그래픽 라이브러리 설치를 위해 `sudo` 암호를 요청할 수 있다.

```bash
bash scripts/setup_sac.sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv --version
```

**MuJoCo 반복 재생**을 시작한다.

```bash
uv run python -m week12_sac.visualize --npz --seed 12
```

macOS에서도 Bash 설치 명령을 사용할 수 있다. 3D 뷰어를 열 때는 재생 명령의 `python`을 `mjpython`으로 바꾼다.

### 2.2 MuJoCo 조작과 정책 파일

`--npz`는 `TermProject_12_SAC/policies/`의 `policy_best.npz`와 `policy_best.json`을 한 쌍으로 읽는다. 환경 설치 후에는 `TermProject_12_SAC` 폴더에서도 재생 명령을 쓸 수 있다.

시드 12부터 시작해서 매 회차 시드가 1씩 증가한다. **N** 또는 **R**로 다음 회차로 넘어가고 **Space**로 일시정지하거나 재개한다. **Q** 또는 **Esc**로 종료한다.

| 추가 옵션 | 동작 |
|---|---|
| `--count 10` | 10회 재생 후 종료 |
| `--xy 0.30 0.02` | 큐브 시작 위치를 X 300 mm, Y 20 mm로 고정 |
| `--delay-ms 150` | 카메라 지연을 150 ms로 고정 |
| `--xy-noise-mm 1` | 카메라 XY 측정 오차의 축별 표준편차를 1 mm로 설정 |

다른 가중치를 쓰려면 `--npz` 대신 `--policy 파일경로`를 지정한다. NPZ 파일과 같은 이름의 JSON 파일이 필요하다.

#### 설치한 환경 확인

두 운영체제의 설치 스크립트 모두 `uv sync --locked`로 [pyproject.toml](pyproject.toml)과 [uv.lock](uv.lock)에 맞춰 설치한다. `uv run`이 루트의 가상환경을 사용하므로 별도로 활성화할 필요가 없다.

| 항목 | 학습·재생에 쓰는 버전 |
|---|---|
| Python / PyTorch | 3.10.x / 2.4.1 CPU |
| MuJoCo / Gymnasium / Stable-Baselines3 | 3.11.0 / 1.2.1 / 2.7.1 |
| NumPy / SciPy / opencv-python | 1.26.4 / 1.13.1 / 4.10.0.84 |
| PyYAML / TensorBoard / cloudpickle | 6.0.3 / 2.20.0 / 3.1.1 |

설치 결과를 다시 확인할 때만 아래 명령을 실행한다. 버전 목록과 `MuJoCo env + top camera render OK: obs (20,)`, `SAC environment ready`가 순서대로 나온다.

```bash
uv run python scripts/check_sac_env.py
```

### 2.3 Jetson 실물 실행 준비

**동봉 정책을 쓰는 경우** Jetson에도 같은 프로젝트를 풀면 된다. PC에서 만든 `.venv`는 복사하지 않는다. Jetson에서 단독으로 실행하므로 PC의 MuJoCo 창은 닫아도 된다.

기존 프로젝트를 갱신할 때는 팔을 받치고 토크를 끈 상태에서 기존 노드를 종료한다. 가중치와 카메라 설정을 백업한다. 같은 Jetson에서 기존 YOLO 환경을 유지하려면 기존 경로의 `TermProject_12_YOLO/.venv`를 그대로 두고 변경된 파일만 교체한다. 새 경로에 풀었다면 3절의 설치 절차를 사용한다.

**직접 학습한 정책을 쓸 경우에만** 내보낸 NPZ와 JSON 파일를 Jetson의 `TermProject_12_SAC/policies/`로 복사한다. 기존 파일 두 개를 먼저 백업한다. USB를 쓰거나 PC에서 아래 예시의 내보내기 경로와 사용자명, 주소를 실제 값으로 바꿔 실행한다.

```bash
scp TermProject_12_SAC/sac_lab/outputs/v5_gap10/export/policy_best.npz TermProject_12_SAC/sac_lab/outputs/v5_gap10/export/policy_best.json 사용자@jetson주소:~/TermProject_12_Tue_Advanced/TermProject_12_SAC/policies/
```

## 3. Jetson 실물 실행 환경 설치

이제부터 7절의 실물 시험까지는 로봇팔과 카메라가 연결된 **Jetson에서 Bash**를 쓴다. 새 터미널마다 프로젝트 루트로 이동한다.

```bash
cd "$HOME/TermProject_12_Tue_Advanced"
```

| 터미널 | 역할 | 실행 순서 |
|---|---|---|
| C | 환경 설치와 빌드, 이후 정책 실행 | 3~4절을 먼저 마치고 7절에서 다시 사용 |
| A | 카메라와 YOLO 검출 | 5절 실행 후 유지 |
| B | 로봇팔 드라이버 | 6절 실행 후 유지 |

실습용 Jetson에 ROS 2, NVIDIA PyTorch, CUDA, 시스템 OpenCV가 설치되어 있다고 가정한다. **실물용 가상환경은 `TermProject_12_YOLO/.venv`**다. Jetson에서 실물만 실행할 때는 루트의 SAC 학습 환경 설치를 건너뛴다. YOLO는 동봉한 `vision_obb_best.pt`를 사용한다.

### 3.1 실습 장비 기본 환경 확인

새 Bash 창에서 아래 명령을 실행한다. ROS 2 경로가 없으면 실습 장비의 기본 설치 경로를 확인한다. 이 프로젝트의 설치 스크립트는 ROS 2와 서보 SDK를 설치하지 않는다.

```bash
source "$HOME/ros2_base/install/setup.bash"
command -v ros2 colcon
python3 -c "import sys, cv2, torch, rclpy, cv_bridge; print(sys.version, cv2.__version__, torch.__version__, torch.cuda.is_available())"
```

사용한 Jetson의 출력은 OpenCV `4.10.0`, NVIDIA torch `2.4.0a0+3bcc3cddb5.nv24.07`, CUDA `True`였다. **YOLO 환경이 이미 준비돼 있다면 3.4절로 이동한다.** 새로 설치할 때는 Git과 CUDA 컴파일러 `/usr/local/cuda/bin/nvcc`가 필요하다.

### 3.2 가상환경 만들기

Jetson의 NVIDIA torch/CUDA와 ROS 2를 그대로 쓰도록 시스템 패키지를 물려받는 가상환경을 만든다.

```bash
if [ -d TermProject_12_YOLO/source_code ]; then
  test -f TermProject_12_YOLO/.venv/pyvenv.cfg || python3 -m venv --system-site-packages TermProject_12_YOLO/.venv
else
  echo "프로젝트 루트(TermProject_12_Tue_Advanced)에서 실행하세요"
fi
```

### 3.3 패키지 설치 (새 환경에서만 실행)

Jetson의 NVIDIA torch 2.4 / CUDA 12.2 기준이다. `sudo` 없이 실행한다. 기존 NVIDIA torch, NumPy, 시스템 OpenCV는 바꾸지 않고, Ultralytics 8.3.253과 그 의존성, CUDA용 torchvision 0.19.0만 설치한다. torchvision 빌드는 시간이 걸린다. `--no-warn-conflicts`는 이 절의 설치 후 의존성 충돌 경고를 숨긴다. 설치 실패와 빌드 오류는 표시된다. 3.4절에서 `CUDA NMS OK`를 확인한다.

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
python3 -m pip install --no-warn-conflicts -c week7-constraints.txt \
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
  python3 -m pip install --no-warn-conflicts --no-build-isolation --no-deps .
)

# YOLO. --no-deps: 시스템 OpenCV와 GPU 패키지가 자동으로 바뀌지 않게 한다.
python3 -m pip install --no-warn-conflicts --no-deps ultralytics==8.3.253
)
```

### 3.4 기존 설치 확인과 pip 경고 진단

**기존 설치에서 pip 경고가 나왔다면 패키지나 파일을 삭제하지 말고 이 단계부터 확인한다.** 프로젝트 루트에서 아래 블록을 실행한다. 실물 노드와 같은 환경의 Python으로 모듈 위치, 버전, GPU 연산을 확인한다. 모터와 카메라는 열지 않는다.

```bash
(
set -e
source scripts/local_ros.sh
python3 -m pip --version
python3 - <<'PY'
import sys
from importlib import import_module, metadata

print("Python", sys.executable)
for pkg in ("opencv-python", "torchvision", "ultralytics"):
    try:
        print("pip", pkg, metadata.version(pkg))
    except metadata.PackageNotFoundError:
        print("No distribution metadata", pkg)
for name in ("cv2", "torch", "torchvision", "ultralytics", "rclpy", "cv_bridge"):
    mod = import_module(name)
    print(name, getattr(mod, "__version__", "-"), mod.__file__)

import cv2, torch, torchvision
print("CUDA", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA unavailable"
boxes = torch.tensor([[0., 0., 10., 10.]], device="cuda")
keep = torchvision.ops.nms(boxes, torch.ones(1, device="cuda"), 0.5)
assert keep.tolist() == [0]
print("CUDA NMS OK")
for line in cv2.getBuildInformation().splitlines():
    if "GStreamer" in line or "GUI:" in line:
        print(line)
PY
)
```

Python 실행 파일 경로가 `TermProject_12_YOLO/.venv/bin/python3`로 끝나는지 확인한다. 이 장비에서 확인했던 조합은 OpenCV 4.10.0, NVIDIA torch 2.4.0a0, torchvision 0.19.0, Ultralytics 8.3.253이다. CSI 카메라에는 GStreamer 지원이 필요하고, 검출 창을 열려면 OpenCV에 GUI 지원이 있어야 한다.

| 출력 또는 증상 | 다음 단계 |
|---|---|
| `requires opencv-python` 경고가 있고 `cv2`는 정상 로드됨 | 시스템 OpenCV는 `opencv-python` 배포 기록이 없을 수 있다. 버전과 GStreamer를 확인하고 5.1절에서 카메라 영상을 확인한다. |
| `requires torchvision` 경고가 있었지만 현재 버전 0.19.0과 `CUDA NMS OK`가 표시됨 | 설치 시점의 경고이거나 다른 Python의 기록일 수 있다. 기존 설치를 유지하고 3.5절로 간다. |
| `No module named 'cv2'` | `TermProject_12_YOLO/.venv/pyvenv.cfg`에서 `include-system-site-packages = true`인지 확인한다. 새 Bash에서 시스템 `python3 -c "import cv2; print(cv2.__file__)"`도 확인한다. |
| `No module named 'torchvision'` | 위의 Python 경로를 확인한다. 해당 환경에 없다면 3.3절에서 기존 torch 버전을 확인하고 torchvision 빌드 오류를 해결한 후 다시 확인한다. |
| CUDA가 False이거나 NMS 연산 실패 | 3.1절에서 NVIDIA torch를 먼저 확인한다. CUDA가 정상이라면 3.3절의 torchvision 빌드가 해당 torch로 완료됐는지 확인한다. |

이 경고만으로 시스템 OpenCV나 NVIDIA torch를 삭제하지 않는다. `--system-site-packages`는 Jetson의 시스템 패키지를 가져오며 `--no-deps`는 Ultralytics 설치 시 해당 구성을 유지한다. PC의 SAC 가상환경에는 Ultralytics를 설치할 필요가 없다.

### 3.5 서보 SDK 확인

로봇팔 드라이버를 실행할 Jetson에서 확인한다. 아래 명령은 SDK만 불러온다.

```bash
source scripts/local_ros.sh
python3 -c "from vassar_feetech_servo_sdk import ServoController; print('Servo SDK OK')"
```

`No module named 'vassar_feetech_servo_sdk'`가 나오는 경우에만 같은 터미널에서 `python3 -m pip install vassar-feetech-servo-sdk`를 실행하고 다시 확인한다.

## 4. ROS 2 패키지 빌드 (터미널 C)

```bash
source scripts/local_ros.sh
colcon build --symlink-install --base-paths "$SAC_DIR/source_code" "$YOLO_DIR/source_code/week07_vision_control" --packages-select term_robot_control week07_vision_control
source install/setup.bash
```

`scripts/local_ros.sh`는 ROS 2(`~/ros2_base`), YOLO `.venv`, 경로 변수(`SAC_DIR`, `YOLO_MODEL`, `CAMERA_CFG` 등)를 설정하고, 빌드 후에는 `install/setup.bash`도 읽는다. `--symlink-install`이라 이후 `joints.yaml`, `camera.yaml`, 기존 코드를 고쳐도 다시 빌드하지 않는다.

## 5. YOLO 확인과 연결 (Jetson)

### 5.1 YOLO 화면으로 검출 확인 (처음 한 번, 터미널 A)

카메라를 쓰는 다른 프로그램(5.2의 ROS 카메라 노드 등)은 먼저 끈다. 검출 창을 띄우므로 Jetson 화면(또는 `echo $DISPLAY`가 비어 있지 않은 터미널)에서 실행한다.

```bash
(
cd TermProject_12_YOLO/source_code
source ~/ros2_base/install/setup.bash
source ../.venv/bin/activate
python3 yolo_obb_live.py
)
```

초록 회전 박스와 박스 아래 흰 글씨 **`X ... Y ... mm`**(로봇 기준 작업판 좌표, 정책이 받는 값과 같은 계산)가 나온다. +X는 로봇에서 멀어지는 쪽(화면 아래), +Y는 로봇의 왼쪽(화면 오른쪽)이다.

1. 큐브를 빨간 점에 놓으면 `X 270 Y +0` 근처, 목표 중심에 놓으면 `X 390 Y +0` 근처가 나오는지 본다. 좌표 차이가 크면 카메라 위치와 설정을 확인한다.
2. 큐브를 체커 한 칸(60 mm)씩 앞뒤로 옮기면 X만, 좌우로 옮기면 Y만 약 60씩 바뀌는지 본다.
3. 여러 위치와 회전에서 박스가 큐브를 감싸는지 본다. 좌표 뒤에 `(policy ignores)`가 붙으면 정책이 그 검출을 쓰지 않는다.

Q 또는 Esc로 끝낸다.

### 5.2 ROS 카메라·YOLO 실행 (시험하는 동안 계속, 터미널 A)

5.1 창을 닫은 뒤 실행한다. 실물 정책은 이 경로(카메라 노드 → YOLO 노드 → `/vision/cube/corners`)로 큐브를 받는다.

```bash
source scripts/local_ros.sh
ros2 launch week07_vision_control object_detection.launch.py \
  python_executable:="$(command -v python3)" \
  config_path:="$YOLO_DIR/source_code/week07_vision_control/config/vision.yaml" \
  model_path:="$YOLO_MODEL" \
  camera_path:="$CAMERA_CFG"
```

로그에 2초마다 `Detected: cube X ... Y ... mm`가 나오면 연결된 것이다. 검출 박스와 좌표를 그린 영상(`/vision/debug_image`)은 다른 터미널에서 볼 수 있다(`rqt_image_view`가 설치되어 있을 때).

```bash
source scripts/local_ros.sh
ros2 run rqt_image_view rqt_image_view /vision/debug_image
```

## 6. 로봇 드라이버 실행 (터미널 B)

팔을 받친 상태에서 드라이버를 한 개만 시작한다. 시작 시 토크가 꺼진다. 한 번 켜 두면 시험마다 다시 켤 필요가 없다.

```bash
source scripts/local_ros.sh
python3 -m term_robot_control.arm_driver
```

## 7. 실물 정책 실행과 종료 (터미널 C)

터미널 A와 B를 켜 둔다. 큐브와 작업판을 준비하고 동작 범위에서 손을 뺀다. 감독자와 정지 수단을 확보한 뒤 토크를 켠다.

```bash
source scripts/local_ros.sh
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

아래 명령은 **실제 로봇팔을 준비 자세로 이동시킨 뒤 정책을 실행한다.** 한 회차는 최대 300스텝, 30초다. 짧게 시험할 때는 아래 명령 끝에 `--steps 10`을 추가한다.

```bash
python3 -m term_robot_control.policy_node --execute
```

다음 회차에는 정책 명령만 다시 실행한다. `Ctrl+C`로 정책을 종료하면 자세 유지 요청을 보낸다. 새 터미널에서 유지 요청을 보내려면 프로젝트 루트에서 아래 명령을 실행한다.

```bash
source scripts/local_ros.sh
ros2 topic pub --once /safety/hold std_msgs/msg/Bool '{data: true}'
```

**팔을 받친 다음** 같은 터미널에서 토크를 끈다. 그 후 드라이버와 카메라 노드를 종료한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```



