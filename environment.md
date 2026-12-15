# 실행 환경

- SAC 학습·MuJoCo 시뮬레이션: uv가 관리하는 저장소 루트의 `.venv` (정의: `pyproject.toml` + `uv.lock`, 설치: `scripts/setup_sac.sh` 또는 `scripts/setup_sac.ps1`). Windows/macOS/Linux PC와 Jetson에서 같은 버전을 쓴다: Python 3.10(uv가 내려받음), torch 2.4.1 CPU, NumPy 1.26.4, MuJoCo 3.11.0, SB3 2.7.1, Gymnasium 1.2.1, OpenCV 4.10.0.84, SciPy 1.13.1. SB3 2.7.1은 torch>=2.3을 요구하며 2.9.x는 torch>=2.8을 요구한다. https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/install.html
- x86_64 Linux와 Windows의 torch는 PyTorch CPU 인덱스(https://download.pytorch.org/whl/cpu)에서, macOS·ARM64 Linux(Jetson)는 PyPI(이미 CPU 빌드)에서 받는다. Jetson의 시스템 NVIDIA torch/CUDA는 건드리지 않는다.
- `uv.lock`을 git에 커밋한다. 설치 스크립트와 CI는 lock이 있으면 `uv sync --locked`로 같은 버전을 설치하고, lock과 `pyproject.toml`이 어긋나면 실패한다. 패키지를 바꾼 뒤에는 `uv lock`으로 다시 만들고 커밋한다.
- YOLO/실물 실행용 `TermProject_12_YOLO/.venv`는 기존 7주차 환경 그대로 Jetson에서만 사용한다. CUDA torchvision과 cv_bridge를 유지한다. 실물 정책 노드는 NumPy로 추론하므로 SAC 환경이 필요 없다.

```bash
uv run bash scripts/capture_environment.sh environment_records/sac
```

```bash
source scripts/local_ros.sh
bash scripts/capture_environment.sh environment_records/robot
```
