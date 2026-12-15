# RobotArm · SAC Pick-and-Place

SO-101 로봇팔이 초록색 큐브를 집어 하늘색 목표 영역에 내려놓는 프로젝트입니다.

## 시연 영상

| MuJoCo 시뮬레이션 | 실물 로봇팔 |
| :---: | :---: |
| [![시드 12에서 큐브를 집어 목표 영역으로 운반하는 MuJoCo 시연](media/mujoco-preview.gif)](media/mujoco-seed12.mp4?raw=true) | [![실물 SO-101 로봇팔이 초록색 큐브를 집어 옮기는 모습](media/real-arm-preview.gif)](media/real-arm.mp4?raw=true) |
| [영상 보기 · 720p MP4](media/mujoco-seed12.mp4?raw=true) · 시드 12 | [영상 보기 · 1080p MP4](media/real-arm.mp4?raw=true) · 60 fps |

## PC에서 재생하기
### Windows · PowerShell

**① 처음 한 번 설치**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_sac.ps1
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

**② 정책 재생**

```powershell
uv run python -m week12_sac.visualize --npz --seed 12
```

### Linux · Bash

프로젝트 루트에서 터미널을 엽니다. Ubuntu에서는 그래픽 라이브러리 설치를 위해 `sudo` 암호를 요청할 수 있습니다. WSL에서는 GUI를 표시할 수 있는 환경이 필요합니다.

**① 처음 한 번 설치**

```bash
bash scripts/setup_sac.sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv --version
```

**② 정책 재생**

```bash
uv run python -m week12_sac.visualize --npz --seed 12
```

## 화면 조작

MuJoCo 3D 창과 상단·정면 카메라 창이 열립니다. 첫 회차는 영상과 같은 시드 12에서 시작하고, 다음 회차마다 시드가 1씩 증가합니다. 시연 영상은 파지 과정을 가까이 보여 주기 위해 시점을 조절했습니다.

| 키 | 동작 |
| --- | --- |
| `Space` | 일시정지 또는 재개 |
| `N` 또는 `R` | 다음 시드로 이동 |
| `Q` 또는 `Esc` | 종료 |
