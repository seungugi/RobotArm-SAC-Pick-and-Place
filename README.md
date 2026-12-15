# RobotArm · SAC Pick-and-Place

SO-101 로봇팔이 초록색 큐브를 집어 하늘색 목표 영역에 내려놓는 프로젝트입니다. MuJoCo에서 **171만 스텝** 학습한 SAC V5 정책을 담았습니다. PC에서 바로 재생할 수 있으며 실물 장비나 별도 학습은 필요하지 않습니다.

## 시연 영상

| MuJoCo 시뮬레이션 | 실물 로봇팔 |
| :---: | :---: |
| [![시드 12에서 큐브를 집어 목표 영역으로 운반하는 MuJoCo 시연](media/mujoco-preview.gif)](media/mujoco-seed12.mp4?raw=true) | ![실물 로봇팔 시연 영상 업로드 예정](media/real-arm-placeholder.svg) |
| [영상 보기 · 720p MP4](media/mujoco-seed12.mp4?raw=true) · 시드 12 | 촬영 후 업로드 예정 |

<!-- 실물 촬영 후 위 표의 오른쪽 칸에 실물 영상 썸네일과 재생 링크를 넣습니다. -->

## PC에서 재생하기

GitHub에서 **Code → Download ZIP**을 선택하고 압축을 풉니다. `README.md`, `scripts`, `uv.lock`이 함께 보이는 폴더가 프로젝트 루트입니다. 아래에서 운영체제에 맞는 한 가지 방법을 선택하세요.

처음 설치할 때는 인터넷 연결이 필요합니다. 설치 스크립트가 `uv`, Python 3.10, CPU용 PyTorch와 MuJoCo를 준비합니다. **`SAC environment ready`**가 표시되면 재생 명령을 실행하세요.

### Windows · PowerShell

파일 탐색기에서 프로젝트 루트를 열고 주소창에 `powershell`을 입력한 뒤 Enter를 누릅니다.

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

다음부터는 프로젝트 루트에서 **② 정책 재생**만 실행하면 됩니다. 한 회차만 보려면 재생 명령 끝에 `--count 1`을 붙이세요.
