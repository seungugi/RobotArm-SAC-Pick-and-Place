# RobotArm · SAC Pick-and-Place

SO-101 로봇팔이 초록색 큐브를 집어 하늘색 목표 영역에 내려놓는 프로젝트입니다.

## 시연 영상

| MuJoCo 시뮬레이션 | 실물 로봇팔 |
| :---: | :---: |
| [![시드 12에서 큐브를 집어 목표 영역으로 운반하는 MuJoCo 시연](media/mujoco-preview.gif)](media/mujoco-seed12.mp4?raw=true) | [![실물 SO-101 로봇팔이 초록색 큐브를 집어 옮기는 모습](media/real-arm-preview.gif)](media/real-arm.mp4?raw=true) |
| [영상 보기 · 720p MP4](media/mujoco-seed12.mp4?raw=true) · 시드 12 | [영상 보기 · 1080p MP4](media/real-arm.mp4?raw=true) · 60 fps |

## 시뮬레이션 재생

**사용 중인 운영체제의 코드 블록 하나만 복사해 터미널에 붙여넣고 Enter를 누르세요.** 프로젝트 다운로드부터 uv, Python 3.10, 패키지 설치까지 마치면 학습된 정책이 MuJoCo에서 시드 12로 실행됩니다.

- 처음 실행할 때는 인터넷 연결이 필요합니다. 비공개 저장소이므로 로그인 창이 뜨면 저장소에 접근할 수 있는 GitHub 계정으로 인증하세요.
- 프로젝트는 홈 폴더의 `RobotArm-SAC-Pick-and-Place`에 저장됩니다. 이미 압축을 풀었다면 `README.md`와 `scripts`가 있는 폴더에서 같은 코드를 실행하세요.
- 다시 재생할 때도 같은 코드를 사용하세요. 기존 프로젝트와 설치된 패키지를 재사용합니다.

### Windows · PowerShell

시작 메뉴에서 **PowerShell**을 엽니다. Git이 없으면 `winget`으로 설치합니다. 설치 승인 창이 뜰 수 있습니다.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $dir = Join-Path $HOME 'RobotArm-SAC-Pick-and-Place'
    if (Test-Path .\scripts\setup_sac.ps1) { $dir = $PWD.Path }
    if (-not (Test-Path -LiteralPath $dir)) {
        if (-not (Get-Command git.exe -ErrorAction SilentlyContinue)) {
            winget install --id Git.Git -e --source winget
            if ($LASTEXITCODE -ne 0) { throw 'Git installation failed' }
            $env:Path = "$env:ProgramFiles\Git\cmd;$env:LOCALAPPDATA\Programs\Git\cmd;$env:Path"
        }
        git.exe clone --depth 1 https://github.com/seungugi/RobotArm-SAC-Pick-and-Place.git $dir
        if ($LASTEXITCODE -ne 0) { throw 'Git clone failed' }
    }
    Set-Location -LiteralPath $dir
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_sac.ps1
    if ($LASTEXITCODE -ne 0) { throw 'SAC setup failed' }
    & .\.venv\Scripts\python.exe -m week12_sac.visualize --npz --seed 12
}
```

### Linux · Bash

Ubuntu 데스크톱이나 GUI를 지원하는 WSL에서 **터미널**을 엽니다. 패키지 설치 중 `sudo` 암호를 요청할 수 있습니다.

```bash
(
    set -e
    dir="$HOME/RobotArm-SAC-Pick-and-Place"
    if [[ -f scripts/setup_sac.sh ]]; then dir="$PWD"; fi
    if [[ ! -d "$dir" ]]; then
        if ! command -v git >/dev/null || ! command -v gh >/dev/null; then
            sudo apt-get update
            sudo apt-get install -y git gh curl
        fi
        gh auth status --hostname github.com >/dev/null 2>&1 ||
            gh auth login --hostname github.com --git-protocol https --web
        gh repo clone https://github.com/seungugi/RobotArm-SAC-Pick-and-Place.git "$dir" -- --depth 1
    fi
    cd "$dir"
    if ! command -v curl >/dev/null && ! command -v wget >/dev/null; then
        sudo apt-get update
        sudo apt-get install -y curl
    fi
    bash scripts/setup_sac.sh
    ./.venv/bin/python -m week12_sac.visualize --npz --seed 12
)
```

## 화면 조작

MuJoCo 3D 창과 상단·정면 카메라 창이 열립니다. 첫 회차는 영상과 같은 시드 12에서 시작하고, 다음 회차마다 시드가 1씩 증가합니다. 시연 영상은 파지 과정을 가까이 보여 주기 위해 시점을 조절했습니다.

| 키 | 동작 |
| --- | --- |
| `Space` | 일시정지 또는 재개 |
| `N` 또는 `R` | 다음 시드로 이동 |
| `Q` 또는 `Esc` | 종료 |
