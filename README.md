# RobotArm · SAC Pick-and-Place

SO-101 로봇팔이 초록색 큐브를 집어 목표 영역에 내려놓는 프로젝트입니다.

## 시연 영상

| MuJoCo 시뮬레이션 | 실물 로봇팔 |
| :---: | :---: |
| [![시드 12에서 큐브를 집어 목표 영역으로 운반하는 MuJoCo 시연](media/mujoco-preview.gif)](media/mujoco-seed12.mp4?raw=true) | [![실물 SO-101 로봇팔이 초록색 큐브를 집어 옮기는 모습](media/real-arm-preview.gif)](media/real-arm.mp4?raw=true) |
| [영상 보기 · 720p MP4](media/mujoco-seed12.mp4?raw=true) · 시드 12 | [영상 보기 · 1080p MP4](media/real-arm.mp4?raw=true) · 60 fps |

## 시뮬레이션 재생

### Windows · PowerShell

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

## 재학습 
학습을 다시 하고 싶다면 프로젝트 루트의 TermProject_12_SAC 폴더안의 practice.md를 참고해주세요.

## 실물 적용
실물 적용시 프로젝트 루트의 practice.md 파일을 참고해주세요 기기마다 별도의 보정이 필요하니 보정 없이 실행시 시뮬레이션과 동작이 다를수있습니다. 현재 보정값은 저희 조가 직접 측정한 보정값입니다.


