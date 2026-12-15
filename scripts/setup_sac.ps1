# SAC training / MuJoCo simulation environment, managed by uv (Windows PowerShell).
# Installs uv if missing; uv downloads Python 3.10 and every package into <repository>\.venv
# (uv.lock pins the versions when present). Nothing is installed into a system Python.
# Native tools (uv) report progress on stderr; failures are detected with $LASTEXITCODE
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[setup] installing uv"
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if ($LASTEXITCODE -ne 0) { throw "uv installation failed" }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
uv --version
if ($LASTEXITCODE -ne 0) { throw "uv is not available" }

Push-Location $Root
try {
    Write-Host "[setup] uv sync (Python 3.10 + packages -> $Root\.venv)"
    if (Test-Path uv.lock) { uv sync --locked } else { uv sync }
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
    uv run python scripts\check_sac_env.py
    if ($LASTEXITCODE -ne 0) { throw "environment check failed" }
}
finally {
    Pop-Location
}
Write-Host ""
Write-Host "Done. From the repository root: uv run python -m week12_sac.<module> ..."
