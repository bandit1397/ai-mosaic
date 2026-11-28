# AI Video Mosaic Studio 설치 스크립트 (Windows PowerShell)
# 사용: PowerShell 에서  .\scripts\install.ps1   (실행 정책 오류 시: powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# Python 3.12 권장 (3.11~3.13 가능)
$py = $null
foreach ($v in @("3.12", "3.13", "3.11")) {
    try { & py -$v -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = $v; break } } catch {}
}
if (-not $py) { Write-Host "Python 3.11~3.13 이 필요합니다. https://www.python.org 에서 설치하세요." -ForegroundColor Red; exit 1 }
Write-Host "Python $py 사용"

if (-not (Test-Path ".venv")) { & py -$py -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# GPU 가속(선택): Windows 의 NVIDIA/AMD/Intel GPU 를 무료로 사용 (onnxruntime-directml)
$gpu = Read-Host "GPU 가속(onnxruntime-directml)을 설치할까요? (Y/n)"
if ($gpu -ne "n") { & .\.venv\Scripts\python.exe -m pip install onnxruntime-directml }

# 무료 AI 모델 다운로드 + SHA-256 검증
& .\.venv\Scripts\python.exe scripts\download_models.py --tests
Write-Host "`n설치 완료. 실행: .\scripts\run.ps1" -ForegroundColor Green
