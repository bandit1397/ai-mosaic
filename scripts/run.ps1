# 실행:  .\scripts\run.ps1  [동영상 경로]
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv\Scripts\python.exe -m app.main @args
