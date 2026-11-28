# 테스트 실행 (합성 영상으로 노출 0·싱크·원본 보존·버튼=단축키 검증)
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:QT_QPA_PLATFORM = "offscreen"
& .\.venv\Scripts\python.exe -m pytest -v @args
