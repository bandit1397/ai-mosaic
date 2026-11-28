# Windows 실행 파일(폴더형) 만들기 → dist\AIMosaicStudio\AIMosaicStudio.exe
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv\Scripts\python.exe -m pip install pyinstaller
& .\.venv\Scripts\pyinstaller.exe --noconfirm --clean --windowed --name AIMosaicStudio `
    --paths . `
    --add-data "models;models" `
    --collect-binaries av `
    --hidden-import onnxruntime `
    app\main.py
# Windows 10/11 에는 UCRT 가 내장되어 있음. PATH 에서 섞여 들어온 오래된 api-ms-win-*.dll/ucrtbase.dll/icu*.dll(다른 프로그램의 구버전)은 Qt 로딩을 깨뜨리므로 제거
Get-ChildItem dist\AIMosaicStudio\_internal -File | Where-Object { $_.Name -like 'api-ms-win-*.dll' -or $_.Name -eq 'ucrtbase.dll' -or $_.Name -like 'icu*.dll' } | Remove-Item -Force
Write-Host "완료: dist\AIMosaicStudio\AIMosaicStudio.exe (폴더째 복사해서 사용)" -ForegroundColor Green
