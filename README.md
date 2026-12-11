# AI Video Mosaic Studio

여러 사람이 등장하는 동영상에서 **선택한 사람의 얼굴만** 자동·수동으로 모자이크하는 Windows 프로그램입니다.
**완전 무료(오픈소스·무료 모델)** 이며, 모든 처리는 **이 PC 안에서만** 이루어집니다(영상·얼굴 정보를 인터넷으로 보내지 않음).

설계 문서: [reserch.md](reserch.md) / reserch.pdf · v0.2 설계: [reserch_v0.2.md](reserch_v0.2.md) · v0.3 설계: [reserch_v0.3.md](reserch_v0.3.md) · v0.4 설계: [reserch_v0.4.md](reserch_v0.4.md) · 사용법: [manual.md](manual.md) · **개발 기록·다음 작업 안내: [process.md](process.md)**

현재 버전: **0.3.0** (수동 ROI 따라그리기·구간고정)

## 주요 기능

| 기능 | 내용 |
|---|---|
| AI 얼굴 감지·추적 | YuNet 얼굴 감지 + YOLOX 사람 감지 + ByteTrack 방식 추적 |
| 가장자리에서 조금씩 등장/퇴장하는 얼굴 | 역방향·정방향 옵티컬 플로우 추적 + 가장자리 외삽 + 시간 여유 → **처음 보이는 프레임부터** 모자이크 |
| 가려졌다 다시 나타나는 얼굴 | 얼굴 특징(SFace) + 이동 예측으로 같은 인물로 연결, 가림 구간 보간, 전신 위치로 머리 추정 |
| 얼굴이 사라진 뒤 남는 모자이크 제거 (v0.2) | 추정 박스 유지 시간 제한(0.6~1.5초), 박스 안 얼굴 재확인, 배경·앞사람 따라가기 차단, 감지에서 먼 추정 정리, `🧽 추정지우기` |
| 수동 ROI 를 여러 프레임에 (v0.3) | `🖐 따라그리기 (F)`: 프레임을 넘기면 박스가 따라옴(움직이면 끌어 맞춤) · `📌 구간고정 (H)`: 시작~종료점 구간 전체에 같은 박스 — 놓친 얼굴, 번호판·화면·문서 등 |
| 주황·보라 추정 구간 모자이크 해제 (v0.4) | `🔓 구간해제 (U)`: 현재 구간 · `📋 구간해제목록 (Ctrl+U)`: 골라서 또는 모든 인물 한꺼번에, **구간 앞·뒤 여유 프레임(기본 5)은 모자이크 유지**, 행마다 여유 조정, 실행 취소 1회 |
| 선택한 사람만 모자이크 | 인물 목록 체크 또는 영상 위 박스 더블클릭 (기본값: 모두 모자이크) |
| 프레임 단위 편집 | ±1 / ±10 프레임 이동, 박스 그리기·이동·크기 조절·삭제, 키프레임 보간, "여기부터 추적" |
| 모든 기능 = 버튼 + 단축키 | 같은 기능을 버튼·메뉴·우클릭·단축키로 실행 (단축키 변경 가능) |
| 타임라인 | 인물별 녹(완료)/주황(가림·추정 확인)/보라(얼굴 없는 추정 1초+)/빨강(검토 필요)/회색(제외), 클릭 이동, 확대/축소, 검토 완료 표시 |
| 누락 검사 | 모자이크 적용 후 얼굴을 다시 찾아 모자이크 밖에 남은 얼굴을 경고 |
| 구간 자르기 | 정밀(프레임 단위) / 빠른(무손실 스트림 복사), 원본 유지 |
| 복원 방지 모자이크 (v0.5, v0.5.1 부터 기본 방식) | 박스 긴 변 4~6칸 + 색 16단계 + 인물별 고정 무작위 무늬(씨앗 미저장) + **시간 고정**(기본 2초 동안 칸 색 고정 → 여러 프레임을 모아도 정보가 쌓이지 않음) + 최소 여백 25% |
| 저장 위치 지정 (v0.4.1) | 내보내기·자르기 저장 때 폴더·이름 선택(지난 폴더 기억), 원본 경로 거부, 덮어쓰기 확인(기본 아니요). 설정에서 끄면 기본 폴더에 바로 저장 |
| 자동 저장 | 모자이크 영상은 `03_Mosaic` 에 새 파일로 저장(번호 자동 증가) + 처리 보고서(원본 해시 확인) |
| 형식 | MP4, MOV, MKV, AVI, WMV, MPG, TS, WebM 등 FFmpeg 가 읽는 형식, 가변 프레임률·회전 영상, 음성 유지 |
| 작업 저장·복구 | 프로젝트 저장, 90초마다 자동 저장, 비정상 종료 후 복구, 실행 취소/다시 실행 |

## 설치 (최초 1회, 인터넷 필요)

1. Python 3.12 설치 (https://www.python.org — 설치 시 "py launcher" 포함)
2. PowerShell 에서 이 폴더로 이동 후:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1
   ```
   - 가상환경(.venv) 생성, 패키지 설치, 무료 AI 모델 3개 다운로드(SHA-256 검증)
   - GPU 가속(onnxruntime-directml, 무료) 설치 여부를 묻습니다 — NVIDIA/AMD/Intel GPU 모두 지원

이후에는 인터넷 없이 동작합니다.

## 실행

```powershell
.\scripts\run.ps1                 # 또는 .\scripts\run.ps1 "D:\영상\cctv.mp4"
```

실행 파일 만들기(파이썬 없는 PC 용): `.\scripts\build_exe.ps1` → `dist\AIMosaicStudio\AIMosaicStudio.exe` (폴더째 복사).
설치 확인: `AIMosaicStudio.exe --selftest 영상.mp4` → `%APPDATA%\AIMosaicStudio\selftest.log`

## 작업 순서

1. **📂 열기 (Ctrl+O)** — 동영상 선택. 영상 옆에 `Video_Mosaic_Project\영상이름\` 작업 폴더가 만들어집니다.
2. (선택) **⟦ 시작점 (I) / ⟧ 종료점 (O) → ✂ 자르기 저장 (Ctrl+T)** — 필요한 구간만 잘라 `02_Trimmed` 에 저장하고 그 파일로 작업
3. **🤖 AI 분석 (F5)** — 진행률 표시, **⏹ 중단(Esc)** 후 다시 F5 를 누르면 이어서 분석
4. **오른쪽 인물 목록**에서 모자이크하지 않을 사람의 체크 해제 (또는 영상 위 박스 더블클릭)
5. **⚠ 다음검토 (Ctrl+→)** 로 주황/빨강 구간을 차례로 확인
   - 박스가 어긋나면 드래그로 이동·크기 조절 (자동 결과보다 수동 수정이 항상 우선)
   - 놓친 얼굴: **➕ 추가 (M)** 로 그리고 **⇆ 추적 (T)** 으로 앞뒤 자동 추적
   - 확인이 끝나면 **✔ 검토완료 (Enter)**
6. **🔎 누락 검사 (F6)** — 모자이크 밖에 남은 얼굴이 있는지 다시 확인
7. **🎬 내보내기 (Ctrl+E)** — 저장 위치 선택(기본 `03_Mosaic\영상이름_mosaic_001.mp4`) + `_report.json`

> 업무용으로 사용할 때는 자동 결과를 100% 신뢰하지 말고, 최종 영상을 반드시 육안으로 검토하세요.

## 단축키 (모두 버튼으로도 실행 가능, F1 로 보기, 도움말 → 단축키 변경)

| 기능 | 단축키 | 기능 | 단축키 |
|---|---|---|---|
| 재생/정지 | Space | 모자이크 영역 추가 | M |
| ±1 프레임 | ← / → | 선택 도구 | V |
| ±10 프레임 | Shift+← / → | 삭제(현재 프레임) | Delete |
| 처음/끝 | Home / End | 구간 삭제(I~O) | Shift+Delete |
| | | 추정 박스만 삭제(I~O) | Ctrl+Shift+Delete |
| | | 주황/보라 구간 해제 / 목록 | U / Ctrl+U |
| 이전/다음 검토 구간 | Ctrl+← / → | 여기부터 추적 | T |
| 프레임·시간 이동 | Ctrl+G | 키프레임 고정 / 자동값 복원 | K / Shift+K |
| 자르기 시작/종료 | I / O | 인물 병합 / 분리 | Ctrl+J / Ctrl+B |
| 자르기 저장 | Ctrl+T | 사각형 / 타원 | R / E |
| 실행 취소/다시 실행 | Ctrl+Z / Ctrl+Y | 미리보기 / 박스 표시 | P / B |
| 저장 / 내보내기 | Ctrl+S / Ctrl+E | 화면 확대/축소/맞춤 | Ctrl+= / Ctrl+- / Ctrl+0 |
| AI 분석 / 중단 | F5 / Esc | 타임라인 확대/축소 | Ctrl+↑ / Ctrl+↓ |
| 누락 검사 | F6 | 검토 완료 | Enter |

마우스: 박스 드래그=이동, 모서리=크기, 더블클릭=모자이크 토글, 우클릭=편집 메뉴, Ctrl+휠=확대, Alt+드래그=화면 이동.

## 테스트

```powershell
.\scripts\test.ps1
```
합성 영상(가장자리 등장, 기둥 뒤 가림, 3인 중 1인 제외, 가변 프레임률, 음성)을 자동 생성해 검증합니다.
- 대상 얼굴 **노출 프레임 0**, 첫 등장 프레임부터 모자이크, 가림 후 같은 인물 유지
- 출력 프레임 수·길이·음성 길이 일치, 가변 프레임률 타임스탬프 보존, 원본 SHA-256 불변
- 정밀 자르기 프레임 수, 파일명 중복 방지, 프로젝트 저장/불러오기
- 모든 기능에 버튼과 단축키가 있고, 버튼 클릭과 단축키 결과가 같은지(pytest-qt)

## 폴더 구조

```
app/core/   media.py(입출력·프레임 인덱스) detect.py(YuNet·SFace·YOLOX) track.py(ByteTrack·옵티컬 플로우)
            analysis.py(7단계 분석) mask.py(수동>자동·렌더링·상태) export.py(내보내기·자르기·누락 검사) project.py
app/ui/     main_window.py actions.py(버튼=단축키 QAction) video_view.py timeline.py person_panel.py dialogs.py workers.py
scripts/    install.ps1 run.ps1 test.ps1 build_exe.ps1 download_models.py
            check_output.py(실제 영상 잔여 얼굴 검사·버전 비교) md2pdf.py(문서 PDF 변환)
tests/      synth.py(합성 영상+정답) evaluate.py test_core.py test_gui.py
```

## 라이선스(구성 요소)

PySide6(LGPL-3.0), OpenCV(Apache-2.0), PyAV(BSD), NumPy/SciPy(BSD), FFmpeg(PyAV 내장, LGPL/GPL),
YuNet(MIT), SFace(Apache-2.0), YOLOX(Apache-2.0), onnxruntime-directml(MIT, 선택). 유료 API·클라우드 사용 없음.
테스트용 단체 사진(tests/data/group.jpg)은 OpenCV Zoo 예제 이미지이며 프로그램 실행에는 필요하지 않습니다.
