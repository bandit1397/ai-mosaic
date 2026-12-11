# AI Video Mosaic Studio — 개발 과정 기록 (process.md)

> 목적: 다음 작업(기능 추가·수정·재설치·다른 PC 이전) 때 **이미 겪은 시행착오를 반복하지 않도록** 개발 과정, 결정 사항, 함정과 해결책을 기록한다.
> 기록일: 2026-11-28 · 작업 위치: `C:\Users\owner\Desktop\ai mosaic` · GitHub: https://github.com/bandit1397/ai-mosaic (main = v0.1.0, 브랜치 `fix/stale-mosaic` = v0.2.0)
> **다음 업그레이드를 시작할 때는 12장부터 읽는다.**

---

## 1. 진행 순서 요약

| 단계 | 한 일 | 결과물 |
|---|---|---|
| 1 | 요구사항 정리 → 무료 구성으로 상세 설계 | `reserch.md`, `reserch.pdf` |
| 2 | 편집 도구·단축키를 모두 버튼으로도 실행하도록 설계 보완 | `reserch.md` 6.3~6.5절 |
| 3 | 설계 재검토 → 실제 구현 → 합성 영상으로 검증 → 버그 수정 반복 | `app/`, `tests/`, `scripts/` |
| 4 | 실행 파일(exe) 빌드 및 자가 시험 | `dist/AIMosaicStudio/` |
| 5 | 문서화 | `README.md`, `reserch.md` 18장, `process.md`, `manual.md(.pdf)` |
| 6 | **v0.2** (브랜치 `fix/stale-mosaic`): 얼굴이 사라진 뒤 남는 모자이크 제거 — 실제 영상 분석 → 설계 → 구현 → exe 재빌드 → 문서 | `reserch_v0.2.md(.pdf)`, 11장 |

---

## 2. 개발 환경 (이 PC 기준)

| 항목 | 값 | 비고 |
|---|---|---|
| OS | Windows 10 Pro 19045 | |
| CPU / GPU | i5-7400 (4스레드) / GTX 1050 | CPU 가 느림 → 분석 속도의 주 병목 |
| Python | 3.11·3.12·3.13·3.14 설치됨, **3.12 가상환경 사용** | 3.14 는 일부 패키지 휠이 늦게 나옴 |
| 가상환경 | `.venv` (`py -3.12 -m venv .venv`) | |
| 주요 패키지 | PySide6 6.12, av 19.0.2(FFmpeg 9 내장), opencv-contrib-python 5.1, numpy, scipy, onnxruntime-directml 1.24, pytest, pytest-qt, pyinstaller | |
| FFmpeg 실행 파일 | `C:\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe` | "빠른 자르기"에만 사용 (나머지는 PyAV 내장 FFmpeg) |
| 모델 | `models\` 의 ONNX 3개 (OpenCV Zoo) | `scripts\download_models.py` 가 SHA-256 검증 |

모델 SHA-256 (다시 받을 때 확인용):
- `face_detection_yunet_2023mar.onnx` 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
- `face_recognition_sface_2021dec.onnx` 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
- `object_detection_yolox_2022nov.onnx` c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063

다운로드 주소: `https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/<폴더>/<파일>` (Git LFS 파일이라 `raw.githubusercontent` 가 아니라 `media.githubusercontent` 를 써야 실제 파일이 받아진다)

---

## 3. 핵심 결정 사항과 이유

| 결정 | 이유 |
|---|---|
| **무료·배포 제약 적은 모델만 기본 사용**: YuNet(MIT), SFace(Apache-2.0), YOLOX(Apache-2.0) | Ultralytics YOLO·BoxMOT 는 AGPL(배포 시 소스 공개), InsightFace 가중치는 비상업 전용 |
| **onnxruntime 대신 OpenCV DNN 기본** | OpenCV 하나로 세 모델 모두 실행 가능 → 설치 단순. onnxruntime-directml 은 GPU 가속용 선택 |
| YOLOX 는 onnxruntime-directml 이 있으면 GPU 로 실행 | CPU 235ms → DirectML 31ms (GTX 1050) |
| YuNet 은 OpenCV 로 실행 | ONNX 파일 입력 크기가 640×640 고정이라 onnxruntime 에선 별도 후처리 필요(미구현) |
| ByteTrack 은 **직접 구현** (scipy 헝가리안) | 외부 추적 라이브러리(AGPL 등) 의존 제거 |
| **멀티 패스 분석** (감지 → 추적 → 양끝 확장 → 연결 → 클러스터링 → 보간) | 저장된 영상이므로 앞뒤 프레임을 모두 활용 가능 → 부분 등장·가림 해결의 핵심 |
| **자동 레이어 + 수동 레이어** | 사용자의 수정이 항상 우선, 재분석해도 수동 수정 보존 |
| **"의심되면 가린다"** (fail-safe) | 노출 1프레임이 과잉 모자이크보다 위험. 한 프레임에 박스 여러 개 허용 |
| 저장은 SQLite 대신 **JSON + pickle 캐시** | 구조 단순, 원자적 저장(임시파일→교체)으로 충분 |
| 모든 기능을 **하나의 QAction** 으로 정의 | 버튼·메뉴·우클릭·단축키가 항상 같은 동작/같은 활성 상태 |
| 버튼 아이콘은 **글리프(문자)로 그려서** 사용 | 아이콘 파일 불필요, 오프라인, 라이선스 문제 없음 |
| 테스트는 **합성 영상 + 정답 박스** | 실제 인물 영상은 개인정보 문제. 노출 여부를 픽셀 단위로 자동 측정 가능 |

---

## 4. 겪은 문제와 해결 (같은 실수 반복 금지 목록)

### 4.1 감지·분석

| 증상 | 원인 | 해결 | 위치 |
|---|---|---|---|
| YuNet 결과 0개 | 패딩·타일 좌표 보정 때 x,y 뿐 아니라 **w,h(2,3열)까지 빼고 더함** | 좌표 열만 보정: `XS=[0,4,6,8,10,12]`, `YS=[1,5,7,9,11,13]` | `detect.py` |
| YOLOX 감지 수 적음 | OpenCV Zoo 예제는 RGB 변환하지만 이 모델은 **BGR 입력이 정답** (BGR 10개 vs RGB 3개) | BGR 그대로 입력 | `detect.py` |
| 가장자리 얼굴이 6~9프레임 노출 | 역방향 확장이 **걸러진 잡음 감지(같은 얼굴 조각)와 부딪혀** 바로 멈춤 | 다른 "유효 트랙렛"의 감지와 부딪힐 때만 중단 | `analysis.extend_tracklets` |
| 가장자리 외삽 박스가 화면 안쪽으로 이동 / 등장 전 프레임까지 30프레임 과잉 모자이크 | 역방향 외삽에서 **속도 부호를 두 번 뒤집음** | 속도는 항상 시간 순방향으로 계산, `step = v * direction` | `analysis._extrapolate` |
| 기둥 뒤로 반쯤 가려질 때 얼굴 일부 노출 | 감지 박스가 **보이는 조각 크기로 작아짐** | 크기 안정화: 직전 15프레임 중앙값 크기와 합집합 | `Tracklet._stabilize` |
| 가림 구간에서 전신 기반 박스가 엉뚱한 위치 | 잘못된 전신 박스 연결 | 짧은 공백은 보간 우선, 전신 연결은 5회 이상·표준편차<0.15 일 때만, 부분 가림 구간엔 보간 박스를 **추가** | `finalize_person`, `body_head_fill` |
| 테스트 영상의 C 가 화면 중앙에 갑자기 등장 | 합성 영상 위치식에 `f` 대신 `f-30` 을 써야 했음 | 수정 | `tests/synth.py` |

### 4.2 영상 입출력

| 증상 | 원인 | 해결 |
|---|---|---|
| VFR 영상 내보내기 후 프레임 간격이 균등해짐 | 인코더 `codec_context.time_base` 기본값이 1/fps 라 PTS 반올림 | `ovs.codec_context.time_base = 원본 time_base` |
| MPEG-4 인코더 열기 실패 (Invalid argument) | MPEG-4 는 time_base 분모가 16비트(≤65535)까지 | MPEG-4 일 때 1/(fps×1000) 로 제한 |
| h264_nvenc 열기 실패 (Function not implemented) | 이 PC GPU 드라이버/빌드 미지원 | 첫 프레임 인코딩 실패 시 libx264 → h264_mf → mpeg4 자동 전환 |
| MPEG-TS 에서 "프레임 0 을 읽을 수 없음" | TS 파일은 **탐색 후 프레임이 안 나오는** 경우가 있음 | 탐색 실패 시 컨테이너를 다시 열어 처음부터 순차 디코딩 (`seek_broken`) |
| TS 자르기 결과에 음성 없음 | 음성은 절대 시간, 영상은 첫 프레임 기준 상대 시간 → **시작 오프셋(1.47초) 불일치** | 음성 시간에서 영상 첫 프레임 절대 시간(offset)을 뺌 |
| (설계 단계에서 예방) 긴 영상 내보내기 시 메모리 폭증 | 영상 전부 쓴 뒤 음성 쓰면 muxer 가 모두 버퍼링 | 영상 프레임마다 음성을 교차 기록 (`_AudioPump.pump_until`) |
| (예방) 스마트폰 회전 영상 | 표시 행렬 회전 | `frame.rotation` 반대 방향으로 픽셀 회전 후 처리·저장(메타데이터 0°) |

### 4.3 GUI

| 증상 | 원인 | 해결 |
|---|---|---|
| 재생 바 오른쪽 위젯이 `»` 로 숨겨짐 | 1600px 폭에서 버튼이 너무 많음 | 프레임 번호 칸은 자르기 바, 시간 표시는 타임라인 바, 범례는 타임라인 아래 줄로 이동 |
| 종료 시 `QUndoStack already deleted` 오류 | 종료 중 시그널 발생 | `_safe_update()` 로 RuntimeError 무시 |
| (예방) Space 키가 버튼을 눌러버림 | 포커스 가진 버튼이 Space 처리 | 모든 도구 버튼 `setFocusPolicy(Qt.NoFocus)` |
| (예방) 숫자 입력칸에서 Enter 가 "검토 완료" 실행 | Return 단축키 충돌 | 포커스가 입력칸이면 검토 완료 대신 포커스만 영상으로 |

### 4.4 실행 파일(PyInstaller)

| 증상 | 원인 | 해결 |
|---|---|---|
| exe 실행 시 "Unhandled exception in script" (1) | `app\main.py` 기준으로 분석해 **`app` 패키지를 못 찾음** | `--paths .` 추가 |
| (2) 창 모드에서만 실패 | `--windowed` 에서는 `sys.stdout/stderr = None` | `main.py` 맨 앞에서 devnull 로 대체 |
| (3) `DLL load failed while importing QtGui` (콘솔 빌드는 정상) | 중첩 PowerShell 의 PATH 에 있던 **다른 프로그램의 구버전 `icudt58.dll`/`icuuc.dll`(+ api-ms-win-*.dll)** 이 번들에 섞여 Qt 가 잘못된 ICU 로드 | 빌드 후 `_internal` 의 `icu*.dll`, `api-ms-win-*.dll`, `ucrtbase.dll` 삭제 (Win10/11 내장) |
| 원인 추적이 어려움 | 창 모드는 오류 출력이 안 보임 | `%APPDATA%\AIMosaicStudio\crash.log` 기록, `--selftest` 옵션 추가 |

**디버깅 요령:** 창 모드 exe 가 실패하면 ① crash.log 확인 ② 같은 옵션에 `--console` 로 빌드해 비교 ③ 두 빌드의 `_internal` DLL 목록을 `comm` 으로 비교.

### 4.5 도구·작업 환경 함정

| 함정 | 대처 |
|---|---|
| Git Bash 의 `mktemp`(`/tmp/...`) 경로를 Windows Python/ffmpeg 가 못 찾음 | 임시 파일은 `C:/Users/.../scratchpad` 같은 Windows 경로 사용 |
| Python `-I` 옵션으로 실행하면 사용자 site 의 패키지(markdown) 못 찾음 | 직접 작성한 스크립트는 `-I` 없이 실행 |
| heredoc 안 Python 문자열의 `\\n`, `C:\\Users` 가 깨짐(실제 줄바꿈/`\U` 이스케이프 오류) | 경로·역슬래시가 들어가는 수정은 Edit 도구 사용 |
| PowerShell 5.1 이 BOM 없는 UTF-8 `.ps1` 의 한글을 깨뜨림 | `.ps1` 은 **UTF-8 BOM** 으로 저장 |
| `opencv-python` 과 `opencv-contrib-python` 동시 설치 시 충돌 | contrib 하나만 |
| OpenCV 4.14 로 바꿔봤더니 더 느림 (YOLOX 502ms) | OpenCV 5.1 유지 |
| `pip` "Cache entry deserialization failed" 경고 | 무시해도 됨 |

---

## 5. 검증 방법 (수정 후 반드시 실행)

```powershell
.\scripts\test.ps1          # 27개 테스트, 약 1분 40초
```

| 테스트 | 확인 내용 |
|---|---|
| `test_selected_faces_never_exposed` | **대상 얼굴 노출 프레임 0** (최우선 지표) |
| `test_edge_entry_covered_from_first_appearance` | 처음 보이는 프레임부터 모자이크 |
| `test_occlusion_keeps_identity` | 기둥 뒤 가림 후 같은 인물 |
| `test_excluded_person_mostly_unmasked` | 제외 인물이 25% 이상 가려지지 않음 |
| `test_export_sync_and_original_untouched` | 프레임 수·길이·음성 일치, 원본 해시 불변, 파일명 증가 |
| `test_vfr_timestamps_preserved` | 가변 프레임률 보존 |
| `test_random_seek_equals_sequential` | 임의 탐색 = 순차 디코딩 픽셀 일치 |
| `test_verify_*` | 누락 검사 정상/경고 |
| `test_gui.py` | 모든 기능에 버튼+단축키 존재, 버튼 클릭 = 단축키 결과, 실행 취소 |

형식 호환성 수동 점검(필요 시): FFmpeg 로 합성 영상을 MKV/AVI/MOV/WebM/WMV/TS/MPG/회전/무음으로 변환 → `probe` + 임의 탐색 + `export_mosaic` 결과 프레임 수·길이 비교. (2026-11-28 모두 통과)

실행 파일 점검:
```powershell
dist\AIMosaicStudio\AIMosaicStudio.exe --selftest "영상.mp4"
Get-Content $env:APPDATA\AIMosaicStudio\selftest.log
```
2026-11-28 결과: 인물 3명, 190프레임 내보내기+음성, DirectML GPU, 34초.

---

v0.2 추가 테스트:

| 테스트 | 확인 내용 |
|---|---|
| `test_no_stale_mosaic_after_disappear[turn/occlude]` | 뒤돌아섬·앞사람 가림 후 **0.6초+여유 안에 모자이크 종료** (v0.1 은 39·48프레임 남음), 보이는 동안 노출 0 |
| `test_prune_stale_and_status` | 감지에서 먼 전신 추정 정리, 두 감지 사이 가림 보간은 유지, 보라 상태 |
| `test_clear_estimates_keeps_detections` | "추정지우기" 버튼=단축키, 감지 박스 유지, 실행 취소 |

실제 영상 잔여 얼굴 검사 (추정 박스를 줄이는 수정 뒤 반드시):
```powershell
.venv\Scripts\python.exe scripts\check_output.py <새 project.json> --compare <이전 project.json>
```
"새 노출 의심" 이 나오면 해당 프레임을 눈으로 확인한다. (2026-11-28 input.mp4: 14건 모두 얼굴 아님/뒷머리/배경 — 11.3 참고)

---

## 6. 코드 구조 (어디를 고치면 되는가)

| 파일 | 역할 | 자주 고칠 곳 |
|---|---|---|
| `app/core/media.py` | 프레임 인덱스(PTS), `VideoReader`(탐색·캐시·TS 대응), `iter_frames` | 새 형식 문제 |
| `app/core/detect.py` | YuNet/SFace/YOLOX, 경계 패딩·타일링, GPU 세션 | 감지 성능 |
| `app/core/track.py` | `ByteTracker`, `FlowBoxTracker`(LK), IoU | 추적 품질 |
| `app/core/analysis.py` | 6단계 분석, `merge_reanalysis` | 노출·과잉 모자이크 |
| `app/core/mask.py` | `person_boxes`(수동>자동·보간), `render_boxes`(교차 보수적), `apply_mosaic`, 타임라인 상태 | 모자이크 모양·강도 |
| `app/core/export.py` | 인코딩(PTS 보존·음성 교차·인코더 전환), 자르기, 누락 검사, 보고서 | 저장 문제 |
| `app/core/project.py` | 데이터 모델·JSON 저장·폴더 규칙·파일명 | 저장 형식 |
| `app/ui/actions.py` | **모든 버튼/단축키 정의 표 `ACTIONS`** | 기능·단축키 추가 |
| `app/ui/main_window.py` | 도구 모음 배치, 핸들러, 실행 취소 명령, 작업 스레드 | 화면 동작 |
| `app/ui/video_view.py` / `timeline.py` / `person_panel.py` | 영상 편집 / 타임라인 / 인물 목록·설정 | |
| `tests/synth.py` / `evaluate.py` | 합성 영상+정답, 노출 측정 | 새 시나리오 |

**새 버튼(기능) 추가 절차:** ① `actions.py` 의 `ACTIONS` 에 (id, 버튼글자, 설명, 단축키, 글리프, 영역, 토글) 추가 → ② `main_window._build_ui` 해당 도구 모음 목록에 id 추가 → ③ `_connect` 의 핸들러 사전에 함수 연결 → ④ 필요하면 `update_actions` 에 활성 조건 → `test_every_action_has_button_and_shortcut` 이 자동 검사.

---

## 7. 처음부터 다시 만들 때 / 다른 PC 로 옮길 때

```powershell
# 1) 폴더 복사 (.venv, dist 제외 가능)
# 2) 설치 (Python 3.12 필요)
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1
# 3) 테스트
.\scripts\test.ps1
# 4) 실행 파일 (선택)
powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
dist\AIMosaicStudio\AIMosaicStudio.exe --selftest tests\data\<영상>.mp4
```

GitHub 에 올릴 때: `.gitignore` 가 `.venv`, `dist`, `build`, 모델(onnx), 테스트 영상·사진, `Video_Mosaic_Project` 를 제외한다. 모델은 설치 스크립트가 받으므로 저장소에 넣지 않는다.

---

## 8. 성능 기준치 (이 PC)

| 항목 | 값 |
|---|---|
| YuNet (960×540 + 패딩) | 약 62ms/프레임 (CPU) — 패딩 없으면 41ms, 640px 이면 31ms |
| SFace | 약 16ms/얼굴 (3프레임마다) |
| YOLOX | CPU 235ms / DirectML 31ms (2프레임마다) |
| 전체 분석 | 960×540 약 6~7 fps → 1080p 10분 영상 45~60분 예상 |
| 내보내기 | 실시간보다 빠름 (190프레임 2.8초) |

---

## 9. 남은 과제 (다음에 할 일 후보)

0. (v0.2 에서 발견) **ByteTrack 은 점수 ≥0.7 감지로만 새 트랙을 시작** → 0.45~0.7 감지만 있는 얼굴(작고 흐린 얼굴)은 버려진다. v0.1 은 다른 인물의 엉뚱한 추정 박스가 우연히 덮어 주던 경우가 있었음. 낮은 점수 감지가 여러 프레임 같은 자리에 이어지면 트랙으로 만드는 보완 필요.
0. (v0.2 에서 발견) 픽셀 모자이크(강도 70)된 얼굴을 YuNet 이 0.5 이상으로 다시 감지함(결과 영상 1,600여 건) → 강도 기본값 상향 검토.
0. 광고판·포스터 속 얼굴(정지 얼굴) 자동 분류.

1. **실제 영상 검증** (CCTV·바디캠·휴대폰) — 합성 영상만으로 검증됨. 실제 노출 사례를 `tests/` 시나리오로 추가.
2. YuNet 을 onnxruntime(GPU)로 실행 (입력 640×640 고정 → 레터박스 + 디코딩 후처리 구현) → 분석 속도 2~3배 기대.
3. 감지와 디코딩을 다른 스레드로 병렬화.
4. 인물별 개별 모자이크 스타일.
5. 긴 영상용 SQLite 저장, 타임라인 썸네일 미니맵.
6. ~~GitHub 저장소 업로드~~ (2026-11-28 완료: main=v0.1, `fix/stale-mosaic`=v0.2). v0.2 를 main 에 합칠지는 사용자 결정.

---

## 10. 작업 방식 메모 (Claude Code 로 이어서 작업할 때)

- 사용자는 한국어로 소통, 경찰 업무 등 개인정보 영상에 쓸 수 있어야 함 → **로컬 처리·원본 보존·노출 0** 이 최우선.
- 사용자가 명시하기 전에는 GitHub 에 커밋/푸시하지 않는다.
- 설계 문서는 `reserch.md`(철자 그대로), 개발 기록은 이 파일, 사용법은 `manual.md`.
- 수정 후에는 `.\scripts\test.ps1` 전부 통과를 확인하고, exe 를 다시 만들면 `--selftest` 로 확인.
- md → pdf 변환: `py -3.14 scripts\md2pdf.py manual.md` (Python `markdown` 으로 HTML 생성(맑은 고딕 CSS) → Edge `--headless --print-to-pdf`). `markdown` 패키지는 **Python 3.14 사용자 site 에만** 있고 `.venv`·3.12 에는 없음. 결과 확인은 `py -3.14` 의 `pymupdf` 로 페이지를 PNG 로 렌더해 본다.

---

## 11. v0.2 — 얼굴이 사라진 뒤 남는 모자이크 제거 (2026-11-28, 브랜치 `fix/stale-mosaic`)

설계: `reserch_v0.2.md`. 원인은 추정 박스(전신 기반·플로우·외삽)에 시간 제한과 "얼굴이 아직 있는가" 검사가 없던 것.

### 11.1 바뀐 것 (코드)

| 위치 | 변경 |
|---|---|
| `project.AnalysisSettings` | `flow_ttl_sec=0.6`, `flow_max_sec=1.5`, `body_reach_sec=1.0`, `stale_check=True` 추가. `Person.weak`, `Person.pruned` 추가(JSON 저장, 이전 파일도 읽힘). 상태 `STALE=5`(보라), 순위표 `STATE_RANK/RANK_STATE` |
| `analysis.extend_tracklets` | 확장 길이 = flow_max(검증 사용) / flow_ttl(미사용). 매 프레임 `FaceDetector.detect_roi`(박스 주변만, 임계 0.3)로 얼굴 재검사. TTL 이후 0.3초 넘게 얼굴 없으면 중단. 얼굴 없음 0.2초 + (박스 이동 = 카메라 이동 `track.global_motion`, 또는 다른 사람 전신의 몸통 위) → 중단 |
| `analysis._extrapolate` | 화면 밖을 향해 움직일 때만 화면 밖까지. 정지·안쪽 이동이면 0.3초까지만 |
| `analysis.stitch` | 검토 연결의 얼굴 유사도를 반환 → 6초 긴 보간은 유사도 ≥0.5 일 때만 |
| `analysis.body_match / assign_bodies / body_head_fill` | 전신 트랙은 **한 인물에만**(헝가리안), 겹침 ≥ max(8, 50%), 표준편차 <0.10, 머리는 전신 위 25% 안, 정지 전신 제외, 얼굴 감지 앞뒤 1초 또는 두 감지 사이(≤6초)만 채움 |
| `analysis.finalize_person` | 시간 여유(pad)는 det/trk/flow/ext 로 끝나는 구간에만 |
| `analysis.prune_stale` (Pass 7) | 안전망: 감지에서 먼 추정 박스 제거, 두 감지 사이 가림 공백은 유지. 근거 약한 인물(감지 < max(10, 0.3×fps))은 추정을 0.6초 이내로 |
| UI | 타임라인 보라색, 분석 설정 4항목, 새 버튼 **🧽 추정지우기(Ctrl+Shift+Delete)**, 근거 약한 인물 연보라 배경·툴팁, 보고서 `추정박스_정리`·`근거약한_인물` |
| `scripts/check_output.py` | 잔여 얼굴 검사(원본에서 감지 → 모자이크 영역 밖 얼굴, `--compare` 로 이전 대비 새 노출) |

### 11.2 결과 (input.mp4, 1723프레임, 감지 캐시 재사용 → 재분석 96초)

| 지표 | v0.1 | v0.2 |
|---|---:|---:|
| 추정 박스 비율 | 53% (6,525) | **27%** (2,191) |
| 감지에서 2초 넘게 떨어진 추정 박스 | 3,477 | **40** (모두 두 감지 사이 가림 공백의 전신 추정) |
| 감지에서 1~2초 떨어진 추정 박스 | 727 | 203 |
| 프레임 400·750·1250·1450·1700 의 엉뚱한 박스 | 7곳 | 0 (750 의 P4 는 P9 뒤에 가려진 얼굴 보간 — 의도된 안전 박스) |
| 합성 뒤돌아섬 / 앞사람 가림 — 사라진 뒤 남는 프레임 | 39 / 48 | **0 / 0** |

### 11.3 이번에 겪은 함정

| 함정 | 대처 |
|---|---|
| 합성 시나리오에서 얼굴을 **갑자기** 바꾸거나 지우면 플로우가 바로 실패해 v0.1 에서도 문제가 재현 안 됨 | 뒤돌아섬은 30프레임 크로스페이드, 가림은 앞사람이 따라잡은 뒤 같이 걷게 → v0.1 에서 2초 남는 것 재현 확인 후 구현 |
| 가림 시나리오 정답 박스가 가려진 부분까지 포함해 '노출'로 잘못 측정 | 정답 = 가려지지 않은 부분만 |
| **모자이크된 결과 영상에 YuNet 을 돌리면 픽셀 모자이크도 얼굴로 감지**(v0.1·v0.2 모두 1,600여 건) → 잔여 얼굴 검사로 쓸 수 없음 | 원본에서 감지하고 프로젝트의 모자이크 영역으로 덮이는지 계산 |
| v0.1 이 덮던 얼굴 14건이 v0.2 에서 안 덮임 | 확인 결과 모두 뒷머리·배경·먼 흐린 점. 점수 0.5~0.6 이라 ByteTrack 이 트랙을 만들지 않은 감지를 v0.1 은 **다른 인물의 엉뚱한 박스가 우연히** 덮었던 것 (9장 0번 과제) |
| Bash 에서 `python -` 를 인자 없이 실행 → 표준입력을 기다리며 멈춤 | 쓰지 말 것. 패치 스크립트는 파일로 써서 실행 |
| heredoc 안에 `'''` 가 있으면 bash 가 따옴표 오류 | 긴 패치는 Write 로 파일을 만든 뒤 실행 |
| v0.1 과 비교 실행 | `git worktree add --detach <scratchpad>\v01 main` + models·tests 복사 → 같은 시나리오 실행 |

### 11.4 빌드·문서
- 버전 `app/__init__.py` → `0.2.0` (창 제목·프로그램 정보에 표시). exe 재빌드 후 `--selftest tests\data\gui_test.mp4` → `OK 15.1s`.
- **exe 가 실행 중이면 빌드가 `dist` 를 지우지 못해 실패** → 빌드 전에 `tasklist | findstr AIMosaic` 로 확인하고 사용자에게 닫아 달라고 한다(저장 안 한 작업이 있을 수 있어 강제 종료하지 않음).
- `manual.md(.pdf)`: GitHub 설치 방법(이전 세션의 미커밋 변경)을 먼저 따로 커밋한 뒤 v0.2 사용법 추가 — 보라색, 연보라 인물, 🧽 추정지우기, 설정 4항목, FAQ.
- `reserch_v0.2.pdf` 생성, `README.md` 에 v0.2 기능·단축키 반영.

---

## 17. v0.5.1 — 기본 방식을 복원 방지 모자이크로 (2026-12-11, 브랜치 `feat/secure-default`)

main(3e6a9ba = v0.5.0)에서 분기. 사용자 요청으로 `Style.method` 기본값 `pixel` → `secure`. 방식 목록 맨 위에 `복원 방지 모자이크 (기본)`.

- **이전에 저장한 project.json 은 저장된 방식 그대로** (style 에 method 가 들어 있으므로). 바꾸려면 방식에서 직접 선택 — 설명서 5.1 에 안내.
- 합성 영상 테스트(`analyzed` 픽스처)가 이제 기본값 = 복원 방지로 돌아감 → **노출 0·내보내기·누락 검사 테스트가 복원 방지 방식으로 통과**. `--selftest` 도 복원 방지 경로를 거침.
- 테스트 59개 통과 (`test_default_style_is_secure_and_old_projects_keep_method`, `test_render_partially_outside[secure-*]` 추가).
- exe 재빌드 + selftest OK (11.2초) — 보고서 `모자이크_방식: secure` 확인.

---

## 16. v0.5 — 복원 방지 모자이크 + 시간 고정 (2026-12-11, 브랜치 `feat/secure-mosaic`)

설계·실측: `reserch_v0.5.md`. main(65d6d40 = v0.4.1)에서 분기. 모자이크 방식에 `secure`(복원 방지) 추가 — 박스 긴 변 4~6칸, 색 16단계, 인물별 고정 무작위 무늬(씨앗 미저장), 시간 고정(기본 2초), 최소 여백 25%. 기본 방식은 픽셀 그대로.

### 16.1 바뀐 것 (코드)

| 위치 | 변경 |
|---|---|
| `core/mask.py` | `render_targets`(인물 id 붙은 박스), `SecureMosaic`(시간 고정·캐시·기준 프레임 읽기), `render_frame(pr, img, f, secure)` — 미리보기·내보내기·누락 검사 공통 입구, `secure_colors/secure_blocks/eff_padding/box_rect/_paint`. `apply_mosaic` 는 사각형 계산만 `box_rect` 로 (기존 방식 결과 동일) |
| `core/export.py` | `secure_for(pr, info)` — 기준 프레임용 VideoReader 를 필요할 때만 열고 닫음. 내보내기·누락 검사가 `render_frame` 사용, 누락 검사 여백도 `eff_padding`. 보고서 `복원방지` |
| `core/project.py` | `Style.hold_sec`(2.0). 불러올 때 모르는 style 항목은 무시(다음 버전 호환) |
| `ui/person_panel.py` | 방식 `복원 방지 모자이크`, `시간 고정` 입력, 칸 수·실제 여백 표시, 방식별 설명(블러 경고) |
| `ui/main_window.py` | `self.secure`(영상 열 때 생성, 미리보기용 — 무늬는 내보낼 때와 다름) |

### 16.2 이번에 겪은 함정

| 함정 | 대처 |
|---|---|
| 합성 영상(tests/synth)에서는 픽셀 70 도 모자이크 위 재감지가 0 → 방식 차이를 못 봄 | 실제 영상으로 따로 측정 (`reserch_v0.5.md` 5.2). 합성 테스트는 회귀 확인용 |
| SFace 유사도 0.30~0.37 이 "같은 사람"처럼 보였음 | 원본 랜드마크로 같은 위치를 정렬하면 누구에게나 0.18 안팎이 나옴 → 가짜 대조(impostor) 평균과 같이 보고, 갤러리 정답률로 판단 |
| 시간 고정 색을 칠한 뒤의 화면에서 계산하면 겹친 박스끼리 오염 | 모든 박스의 칸 색을 먼저 원래 화면에서 계산한 뒤 칠함 |

### 16.3 검증

- 테스트 56개 통과 (`test_secure.py` 6개 + `test_core` 1개 추가). exe 재빌드 + selftest OK (9.7초 — selftest 는 기본 픽셀 방식이라 복원 방지 경로는 테스트·실측으로 확인).
- 실제 영상: 모자이크 위 재감지 픽셀 70 = 48, 블러 70 = 50, 복원 방지 70 = 2. 일반 얼굴 인식(SFace) 갤러리 정답률은 모든 방식이 우연 수준(복원 방지 70 = 3%, 우연 8%).

---

## 15. v0.4.1 — 내보내기·자르기 저장 위치 직접 지정 (2026-12-11, 브랜치 `feat/export-path`)

main(17cc8c5 = v0.4.0)에서 분기. 내보내기(Ctrl+E)·자르기 저장(Ctrl+T) 때 저장 대화상자를 띄워 폴더·이름을 고르게 함 (기본 켬, 설정에서 끔).

### 15.1 바뀐 것 (코드)

| 위치 | 변경 |
|---|---|
| `core/export.py` | `export_mosaic(..., out_path=None)`, `trim(..., out_path=None)` — None 이면 예전 그대로(기본 폴더 + 번호). `check_out_path`(확장자 맞춤·원본 거부·폴더 생성), `same_file`, `default_export_path/default_trim_path/trim_ext`. 빠른 자르기도 `.part` 임시 파일 → `os.replace` (+ `-y`, stdin=DEVNULL) |
| `ui/main_window.py` | `_ask_save_path(kind, ...)` → 경로 / None(묻기 꺼짐) / False(취소). 지난 폴더 기억(설정 `export_dir`/`trim_dir`, 기본 폴더 고르면 지움), 원본 경로 경고 후 다시 묻기, 덮어쓰기 확인 기본 '아니요'. `_save_dialog` 는 테스트에서 바꿔 끼우는 지점 (`DontConfirmOverwrite` 로 Qt 기본 확인 대신 직접 확인) |
| `ui/dialogs.py` | 설정 "내보내기·자르기 저장 때 저장 위치 묻기" (`export.ask_path`, 기본 True) |

### 15.2 이번에 겪은 함정

| 함정 | 대처 |
|---|---|
| 빠른 자르기(FFmpeg)를 기존 파일 경로로 실행하면 "Overwrite? [y/N]" 입력 대기로 멈춤 | 덮어쓰기는 UI 에서 확인하고, FFmpeg 는 `.part` 임시 파일에 `-y` + `stdin=DEVNULL` 로 쓴 뒤 교체 |
| Qt 저장 대화상자의 덮어쓰기 확인은 기본 버튼을 정할 수 없음 | `DontConfirmOverwrite` + 직접 `QMessageBox.question(..., QMessageBox.No)` |
| 지난 폴더를 무조건 기억하면 다른 영상 작업 때 앞 영상의 `03_Mosaic` 에서 열림 | 기본 폴더를 고르면 기억을 지움 |

### 15.3 검증

- 테스트 49개 통과 (`test_export_and_trim_to_chosen_path`, `test_ask_save_path` 추가). 빠른 자르기 지정 경로·덮어쓰기는 스크립트로 확인(임시 파일 남지 않음). exe 재빌드 + selftest OK (10.1초).

---

## 14. v0.4 — 주황·보라 추정 구간 모자이크 해제 (2026-12-11, 브랜치 `feat/clear-segments`)

설계: `reserch_v0.4.md`. main(6c1e1ef = v0.3.0 + 설명서 4.1~4.7)에서 분기. 타임라인의 주황(가림·추적 확인)·보라(얼굴 없는 추정) 구간을 자동으로 찾아, **구간 앞·뒤 여유 프레임(기본 5, 행마다 조정)은 남기고** 가운데만 모자이크 해제. 저장 형식·자동 분석은 그대로 (해제 = 수동 `None`).

### 14.1 바뀐 것 (코드)

| 위치 | 변경 |
|---|---|
| `core/mask.py` | `est_frames(p, n, fps)` (지울 수 있는 추정 프레임 → 주황/보라), `est_segments(pr, n, fps, pids, kinds, rng)`, `clear_frames(p, a, b, head, tail, ...)`, `seg_kind_name` |
| `ui/segments.py` (새 파일) | `ClearSegmentsDialog` 비모달 목록 창, `load_margin/save_margin` (설정 파일 `seg_margin`) |
| `ui/actions.py` | `clear_seg` 🔓 구간해제 U, `seg_dialog` 📋 구간해제목록 Ctrl+U |
| `ui/main_window.py` | `clear_segment_here`, `open_seg_dialog`, `clear_segment_frames`(beginMacro → 인물별 ManualCmd → 실행 취소 1회), 메뉴·편집 도구 모음·우클릭 메뉴, 인물 선택 바뀌면 목록 갱신, 영상 열 때 창 닫기 |

### 14.2 이번에 겪은 함정

| 함정 | 대처 |
|---|---|
| 표를 채우는 동안 `blockSignals(True)` 했는데, 행마다 부르는 함수 안에서 `blockSignals(False)` 로 풀려 itemChanged 가 빈 행을 읽음 | 안쪽에서는 `old = blockSignals(True)` … `blockSignals(old)` 로 이전 상태 복원 |
| QDialog 정리를 `closeEvent` 에 두면 Esc(reject)로 닫을 때 안 불림 | `done()` 을 재정의 (닫기·X·Esc 모두 거침) |
| 비모달 창이 활성일 때 테스트에서 `Ctrl+Z` 키 입력이 메인 창 단축키로 안 감 (WindowShortcut) | 테스트는 도구 모음 버튼 클릭으로 |
| 실제 영상에서 구간 88개 중 41개가 3프레임 시간 여유 조각 → 목록이 지저분 | "기본 여유보다 짧은 구간 숨기기"(기본 켬) |
| 오프스크린 확인 스크립트에서 `py -3 -` 가 대화형 REPL 로 멈춤 / `python -I` 는 PYTHONIOENCODING 무시해 cp949 출력 오류 | `.venv\Scripts\python.exe` 를 직접, 한글 출력은 `ascii()` |

### 14.3 검증

- 테스트 47개 통과 (`test_segments.py` 4개 + GUI 2개 추가).
- exe 재빌드 + `--selftest tests\data\gui_test.mp4` → OK (17.9초, DirectML GPU).
- 실제 영상(기존 project.json, 읽기만): 전체 인물 47개 구간 / 해제 예정 1581프레임 — `reserch_v0.4.md` 5장.

---

## 13. v0.3 — 수동 ROI 따라그리기·구간고정 (2026-11-30, 브랜치 `feat/manual-roi`)

설계: `reserch_v0.3.md`. 직접 그린 박스는 그 프레임에만 적용되어(보간은 키 2개 이상일 때만) 넘기면 사라지던 문제를 해결. **박스 결정 규칙(`person_boxes`)·저장 형식·자동 분석은 그대로**, 수동 키를 대신 써 주는 기능만 추가.

### 13.1 바뀐 것 (코드)

| 위치 | 변경 |
|---|---|
| `core/mask.py` | `REMOVE`(main_window 에서 이동), `follow_changes(p, rect, f0, f1, n, caps)` → (변경, 끝막이, 멈춤), `hold_changes(p, rect, a, b, n)`, 보조 `_after`(변경 적용한 임시 인물)·`_cap`(새로 덮이게 되는 프레임에 None 끝막이) |
| `ui/actions.py` | `follow` 🖐 따라그리기 F (토글), `hold` 📌 구간고정 H |
| `ui/main_window.py` | `FollowCmd`(ManualCmd 상속, `id()/mergeWith` 로 같은 세션 연속 이동을 실행 취소 1회로), `step()` 훅 → `_follow_step`, `_toggle_follow/_stop_follow`(다른 인물 선택·작업 시작·영상 열기 때 해제), `hold_range`(자동 인물이면 경고, 기본 버튼 No), 도구 모음·편집 메뉴·우클릭 메뉴 배치, 상태 표시줄 표시 |
| `ui/video_view.py` | 따라그리기 중 박스 청록 테두리 + 안내 문구 |
| `ui/timeline.py` | 연속 수동 키를 띠 하나로 그림 |
| `core/export.py` | 보고서 `수동_전용_인물_수` |

### 13.2 이번에 겪은 함정

| 함정 | 대처 |
|---|---|
| 끝막이 테스트를 설계 문서 예(숨김 프레임을 지나는 경우)로 썼더니 '숨김에서 멈춤' 규칙이 먼저 걸림 | 실제 다리 발생 조건 = 자동 인물 + 멀리 떨어진 수동 키(자동 박스가 끼면 보간이 꺼져 있다가 이어짐) |
| 실제 영상 확인 스크립트에서 원본 전체(1723프레임 720p)를 메모리로 디코딩 → 10분 넘게 걸림 | 필요한 구간만 디코딩할 것 (`frames[S:E]` 가 아니라 디코딩 중 E 에서 멈추기) |
| 결과 영상끼리 픽셀 비교하면 ROI 밖도 평균 1~1.7 차이 | x264 비트 배분 차이. 기존 결과 불변 확인은 픽셀이 아니라 `render_boxes` 비교로 |
| ManualCmd push 후 화면 갱신이 이전 프레임으로 | push 전에 `self.cur = target` 을 먼저 설정 (redo → changed → show_frame 이 현재 프레임을 그림) |

### 13.3 검증

- 테스트 41개 통과. 실제 영상 결과는 `reserch_v0.3.md` 12장.

---

## 12. 다음 업그레이드 시작 안내 (여기부터 읽기)

### 12.1 현재 상태 (2026-11-30)

| 항목 | 내용 |
|---|---|
| GitHub | https://github.com/bandit1397/ai-mosaic |
| `main` | v0.1.0 — 처음 완성본. **사용자 지시로 이후 작업은 main 을 건드리지 않고 새 브랜치에서** |
| `fix/stale-mosaic` | v0.2.0 — 얼굴이 사라진 뒤 남는 모자이크 제거. main 에 합칠지(PR/merge)는 사용자에게 물어볼 것 |
| `feat/manual-roi` | v0.3.0 — 수동 ROI 따라그리기(F)·구간고정(H) (2026-11-30, 13장). `fix/stale-mosaic` 에서 분기 |
| `feat/clear-segments` | v0.4.0 — 주황·보라 추정 구간 모자이크 해제(U / Ctrl+U, 앞·뒤 여유) (2026-12-11, 14장). main(6c1e1ef)에서 분기 |
| `feat/export-path` | v0.4.1 — 내보내기·자르기 저장 위치 직접 지정 (2026-12-11, 15장). main(17cc8c5)에서 분기 |
| `feat/secure-mosaic` | v0.5.0 — 복원 방지 모자이크 + 시간 고정 (2026-12-11, 16장). main(65d6d40)에서 분기 |
| `feat/secure-default` | v0.5.1 — 기본 방식을 복원 방지 모자이크로 (2026-12-11, 17장). main(3e6a9ba)에서 분기 |
| 테스트 | `.\scripts\test.ps1` 41개 전부 통과 (v0.3) |
| 태그·릴리스 | `v0.1.0`(main f1ecee2, 소스만), `v0.2.0`(ce6adbc, exe zip 첨부), `v0.3.0`(feat/manual-roi 2279176, exe zip 첨부, 2026-11-30), `v0.4.0`(feat/clear-segments a512833, exe zip 첨부, 2026-12-11), `v0.4.1`(feat/export-path 7f8cd7a, exe zip 첨부, 2026-12-11), `v0.5.0`(feat/secure-mosaic 9d82509, exe zip 첨부, 2026-12-11), `v0.5.1`(feat/secure-default c598887, **Latest**, exe zip 첨부 `AIMosaicStudio-v0.5.1-win64.zip` 271MB, 2026-12-11) — https://github.com/bandit1397/ai-mosaic/releases |
| 실행 파일 | `dist\AIMosaicStudio\AIMosaicStudio.exe` (v0.5.1, 2026-12-11 selftest OK 11.2초, 복원 방지 경로). `dist` 는 git 에 안 올라감 → 다른 PC 는 `build_exe.ps1` 로 다시 만들거나 폴더 복사 |
| 실제 검증 영상 | `C:\Users\owner\Desktop\Video_Mosaic_Project\input\input.mp4` (1280×720, 50fps, 1723프레임, 15명) — v0.1 결과 `03_Mosaic\input_mosaic_001.mp4` 에서 문제 발견 |

### 12.2 새 버전 작업 절차 (v0.2 에서 쓴 방식 그대로)

1. **브랜치 만들기**: 최신 작업 브랜치에서 분기 (`git switch fix/stale-mosaic` → `git switch -c feat/<이름>`). main 은 그대로.
2. **문제 분석**: 사용자가 준 실제 영상(또는 모자이크 결과)을 프레임 캡처로 보고, 프로젝트 `project.json` 의 박스 출처(`src`: det/trk/flow/ext/body/interp/pad/manual)별 통계를 낸다. 출처 통계가 원인 찾기에 가장 빨랐다.
3. **설계 문서 먼저**: `reserch_v0.X.md` (문제·분석 수치·원인·설계·테스트 계획·위험·구현 순서). 사용자가 "구현해 주세요" 하기 전에는 구현하지 않는다.
4. **재현 테스트 먼저**: `tests/synth.py` 에 시나리오 추가 → **이전 버전에서 실패하는지 먼저 확인** (`git worktree add --detach <scratchpad>\old <이전 브랜치>` + `models`, `tests\data` 복사). 재현이 안 되면 시나리오를 더 현실적으로 (11.3 함정 참고).
5. **구현** → `.\scripts\test.ps1` 전부 통과.
6. **실제 영상 비교**: 새 project.json 과 이전 project.json 을 `scripts\check_output.py --compare` 로 비교, "새 노출 의심" 은 전부 눈으로 확인. 감지 캐시(`04_Project\cache\det_*.pkl`)는 감지 설정이 같으면 재사용되어 재분석이 빠르다(1723프레임 96초).
7. **버전 올리기**: `app/__init__.py` `__version__`, `manual.md` 2행.
8. **exe 재빌드**: exe 가 꺼져 있는지 확인 → `powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1` (약 3~4분) → `dist\AIMosaicStudio\AIMosaicStudio.exe --selftest tests\data\gui_test.mp4` → `%APPDATA%\AIMosaicStudio\selftest.log` 마지막 줄 `OK`.
9. **문서**: `process.md`(이 파일, 새 장 추가 + 12장 갱신), `manual.md` → `py -3.14 scripts\md2pdf.py manual.md`, `README.md`, 설계 문서 결과 장.
10. **커밋·푸시는 사용자가 요청할 때만.** 커밋 메시지는 한국어.
11. **릴리스(사용자 요청 시):** `git tag -a v0.X.0 <커밋> -m ...` → `git push origin v0.X.0` → exe 폴더를 zip (`shutil.make_archive(<이름>, "zip", "dist", "AIMosaicStudio")`) → `gh release create v0.X.0 --title ... --notes-file <노트.md> --latest <zip>`. 버전마다 태그·릴리스를 따로 만들어 이전 버전도 받을 수 있게 둔다. 이전 버전 exe 는 다시 빌드하지 않고 소스만.

### 12.3 코드에서 자주 손대는 곳 (v0.2 기준)

| 하고 싶은 것 | 위치 |
|---|---|
| 분석 단계 추가·수정 | `app/core/analysis.py` `analyze()` — Pass 1 감지 → 2 ByteTrack → 3 플로우 확장/외삽(`extend_tracklets`) → 4 연결(`stitch`) → 5 군집 → 6 전신·보간·여유(`finalize_person`) → 7 정리(`prune_stale`) |
| 분석 설정 추가 | `project.AnalysisSettings` 필드 + `ui/dialogs.SettingsDialog` 입력칸 2곳(생성·적용). **감지 캐시 키에 들어가는 설정인지** 확인 (감지 결과를 바꾸는 설정만 키에 넣어야 캐시 재사용됨) |
| 타임라인 상태 색 추가 | `project.py` 상태값 + `STATE_RANK/RANK_STATE`, `mask.status_arrays`, `ui/timeline.COLORS`, `main_window` 범례·검토 이동 조건 |
| 버튼(기능) 추가 | 6장 "새 버튼 추가 절차" (actions.py → 도구 모음 → 핸들러 → update_actions), `test_every_action_has_button_and_shortcut` 이 자동 검사 |
| 인물 데이터 필드 추가 | `project.Person` + `to_dict`/`load` (기본값으로 이전 파일 호환) |
| 보고서 항목 | `core/export.py` 보고서 사전 |

### 12.4 다음 과제 우선순위 (사용자 확인 전 제안)

0. (v0.3 후보) 추적 개선 — 범위 선택(3초/종료점까지/놓칠 때까지), 놓친 뒤 유지 + '추적 끊김' 표시, 성긴 키 저장, 따라그리기와 결합 (`reserch_v0.3.md` 10장)

1. **낮은 점수 얼굴 누락** (9장 0번): ByteTrack 새 트랙 시작 임계 0.7 → 0.45~0.7 이 같은 자리에 N 프레임 이어지면 트랙 생성. v0.2 의 `check_output --compare` 14건이 이 유형. **노출 0 관점에서 가장 중요.**
2. 픽셀 모자이크 강도 기본값 재검토 (YuNet 이 강도 70 모자이크를 다시 얼굴로 감지) — 복원 위험 평가 후 기본값 상향 또는 단색 권장.
3. 정지 얼굴(포스터·광고판) 자동 분류.
4. 9장 1~5번 (속도: YuNet GPU, 병렬화 등).

참고: `🔎 누락 검사`(F6)는 모자이크 적용 화면에서 감지하지만 **모자이크 영역 안(겹침 50% 초과) 감지는 무시**하므로 픽셀 모자이크 오인 문제는 없다. 다만 결과 화면 기준이라 버전 간 비교는 못 함 → 비교는 `check_output.py`.
