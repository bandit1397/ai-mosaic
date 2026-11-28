"""AI Video Mosaic Studio 진입점:  python -m app.main [동영상 경로]"""
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

# 창 모드 실행 파일(pyinstaller --windowed)에서는 표준 출력이 없으므로 빈 출력으로 대체
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def selftest(path: str) -> int:
    """설치 확인용: 화면 없이 분석+내보내기를 실행하고 결과를 selftest.log 에 기록."""
    import tempfile
    import time
    from app.core.analysis import analyze
    from app.core.detect import PersonDetector
    from app.core.export import export_mosaic
    from app.core.media import probe
    from app.core.project import AnalysisSettings, Project
    d = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "AIMosaicStudio")
    os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, "selftest.log"), "w", encoding="utf-8")
    t = time.time()
    info = probe(path)
    log.write(f"video {info.width}x{info.height} {info.frame_count}f audio={info.has_audio}\n")
    log.write(f"person detector backend: {PersonDetector().backend}\n")
    persons = analyze(info, AnalysisSettings())
    log.write(f"persons {len(persons)}: " + ", ".join(f"{p.name()}={len(p.auto)}f" for p in persons) + "\n")
    tmp = tempfile.mkdtemp()
    pr = Project(video_path=path, folder=tmp)
    pr.persons = persons
    out = export_mosaic(pr, info)
    o = probe(out)
    log.write(f"export {out} frames={o.frame_count} audio={o.has_audio}\nOK {time.time() - t:.1f}s\n")
    log.close()
    return 0


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2]))
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("AI Video Mosaic Studio")
    app.setStyle("Fusion")
    app.setFont(QFont("Malgun Gothic", 9))
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        w.open_video(sys.argv[1])
    sys.exit(app.exec())


def _crash_log(exc: BaseException):
    import traceback
    d = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "AIMosaicStudio")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "crash.log"), "a", encoding="utf-8") as fp:
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=fp)
    return os.path.join(d, "crash.log")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        _crash_log(e)
        raise
