"""장시간 작업(분석·내보내기·검사)을 별도 스레드에서 실행. 진행률·중단 지원."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal


class Worker(QThread):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)
    cancelled_sig = Signal()

    def __init__(self, fn, name: str, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.name = name
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self):
        try:
            r = self.fn(lambda p, m: self.progress.emit(float(p), str(m)), self.is_cancelled)
            if self._cancel:
                self.cancelled_sig.emit()
            else:
                self.done.emit(r)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "Cancelled":
                self.cancelled_sig.emit()
            else:
                self.failed.emit(f"{e}\n\n{traceback.format_exc(limit=4)}")
