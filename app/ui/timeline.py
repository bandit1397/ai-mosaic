"""인물별 모자이크 상태 타임라인 (녹/주황/보라/빨강/회색), 확대/축소, 클릭 이동."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..core.project import GREEN, GREY, NONE, ORANGE, RANK_STATE, RED, STALE, STATE_RANK

COLORS = {GREEN: QColor("#2e9d4c"), ORANGE: QColor("#f08c00"), RED: QColor("#d62828"), GREY: QColor("#9e9e9e"),
          STALE: QColor("#8e44ad")}
RANK = np.array(STATE_RANK, np.uint8)        # 상태값 → 우선순위
UNRANK = np.array(RANK_STATE, np.uint8)
LABEL_W = 120
RULER_H = 18
ROW_H = 16


class Timeline(QWidget):
    seek = Signal(int)
    person_clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.n = 0
        self.cur = 0
        self.rows: list[tuple] = []      # (pid | None, label, states ndarray, manual_keys list, selected)
        self.trim_in = self.trim_out = None
        self.checked: list = []
        self.issues: list[int] = []
        self.v0, self.v1 = 0, 1
        self.sel_pid = None
        self.fps = 30.0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.NoFocus)
        self._update_height()

    def _update_height(self):
        self.setMinimumHeight(RULER_H + ROW_H * max(2, len(self.rows)) + 4)

    def set_data(self, n, rows, checked, issues, trim_in, trim_out, fps):
        if n != self.n:
            self.v0, self.v1 = 0, max(1, n)
        self.n, self.rows, self.checked, self.issues = n, rows, checked, issues
        self.trim_in, self.trim_out, self.fps = trim_in, trim_out, fps
        self._update_height()
        self.update()

    def set_cur(self, f):
        self.cur = f
        if self.n and not (self.v0 <= f < self.v1):
            span = self.v1 - self.v0
            self.v0 = max(0, min(self.n - span, f - span // 2))
            self.v1 = self.v0 + span
        self.update()

    def zoom(self, factor: float, center: int | None = None):
        if not self.n:
            return
        c = self.cur if center is None else center
        span = int(max(20, min(self.n, (self.v1 - self.v0) / factor)))
        self.v0 = int(max(0, min(self.n - span, c - span * (c - self.v0) / max(1, self.v1 - self.v0))))
        self.v1 = self.v0 + span
        self.update()

    # ----------
    def _x(self, f):
        w = self.width() - LABEL_W
        return LABEL_W + (f - self.v0) / max(1, self.v1 - self.v0) * w

    def _f(self, x):
        w = self.width() - LABEL_W
        return int(self.v0 + (x - LABEL_W) / max(1, w) * (self.v1 - self.v0))

    def _columns(self, states: np.ndarray, w: int):
        """화면 픽셀 열마다 가장 심각한 상태."""
        seg = states[self.v0:self.v1]
        if len(seg) == 0:
            return np.zeros(w, np.uint8)
        idx = np.linspace(0, len(seg), w + 1).astype(int)
        idx = np.minimum(idx, len(seg) - 1)
        r = RANK[seg]
        starts = np.unique(idx[:-1])
        red = np.maximum.reduceat(r, starts)
        col = np.zeros(w, np.uint8)
        pos = np.searchsorted(starts, idx[:-1], side="right") - 1
        col = red[pos]
        return UNRANK[col]

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#fafafa"))
        W = self.width() - LABEL_W
        if not self.n or W <= 10:
            p.setPen(QColor("#888"))
            p.drawText(self.rect(), Qt.AlignCenter, "타임라인 (영상을 열면 표시됩니다)")
            return
        f = QFont("Malgun Gothic", 8)
        p.setFont(f)
        # 눈금
        p.fillRect(QRectF(LABEL_W, 0, W, RULER_H), QColor("#eceff1"))
        span = self.v1 - self.v0
        step = max(1, int(10 ** np.floor(np.log10(max(1, span / 8)))))
        for mult in (1, 2, 5, 10):
            if span / (step * mult) <= 10:
                step *= mult
                break
        p.setPen(QColor("#607d8b"))
        for fr in range((self.v0 // step) * step, self.v1 + 1, step):
            x = self._x(fr)
            if x < LABEL_W:
                continue
            p.drawLine(int(x), RULER_H - 5, int(x), RULER_H)
            t = fr / max(1e-6, self.fps)
            p.drawText(int(x) + 2, 12, f"{fr} ({int(t // 60):02d}:{t % 60:04.1f})")
        # 자르기 구간
        if self.trim_in is not None or self.trim_out is not None:
            a = self.trim_in if self.trim_in is not None else 0
            b = self.trim_out if self.trim_out is not None else self.n - 1
            p.fillRect(QRectF(self._x(a), 0, max(1.0, self._x(b + 1) - self._x(a)), self.height()), QColor(66, 133, 244, 35))
        # 행
        for ri, (pid, label, states, mkeys, selected) in enumerate(self.rows):
            y = RULER_H + ri * ROW_H
            if pid is not None and pid == self.sel_pid:
                p.fillRect(QRectF(0, y, self.width(), ROW_H), QColor("#e3f2fd"))
            p.setPen(QColor("#212121") if selected else QColor("#9e9e9e"))
            p.drawText(QRectF(4, y, LABEL_W - 6, ROW_H), Qt.AlignVCenter | Qt.AlignLeft, label)
            cols = self._columns(states, W)
            # 연속 구간으로 묶어서 그리기
            x = 0
            while x < W:
                s = cols[x]
                x2 = x
                while x2 < W and cols[x2] == s:
                    x2 += 1
                if s != NONE:
                    p.fillRect(QRectF(LABEL_W + x, y + 2, x2 - x, ROW_H - 4), COLORS[int(s)])
                x = x2
            p.setPen(QPen(QColor("#1d3d6e"), 1))
            p.setBrush(QColor("#ffffff"))
            # ◆ 수동 키프레임 표시 (v0.3: 연속 키는 띠 하나로)
            i = 0
            while i < len(mkeys):
                j = i
                while j + 1 < len(mkeys) and mkeys[j + 1] == mkeys[j] + 1:
                    j += 1
                k0, k1 = mkeys[i], mkeys[j]
                if k1 >= self.v0 and k0 < self.v1:
                    x0, x1 = self._x(k0), self._x(k1)
                    p.drawRect(QRectF(x0 - 2, y + 5, max(4.0, x1 - x0 + 4), 6))
                i = j + 1
            if ri == 0:
                # 검토 완료 구간(줄무늬) + 누락 검사 경고
                for a, b in self.checked:
                    if b >= self.v0 and a <= self.v1:
                        r = QRectF(self._x(a), y + 2, max(2.0, self._x(b + 1) - self._x(a)), ROW_H - 4)
                        p.fillRect(r, QBrush(QColor(255, 255, 255, 170), Qt.BDiagPattern))
                p.setPen(QPen(QColor("#b71c1c"), 1))
                for k in self.issues:
                    if self.v0 <= k < self.v1:
                        xx = int(self._x(k))
                        p.drawLine(xx, y, xx, y + ROW_H)
        p.setPen(QColor("#cfd8dc"))
        p.drawLine(LABEL_W, 0, LABEL_W, self.height())
        # 재생 헤드
        x = self._x(self.cur)
        p.setPen(QPen(QColor("#111"), 2))
        p.drawLine(int(x), 0, int(x), self.height())

    def mousePressEvent(self, e):
        if not self.n:
            return
        x, y = e.position().x(), e.position().y()
        if x < LABEL_W:
            ri = int((y - RULER_H) // ROW_H)
            if 0 <= ri < len(self.rows) and self.rows[ri][0] is not None:
                self.person_clicked.emit(self.rows[ri][0])
            return
        self.seek.emit(max(0, min(self.n - 1, self._f(x))))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton and e.position().x() >= LABEL_W and self.n:
            self.seek.emit(max(0, min(self.n - 1, self._f(e.position().x()))))
        elif self.n and e.position().x() >= LABEL_W:
            f = self._f(e.position().x())
            self.setToolTip(f"프레임 {f}  ({f / max(1e-6, self.fps):.2f}초)")

    def wheelEvent(self, e):
        if not self.n:
            return
        if e.modifiers() & Qt.ShiftModifier:
            span = self.v1 - self.v0
            d = -int(span * 0.1) if e.angleDelta().y() > 0 else int(span * 0.1)
            self.v0 = max(0, min(self.n - span, self.v0 + d))
            self.v1 = self.v0 + span
            self.update()
        else:
            c = self._f(e.position().x()) if e.position().x() >= LABEL_W else None
            self.zoom(1.25 if e.angleDelta().y() > 0 else 0.8, c)
