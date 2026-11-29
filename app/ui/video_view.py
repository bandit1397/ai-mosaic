"""영상 미리보기 + 박스 편집 (선택/이동/크기 조절/그리기)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

HANDLE = 7
PERSON_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6",
                 "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#800000", "#aaffc3", "#808000"]


def person_color(pid: int) -> QColor:
    return QColor(PERSON_COLORS[(pid - 1) % len(PERSON_COLORS)])


class VideoView(QWidget):
    box_selected = Signal(object)            # pid | None
    box_edited = Signal(int, list)           # pid, [x,y,w,h]
    box_created = Signal(list)               # [x,y,w,h]
    person_toggle = Signal(int)              # 더블클릭 → 모자이크 대상 토글
    context_requested = Signal(object, object)  # global pos, pid | None
    zoom_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.img: QImage | None = None
        self._arr = None
        self.boxes: list[dict] = []   # {pid, rect:[x,y,w,h], src, selected, name}
        self.sel_pid = None
        self.follow_pid = None        # v0.3 따라그리기 중인 인물(청록 테두리)
        self.mode = "select"
        self.show_boxes = True
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._drag = None             # (kind, start_img_pt, orig_rect, handle)
        self._draw_rect = None
        self._pan_start = None
        self.message = "동영상을 열어 주세요 (📂 열기, Ctrl+O)"

    # ---------- 데이터 ----------
    def set_frame(self, arr, boxes: list[dict]):
        self._arr = arr
        h, w = arr.shape[:2]
        self.img = QImage(arr.data, w, h, arr.strides[0], QImage.Format_BGR888)
        self.boxes = boxes
        if self.sel_pid is not None and not any(b["pid"] == self.sel_pid for b in boxes):
            pass  # 다른 프레임에 박스가 없어도 인물 선택은 유지
        self.update()

    def selected_rect(self):
        for b in self.boxes:
            if b["pid"] == self.sel_pid:
                return b["rect"]
        return None

    # ---------- 좌표 변환 ----------
    def _base_scale(self):
        if self.img is None:
            return 1.0
        return min(self.width() / self.img.width(), self.height() / self.img.height())

    def _scale(self):
        return self._base_scale() * self.zoom

    def _origin(self):
        s = self._scale()
        return QPointF((self.width() - self.img.width() * s) / 2 + self.pan.x(),
                       (self.height() - self.img.height() * s) / 2 + self.pan.y())

    def to_img(self, p: QPointF) -> QPointF:
        o, s = self._origin(), self._scale()
        return QPointF((p.x() - o.x()) / s, (p.y() - o.y()) / s)

    def to_view(self, r) -> QRectF:
        o, s = self._origin(), self._scale()
        return QRectF(o.x() + r[0] * s, o.y() + r[1] * s, r[2] * s, r[3] * s)

    def set_zoom(self, z: float):
        self.zoom = max(0.2, min(12.0, z))
        if self.zoom == 1.0:
            self.pan = QPointF(0, 0)
        self.zoom_changed.emit(self.zoom)
        self.update()

    # ---------- 그리기 ----------
    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#202124"))
        if self.img is None:
            p.setPen(QColor("#bbbbbb"))
            f = QFont("Malgun Gothic", 13)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2)
        o, s = self._origin(), self._scale()
        p.drawImage(QRectF(o.x(), o.y(), self.img.width() * s, self.img.height() * s), self.img)
        if self.show_boxes:
            f = QFont("Malgun Gothic", 9)
            f.setBold(True)
            p.setFont(f)
            for b in self.boxes:
                r = self.to_view(b["rect"])
                c = person_color(b["pid"]) if b["selected"] else QColor("#9e9e9e")
                following = b["pid"] == self.follow_pid
                pen = QPen(QColor("#00bcd4") if following else c,
                           4 if following else 3 if b["pid"] == self.sel_pid else 2)
                if b["src"] not in ("det", "trk", "manual", "track"):
                    pen.setStyle(Qt.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawRect(r)
                tag = f'{b["name"]}{"" if b["selected"] else " (제외)"}'
                tr = QRectF(r.x(), r.y() - 16, max(60, len(tag) * 9), 15)
                p.fillRect(tr, c)
                p.setPen(QColor("white"))
                p.drawText(tr.adjusted(3, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, tag)
                if b["pid"] == self.sel_pid:
                    p.setBrush(QColor("white"))
                    p.setPen(QPen(c, 1))
                    for hp in self._handles(r).values():
                        p.drawRect(QRectF(hp.x() - HANDLE / 2, hp.y() - HANDLE / 2, HANDLE, HANDLE))
        if self._draw_rect is not None:
            p.setPen(QPen(QColor("#ffeb3b"), 2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(self.to_view(self._draw_rect))
        if self.mode == "add":
            p.setPen(QColor("#ffeb3b"))
            p.drawText(10, 20, "추가 모드: 드래그하여 모자이크 영역을 그리세요 (V: 선택 모드)")
        if self.follow_pid is not None:
            p.setPen(QColor("#00e5ff"))
            p.drawText(10, 38, "🖐 따라그리기: ←/→ 로 넘기면 박스가 따라옵니다 — 움직이면 끌어서 맞추기 (F: 끄기)")

    @staticmethod
    def _handles(r: QRectF) -> dict:
        return {"tl": r.topLeft(), "tr": r.topRight(), "bl": r.bottomLeft(), "br": r.bottomRight(),
                "t": QPointF(r.center().x(), r.top()), "b": QPointF(r.center().x(), r.bottom()),
                "l": QPointF(r.left(), r.center().y()), "r": QPointF(r.right(), r.center().y())}

    # ---------- 마우스 ----------
    def _hit(self, pos):
        for b in reversed(self.boxes):
            if self.to_view(b["rect"]).adjusted(-3, -3, 3, 3).contains(pos):
                return b
        return None

    def mousePressEvent(self, e):
        if self.img is None:
            return
        pos = e.position()
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier):
            self._pan_start = (pos, QPointF(self.pan))
            return
        if e.button() == Qt.RightButton:
            b = self._hit(pos)
            if b:
                self.sel_pid = b["pid"]
                self.box_selected.emit(b["pid"])
                self.update()
            self.context_requested.emit(e.globalPosition().toPoint(), b["pid"] if b else None)
            return
        if e.button() != Qt.LeftButton:
            return
        ip = self.to_img(pos)
        if self.mode == "add":
            self._drag = ("draw", ip, None, None)
            self._draw_rect = [ip.x(), ip.y(), 0, 0]
            return
        # 선택된 박스의 핸들
        sr = self.selected_rect()
        if sr is not None:
            vr = self.to_view(sr)
            for name, hp in self._handles(vr).items():
                if abs(hp.x() - pos.x()) <= HANDLE and abs(hp.y() - pos.y()) <= HANDLE:
                    self._drag = ("resize", ip, list(sr), name)
                    return
        b = self._hit(pos)
        if b:
            self.sel_pid = b["pid"]
            self.box_selected.emit(b["pid"])
            self._drag = ("move", ip, list(b["rect"]), None)
        else:
            self.sel_pid = None
            self.box_selected.emit(None)
            self._drag = None
        self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._pan_start is not None:
            p0, pan0 = self._pan_start
            self.pan = pan0 + (pos - p0)
            self.update()
            return
        if self._drag is None:
            return
        kind, start, orig, handle = self._drag
        ip = self.to_img(pos)
        dx, dy = ip.x() - start.x(), ip.y() - start.y()
        if kind == "draw":
            x0, y0 = min(start.x(), ip.x()), min(start.y(), ip.y())
            self._draw_rect = [x0, y0, abs(dx), abs(dy)]
        elif kind == "move":
            r = [orig[0] + dx, orig[1] + dy, orig[2], orig[3]]
            self._set_sel_rect(r)
        elif kind == "resize":
            x0, y0, x1, y1 = orig[0], orig[1], orig[0] + orig[2], orig[1] + orig[3]
            if "l" in handle:
                x0 += dx
            if "r" in handle:
                x1 += dx
            if "t" in handle:
                y0 += dy
            if "b" in handle:
                y1 += dy
            if handle == "t" or handle == "b":
                pass
            r = [min(x0, x1), min(y0, y1), max(4, abs(x1 - x0)), max(4, abs(y1 - y0))]
            self._set_sel_rect(r)
        self.update()

    def _set_sel_rect(self, r):
        for b in self.boxes:
            if b["pid"] == self.sel_pid:
                b["rect"] = r
                break

    def mouseReleaseEvent(self, e):
        if self._pan_start is not None:
            self._pan_start = None
            return
        if self._drag is None:
            return
        kind = self._drag[0]
        self._drag = None
        if kind == "draw":
            r = self._draw_rect
            self._draw_rect = None
            if r and r[2] >= 6 and r[3] >= 6:
                self.box_created.emit([float(v) for v in r])
        elif kind in ("move", "resize"):
            r = self.selected_rect()
            if r is not None:
                self.box_edited.emit(self.sel_pid, [float(v) for v in r])
        self.update()

    def mouseDoubleClickEvent(self, e):
        b = self._hit(e.position())
        if b:
            self.person_toggle.emit(b["pid"])

    def wheelEvent(self, e):
        if self.img is None:
            return
        if e.modifiers() & Qt.ControlModifier:
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self.set_zoom(self.zoom * f)
        else:
            e.ignore()
