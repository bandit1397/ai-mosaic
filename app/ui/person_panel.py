"""오른쪽 패널: 인물 목록(썸네일·모자이크 체크) + 모자이크 설정."""
from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPushButton, QSlider, QToolButton,
                               QVBoxLayout, QWidget)

from .video_view import person_color

METHODS = [("secure", "복원 방지 모자이크 (기본)"), ("pixel", "픽셀 모자이크"), ("blur", "블러"), ("solid", "단색 가림")]
METHOD_TIP = {
    "pixel": "일반 픽셀 모자이크. 칸이 잘면(강도 낮음) AI 로 같은 사람인지 맞춰 볼 위험이 있습니다.",
    "secure": "복원 방지: 얼굴을 4~6칸으로 크게 나누고 색을 16단계로 줄이고 무작위 무늬를 섞습니다.\n"
              "시간 고정: 정한 시간 동안 칸 색을 바꾸지 않아 여러 프레임을 합쳐도 정보가 쌓이지 않습니다.\n"
              "여백은 최소 25% 가 적용됩니다.",
    "blur": "블러: 복원 위험이 가장 큰 방식입니다 (역연산으로 일부 되살릴 수 있음). 업무용에는 권장하지 않습니다.",
    "solid": "단색 가림: 얼굴 정보가 남지 않아 복원할 수 없습니다.",
}


class PersonPanel(QWidget):
    selection_changed = Signal(object)     # pid | None (목록에서 고른 인물)
    mosaic_toggled = Signal(int, bool)
    bulk = Signal(str)                     # all | none | invert
    renamed = Signal(int, str)
    style_changed = Signal(dict)

    def __init__(self, acts, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(250)
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        g = QGroupBox("모자이크 대상 선택 (체크 = 모자이크)")
        gv = QVBoxLayout(g)
        self.list = QListWidget()
        self.list.setIconSize(QSize(48, 48))
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.list.itemChanged.connect(self._item_changed)
        self.list.itemSelectionChanged.connect(self._sel_changed)
        gv.addWidget(self.list)
        row = QHBoxLayout()
        for key, txt, tip in (("all", "☑ 모두", "모든 인물 모자이크"), ("none", "☐ 해제", "모두 해제"),
                              ("invert", "⇄ 반전", "선택 반전")):
            b = QPushButton(txt)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, k=key: self.bulk.emit(k))
            row.addWidget(b)
        gv.addLayout(row)
        row2 = QHBoxLayout()
        for aid in ("merge", "split", "track"):
            tb = QToolButton()
            tb.setDefaultAction(acts[aid])
            tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            tb.setFocusPolicy(Qt.NoFocus)
            row2.addWidget(tb)
        gv.addLayout(row2)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#555")
        gv.addWidget(self.info)
        v.addWidget(g, 3)

        s = QGroupBox("모자이크 설정")
        f = QFormLayout(s)
        self.method = QComboBox()
        for k, t in METHODS:
            self.method.addItem(t, k)
        self.method.currentIndexChanged.connect(self._emit_style)
        f.addRow("방식", self.method)
        self.strength = QSlider(Qt.Horizontal)
        self.strength.setRange(0, 100)
        self.strength_lbl = QLabel()
        self.strength.valueChanged.connect(self._emit_style)
        hs = QHBoxLayout(); hs.addWidget(self.strength); hs.addWidget(self.strength_lbl)
        f.addRow("강도", hs)
        self.padding = QSlider(Qt.Horizontal)
        self.padding.setRange(0, 80)
        self.padding_lbl = QLabel()
        self.padding.valueChanged.connect(self._emit_style)
        hp = QHBoxLayout(); hp.addWidget(self.padding); hp.addWidget(self.padding_lbl)
        f.addRow("여백", hp)
        self.hold = QDoubleSpinBox()
        self.hold.setRange(0.5, 30.0)
        self.hold.setSingleStep(0.5)
        self.hold.setDecimals(1)
        self.hold.setSuffix(" 초")
        self.hold.setValue(2.0)
        self.hold.setToolTip("복원 방지 모자이크의 칸 색을 이 시간 동안 고정합니다. 길수록 안전(정보가 덜 쌓임)")
        self.hold.valueChanged.connect(self._emit_style)
        f.addRow("시간 고정", self.hold)
        self.method_tip = QLabel("")
        self.method_tip.setWordWrap(True)
        self.method_tip.setStyleSheet("color:#555")
        f.addRow(self.method_tip)
        hb = QHBoxLayout()
        for aid in ("shape_rect", "shape_ellipse"):
            tb = QToolButton()
            tb.setDefaultAction(acts[aid])
            tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            tb.setFocusPolicy(Qt.NoFocus)
            hb.addWidget(tb)
        f.addRow("모양", hb)
        self.color_btn = QPushButton("■ 색 선택")
        self.color_btn.setFocusPolicy(Qt.NoFocus)
        self.color_btn.clicked.connect(self._pick_color)
        f.addRow("단색", self.color_btn)
        self._color = (0, 0, 0)
        v.addWidget(s, 0)
        self._block = False

    # ----------
    def set_persons(self, persons, stats_text: dict, sel_pid=None):
        self._block = True
        self.list.clear()
        for p in persons:
            it = QListWidgetItem(p.name())
            it.setData(Qt.UserRole, p.id)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            it.setCheckState(Qt.Checked if p.selected else Qt.Unchecked)
            if p.thumb and os.path.exists(p.thumb):
                it.setIcon(QIcon(p.thumb))
            else:
                pm = QPixmap(48, 48)
                pm.fill(person_color(p.id))
                it.setIcon(QIcon(pm))
            it.setToolTip(stats_text.get(p.id, ""))
            it.setForeground(QColor("#000") if p.selected else QColor("#888"))
            if getattr(p, "weak", False):          # v0.2: 근거 약한 인물(얼굴 감지 적음) 표시
                it.setBackground(QColor("#f3e5f5"))
            self.list.addItem(it)
            if p.id == sel_pid:
                it.setSelected(True)
        self._block = False

    def selected_pids(self) -> list[int]:
        return [it.data(Qt.UserRole) for it in self.list.selectedItems()]

    def select_pid(self, pid):
        self._block = True
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setSelected(it.data(Qt.UserRole) == pid)
            if it.data(Qt.UserRole) == pid:
                self.list.scrollToItem(it)
        self._block = False

    def set_style(self, st):
        self._block = True
        self.method.setCurrentIndex(max(0, [k for k, _ in METHODS].index(st.method)))
        self.strength.setValue(st.strength)
        self.padding.setValue(st.padding)
        self.hold.setValue(float(getattr(st, "hold_sec", 2.0)))
        self._color = tuple(st.color)
        self._upd_labels()
        self._block = False

    def _upd_labels(self):
        m = self.method.currentData()
        if m == "secure":
            from ..core.mask import SECURE_MIN_PAD, secure_blocks
            self.strength_lbl.setText(f"{self.strength.value()}% ({secure_blocks(self.strength.value())}칸)")
            pad = self.padding.value()
            self.padding_lbl.setText(f"{pad}%" if pad >= SECURE_MIN_PAD else f"{pad}%→{SECURE_MIN_PAD}%")
        else:
            self.strength_lbl.setText(f"{self.strength.value()}%")
            self.padding_lbl.setText(f"{self.padding.value()}%")
        self.hold.setEnabled(m == "secure")
        self.method_tip.setText(METHOD_TIP.get(m, ""))
        c = self._color
        self.color_btn.setStyleSheet(f"color: rgb({c[0]},{c[1]},{c[2]})")

    def _emit_style(self, *_):
        self._upd_labels()
        if self._block:
            return
        self.style_changed.emit({"method": self.method.currentData(), "strength": self.strength.value(),
                                 "padding": self.padding.value(), "color": self._color, "hold_sec": self.hold.value()})

    def _pick_color(self):
        c = QColorDialog.getColor(QColor(*self._color), self, "단색 가림 색")
        if c.isValid():
            self._color = (c.red(), c.green(), c.blue())
            self._emit_style()

    def _item_changed(self, it):
        if self._block:
            return
        pid = it.data(Qt.UserRole)
        self.mosaic_toggled.emit(pid, it.checkState() == Qt.Checked)
        self.renamed.emit(pid, it.text())

    def _sel_changed(self):
        if self._block:
            return
        pids = self.selected_pids()
        self.selection_changed.emit(pids[0] if len(pids) == 1 else (pids[0] if pids else None))
