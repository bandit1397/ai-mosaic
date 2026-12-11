"""v0.4: 추정 구간(주황 가림·추적 확인 / 보라 얼굴 없는 추정) 모자이크 해제 대화상자.

- 구간 목록에서 원하는 구간만 골라 해제, 또는 전체 인물 일괄 해제
- 구간마다 앞·뒤 여유 프레임(모자이크 유지)을 따로 조정
- 행 더블클릭/보기 버튼으로 타임라인 이동해 영상을 확인하면서 작업 (창을 띄운 채 영상 조작 가능)
- 실행 취소 1회로 전체 되돌림
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..core.mask import clear_frames, est_frames, est_segments, seg_kind_name
from ..core.project import ORANGE, STALE
from .actions import load_settings, save_settings

DEFAULT_MARGIN = 5
C_ON, C_NAME, C_KIND, C_A, C_B, C_LEN, C_HEAD, C_TAIL, C_RANGE, C_CNT = range(10)
HEADERS = ["해제", "인물", "종류", "시작", "종료", "길이", "앞 여유", "뒤 여유", "해제 범위", "해제 프레임"]


def load_margin() -> tuple[int, int]:
    m = load_settings().get("seg_margin", [DEFAULT_MARGIN, DEFAULT_MARGIN])
    try:
        return max(0, int(m[0])), max(0, int(m[1]))
    except Exception:
        return DEFAULT_MARGIN, DEFAULT_MARGIN


def save_margin(head: int, tail: int):
    d = load_settings()
    d["seg_margin"] = [int(head), int(tail)]
    save_settings(d)


def _spin(v: int) -> QSpinBox:
    s = QSpinBox()
    s.setRange(0, 99999)
    s.setValue(v)
    s.setSuffix(" F")
    return s


class ClearSegmentsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.pr = win.pr
        self.setWindowTitle("추정 구간 모자이크 해제 (주황·보라)")
        self.setWindowModality(Qt.NonModal)
        self.resize(900, 560)
        self.segs: list[dict] = []
        self.row_state: dict[tuple, tuple] = {}      # (pid, a, b) -> (해제 체크, 앞, 뒤) — 새로고침해도 유지
        head, tail = load_margin()

        v = QVBoxLayout(self)
        f = QFormLayout()
        self.target = QComboBox()
        self.target.addItem("선택 인물", "sel")
        self.target.addItem("모자이크 대상 전체 인물 (☑)", "all")
        f.addRow("대상", self.target)
        kb = QHBoxLayout()
        self.k_orange = QCheckBox("주황 (가림·추적 확인)")
        self.k_stale = QCheckBox("보라 (얼굴 없는 추정)")
        self.k_orange.setChecked(True)
        self.k_stale.setChecked(True)
        kb.addWidget(self.k_orange)
        kb.addWidget(self.k_stale)
        self.hide_short = QCheckBox("기본 여유보다 짧은 구간 숨기기 (해제할 프레임 없음)")
        self.hide_short.setChecked(True)
        kb.addWidget(self.hide_short)
        kb.addStretch(1)
        f.addRow("종류", kb)
        self.rng = QComboBox()
        self.rng.addItem("영상 전체", "all")
        self.rng.addItem("시작점~종료점 (I~O)", "io")
        f.addRow("범위", self.rng)
        mb = QHBoxLayout()
        self.head = _spin(head)
        self.tail = _spin(tail)
        mb.addWidget(QLabel("구간 시작 후"))
        mb.addWidget(self.head)
        mb.addWidget(QLabel("· 종료 전"))
        mb.addWidget(self.tail)
        mb.addWidget(QLabel("는 모자이크 유지"))
        self.apply_all = QPushButton("모든 행에 적용")
        mb.addWidget(self.apply_all)
        mb.addStretch(1)
        f.addRow("기본 여유", mb)
        v.addLayout(f)

        self.t = QTableWidget(0, len(HEADERS))
        self.t.setHorizontalHeaderLabels(HEADERS)
        self.t.verticalHeader().hide()
        self.t.setSelectionBehavior(QTableWidget.SelectRows)
        self.t.setSelectionMode(QTableWidget.SingleSelection)
        self.t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.t.horizontalHeader().setSectionResizeMode(C_RANGE, QHeaderView.Stretch)
        v.addWidget(self.t, 1)

        nb = QHBoxLayout()
        nb.addWidget(QLabel("선택한 행 보기:"))
        self.go = {}
        for key, txt in (("a", "⏮ 구간 시작"), ("s", "◀ 해제 시작"), ("e", "해제 끝 ▶"), ("b", "구간 끝 ⏭")):
            btn = QPushButton(txt)
            btn.clicked.connect(lambda _=False, k=key: self.goto_row(k))
            nb.addWidget(btn)
            self.go[key] = btn
        nb.addStretch(1)
        self.all_on = QPushButton("모두 선택")
        self.all_off = QPushButton("모두 해제")
        nb.addWidget(self.all_on)
        nb.addWidget(self.all_off)
        v.addLayout(nb)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        v.addWidget(QLabel("※ 실제 얼굴 감지 박스가 함께 있는 프레임과 직접 고친(수동) 프레임은 해제하지 않습니다. "
                           "행 더블클릭 = 그 구간으로 이동. 해제 후 Ctrl+Z 한 번으로 전체 되돌림."))
        bb = QHBoxLayout()
        self.refresh_btn = QPushButton("목록 새로고침")
        self.run_btn = QPushButton("체크한 구간 모자이크 해제")
        self.run_btn.setDefault(True)
        close = QPushButton("닫기")
        bb.addWidget(self.refresh_btn)
        bb.addStretch(1)
        bb.addWidget(self.run_btn)
        bb.addWidget(close)
        v.addLayout(bb)

        for w in (self.target, self.rng):
            w.currentIndexChanged.connect(lambda _=0: self.refresh())
        for w in (self.k_orange, self.k_stale, self.hide_short):
            w.toggled.connect(lambda _=False: self.refresh())
        self.head.valueChanged.connect(self._margin_changed)
        self.tail.valueChanged.connect(self._margin_changed)
        self.apply_all.clicked.connect(self._apply_all_rows)
        self.all_on.clicked.connect(lambda: self._check_all(True))
        self.all_off.clicked.connect(lambda: self._check_all(False))
        self.refresh_btn.clicked.connect(self.refresh)
        self.run_btn.clicked.connect(self.run)
        close.clicked.connect(self.close)
        self.t.cellDoubleClicked.connect(lambda r, c: self.goto_row("b" if c == C_B else "a", r))
        self.t.itemChanged.connect(lambda _it: self._update_info())
        win.undo.indexChanged.connect(self._on_undo)
        self.refresh()

    # ------------------------------------------------------------ 목록
    def kinds(self) -> tuple:
        return tuple(k for k, c in ((ORANGE, self.k_orange), (STALE, self.k_stale)) if c.isChecked())

    def _pids(self):
        if self.target.currentData() == "all":
            return {p.id for p in self.pr.persons if p.selected}
        return {self.win.sel_pid} if self.win.sel_pid is not None else set()

    def _range(self):
        if self.rng.currentData() == "io":
            a, b = self.pr.trim_in, self.pr.trim_out
            if a is None or b is None:
                return None, "시작점(I)과 종료점(O)이 지정되지 않았습니다."
            return (min(a, b), max(a, b)), ""
        return (0, self.win.n - 1), ""

    def _save_rows(self):
        for r, s in enumerate(self.segs):
            if self.t.item(r, C_ON) is None:
                continue
            self.row_state[(s["pid"], s["a"], s["b"])] = (self.t.item(r, C_ON).checkState() == Qt.Checked,
                                                          self.t.cellWidget(r, C_HEAD).value(),
                                                          self.t.cellWidget(r, C_TAIL).value())

    def refresh(self):
        if self.win.pr is not self.pr:           # 다른 영상을 열었음
            self.close()
            return
        self._save_rows()
        sel = self.pr.person(self.win.sel_pid) if self.win.sel_pid is not None else None
        self.target.setItemText(0, f"선택 인물 ({sel.name()})" if sel else "선택 인물 (없음 — 인물을 먼저 선택)")
        rng, msg = self._range()
        kinds = self.kinds()
        self.segs = (est_segments(self.pr, self.win.n, self.win.info.fps, self._pids(), kinds, rng)
                     if rng and kinds else [])
        dh, dt = self.head.value(), self.tail.value()
        found = len(self.segs)
        if self.hide_short.isChecked():
            self.segs = [s for s in self.segs if s["b"] - s["a"] + 1 > dh + dt]
        self._hidden = found - len(self.segs)
        self.t.blockSignals(True)
        self.t.setRowCount(len(self.segs))
        for r, s in enumerate(self.segs):
            on, h, tl = self.row_state.get((s["pid"], s["a"], s["b"]), (True, dh, dt))
            p = self.pr.person(s["pid"])
            it = QTableWidgetItem()
            it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            it.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.t.setItem(r, C_ON, it)
            for c, val in ((C_NAME, p.name()), (C_KIND, seg_kind_name(s["kinds"])), (C_A, s["a"]), (C_B, s["b"]),
                           (C_LEN, s["b"] - s["a"] + 1)):
                x = QTableWidgetItem(str(val))
                x.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if c in (C_A, C_B, C_LEN):
                    x.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.t.setItem(r, c, x)
            for c, val in ((C_HEAD, h), (C_TAIL, tl)):
                sp = _spin(val)
                sp.valueChanged.connect(lambda _v, row=r: self._row_changed(row))
                self.t.setCellWidget(r, c, sp)
            for c in (C_RANGE, C_CNT):
                x = QTableWidgetItem("")
                x.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.t.setItem(r, c, x)
            self._fill_result(r)
        self.t.blockSignals(False)
        if not kinds:
            msg = "종류를 하나 이상 고르세요."
        elif not self.segs and not msg:
            msg = "해당하는 추정 구간이 없습니다."
        self._msg = msg
        self._update_info()

    def _row_margin(self, r) -> tuple[int, int]:
        return self.t.cellWidget(r, C_HEAD).value(), self.t.cellWidget(r, C_TAIL).value()

    def _fill_result(self, r):
        s = self.segs[r]
        h, tl = self._row_margin(r)
        sa, sb = s["a"] + h, s["b"] - tl
        old = self.t.blockSignals(True)
        if sa > sb:
            self.t.item(r, C_RANGE).setText("없음 (구간이 여유보다 짧음)")
            self.t.item(r, C_CNT).setText("0")
        else:
            self.t.item(r, C_RANGE).setText(f"{sa} ~ {sb}")
            self.t.item(r, C_CNT).setText(str(sb - sa + 1))
        self.t.blockSignals(old)

    def _row_changed(self, r):
        if r < len(self.segs):
            self._fill_result(r)
            self._update_info()

    def _margin_changed(self):
        save_margin(self.head.value(), self.tail.value())
        self.win.seg_margin = (self.head.value(), self.tail.value())
        if self.hide_short.isChecked():
            self.refresh()

    def _apply_all_rows(self):
        for r in range(len(self.segs)):
            self.t.cellWidget(r, C_HEAD).setValue(self.head.value())
            self.t.cellWidget(r, C_TAIL).setValue(self.tail.value())

    def _check_all(self, on: bool):
        self.t.blockSignals(True)
        for r in range(len(self.segs)):
            self.t.item(r, C_ON).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.t.blockSignals(False)
        self._update_info()

    def _checked_rows(self) -> list[int]:
        return [r for r in range(len(self.segs))
                if self.t.item(r, C_ON) is not None and self.t.item(r, C_ON).checkState() == Qt.Checked]

    def _update_info(self):
        rows = self._checked_rows()
        tot = 0
        for r in rows:
            try:
                tot += int(self.t.item(r, C_CNT).text())
            except (AttributeError, ValueError):
                pass
        fps = self.win.info.fps
        hid = getattr(self, "_hidden", 0)
        txt = (f"구간 {len(self.segs)}개" + (f"(짧은 구간 {hid}개 숨김)" if hid else "")
               + f" 중 {len(rows)}개 체크 — 해제 예정 약 {tot}프레임 ({tot / max(1e-6, fps):.1f}초)")
        if getattr(self, "_msg", ""):
            txt = f"{self._msg}  " + txt
        self.info.setText(txt)
        self.run_btn.setEnabled(bool(rows) and not self.win.busy)

    def _on_undo(self, _i):
        if self.isVisible():
            self.refresh()

    # ------------------------------------------------------------ 이동
    def goto_row(self, where: str, r: int | None = None):
        if r is None:
            r = self.t.currentRow()
        if not (0 <= r < len(self.segs)):
            return
        s = self.segs[r]
        h, tl = self._row_margin(r)
        f = {"a": s["a"], "b": s["b"], "s": s["a"] + h, "e": s["b"] - tl}[where]
        f = max(s["a"], min(s["b"], f))
        if self.win.sel_pid != s["pid"]:
            self.win._select_person(s["pid"])
        self.win.seek(f)

    # ------------------------------------------------------------ 실행
    def run(self):
        if self.win.busy:
            return
        kinds = self.kinds()
        by_pid: dict[int, set] = {}
        cache = {}
        n, fps = self.win.n, self.win.info.fps
        rows = self._checked_rows()
        for r in rows:
            s = self.segs[r]
            p = self.pr.person(s["pid"])
            if p is None:
                continue
            if p.id not in cache:
                cache[p.id] = est_frames(p, n, fps)
            h, tl = self._row_margin(r)
            by_pid.setdefault(p.id, set()).update(clear_frames(p, s["a"], s["b"], h, tl, n, fps, kinds, cache[p.id]))
        total = sum(len(v) for v in by_pid.values())
        if not total:
            self.win.statusBar().showMessage("해제할 프레임이 없습니다 (구간이 여유보다 짧거나 이미 해제됨).", 5000)
            return
        self.win.clear_segment_frames(by_pid, f"추정 구간 해제 {len(rows)}구간 {total}프레임")
        self.win.statusBar().showMessage(
            f"추정 구간 {len(rows)}개, {total}프레임 모자이크 해제 (구간 앞뒤 여유는 유지, Ctrl+Z 로 되돌림)", 8000)

    def done(self, r):          # 닫기 버튼·X·Esc 모두 여기로
        try:
            self.win.undo.indexChanged.disconnect(self._on_undo)
        except (RuntimeError, TypeError):
            pass
        if getattr(self.win, "seg_dlg", None) is self:
            self.win.seg_dlg = None
        super().done(r)
