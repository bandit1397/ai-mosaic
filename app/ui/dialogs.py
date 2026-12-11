"""설정·단축키·도움말 대화상자."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHeaderView, QKeySequenceEdit, QLabel, QMessageBox, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from .actions import ACTIONS, key_label

AREA_NAME = {"top": "상단 도구 모음", "edit": "편집 도구 모음", "play": "재생 바", "trim": "자르기 바", "timeline": "타임라인"}


class ShortcutHelp(QDialog):
    def __init__(self, reg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("단축키 보기 (버튼과 단축키는 같은 기능)")
        self.resize(640, 640)
        v = QVBoxLayout(self)
        t = QTableWidget(len(ACTIONS), 4)
        t.setHorizontalHeaderLabels(["버튼", "단축키", "기능", "위치"])
        for i, (aid, short, desc, *_r) in enumerate(ACTIONS):
            area = _r[2]
            for j, val in enumerate((f"{_r[1]} {short}", key_label(reg.key_of(aid)), desc, AREA_NAME[area])):
                it = QTableWidgetItem(val)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                t.setItem(i, j, it)
        t.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        t.verticalHeader().hide()
        v.addWidget(t)
        v.addWidget(QLabel("추가: 영상 위 박스 더블클릭 = 모자이크 대상 토글, 우클릭 = 편집 메뉴,\n"
                           "Ctrl+휠 = 화면 확대, Alt+드래그/가운데 버튼 = 화면 이동, 타임라인 휠 = 확대/축소, Shift+휠 = 이동"))
        b = QDialogButtonBox(QDialogButtonBox.Close)
        b.rejected.connect(self.reject)
        v.addWidget(b)


class ShortcutEditor(QDialog):
    def __init__(self, reg, parent=None):
        super().__init__(parent)
        self.reg = reg
        self.setWindowTitle("단축키 변경")
        self.resize(560, 640)
        v = QVBoxLayout(self)
        self.t = QTableWidget(len(ACTIONS), 2)
        self.t.setHorizontalHeaderLabels(["기능", "단축키 (칸을 누르고 키 입력)"])
        self.edits = {}
        for i, (aid, short, desc, *_r) in enumerate(ACTIONS):
            it = QTableWidgetItem(f"{short} — {desc}")
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.t.setItem(i, 0, it)
            e = QKeySequenceEdit(QKeySequence(reg.key_of(aid)))
            self.t.setCellWidget(i, 1, e)
            self.edits[aid] = e
        self.t.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        v.addWidget(self.t)
        rb = QPushButton("기본값 복원")
        rb.clicked.connect(self._reset)
        v.addWidget(rb)
        b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        b.accepted.connect(self._ok)
        b.rejected.connect(self.reject)
        v.addWidget(b)

    def _reset(self):
        for aid, key in self.reg.defaults().items():
            self.edits[aid].setKeySequence(QKeySequence(key))

    def _ok(self):
        keys = {aid: e.keySequence().toString() for aid, e in self.edits.items()}
        seen = {}
        for aid, k in keys.items():
            if k and k in seen:
                QMessageBox.warning(self, "단축키 중복", f"'{k}' 가 두 기능에 지정되었습니다.\n({seen[k]}, {aid})")
                return
            if k:
                seen[k] = aid
        for aid, k in keys.items():
            self.reg.set_key(aid, k)
        self.reg.save_custom()
        self.accept()


class SettingsDialog(QDialog):
    def __init__(self, s, export_opts: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("분석·저장 설정")
        self.s = s
        f = QFormLayout(self)
        self.face = QDoubleSpinBox(); self.face.setRange(0.2, 0.9); self.face.setSingleStep(0.05); self.face.setValue(s.face_score)
        f.addRow("얼굴 감지 임계값 (낮을수록 많이 찾음)", self.face)
        self.maxs = QSpinBox(); self.maxs.setRange(480, 3840); self.maxs.setSingleStep(160); self.maxs.setValue(s.max_side)
        f.addRow("분석 해상도(긴 변, px)", self.maxs)
        self.tile = QCheckBox("작은 얼굴 정밀 모드(타일링, 느림)"); self.tile.setChecked(s.tile)
        f.addRow(self.tile)
        self.ext = QDoubleSpinBox(); self.ext.setRange(0.2, 10); self.ext.setValue(s.ext_sec)
        f.addRow("가장자리 외삽 최대(초)", self.ext)
        # v0.2: 얼굴이 사라진 뒤 남는 모자이크 제한
        self.fttl = QDoubleSpinBox(); self.fttl.setRange(0.1, 5); self.fttl.setSingleStep(0.1); self.fttl.setValue(s.flow_ttl_sec)
        f.addRow("추정 박스 기본 유지(초, 얼굴 재확인 없이)", self.fttl)
        self.fmax = QDoubleSpinBox(); self.fmax.setRange(0.1, 10); self.fmax.setSingleStep(0.1); self.fmax.setValue(s.flow_max_sec)
        f.addRow("추정 박스 최대 유지(초, 얼굴 재확인 시)", self.fmax)
        self.breach = QDoubleSpinBox(); self.breach.setRange(0, 10); self.breach.setSingleStep(0.1); self.breach.setValue(s.body_reach_sec)
        f.addRow("전신 기반 추정 범위(초, 얼굴 감지 앞뒤)", self.breach)
        self.stale = QCheckBox("소멸 검증: 박스 안에 얼굴이 아직 있는지 검사(배경·앞사람 따라가기 방지)")
        self.stale.setChecked(s.stale_check)
        f.addRow(self.stale)
        self.gap = QDoubleSpinBox(); self.gap.setRange(0.5, 30); self.gap.setValue(s.stitch_gap_sec)
        f.addRow("가림 후 재등장 연결 최대 공백(초)", self.gap)
        self.fill = QDoubleSpinBox(); self.fill.setRange(0, 10); self.fill.setValue(s.fill_gap_sec)
        f.addRow("공백 보간 채움 최대(초)", self.fill)
        self.pad = QSpinBox(); self.pad.setRange(0, 30); self.pad.setValue(s.pad_frames)
        f.addRow("시간 여유(프레임)", self.pad)
        self.sim = QDoubleSpinBox(); self.sim.setRange(0.2, 0.9); self.sim.setSingleStep(0.02); self.sim.setValue(s.cluster_sim)
        f.addRow("동일 인물 판단 유사도", self.sim)
        self.cross = QCheckBox("교차 시 보수적 처리(겹친 제외 인물도 가림)"); self.cross.setChecked(s.cross_safe)
        f.addRow(self.cross)
        self.codec = QComboBox()
        for c, t in (("libx264", "H.264 (CPU, 권장)"), ("h264_nvenc", "H.264 NVIDIA GPU"), ("h264_qsv", "H.264 Intel GPU"),
                     ("h264_amf", "H.264 AMD GPU"), ("mpeg4", "MPEG-4")):
            self.codec.addItem(t, c)
        i = self.codec.findData(export_opts.get("codec", "libx264"))
        self.codec.setCurrentIndex(max(0, i))
        f.addRow("내보내기 인코더", self.codec)
        self.fast = QCheckBox("빠른 자르기(스트림 복사, 키프레임 단위 · 무손실)"); self.fast.setChecked(export_opts.get("fast_trim", False))
        f.addRow(self.fast)
        self.ask = QCheckBox("내보내기·자르기 저장 때 저장 위치 묻기 (끄면 03_Mosaic / 02_Trimmed 에 바로 저장)")
        self.ask.setChecked(export_opts.get("ask_path", True))
        f.addRow(self.ask)
        b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        f.addRow(b)

    def apply(self, export_opts: dict):
        s = self.s
        s.face_score, s.max_side, s.tile = self.face.value(), self.maxs.value(), self.tile.isChecked()
        s.ext_sec, s.stitch_gap_sec, s.fill_gap_sec = self.ext.value(), self.gap.value(), self.fill.value()
        s.pad_frames, s.cluster_sim, s.cross_safe = self.pad.value(), self.sim.value(), self.cross.isChecked()
        s.flow_ttl_sec, s.flow_max_sec = self.fttl.value(), max(self.fttl.value(), self.fmax.value())
        s.body_reach_sec, s.stale_check = self.breach.value(), self.stale.isChecked()
        s.high_score = max(s.face_score + 0.1, 0.7)
        export_opts["codec"] = self.codec.currentData()
        export_opts["fast_trim"] = self.fast.isChecked()
        export_opts["ask_path"] = self.ask.isChecked()
