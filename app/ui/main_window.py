"""메인 창: 버튼식 도구 모음(상단·왼쪽·재생 바·자르기 바·타임라인) + 영상 + 인물 패널."""
from __future__ import annotations

import copy
import os
import re
import shutil
import stat
import threading

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QActionGroup, QDesktopServices, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QDockWidget, QFileDialog, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar,
                               QScrollArea, QSizePolicy, QSpinBox, QSplitter, QToolBar, QToolButton, QVBoxLayout, QWidget)

from .. import __version__
from ..core import analysis as A
from ..core.export import (check_out_path, default_export_path, default_trim_path, export_mosaic, trim, trim_ext,
                           verify)
from ..core.mask import (REMOVE, SecureMosaic, clear_frames, render_frame, est_frames, follow_changes, hold_changes, overall,
                         person_boxes, status_arrays)
from ..core.media import VIDEO_EXTS, VideoReader, probe
from ..core.project import (EST_SRC, ORANGE, RED, SRC_NAME, STALE, Project, clear_temp, project_folder_for,
                            sha256_file)
from ..core.track import FlowBoxTracker, to_gray
from .actions import ActionRegistry, load_settings, save_settings
from .dialogs import SettingsDialog, ShortcutEditor, ShortcutHelp
from .person_panel import PersonPanel
from .segments import ClearSegmentsDialog, load_margin
from .timeline import Timeline
from .video_view import VideoView
from .workers import Worker

# ------------------------------------------------------------------ 실행 취소 명령
class ManualCmd(QUndoCommand):
    """수동 레이어 변경: changes = {frame: (old, new)}; 값 = REMOVE | None(숨김) | [x,y,w,h]"""

    def __init__(self, win, pid, changes, text):
        super().__init__(text)
        self.win, self.pid, self.changes = win, pid, changes

    def _apply(self, idx):
        p = self.win.pr.person(self.pid)
        if p is None:
            return
        for f, pair in self.changes.items():
            v = pair[idx]
            if v == REMOVE:
                p.manual.pop(f, None)
            else:
                p.manual[f] = None if v is None else list(v)
        p.touch()
        self.win.changed(structure=False)

    def redo(self):
        self._apply(1)

    def undo(self):
        self._apply(0)


class FollowCmd(ManualCmd):
    """v0.3 따라그리기: 같은 세션·같은 인물의 연속 이동은 실행 취소 한 번으로 합친다."""
    ID = 7301

    def __init__(self, win, pid, changes, session):
        super().__init__(win, pid, changes, f"따라그리기 {len(changes)}프레임")
        self.session = session

    def id(self):
        return self.ID

    def mergeWith(self, other):
        if not isinstance(other, FollowCmd) or other.pid != self.pid or other.session != self.session:
            return False
        for f, (o, nv) in other.changes.items():
            self.changes[f] = (self.changes[f][0], nv) if f in self.changes else (o, nv)
        self.setText(f"따라그리기 {len(self.changes)}프레임")
        return True


class SnapshotCmd(QUndoCommand):
    """인물 목록 전체 스냅샷 (병합/분리/분석 결과/새 인물 등 구조 변경)."""

    def __init__(self, win, before, after, text, skip_first=True):
        super().__init__(text)
        self.win, self.before, self.after = win, before, after
        self.skip = skip_first

    def _set(self, persons):
        self.win.pr.persons = copy.deepcopy(persons)
        for p in self.win.pr.persons:
            p.touch()
        self.win.pr.next_pid = max([p.id for p in self.win.pr.persons] + [self.win.pr.next_pid - 1]) + 1
        self.win.changed(structure=True)

    def redo(self):
        if self.skip:
            self.skip = False
            return
        self._set(self.after)

    def undo(self):
        self._set(self.before)


class FnCmd(QUndoCommand):
    def __init__(self, text, do, undo):
        super().__init__(text)
        self._do, self._undo = do, undo

    def redo(self):
        self._do()

    def undo(self):
        self._undo()


# ------------------------------------------------------------------ 메인 창
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"AI Video Mosaic Studio {__version__}")
        self.resize(1500, 950)
        self.pr: Project | None = None
        self.info = None
        self.reader: VideoReader | None = None
        self.cur = 0
        self.sel_pid = None
        self.follow_pid = None        # v0.3 따라그리기 중인 인물
        self.follow_caps: set = set() # 이번 따라그리기 세션이 만든 끝막이(None) 프레임
        self.follow_session = 0
        self.seg_dlg: ClearSegmentsDialog | None = None   # v0.4 추정 구간 해제 창
        self.seg_margin = load_margin()                    # v0.4 구간 앞·뒤 여유(프레임)
        self.dirty = False
        self.worker: Worker | None = None
        self.overall_arr = None
        self.secure: SecureMosaic | None = None
        self.opts = load_settings().get("export", {"codec": "libx264", "fast_trim": False})
        self.undo = QUndoStack(self)
        self.reg = ActionRegistry(self)
        self._build_ui()
        self._connect()
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._tick)
        self.autosave = QTimer(self)
        self.autosave.timeout.connect(self._autosave)
        self.autosave.start(90_000)
        self.update_actions()

    # ================================================================ UI
    def _build_ui(self):
        r = self.reg
        # ---- 메뉴 (같은 QAction 공유)
        mb = self.menuBar()
        m = mb.addMenu("파일(&F)")
        for aid in ("open", "save"):
            m.addAction(r[aid])
        m.addSeparator()
        m.addAction(r["export"])
        m.addAction(r["trim"])
        m.addSeparator()
        self.act_copy_orig = m.addAction("원본 사본 보관 (01_Original, 읽기 전용)")
        self.act_open_folder = m.addAction("작업 폴더 열기")
        self.act_clear_temp = m.addAction("임시·분석 데이터 삭제")
        m.addSeparator()
        m.addAction("종료", self.close)
        m = mb.addMenu("편집(&E)")
        for aid in ("undo", "redo", None, "tool_select", "tool_add", "delete", "delete_range", "clear_est", "clear_seg", "seg_dialog", "track", "follow",
                    "hold", "key", "unkey", None, "merge", "split", None, "mark_in", "mark_out", "clear_marks", "check"):
            m.addSeparator() if aid is None else m.addAction(r[aid])
        m = mb.addMenu("보기(&V)")
        for aid in ("preview", "boxes", "zoom_in", "zoom_out", "zoom_fit", "tl_zoom_in", "tl_zoom_out"):
            m.addAction(r[aid])
        m.addSeparator()
        self.act_icon_only = m.addAction("버튼: 아이콘만 표시(작은 화면)")
        self.act_icon_only.setCheckable(True)
        m = mb.addMenu("분석(&A)")
        for aid in ("analyze", "cancel", "verify"):
            m.addAction(r[aid])
        m.addSeparator()
        self.act_settings = m.addAction("분석·저장 설정...")
        m = mb.addMenu("도움말(&H)")
        m.addAction(r["help_keys"])
        self.act_keys_edit = m.addAction("단축키 변경...")
        self.act_about = m.addAction("프로그램 정보")

        # ---- 상단 도구 모음
        self.tb_top = QToolBar("상단 도구 모음")
        self.tb_top.setObjectName("tb_top")
        self.tb_top.setIconSize(QSize(22, 22))
        for aid in ("open", "analyze", "cancel", "save", "export", "verify", None, "undo", "redo", None, "help_keys"):
            self.tb_top.addSeparator() if aid is None else self.tb_top.addAction(r[aid])
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.setTextVisible(True)
        self.progress.hide()
        self.progress_lbl = QLabel("")
        sp = QWidget()
        sp.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.tb_top.addWidget(sp)
        self.tb_top.addWidget(self.progress_lbl)
        self.tb_top.addWidget(self.progress)
        self.addToolBar(Qt.TopToolBarArea, self.tb_top)

        # ---- 왼쪽 편집 도구 모음 (세로, 토글 버튼)
        self.tb_edit = QToolBar("편집 도구 모음")
        self.tb_edit.setObjectName("tb_edit")
        self.tb_edit.setIconSize(QSize(20, 20))
        self.tb_edit.setOrientation(Qt.Vertical)
        for aid in ("tool_select", "tool_add", None, "shape_rect", "shape_ellipse", None, "delete", "delete_range",
                    "clear_est", "clear_seg", "seg_dialog", "track", "follow", "hold", "key", "unkey", None, "merge", "split", None,
                    "preview", "boxes", None,
                    "zoom_in", "zoom_out", "zoom_fit"):
            self.tb_edit.addSeparator() if aid is None else self.tb_edit.addAction(r[aid])
        self.addToolBar(Qt.LeftToolBarArea, self.tb_edit)
        g = QActionGroup(self)
        g.setExclusive(True)
        for aid in ("tool_select", "tool_add"):
            g.addAction(r[aid])
        r["tool_select"].setChecked(True)
        g2 = QActionGroup(self)
        g2.setExclusive(True)
        for aid in ("shape_rect", "shape_ellipse"):
            g2.addAction(r[aid])
        r["shape_rect"].setChecked(True)
        r["boxes"].setChecked(True)
        r["preview"].setChecked(True)

        # ---- 가운데: 영상 + 재생 바 + 자르기 바 + 타임라인
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(2, 2, 2, 2)
        cv.setSpacing(2)
        self.view = VideoView()
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(self.view, 1)

        self.tb_play = QToolBar("재생 바")
        self.tb_play.setIconSize(QSize(22, 22))
        for aid in ("first", "prev10", "prev1", "play", "next1", "next10", "last", None, "prev_review", "next_review", None):
            self.tb_play.addSeparator() if aid is None else self.tb_play.addAction(r[aid])
        tv.addWidget(self.tb_play)

        self.tb_trim = QToolBar("자르기 바")
        self.tb_trim.setIconSize(QSize(20, 20))
        for aid in ("mark_in", "mark_out", "clear_marks", "trim"):
            self.tb_trim.addAction(r[aid])
        self.trim_lbl = QLabel("  자르기 구간: 지정 안 됨")
        self.tb_trim.addWidget(self.trim_lbl)
        sp2 = QWidget()
        sp2.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.tb_trim.addWidget(sp2)
        self.tb_trim.addWidget(QLabel(" 프레임 "))
        self.spin = QSpinBox()
        self.spin.setRange(0, 0)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(90)
        self.tb_trim.addWidget(self.spin)
        self.tb_trim.addAction(r["goto"])
        self.time_lbl = QLabel(" 00:00:00.000 / 00:00:00.000 ")
        self.time_lbl.setStyleSheet("font-family: Consolas; font-size: 12px; font-weight: bold")
        tv.addWidget(self.tb_trim)

        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        self.tb_tl = QToolBar("타임라인")
        self.tb_tl.setIconSize(QSize(18, 18))
        self.tb_tl.addWidget(self.time_lbl)
        self.tb_tl.addWidget(QLabel("  모자이크 타임라인  "))
        for aid in ("check", "tl_zoom_in", "tl_zoom_out"):
            self.tb_tl.addAction(r[aid])
        legend = QLabel('  <span style="color:#2e9d4c">■</span> 처리 완료  <span style="color:#f08c00">■</span> 가림·추적 확인'
                        '  <span style="color:#8e44ad">■</span> 얼굴 없는 추정(1초+)'
                        '  <span style="color:#d62828">■</span> 검토 필요  <span style="color:#9e9e9e">■</span> 제외'
                        '  ▯ 키프레임  ▨ 확인함')
        bv.addWidget(self.tb_tl)
        self.timeline = Timeline()
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.timeline)
        sc.setMinimumHeight(110)
        bv.addWidget(sc, 1)
        legend.setText(legend.text() + "   |   타임라인: 클릭=이동, 휠=확대/축소, Shift+휠=좌우 이동, 이름 클릭=인물 선택")
        legend.setStyleSheet("color:#444")
        bv.addWidget(legend)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(bottom)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        cv.addWidget(split)
        self.setCentralWidget(center)

        # ---- 오른쪽 인물 패널
        self.panel = PersonPanel(r)
        dock = QDockWidget("인물 목록 · 모자이크 설정", self)
        dock.setObjectName("dock_persons")
        dock.setWidget(self.panel)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

        for tb in (self.tb_top, self.tb_edit, self.tb_play, self.tb_trim, self.tb_tl):
            tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            tb.setFocusPolicy(Qt.NoFocus)
            for a in tb.actions():
                w = tb.widgetForAction(a)
                if isinstance(w, QToolButton):
                    w.setFocusPolicy(Qt.NoFocus)
                    w.setMinimumHeight(30)
                    if a.objectName() in ("prev1", "next1", "prev10", "next10"):
                        w.setAutoRepeat(True)          # 길게 누르면 계속 이동
                        w.setAutoRepeatInterval(90)
        self.src_lbl = QLabel("")
        self.statusBar().addPermanentWidget(self.src_lbl)
        self.statusBar().showMessage("준비 — 📂 열기(Ctrl+O)로 동영상을 여세요")

    def _connect(self):
        r = self.reg
        h = {
            "open": self.open_video, "analyze": self.run_analysis, "cancel": self.cancel_work, "save": self.save,
            "export": self.export, "verify": self.run_verify, "undo": self.undo.undo, "redo": self.undo.redo,
            "help_keys": lambda: ShortcutHelp(self.reg, self).exec(),
            "tool_select": lambda: self._set_mode("select"), "tool_add": lambda: self._set_mode("add"),
            "shape_rect": lambda: self._set_shape("rect"), "shape_ellipse": lambda: self._set_shape("ellipse"),
            "delete": self.delete_box, "delete_range": self.delete_range, "clear_est": self.clear_estimates, "track": self.track_from_here,
            "clear_seg": self.clear_segment_here, "seg_dialog": self.open_seg_dialog,
            "follow": self._toggle_follow, "hold": self.hold_range,
            "key": self.add_key, "unkey": self.remove_key, "merge": self.merge, "split": self.split,
            "preview": lambda: self.show_frame(), "boxes": self._toggle_boxes,
            "zoom_in": lambda: self.view.set_zoom(self.view.zoom * 1.25),
            "zoom_out": lambda: self.view.set_zoom(self.view.zoom / 1.25), "zoom_fit": lambda: self.view.set_zoom(1.0),
            "first": lambda: self.seek(0), "last": lambda: self.seek(self.n - 1),
            "prev1": lambda: self.step(-1), "next1": lambda: self.step(1),
            "prev10": lambda: self.step(-10), "next10": lambda: self.step(10),
            "play": self.toggle_play, "prev_review": lambda: self.jump_review(-1), "next_review": lambda: self.jump_review(1),
            "goto": self.goto_dialog, "mark_in": lambda: self.set_mark("in"), "mark_out": lambda: self.set_mark("out"),
            "clear_marks": lambda: self.set_mark("clear"), "trim": self.do_trim, "check": self.check_review,
            "tl_zoom_in": lambda: self.timeline.zoom(1.5), "tl_zoom_out": lambda: self.timeline.zoom(1 / 1.5),
        }
        for aid, fn in h.items():
            r[aid].triggered.connect(lambda _=False, f=fn: f())
        self.undo.canUndoChanged.connect(lambda _: self._safe_update())
        self.undo.canRedoChanged.connect(lambda _: self._safe_update())
        self.view.box_selected.connect(self._on_view_select)
        self.view.box_edited.connect(self._on_box_edited)
        self.view.box_created.connect(self._on_box_created)
        self.view.person_toggle.connect(lambda pid: self.set_mosaic(pid, None))
        self.view.context_requested.connect(self._context_menu)
        self.timeline.seek.connect(self.seek)
        self.timeline.person_clicked.connect(self._select_person)
        self.panel.selection_changed.connect(self._select_person)
        self.panel.mosaic_toggled.connect(self.set_mosaic)
        self.panel.renamed.connect(self._rename)
        self.panel.bulk.connect(self._bulk)
        self.panel.style_changed.connect(self._style)
        self.spin.valueChanged.connect(self._spin_changed)
        self.act_settings.triggered.connect(self.settings_dialog)
        self.act_keys_edit.triggered.connect(lambda: ShortcutEditor(self.reg, self).exec())
        self.act_about.triggered.connect(self.about)
        self.act_icon_only.toggled.connect(self._icon_only)
        self.act_copy_orig.triggered.connect(self.copy_original)
        self.act_open_folder.triggered.connect(lambda: self.pr and QDesktopServices.openUrl(QUrl.fromLocalFile(self.pr.folder)))
        self.act_clear_temp.triggered.connect(self.clear_temp)

    # ================================================================ 상태
    @property
    def n(self) -> int:
        return self.info.frame_count if self.info else 0

    @property
    def busy(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _safe_update(self):
        try:
            self.update_actions()
        except RuntimeError:      # 종료 중 객체 해제
            pass

    def update_actions(self):
        r = self.reg
        has = self.info is not None
        busy = self.busy
        sel = self.sel_pid is not None and self.pr is not None and self.pr.person(self.sel_pid) is not None
        has_box = sel and bool(person_boxes(self.pr.person(self.sel_pid), self.cur)) if has else False
        editable = has and not busy
        for aid in ("save", "export", "verify", "analyze", "mark_in", "mark_out", "clear_marks", "trim", "check",
                    "first", "last", "prev1", "next1", "prev10", "next10", "play", "prev_review", "next_review", "goto",
                    "tool_select", "tool_add", "shape_rect", "shape_ellipse", "preview", "boxes", "zoom_in", "zoom_out",
                    "zoom_fit", "tl_zoom_in", "tl_zoom_out"):
            r[aid].setEnabled(has)
        for aid in ("save", "export", "verify", "analyze", "trim"):
            r[aid].setEnabled(editable)
        r["open"].setEnabled(not busy)
        r["cancel"].setEnabled(busy)
        r["delete"].setEnabled(editable and has_box)
        r["key"].setEnabled(editable and has_box)
        r["track"].setEnabled(editable and has_box)
        r["follow"].setEnabled(editable and (has_box or self.follow_pid is not None))
        r["hold"].setEnabled(editable and has_box and self.pr.trim_in is not None and self.pr.trim_out is not None)
        r["unkey"].setEnabled(editable and sel and self.cur in self.pr.person(self.sel_pid).manual if sel else False)
        r["delete_range"].setEnabled(editable and sel)
        r["clear_est"].setEnabled(editable and sel)
        r["clear_seg"].setEnabled(editable and self.pr is not None)
        r["seg_dialog"].setEnabled(editable and self.pr is not None)
        r["split"].setEnabled(editable and sel)
        r["merge"].setEnabled(editable and len(self.panel.selected_pids()) >= 2)
        r["undo"].setEnabled(editable and self.undo.canUndo())
        r["redo"].setEnabled(editable and self.undo.canRedo())
        r["trim"].setEnabled(editable and self.pr is not None and self.pr.trim_in is not None and self.pr.trim_out is not None)

    def changed(self, structure: bool = False):
        self.dirty = True
        if structure:
            self.refresh_persons()
        self.refresh_status()
        self.show_frame()

    def refresh_persons(self):
        if not self.pr:
            return
        txt = {}
        for p in self.pr.persons:
            lo, hi = p.span()
            if lo is not None:
                txt[p.id] = (f"{p.name()}\n등장: {lo}~{hi} 프레임 ({lo / self.info.fps:.1f}~{hi / self.info.fps:.1f}초)\n"
                             f"박스 {len(p.frames())}프레임, 수동 키프레임 {len(p.manual)}개"
                             + (f"\n분석 때 정리한 얼굴 없는 추정 박스 {p.pruned}개" if p.pruned else "")
                             + ("\n⚠ 근거 약함: 얼굴 감지가 적은 인물 — 실제 사람인지 확인하세요" if p.weak else ""))
        self.panel.set_persons(self.pr.persons, txt, self.sel_pid)

    def refresh_status(self):
        if not self.pr:
            return
        st = status_arrays(self.pr, self.n, self.info.fps)
        self.overall_arr = overall(st, self.pr, self.n)
        rows = [(None, "전체(대상)", self.overall_arr, [], True)]
        for p in self.pr.persons:
            rows.append((p.id, ("☑ " if p.selected else "☐ ") + p.name(), st[p.id], p.manual_keys(), p.selected))
        self.timeline.sel_pid = self.sel_pid
        self.timeline.set_data(self.n, rows, self.pr.checked, [i[0] for i in self.pr.issues],
                               self.pr.trim_in, self.pr.trim_out, self.info.fps)
        self._trim_label()

    # ================================================================ 열기/저장
    def open_video(self, path: str | None = None):
        if self.busy or not self._confirm_discard():
            return
        if not path:
            filt = "동영상 (" + " ".join("*" + e for e in VIDEO_EXTS) + ");;모든 파일 (*.*)"
            path, _ = QFileDialog.getOpenFileName(self, "동영상 열기", load_settings().get("last_dir", ""), filt)
            if not path:
                return
        try:
            info = probe(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "열 수 없음", f"동영상을 열 수 없습니다.\n{e}")
            return
        if self.seg_dlg is not None:
            self.seg_dlg.close()
        d = load_settings()
        d["last_dir"] = os.path.dirname(path)
        save_settings(d)
        folder = project_folder_for(path)
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            folder = os.path.join(os.path.expanduser("~"), "Documents", "Video_Mosaic_Project",
                                  os.path.splitext(os.path.basename(path))[0])
            os.makedirs(folder, exist_ok=True)
        pr = Project(video_path=os.path.abspath(path), folder=folder)
        pf, af = pr.project_file, pr.autosave_file
        try:
            if os.path.exists(af) and (not os.path.exists(pf) or os.path.getmtime(af) > os.path.getmtime(pf)):
                if QMessageBox.question(self, "작업 복구", "저장되지 않은 자동 저장 작업이 있습니다. 복구할까요?") == QMessageBox.Yes:
                    pr = Project.load(af, folder)
                elif os.path.exists(pf):
                    pr = Project.load(pf, folder)
            elif os.path.exists(pf):
                if QMessageBox.question(self, "이전 작업", "이 영상의 이전 작업(project.json)을 불러올까요?") == QMessageBox.Yes:
                    pr = Project.load(pf, folder)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "불러오기 실패", f"프로젝트 파일을 읽지 못해 새로 시작합니다.\n{e}")
            pr = Project(video_path=os.path.abspath(path), folder=folder)
        pr.video_path = os.path.abspath(path)
        if self.reader:
            self.reader.close()
        self.pr, self.info = pr, info
        self.reader = VideoReader(info)
        self.secure = SecureMosaic(pr, info.fps, self.reader.get)   # v0.5 미리보기용 (무늬는 내보낼 때마다 새로)
        self.undo.clear()
        self._stop_follow()
        self.dirty = False
        self.cur = 0
        self.sel_pid = None
        self.spin.blockSignals(True)
        self.spin.setRange(0, info.frame_count - 1)
        self.spin.blockSignals(False)
        self.panel.set_style(pr.style)
        self.reg["shape_ellipse" if pr.style.shape == "ellipse" else "shape_rect"].setChecked(True)
        self.refresh_persons()
        self.refresh_status()
        self.view.set_zoom(1.0)
        self.show_frame(0)
        self.setWindowTitle(f"AI Video Mosaic Studio — {os.path.basename(path)}")
        self.statusBar().showMessage(
            f"{os.path.basename(path)} | {info.width}x{info.height} | {info.fps:.3f} fps | {info.frame_count} 프레임 | "
            f"{info.duration:.2f}초 | 코덱 {info.codec} | 음성 {'있음' if info.has_audio else '없음'} | 작업 폴더: {folder}")
        if not pr.sha256:
            threading.Thread(target=self._hash_bg, args=(pr,), daemon=True).start()
        self.update_actions()
        self.view.setFocus()

    def _hash_bg(self, pr):
        try:
            pr.sha256 = sha256_file(pr.video_path)
        except OSError:
            pass

    def _confirm_discard(self) -> bool:
        if not self.dirty or not self.pr:
            return True
        r = QMessageBox.question(self, "저장", "변경 내용을 저장할까요?",
                                 QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Yes:
            self.save()
        return True

    def save(self):
        if not self.pr:
            return
        self.pr.save()
        try:
            os.remove(self.pr.autosave_file)
        except OSError:
            pass
        self.dirty = False
        self.statusBar().showMessage(f"저장됨: {self.pr.project_file}", 5000)

    def _autosave(self):
        if self.pr and self.dirty and not self.busy:
            try:
                self.pr.save(self.pr.autosave_file)
            except OSError:
                pass

    def closeEvent(self, e):
        if self.busy:
            if QMessageBox.question(self, "작업 중", "진행 중인 작업을 중단하고 종료할까요?") != QMessageBox.Yes:
                e.ignore()
                return
            self.worker.cancel()
            self.worker.wait(5000)
        if not self._confirm_discard():
            e.ignore()
            return
        d = load_settings()
        d["export"] = self.opts
        save_settings(d)
        e.accept()

    # ================================================================ 표시/이동
    def show_frame(self, n: int | None = None):
        if not self.info:
            return
        n = self.cur if n is None else max(0, min(self.n - 1, n))
        self.cur = n
        try:
            img = self.reader.get(n)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"프레임 {n} 읽기 실패: {e}")
            return
        boxes = []
        for p in self.pr.persons:
            for b in person_boxes(p, n):
                boxes.append({"pid": p.id, "rect": list(b[:4]), "src": b[4], "selected": p.selected, "name": p.name()})
        disp = img
        if self.reg["preview"].isChecked():
            disp = render_frame(self.pr, img, n, self.secure)
        self.view.sel_pid = self.sel_pid
        self.view.follow_pid = self.follow_pid
        self.view.set_frame(disp, boxes)
        self.spin.blockSignals(True)
        self.spin.setValue(n)
        self.spin.blockSignals(False)
        t, T = self.info.time_of(n), self.info.duration
        self.time_lbl.setText(f" {_fmt(t)} / {_fmt(T)}   ({n} / {self.n - 1} F) ")
        self.timeline.set_cur(n)
        src = ""
        if self.sel_pid is not None:
            p = self.pr.person(self.sel_pid)
            bs = person_boxes(p, n) if p else []
            src = f"선택: {p.name()} — " + (", ".join(SRC_NAME.get(b[4], b[4]) for b in bs) if bs else "이 프레임에 박스 없음") if p else ""
        if self.follow_pid is not None:
            src = "🖐 따라그리기 켜짐 — " + src
        self.src_lbl.setText(src + "  ")
        self.update_actions()

    def seek(self, n: int):
        if self.play_timer.isActive() and abs(n - self.cur) > 1:
            pass
        self.show_frame(n)

    def step(self, d: int):
        if self.play_timer.isActive():
            self.toggle_play()
        if self.follow_pid is not None and self.pr and not self.busy:
            self._follow_step(d)
            return
        self.show_frame(self.cur + d)

    def _spin_changed(self, v):
        self.show_frame(v)
        self.view.setFocus()

    def toggle_play(self):
        if not self.info:
            return
        a = self.reg["play"]
        if self.play_timer.isActive():
            self.play_timer.stop()
            a.setIconText(a.iconText().replace("정지", "재생"))
        else:
            if self.cur >= self.n - 1:
                self.cur = 0
            self.play_timer.start(max(5, int(1000 / max(1.0, self.info.fps))))
            a.setIconText(a.iconText().replace("재생", "정지"))

    def _tick(self):
        if self.cur >= self.n - 1:
            self.toggle_play()
            return
        self.show_frame(self.cur + 1)

    def goto_dialog(self):
        if not self.info:
            return
        s, ok = QInputDialog.getText(self, "이동", "프레임 번호 또는 시간 (예: 1234  또는  00:01:23.5  또는  83.5s)")
        if not ok or not s.strip():
            return
        s = s.strip()
        try:
            if re.fullmatch(r"\d+", s):
                self.seek(int(s))
            else:
                sec = 0.0
                s2 = s.rstrip("sS초")
                for part in s2.split(":"):
                    sec = sec * 60 + float(part)
                self.seek(self.info.frame_at_time(sec))
        except ValueError:
            QMessageBox.warning(self, "이동", "형식을 확인하세요.")
        self.view.setFocus()

    def jump_review(self, d: int):
        if self.overall_arr is None:
            return
        o = self.overall_arr
        bad = ((o == ORANGE) | (o == STALE) | (o == RED)).astype(bool)
        for a, b in self.pr.checked:
            bad[a:b + 1] = False
        f = self.cur
        if d > 0:
            while f < self.n and bad[f]:
                f += 1
            idx = np.nonzero(bad[f:])[0]
            if len(idx):
                self.seek(f + int(idx[0]))
            else:
                self.statusBar().showMessage("다음 검토 필요 구간이 없습니다.", 4000)
        else:
            while f >= 0 and bad[f]:
                f -= 1
            idx = np.nonzero(bad[:max(0, f + 1)])[0]
            if len(idx):
                e = int(idx[-1])
                while e > 0 and bad[e - 1]:
                    e -= 1
                self.seek(e)
            else:
                self.statusBar().showMessage("이전 검토 필요 구간이 없습니다.", 4000)

    def check_review(self):
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QAbstractSpinBox)):
            self.view.setFocus()
            return
        if self.overall_arr is None:
            return
        o = self.overall_arr
        f = self.cur
        if o[f] not in (ORANGE, STALE, RED):
            self.statusBar().showMessage("현재 프레임은 검토 필요(주황/보라/빨강) 구간이 아닙니다.", 4000)
            return
        a = b = f
        while a > 0 and o[a - 1] in (ORANGE, STALE, RED):
            a -= 1
        while b < self.n - 1 and o[b + 1] in (ORANGE, STALE, RED):
            b += 1
        rng = [a, b]

        def do():
            self.pr.checked.append(rng)
            self.changed()

        def und():
            if rng in self.pr.checked:
                self.pr.checked.remove(rng)
            self.changed()
        self.undo.push(FnCmd(f"검토 완료 {a}~{b}", do, und))
        self.statusBar().showMessage(f"검토 완료 표시: {a}~{b} 프레임", 4000)

    # ================================================================ 선택/편집
    def _set_mode(self, m):
        self.view.mode = m
        self.view.update()

    def _set_shape(self, s):
        if self.pr and self.pr.style.shape != s:
            self.pr.style.shape = s
            self.dirty = True
            self.show_frame()

    def _toggle_boxes(self):
        self.view.show_boxes = self.reg["boxes"].isChecked()
        self.view.update()

    def _icon_only(self, on):
        for tb in (self.tb_top, self.tb_edit, self.tb_play, self.tb_trim, self.tb_tl):
            tb.setToolButtonStyle(Qt.ToolButtonIconOnly if on else Qt.ToolButtonTextBesideIcon)

    def _on_view_select(self, pid):
        if pid != self.follow_pid:
            self._stop_follow()
        self.sel_pid = pid
        self.panel.select_pid(pid)
        self.timeline.sel_pid = pid
        self.timeline.update()
        if self.seg_dlg is not None and self.seg_dlg.target.currentData() == "sel":
            self.seg_dlg.refresh()
        self.show_frame()

    def _select_person(self, pid):
        if pid != self.follow_pid:
            self._stop_follow()
        self.sel_pid = pid
        self.panel.select_pid(pid)
        self.timeline.sel_pid = pid
        self.timeline.update()
        if self.seg_dlg is not None and self.seg_dlg.target.currentData() == "sel":
            self.seg_dlg.refresh()
        p = self.pr.person(pid) if (self.pr and pid is not None) else None
        if p and not person_boxes(p, self.cur):
            lo, _ = p.span()
            if lo is not None and QApplication.keyboardModifiers() & Qt.ShiftModifier:
                self.cur = lo
        self.show_frame()

    def _sel_box(self):
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if not p:
            return None, None
        r = self.view.selected_rect()
        if r is None:
            bs = person_boxes(p, self.cur)
            r = bs[0][:4] if bs else None
        return p, r

    def _old(self, p, f):
        return copy.deepcopy(p.manual[f]) if f in p.manual else REMOVE

    def _on_box_edited(self, pid, rect):
        p = self.pr.person(pid)
        if not p:
            return
        self.undo.push(ManualCmd(self, pid, {self.cur: (self._old(p, self.cur), rect)}, "박스 수정"))

    def _on_box_created(self, rect):
        if not self.pr:
            return
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if p is None:
            before = copy.deepcopy(self.pr.persons)
            p = self.pr.new_person(label="")
            p.label = f"수동 인물 {p.id:03d}"
            p.manual[self.cur] = rect
            p.touch()
            self.sel_pid = p.id
            self.undo.push(SnapshotCmd(self, before, copy.deepcopy(self.pr.persons), "모자이크 영역 추가"))
            self.changed(structure=True)
        else:
            self.undo.push(ManualCmd(self, p.id, {self.cur: (self._old(p, self.cur), rect)}, "모자이크 영역 추가"))
        self.statusBar().showMessage(f"{p.name()} 에 영역 추가 — 다른 프레임에도 추가하면 사이가 자동 보간됩니다. "
                                     f"T(추적)로 자동으로 따라가게 할 수 있습니다.", 6000)

    def delete_box(self):
        p, r = self._sel_box()
        if not p or r is None:
            return
        self.undo.push(ManualCmd(self, p.id, {self.cur: (self._old(p, self.cur), None)}, "영역 삭제"))

    def delete_range(self):
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if not p:
            return
        a, b = self.pr.trim_in, self.pr.trim_out
        if a is None or b is None:
            QMessageBox.information(self, "구간 삭제", "먼저 시작점(I)과 종료점(O)으로 구간을 지정하세요.")
            return
        ch = {f: (self._old(p, f), None) for f in range(min(a, b), max(a, b) + 1)
              if person_boxes(p, f) or f in p.manual}
        if ch:
            self.undo.push(ManualCmd(self, p.id, ch, f"구간 삭제 {a}~{b}"))

    def clear_estimates(self):
        """v0.2: 선택 인물의 시작~종료점 구간에서 실제 감지가 없는 추정 박스만 삭제(수동 '없음')."""
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if not p:
            return
        a, b = self.pr.trim_in, self.pr.trim_out
        if a is None or b is None:
            QMessageBox.information(self, "추정 박스 지우기", "먼저 시작점(I)과 종료점(O)으로 구간을 지정하세요.")
            return
        ch = {f: (self._old(p, f), None) for f in range(min(a, b), max(a, b) + 1)
              if f not in p.manual and p.auto.get(f) and all(x[4] in EST_SRC for x in p.auto[f])}
        if ch:
            self.undo.push(ManualCmd(self, p.id, ch, f"추정 박스 지우기 {a}~{b}"))
        self.statusBar().showMessage(f"{p.name()}: 추정 박스 {len(ch)}프레임 삭제 (감지 박스는 유지)", 5000)

    # ---------------------------------------------------------------- v0.4 추정 구간 해제
    def clear_segment_frames(self, by_pid: dict, text: str):
        """{pid: 프레임들} 을 수동 '없음'으로 — 여러 인물이어도 실행 취소 한 번."""
        items = [(pid, sorted(fs)) for pid, fs in by_pid.items() if fs and self.pr.person(pid)]
        if not items:
            return
        self.undo.beginMacro(text)
        for pid, fs in items:
            p = self.pr.person(pid)
            self.undo.push(ManualCmd(self, pid, {f: (self._old(p, f), None) for f in fs}, text))
        self.undo.endMacro()

    def clear_segment_here(self):
        """U: 현재 프레임이 든 주황/보라 추정 구간을 앞·뒤 여유만 남기고 해제."""
        if not self.pr:
            return
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if p is None:     # 선택이 없으면 현재 프레임에 추정 박스가 있는 인물이 하나일 때 그 인물
            cand = [q for q in self.pr.persons if q.selected and self.cur in est_frames(q, self.n, self.info.fps)]
            if len(cand) != 1:
                self.statusBar().showMessage("먼저 인물을 선택하세요 (타임라인 이름 또는 영상 박스 클릭).", 5000)
                return
            p = cand[0]
        ef = est_frames(p, self.n, self.info.fps)
        if self.cur not in ef:
            self.statusBar().showMessage(f"{p.name()}: 현재 프레임은 해제할 수 있는 주황/보라 추정 구간이 아닙니다 "
                                         "(감지·수동 프레임은 제외).", 5000)
            return
        a = b = self.cur
        while a - 1 in ef:
            a -= 1
        while b + 1 in ef:
            b += 1
        head, tail = self.seg_margin
        fs = clear_frames(p, a, b, head, tail, self.n, self.info.fps, ef=ef)
        if not fs:
            self.statusBar().showMessage(f"{p.name()}: 구간 {a}~{b}({b - a + 1}프레임)가 여유(앞 {head}·뒤 {tail})보다 "
                                         "짧아 해제하지 않았습니다.", 6000)
            return
        self.clear_segment_frames({p.id: fs}, f"구간 해제 {fs[0]}~{fs[-1]}")
        self.statusBar().showMessage(f"{p.name()}: 구간 {a}~{b} 중 {fs[0]}~{fs[-1]} ({len(fs)}프레임) 모자이크 해제 "
                                     f"(앞 {head}·뒤 {tail}프레임 유지, Ctrl+Z 로 되돌림)", 8000)

    def open_seg_dialog(self):
        if not self.pr:
            return
        if self.seg_dlg is None:
            self.seg_dlg = ClearSegmentsDialog(self)
            if self.sel_pid is None:
                self.seg_dlg.target.setCurrentIndex(1)
        else:
            self.seg_dlg.refresh()
        self.seg_dlg.show()
        self.seg_dlg.raise_()
        self.seg_dlg.activateWindow()

    def add_key(self):
        p, r = self._sel_box()
        if not p or r is None:
            return
        self.undo.push(ManualCmd(self, p.id, {self.cur: (self._old(p, self.cur), list(r))}, "키프레임 고정"))

    def remove_key(self):
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if not p or self.cur not in p.manual:
            return
        self.undo.push(ManualCmd(self, p.id, {self.cur: (self._old(p, self.cur), REMOVE)}, "자동값 복원"))

    def set_mosaic(self, pid, on):
        p = self.pr.person(pid) if self.pr else None
        if not p:
            return
        new = (not p.selected) if on is None else bool(on)
        if new == p.selected:
            return
        old = p.selected

        def setv(v):
            q = self.pr.person(pid)
            if q:
                q.selected = v
            self.changed(structure=True)
        self.undo.push(FnCmd("모자이크 대상 변경", lambda: setv(new), lambda: setv(old)))

    def _rename(self, pid, text):
        p = self.pr.person(pid)
        if p and text and text != p.name():
            p.label = text
            self.dirty = True
            self.refresh_status()

    def _bulk(self, kind):
        if not self.pr:
            return
        before = copy.deepcopy(self.pr.persons)
        for p in self.pr.persons:
            p.selected = True if kind == "all" else False if kind == "none" else not p.selected
        self.undo.push(SnapshotCmd(self, before, copy.deepcopy(self.pr.persons), "모자이크 대상 일괄 변경"))
        self.changed(structure=True)

    def _style(self, d):
        if not self.pr:
            return
        for k, v in d.items():
            setattr(self.pr.style, k, v)
        self.dirty = True
        self.show_frame()

    def merge(self):
        pids = self.panel.selected_pids()
        if len(pids) < 2:
            QMessageBox.information(self, "병합", "인물 목록에서 Ctrl+클릭으로 2명 이상 선택하세요.")
            return
        before = copy.deepcopy(self.pr.persons)
        tgt = self.pr.person(pids[0])
        for pid in pids[1:]:
            o = self.pr.person(pid)
            for f, bs in o.auto.items():
                tgt.auto.setdefault(f, []).extend(copy.deepcopy(bs))
            for f, b in o.manual.items():
                tgt.manual.setdefault(f, b)
            tgt.selected = tgt.selected or o.selected
            if not tgt.thumb:
                tgt.thumb = o.thumb
            self.pr.persons.remove(o)
        tgt.misc = False
        tgt.touch()
        self.sel_pid = tgt.id
        self.undo.push(SnapshotCmd(self, before, copy.deepcopy(self.pr.persons), f"인물 병합 → {tgt.name()}"))
        self.changed(structure=True)

    def split(self):
        p = self.pr.person(self.sel_pid) if self.sel_pid is not None else None
        if not p:
            return
        f0 = self.cur
        if not any(f >= f0 for f in p.frames()) or not any(f < f0 for f in p.frames()):
            QMessageBox.information(self, "분리", "현재 프레임 앞뒤에 모두 박스가 있어야 분리할 수 있습니다.")
            return
        before = copy.deepcopy(self.pr.persons)
        q = self.pr.new_person(selected=p.selected)
        q.auto = {f: b for f, b in p.auto.items() if f >= f0}
        q.manual = {f: b for f, b in p.manual.items() if f >= f0}
        q.thumb = p.thumb
        p.auto = {f: b for f, b in p.auto.items() if f < f0}
        p.manual = {f: b for f, b in p.manual.items() if f < f0}
        p.touch(); q.touch()
        self.undo.push(SnapshotCmd(self, before, copy.deepcopy(self.pr.persons), f"인물 분리 @ {f0}"))
        self.changed(structure=True)

    def _context_menu(self, gpos, pid):
        m = QMenu(self)
        if pid is not None:
            p = self.pr.person(pid)
            m.addAction(f"{p.name()}: 모자이크 {'해제' if p.selected else '적용'}", lambda: self.set_mosaic(pid, None))
            m.addSeparator()
            for aid in ("delete", "delete_range", "clear_est", "clear_seg", "key", "unkey", "track", "follow", "hold", "split"):
                m.addAction(self.reg[aid])
        else:
            m.addAction(self.reg["tool_add"])
        m.addSeparator()
        for aid in ("preview", "boxes", "zoom_fit"):
            m.addAction(self.reg[aid])
        m.exec(gpos)

    def set_mark(self, kind):
        if not self.pr:
            return
        old = (self.pr.trim_in, self.pr.trim_out)
        new = (self.cur, old[1]) if kind == "in" else (old[0], self.cur) if kind == "out" else (None, None)

        def setv(v):
            self.pr.trim_in, self.pr.trim_out = v
            self.changed()
        self.undo.push(FnCmd("자르기 구간", lambda: setv(new), lambda: setv(old)))

    def _trim_label(self):
        a, b = self.pr.trim_in, self.pr.trim_out
        if a is None and b is None:
            self.trim_lbl.setText("  자르기 구간: 지정 안 됨")
        else:
            fa = "?" if a is None else f"{a} ({_fmt(self.info.time_of(a))})"
            fb = "?" if b is None else f"{b} ({_fmt(self.info.time_of(b))})"
            self.trim_lbl.setText(f"  자르기 구간: {fa} ~ {fb}")

    # ================================================================ 장시간 작업
    def _start(self, fn, name, on_done):
        if self.busy:
            return
        self._stop_follow()
        if self.play_timer.isActive():
            self.toggle_play()
        w = Worker(fn, name, self)
        w.progress.connect(self._on_progress)
        w.done.connect(lambda r: (self._finish(), on_done(r)))
        w.failed.connect(lambda msg: (self._finish(), QMessageBox.critical(self, f"{name} 오류", msg)))
        w.cancelled_sig.connect(lambda: (self._finish(), self.statusBar().showMessage(f"{name} 중단됨", 6000)))
        self.worker = w
        self.progress.setValue(0)
        self.progress.show()
        self.progress_lbl.setText(name)
        w.start()
        self.update_actions()

    def _on_progress(self, p, msg):
        self.progress.setValue(int(p * 100))
        self.progress_lbl.setText(msg + "  ")

    def _finish(self):
        self.progress.hide()
        self.progress_lbl.setText("")
        self.worker = None
        self.update_actions()

    def cancel_work(self):
        if self.busy:
            self.worker.cancel()
            self.progress_lbl.setText("중단 중...")
        elif self.view.mode == "add":
            self.reg["tool_select"].trigger()

    def run_analysis(self):
        if not self.info:
            return
        if self.pr.analyzed and QMessageBox.question(
                self, "AI 분석", "다시 분석할까요? (수동 수정·선택·이름은 가능한 한 유지됩니다)") != QMessageBox.Yes:
            return
        info, s = self.info, copy.deepcopy(self.pr.settings)
        cache = os.path.join(self.pr.sub("04_Project"), "cache")
        thumbs = os.path.join(self.pr.sub("04_Project"), "thumbs")

        def fn(progress, cancelled):
            return A.analyze(info, s, cache_dir=cache, thumbs_dir=thumbs, progress=progress, cancelled=cancelled)

        def done(persons):
            before = copy.deepcopy(self.pr.persons)
            A.merge_reanalysis(self.pr, persons)
            for p in self.pr.persons:
                p.touch()
            self.undo.push(SnapshotCmd(self, before, copy.deepcopy(self.pr.persons), "AI 분석 결과"))
            self.changed(structure=True)
            self.save()
            n_sel = sum(p.selected for p in self.pr.persons)
            QMessageBox.information(self, "AI 분석 완료",
                                    f"인물 {len(self.pr.persons)}명을 찾았습니다 (모자이크 대상 {n_sel}명).\n\n"
                                    "• 기본값은 '모든 인물 모자이크'입니다. 제외할 사람의 체크를 해제하세요.\n"
                                    "• 타임라인의 주황/보라/빨강 구간을 ⚠ 다음검토(Ctrl+→)로 확인하세요.\n"
                                    "• 내보내기 전에 🔎 누락 검사(F6)를 권장합니다.")
        self._start(fn, "AI 분석", done)

    def run_verify(self):
        if not self.info:
            return
        pr, info = self.pr, self.info

        def fn(progress, cancelled):
            return verify(pr, info, 1, progress, cancelled)

        def done(issues):
            old = self.pr.issues

            def setv(v):
                self.pr.issues = v
                self.changed()
            self.undo.push(FnCmd("누락 검사", lambda: setv(issues), lambda: setv(old)))
            if issues:
                frames = sorted({i[0] for i in issues})
                QMessageBox.warning(self, "누락 검사", f"모자이크 밖에서 얼굴로 보이는 영역 {len(issues)}건 "
                                    f"({len(frames)}프레임)을 찾았습니다.\n첫 프레임({frames[0]})으로 이동합니다. "
                                    "M(추가)으로 영역을 그리거나 인물을 선택해 수정하세요.")
                self.seek(frames[0])
            else:
                QMessageBox.information(self, "누락 검사", "모자이크 밖에서 발견된 얼굴이 없습니다.\n(최종 육안 검토를 권장합니다)")
        self._start(fn, "누락 검사", done)

    def export(self):
        if not self.info:
            return
        if not any(p.selected and p.frames() for p in self.pr.persons):
            if QMessageBox.question(self, "내보내기", "모자이크 대상이 없습니다. 그래도 내보낼까요?") != QMessageBox.Yes:
                return
        o = self.overall_arr
        if o is not None:
            bad = ((o == ORANGE) | (o == STALE) | (o == RED))
            for a, b in self.pr.checked:
                bad[a:b + 1] = False
            nb = int(bad.sum())
            if nb or self.pr.issues:
                if QMessageBox.question(self, "내보내기 확인",
                                        f"검토하지 않은 주황/보라/빨강 프레임 {nb}개, 누락 검사 경고 {len(self.pr.issues)}건이 있습니다.\n"
                                        "그래도 내보낼까요?") != QMessageBox.Yes:
                    return
        pr, info, codec = self.pr, self.info, self.opts.get("codec", "libx264")
        out = self._ask_save_path("export", "모자이크 영상 저장 위치", default_export_path(pr, info), ".mp4",
                                  lambda folder: default_export_path(pr, info, folder))
        if out is False:
            return
        self.save()

        def fn(progress, cancelled):
            return export_mosaic(pr, info, progress, cancelled, codec=codec, out_path=out)

        def done(path):
            self.save()
            r = QMessageBox.information(self, "내보내기 완료", f"모자이크 영상을 저장했습니다.\n{path}\n\n원본은 변경되지 않았습니다."
                                        "\n(보고서: *_report.json)\n\n폴더를 열까요?", QMessageBox.Yes | QMessageBox.No)
            if r == QMessageBox.Yes:
                QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))
        self._start(fn, "모자이크 영상 저장", done)

    def _save_dialog(self, title: str, suggested: str, filt: str) -> str:
        """저장 대화상자 (테스트에서 바꿔 끼울 수 있게 분리). 덮어쓰기 확인은 직접 함(기본 버튼 '아니요')."""
        path, _ = QFileDialog.getSaveFileName(self, title, suggested, filt,
                                              options=QFileDialog.DontConfirmOverwrite)
        return path

    def _ask_save_path(self, kind: str, title: str, default: str, ext: str, suggest_in):
        """v0.4.1: 저장 위치 묻기. 반환: 경로 / None(묻기 꺼짐 → 기본 폴더) / False(취소).
        - 처음 제안 = 지난번에 고른 폴더(없으면 기본 폴더)의 번호 붙은 이름
        - 원본 영상 경로는 거부, 같은 이름 파일은 덮어쓸지 확인(기본 '아니요')"""
        if not self.opts.get("ask_path", True):
            return None
        key = f"{kind}_dir"
        default_dir = os.path.dirname(default)
        last = load_settings().get(key)
        suggested = suggest_in(last) if last and os.path.isdir(last) else default
        filt = f"동영상 (*{ext});;모든 파일 (*.*)"
        while True:
            path = self._save_dialog(title, suggested, filt)
            if not path:
                return False
            try:
                out = check_out_path(self.info, path, ext)
            except (ValueError, OSError) as e:
                QMessageBox.warning(self, title, f"이 위치에는 저장할 수 없습니다.\n{e}")
                suggested = path
                continue
            if os.path.exists(out) and QMessageBox.question(
                    self, title, f"같은 이름의 파일이 이미 있습니다.\n{out}\n\n덮어쓸까요? (기존 파일은 지워집니다)",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                suggested = out
                continue
            break
        d = load_settings()
        folder = os.path.dirname(out)
        if os.path.normcase(folder) == os.path.normcase(os.path.abspath(default_dir)):
            d.pop(key, None)             # 기본 폴더를 골랐으면 기억 안 함 (영상마다 자기 작업 폴더)
        else:
            d[key] = folder
        save_settings(d)
        return out

    def do_trim(self):
        a, b = self.pr.trim_in, self.pr.trim_out
        if a is None or b is None:
            QMessageBox.information(self, "자르기", "시작점(I)과 종료점(O)을 먼저 지정하세요.")
            return
        pr, info, fast = self.pr, self.info, self.opts.get("fast_trim", False)
        out = self._ask_save_path("trim", "잘라낸 영상 저장 위치", default_trim_path(pr, info, fast), trim_ext(info, fast),
                                  lambda folder: default_trim_path(pr, info, fast, folder))
        if out is False:
            return

        def fn(progress, cancelled):
            return trim(pr, info, a, b, fast, progress, cancelled, out_path=out)

        def done(path):
            r = QMessageBox.question(self, "자르기 완료", f"잘라낸 영상을 저장했습니다 (원본 유지).\n{path}\n\n"
                                     "잘라낸 영상을 열어 모자이크 작업을 할까요?")
            if r == QMessageBox.Yes:
                self.open_video(path)
        self._start(fn, "구간 자르기", done)

    def track_from_here(self):
        p, r = self._sel_box()
        if not p or r is None:
            return
        info, f0, pid = self.info, self.cur, p.id
        N = int(info.fps * 3)
        rect0 = list(r)

        def fn(progress, cancelled):
            rd = VideoReader(info, cache_size=N + 4)
            out = {}
            try:
                scale = min(1.0, 960 / max(info.width, info.height))
                fl = FlowBoxTracker()
                for k, d in enumerate((-1, 1)):
                    a, b = (max(0, f0 - N), f0) if d < 0 else (f0, min(info.frame_count - 1, f0 + N))
                    frames = rd.get_range(a, b)
                    order = list(range(len(frames)))
                    if d < 0:
                        order = order[::-1]
                    box = [v * scale for v in rect0]
                    g0 = to_gray(frames[order[0]], scale)
                    for i in order[1:]:
                        if cancelled():
                            return out
                        g1 = to_gray(frames[i], scale)
                        nb, conf = fl.step(g0, g1, box)
                        if nb is None or conf < 0.3:
                            break
                        box, g0 = nb, g1
                        out[a + i] = [v / scale for v in nb]
                    progress(0.5 * (k + 1), "수동 추적")
            finally:
                rd.close()
            return out

        def done(boxes):
            q = self.pr.person(pid)
            if not q or not boxes:
                self.statusBar().showMessage("추적할 수 없습니다 (특징점 부족).", 5000)
                return
            ch = {f: (self._old(q, f), b) for f, b in boxes.items()}
            ch[f0] = (self._old(q, f0), rect0)
            self.undo.push(ManualCmd(self, pid, ch, f"추적 {min(boxes)}~{max(boxes)}"))
            self.statusBar().showMessage(f"추적 완료: {min(ch)}~{max(ch)} 프레임 ({len(ch)}개 수동 키프레임)", 6000)
        self._start(fn, "선택 박스 추적", done)

    # ================================================================ v0.3 따라그리기 · 구간고정
    def _toggle_follow(self):
        if not self.reg["follow"].isChecked():
            self._stop_follow("따라그리기 끔")
            return
        p, r = self._sel_box() if self.pr else (None, None)
        if not p or r is None:
            self.reg["follow"].setChecked(False)
            self.statusBar().showMessage("따라그리기: 먼저 박스가 있는 인물(영역)을 선택하세요.", 5000)
            return
        self.follow_pid = p.id
        self.follow_caps = set()
        self.follow_session += 1
        self.statusBar().showMessage(f"🖐 따라그리기: {p.name()} — ←/→(Shift: 10프레임)로 넘기면 박스가 따라옵니다. "
                                     "대상이 움직이면 박스를 끌어 맞추세요. F 로 끕니다.", 8000)
        self.show_frame()

    def _stop_follow(self, msg: str | None = None):
        was = self.follow_pid is not None
        self.follow_pid = None
        self.follow_caps = set()
        if self.reg["follow"].isChecked():
            self.reg["follow"].setChecked(False)
        if was:
            self.view.follow_pid = None
            self.view.update()
            if msg:
                self.statusBar().showMessage(msg, 5000)

    def _follow_step(self, d: int):
        p = self.pr.person(self.follow_pid)
        if p is None:
            self._stop_follow()
            self.show_frame(self.cur + d)
            return
        r = self.view.selected_rect() if self.view.sel_pid == p.id else None
        if r is None:
            bs = person_boxes(p, self.cur)
            r = bs[0][:4] if bs else None
        target = max(0, min(self.n - 1, self.cur + d))
        if r is None or target == self.cur:
            self.show_frame(target)
            return
        ch, cap, stopped = follow_changes(p, r, self.cur, target, self.n, self.follow_caps)
        self.follow_caps -= set(ch)
        if cap is not None:
            self.follow_caps.add(cap)
        if ch:
            changes = {f: (self._old(p, f), v) for f, v in ch.items()}
            self.cur = target
            self.undo.push(FollowCmd(self, p.id, changes, self.follow_session))
        else:
            self.show_frame(target)
        if stopped:
            self._stop_follow("숨김으로 지정한 프레임이 있어 따라그리기를 멈췄습니다 (덮어쓰지 않음).")
            self.show_frame()

    def hold_range(self):
        p, r = self._sel_box()
        if not p or r is None:
            return
        a, b = self.pr.trim_in, self.pr.trim_out
        if a is None or b is None:
            QMessageBox.information(self, "구간 고정", "먼저 시작점(I)과 종료점(O)으로 구간을 지정하세요.")
            return
        a, b = min(a, b), max(a, b)
        ch = hold_changes(p, r, a, b, self.n)
        nkeys = sum(1 for f in p.manual if a <= f <= b)
        msg = (f"{p.name()}: 프레임 {a}~{b} ({b - a + 1}프레임, {(b - a + 1) / self.info.fps:.1f}초)에 "
               f"이 박스를 고정합니다.")
        if not (a <= self.cur <= b):
            msg += f"\n현재 프레임({self.cur})의 박스를 사용합니다."
        if nkeys:
            msg += f"\n구간 안의 기존 수동 키 {nkeys}개를 바꿉니다."
        default = QMessageBox.Yes
        if p.auto:
            nauto = sum(1 for f in range(a, b + 1) if f in p.auto)
            msg += (f"\n\n⚠ AI 가 찾은 인물입니다. 이 구간의 AI 결과({nauto}프레임)를 덮어씁니다."
                    "\n(놓친 대상을 가리려면 인물을 선택하지 않고 ➕ 추가로 새 영역을 그리는 것을 권장)")
            default = QMessageBox.No
        if QMessageBox.question(self, "구간 고정", msg, QMessageBox.Yes | QMessageBox.No, default) != QMessageBox.Yes:
            return
        self.undo.push(ManualCmd(self, p.id, {f: (self._old(p, f), v) for f, v in ch.items()}, f"구간 고정 {a}~{b}"))
        self.statusBar().showMessage(f"{p.name()}: {a}~{b} 구간 고정 완료 — 중간 프레임에서 박스를 끌면 그 부분만 고쳐집니다.", 6000)

    # ================================================================ 기타
    def settings_dialog(self):
        if not self.pr:
            QMessageBox.information(self, "설정", "먼저 동영상을 여세요.")
            return
        d = SettingsDialog(self.pr.settings, self.opts, self)
        if d.exec():
            d.apply(self.opts)
            self.dirty = True
            self.refresh_status()
            self.show_frame()
            ds = load_settings()
            ds["export"] = self.opts
            save_settings(ds)

    def copy_original(self):
        if not self.pr:
            return
        src = self.pr.video_path
        dst = os.path.join(self.pr.sub("01_Original"), os.path.basename(src))
        if os.path.exists(dst):
            QMessageBox.information(self, "원본 사본", f"이미 보관되어 있습니다.\n{dst}")
            return

        def fn(progress, cancelled):
            progress(0.1, "원본 사본 복사 중")
            shutil.copy2(src, dst)
            os.chmod(dst, stat.S_IREAD)
            return dst
        self._start(fn, "원본 사본 보관", lambda p: QMessageBox.information(self, "원본 사본", f"읽기 전용으로 보관했습니다.\n{p}"))

    def clear_temp(self):
        if not self.pr:
            return
        if QMessageBox.question(self, "임시 데이터 삭제", "썸네일·분석 캐시·임시 파일을 삭제할까요?\n(얼굴 이미지 정보가 PC에서 지워집니다)") != QMessageBox.Yes:
            return
        n = clear_temp(self.pr)
        self.refresh_persons()
        self.dirty = True
        QMessageBox.information(self, "임시 데이터 삭제", f"{n}개 파일을 삭제했습니다.")

    def about(self):
        QMessageBox.about(self, "프로그램 정보",
                          f"<b>AI Video Mosaic Studio {__version__}</b><br>모든 처리는 이 PC 안에서만 수행됩니다(인터넷 전송 없음).<br><br>"
                          "무료 구성 요소: PySide6(LGPL), OpenCV(Apache-2.0), PyAV(BSD), FFmpeg,<br>"
                          "YuNet 얼굴 감지(MIT), SFace 얼굴 특징(Apache-2.0), YOLOX 사람 감지(Apache-2.0),<br>"
                          "ByteTrack 방식 추적(직접 구현), onnxruntime-directml(MIT, 선택)")


def _fmt(t: float) -> str:
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    return f"{h:02d}:{m:02d}:{t % 60:06.3f}"
