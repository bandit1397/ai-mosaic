"""GUI: 버튼 클릭과 단축키가 같은 결과를 내는지, 편집·실행취소가 동작하는지."""
import os
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from tests import synth

VID = os.path.join(os.path.dirname(__file__), "data", "gui_test.mp4")


@pytest.fixture(scope="module")
def video():
    synth.make(VID, n=60)
    return VID


@pytest.fixture
def win(qtbot, video, monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    from app.ui.main_window import MainWindow
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.open_video(video)
    w.activateWindow()
    w.view.setFocus()
    return w


def click(win, tb, aid, qtbot):
    btn = tb.widgetForAction(win.reg[aid])
    qtbot.mouseClick(btn, Qt.LeftButton)


def test_buttons_equal_shortcuts(win, qtbot):
    assert win.cur == 0
    click(win, win.tb_play, "next10", qtbot)
    assert win.cur == 10
    qtbot.keyClick(win.view, Qt.Key_Right, Qt.ShiftModifier)
    assert win.cur == 20
    click(win, win.tb_play, "prev1", qtbot)
    assert win.cur == 19
    qtbot.keyClick(win.view, Qt.Key_Left)
    assert win.cur == 18
    qtbot.keyClick(win.view, Qt.Key_End)
    assert win.cur == win.n - 1
    click(win, win.tb_play, "first", qtbot)
    assert win.cur == 0


def test_every_action_has_button_and_shortcut(win):
    from app.ui.actions import ACTIONS
    bars = [win.tb_top, win.tb_edit, win.tb_play, win.tb_trim, win.tb_tl]
    on_bar = {a.objectName() for tb in bars for a in tb.actions()}
    for aid, *_ in ACTIONS:
        assert aid in on_bar, f"{aid} 버튼 없음"
        assert win.reg[aid].shortcut().toString(), f"{aid} 단축키 없음"
        assert "(" in win.reg[aid].iconText()     # 버튼에 단축키 표기


def test_manual_box_undo(win, qtbot):
    win.show_frame(5)
    win._on_box_created([100.0, 100.0, 80.0, 80.0])
    p = win.pr.person(win.sel_pid)
    assert p is not None and p.manual[5] == [100.0, 100.0, 80.0, 80.0]
    win.show_frame(15)
    win._on_box_created([200.0, 100.0, 80.0, 80.0])
    from app.core.mask import person_boxes
    b = person_boxes(p, 10)[0]
    assert abs(b[0] - 150) < 1e-6           # 키프레임 보간
    qtbot.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)
    assert 15 not in win.pr.person(p.id).manual
    click(win, win.tb_top, "redo", qtbot)
    assert 15 in win.pr.person(p.id).manual
    win.show_frame(10)
    qtbot.keyClick(win.view, Qt.Key_Delete)   # 삭제 = 이 프레임 숨김
    assert win.pr.person(p.id).manual[10] is None


def test_marks_and_tool_toggle(win, qtbot):
    win.show_frame(7)
    qtbot.keyClick(win.view, Qt.Key_I)
    win.show_frame(30)
    click(win, win.tb_trim, "mark_out", qtbot)
    assert (win.pr.trim_in, win.pr.trim_out) == (7, 30)
    qtbot.keyClick(win.view, Qt.Key_M)
    assert win.view.mode == "add" and win.reg["tool_add"].isChecked()
    click(win, win.tb_edit, "tool_select", qtbot)
    assert win.view.mode == "select"


def test_clear_estimates_keeps_detections(win, qtbot):
    """v0.2 '추정지우기': 구간 안의 추정 박스만 지우고 감지 박스는 남긴다. 버튼 = 단축키, 실행취소 가능."""
    p = win.pr.new_person()
    p.auto = {f: [[10, 10, 40, 40, "det" if f < 20 else "flow", 0.9]] for f in range(10, 40)}
    win.sel_pid = p.id
    win.changed(structure=True)
    win.pr.trim_in, win.pr.trim_out = 10, 39
    win.update_actions()
    click(win, win.tb_edit, "clear_est", qtbot)
    from app.core.mask import person_boxes
    assert person_boxes(p, 15) and not person_boxes(p, 25)
    qtbot.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)
    assert person_boxes(win.pr.person(p.id), 25)
    qtbot.keyClick(win.view, Qt.Key_Delete, Qt.ControlModifier | Qt.ShiftModifier)
    assert not person_boxes(win.pr.person(p.id), 25)


# ---------------------------------------------------------------- v0.3: 따라그리기·구간고정
def test_follow_mode_and_single_undo(win, qtbot):
    win.show_frame(5)
    win._on_box_created([100.0, 100.0, 80.0, 80.0])
    pid = win.sel_pid
    qtbot.keyClick(win.view, Qt.Key_F)
    assert win.follow_pid == pid and win.reg["follow"].isChecked()
    for _ in range(5):
        qtbot.keyClick(win.view, Qt.Key_Right)
    p = win.pr.person(pid)
    assert win.cur == 10 and all(p.manual.get(f) == [100.0, 100.0, 80.0, 80.0] for f in range(6, 11))
    qtbot.keyClick(win.view, Qt.Key_Right, Qt.ShiftModifier)          # 10프레임: 사이 빈틈 없이
    assert all(p.manual.get(f) for f in range(11, 21))
    qtbot.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)            # 한 번에 전부 취소
    p = win.pr.person(pid)
    assert sorted(p.manual) == [5]


def test_follow_uses_moved_box(win, qtbot):
    win.show_frame(5)
    win._on_box_created([100.0, 100.0, 80.0, 80.0])
    pid = win.sel_pid
    click(win, win.tb_edit, "follow", qtbot)
    qtbot.keyClick(win.view, Qt.Key_Right)
    win._on_box_edited(pid, [150.0, 100.0, 80.0, 80.0])               # 대상이 움직여 끌어 맞춤
    qtbot.keyClick(win.view, Qt.Key_Right)
    p = win.pr.person(pid)
    assert p.manual[7] == [150.0, 100.0, 80.0, 80.0]
    qtbot.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)            # 마지막 수정 이후만 취소
    p = win.pr.person(pid)
    assert 7 not in p.manual and p.manual[6] == [150.0, 100.0, 80.0, 80.0]


def test_follow_not_on_jump_and_off(win, qtbot):
    win.show_frame(5)
    win._on_box_created([100.0, 100.0, 80.0, 80.0])
    pid = win.sel_pid
    qtbot.keyClick(win.view, Qt.Key_F)
    win.seek(30)                                                      # 타임라인 클릭 이동 = 복사 안 함
    assert sorted(win.pr.person(pid).manual) == [5]
    win.show_frame(5)
    qtbot.keyClick(win.view, Qt.Key_F)                                # 끄기
    assert win.follow_pid is None
    qtbot.keyClick(win.view, Qt.Key_Right)
    assert sorted(win.pr.person(pid).manual) == [5]


def test_hold_range(win, qtbot, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    win.show_frame(20)
    qtbot.keyClick(win.view, Qt.Key_I)
    win.show_frame(40)
    qtbot.keyClick(win.view, Qt.Key_O)
    win.show_frame(30)
    win._on_box_created([50.0, 60.0, 70.0, 80.0])
    pid = win.sel_pid
    qtbot.keyClick(win.view, Qt.Key_H)
    from app.core.mask import person_boxes
    p = win.pr.person(pid)
    assert all(person_boxes(p, f)[0][:4] == [50.0, 60.0, 70.0, 80.0] for f in range(20, 41))
    assert person_boxes(p, 19) == [] and person_boxes(p, 41) == []
    qtbot.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)
    assert sorted(win.pr.person(pid).manual) == [30]


# ---------------------------------------------------------------- v0.4: 추정 구간 해제
def _est_person(win, x, det_end=10, est_end=50):
    p = win.pr.new_person()
    p.auto = {f: [[x, 10, 40, 40, "det" if f < det_end else "flow", 0.9]] for f in range(0, est_end)}
    return p


def test_clear_segment_here_keeps_margins(win, qtbot):
    from app.core.mask import person_boxes
    p = _est_person(win, 10)                       # 감지 0~9, 추정 10~49
    win.seg_margin = (5, 5)
    win._select_person(p.id)
    win.changed(structure=True)
    win.seek(30)
    qtbot.keyClick(win.view, Qt.Key_U)
    p = win.pr.person(p.id)
    assert all(person_boxes(p, f) for f in list(range(0, 15)) + list(range(45, 50)))   # 감지 + 앞·뒤 여유 유지
    assert not any(person_boxes(p, f) for f in range(15, 45))
    qtbot.keyClick(win.view, Qt.Key_Z, Qt.ControlModifier)
    assert all(person_boxes(win.pr.person(p.id), f) for f in range(50))
    win.seek(5)                                    # 감지 프레임에서는 아무것도 안 함
    click(win, win.tb_edit, "clear_seg", qtbot)
    assert not win.pr.person(p.id).manual


def test_segment_dialog_all_persons_row_margin_single_undo(win, qtbot):
    from app.core.mask import person_boxes
    from app.ui.segments import C_HEAD, C_ON, C_TAIL
    p1 = _est_person(win, 10)
    p2 = _est_person(win, 200, det_end=5, est_end=40)
    win.changed(structure=True)
    qtbot.keyClick(win.view, Qt.Key_U, Qt.ControlModifier)
    d = win.seg_dlg
    assert d is not None and d.isVisible()
    d.target.setCurrentIndex(1)                    # 모자이크 대상 전체
    d.head.setValue(5)
    d.tail.setValue(5)
    d._apply_all_rows()
    rows = {s["pid"]: r for r, s in enumerate(d.segs)}
    assert set(rows) == {p1.id, p2.id}
    d.t.cellWidget(rows[p2.id], C_HEAD).setValue(10)          # 행마다 여유 조정
    d.t.cellWidget(rows[p2.id], C_TAIL).setValue(0)
    d.goto_row("s", rows[p2.id])
    assert win.cur == 15 and win.sel_pid == p2.id
    d.run()
    a, b = win.pr.person(p1.id), win.pr.person(p2.id)
    assert not any(person_boxes(a, f) for f in range(15, 45)) and person_boxes(a, 14) and person_boxes(a, 45)
    assert not any(person_boxes(b, f) for f in range(15, 40)) and person_boxes(b, 14)
    assert not d.segs or all(s["b"] - s["a"] < 11 for s in d.segs)  # 남은 것은 여유 조각뿐
    click(win, win.tb_top, "undo", qtbot)                     # 두 인물 모두 한 번에 되돌림 (창이 떠 있어 버튼으로)
    assert all(person_boxes(win.pr.person(p1.id), f) for f in range(50))
    assert all(person_boxes(win.pr.person(p2.id), f) for f in range(40))
    # 체크 해제한 행은 건드리지 않음
    d.refresh()
    rows = {s["pid"]: r for r, s in enumerate(d.segs)}
    d.t.item(rows[p1.id], C_ON).setCheckState(Qt.Unchecked)
    d.run()
    assert all(person_boxes(win.pr.person(p1.id), f) for f in range(50))
    assert not person_boxes(win.pr.person(p2.id), 20)
    d.close()
    assert win.seg_dlg is None


# ---------------------------------------------------------------- v0.4.1: 저장 위치 지정
def test_ask_save_path(win, monkeypatch, tmp_path):
    from app.core.export import default_export_path
    from app.ui import main_window as mw
    pr, info = win.pr, win.info
    default = default_export_path(pr, info)
    answers, seen = [], []

    def dlg(title, suggested, filt):
        seen.append(suggested)
        return answers.pop(0) if answers else ""
    monkeypatch.setattr(win, "_save_dialog", dlg)
    ask = lambda: win._ask_save_path("export", "t", default, ".mp4", lambda f: default_export_path(pr, info, f))

    answers[:] = [""]                                          # 취소
    assert ask() is False and seen[-1] == default
    other = tmp_path / "out" / "a.mp4"
    answers[:] = [info.path, str(other)]                       # 원본 경로 → 거부 후 다시 묻기
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a))
    assert ask() == str(other) and warned
    assert mw.load_settings()["export_dir"] == str(other.parent)
    answers[:] = [""]                                          # 다음엔 지난 폴더에서 시작
    ask()
    assert os.path.dirname(seen[-1]) == str(other.parent)
    other.write_bytes(b"x")                                    # 같은 이름 → 덮어쓰기 '아니요'(기본) → 다시 묻기
    answers[:] = [str(other), str(tmp_path / "out" / "b")]
    assert ask() == str(tmp_path / "out" / "b.mp4")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    answers[:] = [str(other)]
    assert ask() == str(other)
    answers[:] = [default]                                     # 기본 폴더를 고르면 기억 지움
    assert ask() == default and "export_dir" not in mw.load_settings()
    win.opts["ask_path"] = False                               # 묻기 끄기 → 기본 폴더(None)
    assert ask() is None
