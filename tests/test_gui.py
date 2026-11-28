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
