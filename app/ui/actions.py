"""모든 기능 = 하나의 QAction. 버튼·메뉴·우클릭 메뉴·단축키가 같은 QAction 을 공유한다."""
from __future__ import annotations

import json
import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QPainter, QPixmap

# id, 버튼 글자, 메뉴/설명, 기본 단축키, 아이콘 글리프, 영역, 토글 여부
ACTIONS = [
    # 상단 도구 모음
    ("open", "열기", "동영상 파일 열기", "Ctrl+O", "📂", "top", False),
    ("analyze", "AI 분석", "AI 얼굴 분석 시작/재개", "F5", "🤖", "top", False),
    ("cancel", "중단", "진행 중인 작업 중단", "Esc", "⏹", "top", False),
    ("save", "저장", "프로젝트 저장", "Ctrl+S", "💾", "top", False),
    ("export", "내보내기", "모자이크 영상 내보내기 (03_Mosaic)", "Ctrl+E", "🎬", "top", False),
    ("verify", "누락 검사", "모자이크 밖에 남은 얼굴 재탐지", "F6", "🔎", "top", False),
    ("undo", "실행취소", "실행 취소", "Ctrl+Z", "↶", "top", False),
    ("redo", "다시실행", "다시 실행", "Ctrl+Y", "↷", "top", False),
    ("help_keys", "단축키", "단축키 보기", "F1", "⌨", "top", False),
    # 편집 도구 모음 (왼쪽 세로)
    ("tool_select", "선택", "선택 도구: 박스 선택·이동·크기 조절", "V", "↖", "edit", True),
    ("tool_add", "추가", "모자이크 영역 추가(드래그로 그리기)", "M", "➕", "edit", True),
    ("shape_rect", "사각형", "모자이크 모양: 사각형", "R", "▭", "edit", True),
    ("shape_ellipse", "타원", "모자이크 모양: 타원", "E", "⬭", "edit", True),
    ("delete", "삭제", "선택 영역 삭제(현재 프레임)", "Delete", "🗑", "edit", False),
    ("delete_range", "구간삭제", "선택 인물의 시작~종료점 구간 박스 삭제", "Shift+Delete", "🧹", "edit", False),
    ("clear_est", "추정지우기", "선택 인물의 시작~종료점 구간에서 추정 박스(감지 아님)만 삭제", "Ctrl+Shift+Delete", "🧽",
     "edit", False),
    ("clear_seg", "구간해제", "현재 프레임의 주황/보라 추정 구간 모자이크 해제(앞·뒤 여유 프레임은 유지)", "U", "🔓", "edit", False),
    ("seg_dialog", "구간해제목록", "주황/보라 추정 구간 목록: 골라서 또는 전체 인물 해제, 구간별 앞·뒤 여유 조정", "Ctrl+U", "📋",
     "edit", False),
    ("track", "추적", "선택 박스에서 정/역방향 자동 추적", "T", "⇆", "edit", False),
    ("follow", "따라그리기", "켜 두면 ←/→ 로 넘길 때 선택 박스가 박스 없는 다음 프레임으로 복사됨", "F", "🖐", "edit", True),
    ("hold", "구간고정", "선택 박스를 시작~종료점 구간 전체에 고정", "H", "📌", "edit", False),
    ("key", "키프레임", "현재 박스를 수동 키프레임으로 고정", "K", "◆", "edit", False),
    ("unkey", "자동복원", "이 프레임의 수동 수정 제거(자동 결과로)", "Shift+K", "⟲", "edit", False),
    ("merge", "병합", "선택한 인물들을 한 인물로 병합", "Ctrl+J", "🔗", "edit", False),
    ("split", "분리", "선택 인물을 현재 프레임에서 둘로 분리", "Ctrl+B", "✂", "edit", False),
    ("preview", "미리보기", "모자이크 미리보기 켜기/끄기", "P", "👁", "edit", True),
    ("boxes", "박스표시", "박스·인물 번호 표시 켜기/끄기", "B", "🏷", "edit", True),
    ("zoom_in", "확대", "화면 확대", "Ctrl+=", "🔍", "edit", False),
    ("zoom_out", "축소", "화면 축소", "Ctrl+-", "🔎", "edit", False),
    ("zoom_fit", "맞춤", "화면에 맞춤", "Ctrl+0", "⛶", "edit", False),
    # 재생 바
    ("first", "처음", "처음으로", "Home", "⏮", "play", False),
    ("prev10", "-10F", "이전 10프레임", "Shift+Left", "⏪", "play", False),
    ("prev1", "-1F", "이전 1프레임", "Left", "◀", "play", False),
    ("play", "재생", "재생/정지", "Space", "▶", "play", False),
    ("next1", "+1F", "다음 1프레임", "Right", "▶", "play", False),
    ("next10", "+10F", "다음 10프레임", "Shift+Right", "⏩", "play", False),
    ("last", "끝", "끝으로", "End", "⏭", "play", False),
    ("prev_review", "이전검토", "이전 검토 필요 구간", "Ctrl+Left", "⚠", "play", False),
    ("next_review", "다음검토", "다음 검토 필요 구간", "Ctrl+Right", "⚠", "play", False),
    ("goto", "이동", "프레임 번호/시간으로 이동", "Ctrl+G", "🔢", "play", False),
    # 자르기 바
    ("mark_in", "시작점", "자르기 시작점 지정", "I", "⟦", "trim", False),
    ("mark_out", "종료점", "자르기 종료점 지정", "O", "⟧", "trim", False),
    ("clear_marks", "지우기", "시작/종료점 지우기", "Ctrl+Shift+I", "⌫", "trim", False),
    ("trim", "자르기 저장", "지정 구간을 02_Trimmed 에 저장", "Ctrl+T", "✂", "trim", False),
    # 타임라인
    ("check", "검토완료", "현재 주황/보라/빨강 구간을 '확인함'으로 표시", "Return", "✔", "timeline", False),
    ("tl_zoom_in", "확대", "타임라인 확대", "Ctrl+Up", "➕", "timeline", False),
    ("tl_zoom_out", "축소", "타임라인 축소", "Ctrl+Down", "➖", "timeline", False),
]

GLYPH_COLOR = {"top": "#1d3d6e", "edit": "#333333", "play": "#14532d", "trim": "#7c2d12", "timeline": "#1d3d6e"}


def settings_path() -> str:
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "AIMosaicStudio")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "settings.json")


def load_settings() -> dict:
    try:
        with open(settings_path(), encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return {}


def save_settings(d: dict):
    try:
        with open(settings_path(), "w", encoding="utf-8") as fp:
            json.dump(d, fp, ensure_ascii=False, indent=2)
    except OSError:
        pass


def glyph_icon(ch: str, color: str = "#333333") -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    f = QFont("Segoe UI Emoji")
    f.setPixelSize(44)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(QRectF(0, 0, 64, 64), Qt.AlignCenter, ch)
    p.end()
    return QIcon(pm)


def key_label(seq: str) -> str:
    rep = {"Left": "←", "Right": "→", "Up": "↑", "Down": "↓", "Return": "Enter", "Delete": "Del"}
    parts = seq.split("+") if seq != "Ctrl+=" else ["Ctrl", "+"]
    if seq == "Ctrl+-":
        parts = ["Ctrl", "-"]
    return "+".join(rep.get(x, x) for x in parts)


class ActionRegistry:
    def __init__(self, window):
        self.window = window
        self.acts: dict[str, QAction] = {}
        self.meta: dict[str, tuple] = {}
        custom = load_settings().get("shortcuts", {})
        for aid, short, desc, key, glyph, area, checkable in ACTIONS:
            act = QAction(glyph_icon(glyph, GLYPH_COLOR[area]), desc, window)
            act.setObjectName(aid)
            act.setCheckable(checkable)
            act.setShortcutContext(Qt.WindowShortcut)
            act.setAutoRepeat(aid in ("prev1", "next1", "prev10", "next10"))
            self.acts[aid] = act
            self.meta[aid] = (short, desc, key, glyph, area)
            self.set_key(aid, custom.get(aid, key))
            window.addAction(act)

    def set_key(self, aid: str, key: str):
        act = self.acts[aid]
        short, desc, *_ = self.meta[aid]
        act.setShortcut(QKeySequence(key) if key else QKeySequence())
        kl = key_label(key) if key else ""
        act.setIconText(f"{short} ({kl})" if kl else short)
        act.setToolTip(f"{desc} ({kl})" if kl else desc)
        act.setData(key)

    def key_of(self, aid: str) -> str:
        return self.acts[aid].data() or ""

    def defaults(self) -> dict:
        return {a[0]: a[3] for a in ACTIONS}

    def save_custom(self):
        d = load_settings()
        d["shortcuts"] = {aid: self.key_of(aid) for aid in self.acts}
        save_settings(d)

    def __getitem__(self, k) -> QAction:
        return self.acts[k]

    def area(self, area: str) -> list[str]:
        return [a[0] for a in ACTIONS if a[5] == area]
