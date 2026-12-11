"""프로젝트 데이터 모델과 저장(JSON). 자동 레이어(auto) + 수동 레이어(manual) 구조."""
from __future__ import annotations

import bisect
import datetime as _dt
import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field

# 박스 출처 → 타임라인 상태
GREEN, ORANGE, RED, GREY, NONE = 1, 2, 3, 4, 0
STALE = 5          # v0.2: 얼굴 감지에서 1초 넘게 떨어진 추정 박스 (보라, 검토 권장)
STALE_SEC = 1.0
EST_SRC = ("flow", "ext", "body", "interp", "pad")
# 상태값 → 심각도 순위 (없음 < 회색 < 녹 < 주황 < 보라 < 빨강), 순위 → 상태값
STATE_RANK = (0, 2, 3, 5, 1, 4)
RANK_STATE = (NONE, GREY, GREEN, ORANGE, STALE, RED)
SRC_STATE = {"det": GREEN, "trk": GREEN, "manual": GREEN, "track": GREEN,
             "flow": ORANGE, "body": ORANGE, "ext": ORANGE, "interp": ORANGE, "pad": ORANGE}
SRC_NAME = {"det": "감지", "trk": "추적", "flow": "역/정방향 추적", "body": "전신 기반 추정",
            "ext": "가장자리 외삽", "interp": "가림 보간", "pad": "시간 여유", "manual": "수동", "track": "수동 추적"}


@dataclass
class Style:
    method: str = "secure"       # secure(복원 방지, v0.5.1 부터 기본) | pixel | blur | solid
    strength: int = 70           # 0~100
    padding: int = 25            # %
    shape: str = "rect"          # rect | ellipse
    color: tuple = (0, 0, 0)
    hold_sec: float = 2.0        # v0.5 복원 방지 모자이크: 칸 색을 고정하는 시간(초)


@dataclass
class AnalysisSettings:
    face_score: float = 0.45
    high_score: float = 0.7
    max_side: int = 1280
    tile: bool = False
    person_stride: int = 2
    embed_stride: int = 3
    ext_sec: float = 2.0         # 역/정방향 확장 최대 길이
    stitch_gap_sec: float = 6.0  # 가림 후 재등장 연결 최대 공백
    fill_gap_sec: float = 2.0    # 이 길이 이하의 공백은 보간으로 채움
    pad_frames: int = 3          # 시간 여유
    cluster_sim: float = 0.42    # 동일 인물 판단 코사인 유사도
    cross_safe: bool = True      # 교차 시 보수적 처리
    # v0.2: 얼굴이 사라진 뒤 남는 추정 박스 제한
    flow_ttl_sec: float = 0.6    # 얼굴 재확인 없이 유지하는 역/정방향 추적
    flow_max_sec: float = 1.5    # 얼굴 재확인이 될 때 최대 (역/정방향 추적 상한)
    body_reach_sec: float = 1.0  # 얼굴 감지 구간 밖으로 전신 기반 추정이 뻗을 수 있는 시간
    stale_check: bool = True     # 박스 안에 아직 얼굴이 있는지 검사 (소멸 검증)


@dataclass
class Person:
    id: int
    label: str = ""
    selected: bool = True
    auto: dict = field(default_factory=dict)     # frame -> [[x,y,w,h,src,conf], ...]
    manual: dict = field(default_factory=dict)   # frame -> [x,y,w,h] | None(숨김)
    thumb: str | None = None
    misc: bool = False
    weak: bool = False           # v0.2: 얼굴 감지가 적은 인물(근거 약함, 검토 권장)
    pruned: int = 0              # v0.2: 분석 때 정리한 '얼굴 없는 추정 박스' 수
    _mkeys: list | None = field(default=None, repr=False, compare=False)

    def name(self) -> str:
        return self.label or (f"기타(짧은 감지)" if self.misc else f"인물 {self.id:03d}")

    def manual_keys(self) -> list:
        if self._mkeys is None:
            self._mkeys = sorted(self.manual)
        return self._mkeys

    def touch(self):
        self._mkeys = None

    def frames(self) -> set:
        return set(self.auto) | {f for f, b in self.manual.items() if b is not None}

    def span(self):
        fr = self.frames()
        return (min(fr), max(fr)) if fr else (None, None)


@dataclass
class Project:
    video_path: str
    folder: str
    sha256: str = ""
    persons: list = field(default_factory=list)
    style: Style = field(default_factory=Style)
    settings: AnalysisSettings = field(default_factory=AnalysisSettings)
    trim_in: int | None = None
    trim_out: int | None = None
    checked: list = field(default_factory=list)   # [[start,end], ...] 검토 완료 구간
    issues: list = field(default_factory=list)    # 누락 검사 결과 [[frame, x,y,w,h], ...]
    exports: list = field(default_factory=list)
    analyzed: bool = False
    next_pid: int = 1

    # ---------- 인물 ----------
    def person(self, pid: int) -> Person | None:
        for p in self.persons:
            if p.id == pid:
                return p
        return None

    def new_person(self, **kw) -> Person:
        p = Person(id=self.next_pid, **kw)
        self.next_pid += 1
        self.persons.append(p)
        return p

    def is_checked(self, f: int) -> bool:
        return any(a <= f <= b for a, b in self.checked)

    # ---------- 폴더 ----------
    def sub(self, name: str) -> str:
        p = os.path.join(self.folder, name)
        os.makedirs(p, exist_ok=True)
        return p

    @property
    def project_file(self) -> str:
        return os.path.join(self.sub("04_Project"), "project.json")

    @property
    def autosave_file(self) -> str:
        return os.path.join(self.sub("04_Project"), "autosave.json")

    # ---------- 저장/불러오기 ----------
    def to_dict(self) -> dict:
        return {
            "app": "AI Video Mosaic Studio", "format": 1,
            "saved": _dt.datetime.now().isoformat(timespec="seconds"),
            "video_path": self.video_path, "sha256": self.sha256,
            "style": asdict(self.style), "settings": asdict(self.settings),
            "trim_in": self.trim_in, "trim_out": self.trim_out,
            "checked": self.checked, "issues": self.issues, "exports": self.exports,
            "analyzed": self.analyzed, "next_pid": self.next_pid,
            "persons": [{
                "id": p.id, "label": p.label, "selected": p.selected, "thumb": p.thumb, "misc": p.misc,
                "weak": p.weak, "pruned": p.pruned,
                "auto": {str(k): v for k, v in p.auto.items()},
                "manual": {str(k): v for k, v in p.manual.items()},
            } for p in self.persons],
        }

    def save(self, path: str | None = None):
        path = path or self.project_file
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(self.to_dict(), fp, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)

    @staticmethod
    def load(path: str, folder: str | None = None) -> "Project":
        with open(path, encoding="utf-8") as fp:
            d = json.load(fp)
        pr = Project(video_path=d["video_path"], folder=folder or os.path.dirname(os.path.dirname(path)))
        pr.sha256 = d.get("sha256", "")
        st = d.get("style", {})
        if "color" in st:
            st["color"] = tuple(st["color"])
        pr.style = Style(**{k: v for k, v in st.items() if k in Style.__dataclass_fields__})   # 다음 버전 항목은 무시
        pr.settings = AnalysisSettings(**{k: v for k, v in d.get("settings", {}).items()
                                          if k in AnalysisSettings.__dataclass_fields__})
        pr.trim_in, pr.trim_out = d.get("trim_in"), d.get("trim_out")
        pr.checked = d.get("checked", [])
        pr.issues = d.get("issues", [])
        pr.exports = d.get("exports", [])
        pr.analyzed = d.get("analyzed", False)
        pr.next_pid = d.get("next_pid", 1)
        for q in d.get("persons", []):
            pr.persons.append(Person(id=q["id"], label=q.get("label", ""), selected=q.get("selected", True),
                                     thumb=q.get("thumb"), misc=q.get("misc", False),
                                     weak=q.get("weak", False), pruned=q.get("pruned", 0),
                                     auto={int(k): v for k, v in q.get("auto", {}).items()},
                                     manual={int(k): v for k, v in q.get("manual", {}).items()}))
        return pr


def project_folder_for(video_path: str) -> str:
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(os.path.dirname(os.path.abspath(video_path)), "Video_Mosaic_Project", stem)


def sha256_file(path: str, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def unique_path(folder: str, stem: str, tag: str, ext: str) -> str:
    """중복되지 않는 파일명: stem_tag_001.ext, _002 ..."""
    os.makedirs(folder, exist_ok=True)
    i = 1
    while True:
        p = os.path.join(folder, f"{stem}_{tag}_{i:03d}{ext}")
        if not os.path.exists(p):
            return p
        i += 1


def clear_temp(project: Project) -> int:
    """임시·분석 데이터 삭제 (05_Temp, 썸네일, 분석 캐시). 삭제한 파일 수 반환."""
    n = 0
    for sub in ("05_Temp", os.path.join("04_Project", "thumbs"), os.path.join("04_Project", "cache")):
        p = os.path.join(project.folder, sub)
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                n += len(files)
            shutil.rmtree(p, ignore_errors=True)
    for pr in project.persons:
        pr.thumb = None
    return n


def nearest_keys(keys: list, f: int):
    i = bisect.bisect_left(keys, f)
    prev = keys[i - 1] if i > 0 else None
    nxt = keys[i] if i < len(keys) else None
    if nxt == f:
        return f, f
    return prev, nxt
