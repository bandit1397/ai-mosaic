"""v0.4: 추정 구간(주황/보라) 찾기와 앞·뒤 여유를 둔 해제 프레임 계산."""
from app.core.mask import clear_frames, est_frames, est_segments, person_boxes, seg_kind_name
from app.core.project import ORANGE, STALE, Person, Project

N, FPS = 200, 30.0


def _person(pid=1):
    # 감지 0~9, 추정(flow) 10~99, 감지 100~109 → 감지에서 30프레임 넘게 먼 40~69 = 보라
    p = Person(id=pid)
    p.auto = {f: [[10, 10, 40, 40, "det" if (f < 10 or f >= 100) else "flow", 0.9]] for f in range(110)}
    return p


def _pr(*ps):
    pr = Project(video_path="x.mp4", folder=".")
    pr.persons = list(ps)
    pr.next_pid = max(p.id for p in ps) + 1
    return pr


def test_est_frames_kinds():
    ef = est_frames(_person(), N, FPS)
    assert set(ef) == set(range(10, 100))
    assert {f for f, k in ef.items() if k == STALE} == set(range(40, 70))


def test_segments_by_kind():
    pr = _pr(_person())
    both = est_segments(pr, N, FPS)
    assert [(s["a"], s["b"]) for s in both] == [(10, 99)]
    assert seg_kind_name(both[0]["kinds"]) == "주황+보라"
    assert [(s["a"], s["b"]) for s in est_segments(pr, N, FPS, kinds=(STALE,))] == [(40, 69)]
    assert [(s["a"], s["b"]) for s in est_segments(pr, N, FPS, kinds=(ORANGE,))] == [(10, 39), (70, 99)]
    assert [(s["a"], s["b"]) for s in est_segments(pr, N, FPS, rng=(50, 150))] == [(50, 99)]


def test_mixed_and_manual_frames_excluded():
    p = _person()
    p.auto[50].append([300, 10, 40, 40, "det", 0.9])      # 감지 박스가 함께 있는 프레임
    p.manual[20] = [1, 2, 3, 4]                             # 직접 고친 프레임
    segs = est_segments(_pr(p), N, FPS)
    assert [(s["a"], s["b"]) for s in segs] == [(10, 19), (21, 49), (51, 99)]


def test_clear_frames_keeps_margins():
    p = _person()
    fs = clear_frames(p, 10, 99, 5, 5, N, FPS)
    assert fs == list(range(15, 95))
    assert clear_frames(p, 10, 99, 3, 10, N, FPS) == list(range(13, 90))    # 구간별 다른 여유
    assert clear_frames(p, 10, 19, 5, 5, N, FPS) == []                      # 여유보다 짧은 구간
    assert clear_frames(p, 10, 99, 0, 0, N, FPS, kinds=(STALE,)) == list(range(40, 70))
    p.manual[60] = [1, 2, 3, 4]                                              # 목록이 오래돼도 수동은 안 건드림
    assert 60 not in clear_frames(p, 10, 99, 5, 5, N, FPS)
    assert all(person_boxes(p, f) for f in range(0, 110))                    # 계산만 하고 바꾸지 않음
