"""핵심 기능 테스트 (합성 영상 사용, 실제 인물 영상 불필요)."""
import os

import av
import numpy as np
import pytest

from app.core.analysis import analyze
from app.core.export import export_mosaic, trim, verify
from app.core.mask import apply_mosaic, person_boxes
from app.core.media import VideoReader, probe
from app.core.project import AnalysisSettings, Person, Project, Style, sha256_file, unique_path
from tests import synth
from tests.evaluate import exposure, first_visible, match_persons

DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("scene")
    path = str(d / "scene.mp4")
    meta = synth.make(path)
    return path, meta, d


@pytest.fixture(scope="module")
def analyzed(scene):
    path, meta, d = scene
    info = probe(path)
    persons = analyze(info, AnalysisSettings(), cache_dir=str(d / "cache"))
    pr = Project(video_path=path, folder=str(d / "proj"), sha256=sha256_file(path))
    pr.persons = persons
    m = match_persons(persons, meta["gt"])
    for p in persons:
        p.selected = p.id not in m["B"]          # B 만 제외
    return info, pr, meta, m


def _audio_dur(p):
    with av.open(p) as c:
        a = c.streams.audio[0]
        return float(a.duration * a.time_base)


# ---------------------------------------------------------------- 입출력
def test_random_seek_equals_sequential(scene):
    info = probe(scene[0])
    seq = VideoReader(info).get_range(0, info.frame_count - 1)
    r = VideoReader(info)
    for n in [150, 3, 99, 98, 0, info.frame_count - 1, 60, 61, 10]:
        assert np.array_equal(r.get(n), seq[n]), n


def test_vfr_timestamps_preserved(tmp_path):
    src = str(tmp_path / "vfr.mp4")
    synth.make(src, n=60, vfr=True)
    info = probe(src)
    pr = Project(video_path=src, folder=str(tmp_path / "p"))
    out = export_mosaic(pr, info)
    o = probe(out)
    assert o.frame_count == info.frame_count
    t_in = [info.time_of(i) for i in range(info.frame_count)]
    t_out = [o.time_of(i) for i in range(o.frame_count)]
    assert np.allclose(t_in, t_out, atol=1e-3)
    assert len(set(np.round(np.diff(t_in), 4))) > 1       # 정말 가변 프레임률인지


# ---------------------------------------------------------------- 분석: 노출 0
def test_selected_faces_never_exposed(analyzed):
    info, pr, meta, m = analyzed
    assert m["A"] and m["C"] and m["B"]
    assert not (m["A"] & m["B"]) and not (m["C"] & m["B"])
    for k in ("A", "C"):
        assert exposure(pr, meta["gt"][k]) == [], k


def test_edge_entry_covered_from_first_appearance(analyzed):
    info, pr, meta, m = analyzed
    for k in ("A", "C"):
        fv = first_visible(meta["gt"][k])
        first_box = min(min(pr.person(i).auto) for i in m[k])
        assert first_box <= fv, (k, first_box, fv)


def test_occlusion_keeps_identity(analyzed):
    """A 는 기둥 뒤를 지나도 한 인물로 유지되어야 한다."""
    info, pr, meta, m = analyzed
    assert len(m["A"]) == 1


def test_excluded_person_mostly_unmasked(analyzed):
    info, pr, meta, m = analyzed
    from app.core.mask import render_boxes
    from app.core.track import iou
    gt = meta["gt"]["B"]
    masked = sum(1 for f, g in enumerate(gt) if g and any(iou(b, g) > 0.3 for b in render_boxes(pr, f)))
    assert masked / len(gt) < 0.25        # 교차 시 보수적 처리 구간 외에는 가리지 않음


# ---------------------------------------------------------------- 내보내기·자르기
def test_export_sync_and_original_untouched(analyzed):
    info, pr, meta, m = analyzed
    h0 = sha256_file(info.path)
    out = export_mosaic(pr, info)
    o = probe(out)
    assert o.frame_count == info.frame_count
    assert abs(o.duration - info.duration) < 1e-3
    assert abs(_audio_dur(out) - _audio_dur(info.path)) < 0.03
    assert sha256_file(info.path) == h0
    assert os.path.exists(os.path.splitext(out)[0] + "_report.json")
    out2 = export_mosaic(pr, info)
    assert out2 != out and out2.endswith("_002.mp4")


def test_export_and_trim_to_chosen_path(analyzed, tmp_path):
    """v0.4.1: 지정한 위치로 저장 — 확장자 맞춤, 보고서는 영상 옆, 확인된 덮어쓰기, 원본 경로 거부."""
    info, pr, meta, m = analyzed
    h0 = sha256_file(info.path)
    dst = tmp_path / "USB" / "결과 영상"                      # 없는 폴더·공백·한글 이름
    out = export_mosaic(pr, info, out_path=str(dst))
    assert out == str(dst) + ".mp4" and os.path.exists(out)
    assert os.path.exists(str(dst) + "_report.json")
    assert probe(out).frame_count == info.frame_count
    assert pr.exports[-1]["path"] == out
    size0 = os.path.getsize(out)
    out2 = export_mosaic(pr, info, end=9, out_path=out)      # 덮어쓰기(사용자 확인 후)
    assert out2 == out and os.path.getsize(out) < size0
    assert not [f for f in os.listdir(dst.parent) if ".part" in f]
    with pytest.raises(ValueError):
        export_mosaic(pr, info, out_path=info.path)
    with pytest.raises(ValueError):
        trim(pr, info, 0, 9, out_path=os.path.splitext(info.path)[0].upper() + ".MP4")
    t = trim(pr, info, 5, 14, out_path=str(tmp_path / "cut.mov"))
    assert t == str(tmp_path / "cut.mov.mp4") and probe(t).frame_count == 10   # 정밀 자르기는 mp4
    assert sha256_file(info.path) == h0


def _redetect_inside(pr, info, sec_factory, frames):
    """모자이크 안에서 얼굴 감지기(낮은 임계값)가 다시 얼굴을 찾는 횟수."""
    from app.core.detect import FaceDetector
    from app.core.mask import box_rect, render_boxes, render_frame
    fd = FaceDetector(score=0.35, max_side=1280)
    rd = VideoReader(info)
    sec = sec_factory(rd)
    hits = 0
    for f in frames:
        img = rd.get(f).copy()
        rects = [box_rect(b, pr.style, info.width, info.height) for b in render_boxes(pr, f)]
        out = render_frame(pr, img, f, sec)
        for row in fd.detect(out):
            cx, cy = row[0] + row[2] / 2, row[1] + row[3] / 2
            hits += any(r and r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in rects)
    rd.close()
    return hits


def test_secure_mosaic_not_redetected_and_export(analyzed, tmp_path):
    """v0.5 복원 방지: 모자이크 위에서 얼굴이 다시 감지되지 않음, 내보내기 보고서에 씨앗 없음."""
    import json
    from app.core.mask import SecureMosaic
    info, pr, meta, m = analyzed
    old = pr.style
    try:
        frames = range(0, info.frame_count, 3)
        pr.style = Style(method="pixel", strength=70)
        pixel_hits = _redetect_inside(pr, info, lambda rd: None, frames)
        pr.style = Style(method="secure", strength=70, padding=10, hold_sec=2.0)
        sec_hits = _redetect_inside(pr, info, lambda rd: SecureMosaic(pr, info.fps, rd.get), frames)
        print("re-detect pixel70", pixel_hits, "secure", sec_hits)
        assert sec_hits == 0
        h0 = sha256_file(info.path)
        out = export_mosaic(pr, info, out_path=str(tmp_path / "sec.mp4"))
        assert probe(out).frame_count == info.frame_count and sha256_file(info.path) == h0
        rep = json.load(open(str(tmp_path / "sec_report.json"), encoding="utf-8"))
        assert rep["모자이크_방식"] == "secure" and rep["복원방지"]["적용_여백"] == 25
        assert "seed" not in json.dumps(rep).lower() and "씨앗 저장 안 함" in rep["복원방지"]["고정무늬"]
        assert verify(pr, info, stride=5) == []
    finally:
        pr.style = old


def test_verify_finds_no_missed_faces(analyzed):
    info, pr, meta, m = analyzed
    assert verify(pr, info, stride=2) == []


def test_verify_detects_unmasked_face(analyzed):
    info, pr, meta, m = analyzed
    saved = [(p.id, p.selected) for p in pr.persons]
    pr2 = Project(video_path=pr.video_path, folder=pr.folder)
    pr2.persons = []                               # 아무것도 가리지 않으면 경고가 나와야 함
    assert len(verify(pr2, info, stride=20)) > 0


def test_precise_trim(analyzed):
    info, pr, meta, m = analyzed
    out = trim(pr, info, 20, 79)
    o = probe(out)
    assert o.frame_count == 60
    assert abs(_audio_dur(out) - 2.0) < 0.05
    assert os.path.dirname(out).endswith("02_Trimmed")


# ---------------------------------------------------------------- 단위
def test_unique_path(tmp_path):
    a = unique_path(str(tmp_path), "v", "mosaic", ".mp4")
    open(a, "w").close()
    b = unique_path(str(tmp_path), "v", "mosaic", ".mp4")
    assert a.endswith("_001.mp4") and b.endswith("_002.mp4")


def test_manual_overrides_and_interpolation():
    p = Person(id=1)
    p.manual = {10: [0, 0, 10, 10], 20: [100, 0, 10, 10], 25: None}
    p.touch()
    assert person_boxes(p, 12)[0][0] == pytest.approx(20)
    assert person_boxes(p, 25) == [] and person_boxes(p, 22) == []
    p2 = Person(id=2, auto={5: [[1, 2, 3, 4, "det", 0.9]]}, manual={5: [9, 9, 9, 9]})
    assert person_boxes(p2, 5)[0][:4] == [9, 9, 9, 9]


@pytest.mark.parametrize("method", ["secure", "pixel", "blur", "solid"])
@pytest.mark.parametrize("shape", ["rect", "ellipse"])
def test_render_partially_outside(method, shape):
    img = np.random.default_rng(0).integers(0, 255, (100, 160, 3), dtype=np.uint8)
    out = apply_mosaic(img, [[-30, -20, 60, 60, "ext"], [140, 80, 50, 50, "det"]], Style(method=method, shape=shape))
    assert out.shape == img.shape and not np.array_equal(out, img)


def test_default_style_is_secure_and_old_projects_keep_method(tmp_path):
    """v0.5.1: 새 프로젝트 기본 = 복원 방지. 이전에 저장한 프로젝트는 저장된 방식 그대로."""
    import json
    assert Style().method == "secure" and Project(video_path="x.mp4", folder=str(tmp_path)).style.method == "secure"
    pr = Project(video_path="x.mp4", folder=str(tmp_path))
    pr.style = Style(method="pixel", strength=70)
    pr.save()
    d = json.load(open(pr.project_file, encoding="utf-8"))
    d["style"].pop("hold_sec")                       # v0.4 이하 파일 모양
    json.dump(d, open(pr.project_file, "w", encoding="utf-8"))
    q = Project.load(pr.project_file, str(tmp_path))
    assert q.style.method == "pixel" and q.style.hold_sec == 2.0


def test_project_roundtrip(tmp_path):
    pr = Project(video_path="x.mp4", folder=str(tmp_path))
    p = pr.new_person()
    p.auto = {3: [[1, 2, 3, 4, "det", 0.9]]}
    p.manual = {4: None, 5: [1, 1, 2, 2]}
    pr.trim_in, pr.checked = 3, [[1, 2]]
    pr.save()
    q = Project.load(pr.project_file, str(tmp_path))
    assert q.persons[0].auto[3][0][:4] == [1, 2, 3, 4]
    assert q.persons[0].manual == {4: None, 5: [1, 1, 2, 2]}
    assert q.trim_in == 3 and q.checked == [[1, 2]]


# ---------------------------------------------------------------- v0.2: 사라진 뒤 남는 모자이크
@pytest.mark.parametrize("kind", ["turn", "occlude"])
def test_no_stale_mosaic_after_disappear(tmp_path, kind):
    from tests.evaluate import stale_frames
    path = str(tmp_path / f"{kind}.mp4")
    meta = synth.make_disappear(path, kind)
    info = probe(path)
    s = AnalysisSettings()
    pr = Project(video_path=path, folder=str(tmp_path / "proj"))
    pr.persons = analyze(info, s, cache_dir=str(tmp_path / "cache"))
    # 얼굴이 보이는 동안은 노출 0
    assert exposure(pr, meta["gt"]) == []
    # 사라진 뒤에는 TTL(0.6초) + 시간 여유 + 여유 3프레임 안에 모자이크가 끝나야 함
    allow = int(s.flow_ttl_sec * info.fps) + s.pad_frames + 3
    st = stale_frames(pr, meta["gt"], allow)
    assert st == [], (kind, len(st), st[:3], st[-3:])


def test_prune_stale_and_status():
    """v0.2: 감지에서 먼 추정 박스는 정리, 가림 공백(두 감지 사이)은 유지, 1초 넘는 추정은 보라 상태."""
    from app.core.analysis import prune_stale
    from app.core.mask import status_arrays
    from app.core.project import STALE
    s = AnalysisSettings()
    fps = 30
    b = lambda src: [0, 0, 10, 10, src, 0.5]
    boxes = {f: b("det") for f in range(0, 10)}
    boxes.update({f: b("body") for f in range(10, 200)})        # 끝없이 이어지는 전신 추정
    boxes.update({f: b("det") for f in range(300, 310)})
    boxes.update({f: b("interp") for f in range(310, 400)})     # 3초 가림 보간
    boxes.update({f: b("det") for f in range(400, 410)})
    removed = prune_stale(boxes, fps, s)
    reach = int(s.body_reach_sec * fps) + s.pad_frames
    assert max(f for f in boxes if f < 300) == 9 + reach
    assert removed == 190 - reach
    assert all(f in boxes for f in range(310, 400))               # 두 감지 사이(≤6초)는 유지
    p = Person(id=1, auto={f: [v] for f, v in boxes.items()})
    pr = Project(video_path="x.mp4", folder=".")
    pr.persons = [p]
    st = status_arrays(pr, 410, fps)[1]
    assert st[350] == STALE and st[315] != STALE and st[5] != STALE


# ---------------------------------------------------------------- v0.3: 수동 ROI 따라그리기·구간고정
def _apply(p, ch):
    from app.core.mask import REMOVE
    for f, v in ch.items():
        if v == REMOVE:
            p.manual.pop(f, None)
        else:
            p.manual[f] = v
    p.touch()


def test_follow_one_frame():
    from app.core.mask import follow_changes
    p = Person(id=1, manual={5: [10, 10, 20, 20]})
    assert person_boxes(p, 6) == []                         # v0.2: 키 1개 = 1프레임만
    ch, cap, stopped = follow_changes(p, [10, 10, 20, 20], 5, 6, 100)
    assert ch == {6: [10, 10, 20, 20]} and cap is None and not stopped
    _apply(p, ch)
    assert person_boxes(p, 6)[0][:4] == [10, 10, 20, 20]


def test_follow_ten_frames_no_gap_with_auto():
    from app.core.mask import follow_changes
    det = lambda x: [[x, 0, 20, 20, "det", 0.9]]           # noqa: E731
    p = Person(id=1, auto={10: det(0), 12: det(50), 15: det(80)})
    ch, cap, stopped = follow_changes(p, [0, 0, 20, 20], 10, 20, 100)
    assert 12 not in ch and 15 not in ch                    # 자동 박스는 유지
    _apply(p, ch)
    assert all(person_boxes(p, f) for f in range(10, 21))   # 빈틈 없음
    assert person_boxes(p, 13)[0][0] == 50                  # 지나친 자동 박스를 이어서 따라감
    assert person_boxes(p, 12)[0][4] == "det"


def test_follow_existing_box_untouched():
    from app.core.mask import follow_changes
    p = Person(id=1, auto={6: [[1, 1, 5, 5, "det", 0.9]]})
    ch, _, _ = follow_changes(p, [0, 0, 9, 9], 5, 6, 100)
    assert ch == {}


def test_follow_respects_hidden_but_moves_cap():
    from app.core.mask import follow_changes
    p = Person(id=1, manual={5: [0, 0, 9, 9], 6: None})
    ch, cap, stopped = follow_changes(p, [0, 0, 9, 9], 5, 6, 100)
    assert ch == {} and stopped
    ch, cap, stopped = follow_changes(p, [0, 0, 9, 9], 5, 6, 100, caps={6})
    assert ch == {6: [0, 0, 9, 9]} and not stopped


def test_follow_cap_prevents_bridge():
    from app.core.mask import follow_changes
    # 자동 감지 0~10, 멀리 500 에 수동 키 → 11 에 키를 쓰면 12~499 가 새로 보간될 수 있음
    p = Person(id=1, auto={f: [[0, 0, 9, 9, "det", 0.9]] for f in range(11)}, manual={500: [300, 0, 9, 9]})
    assert person_boxes(p, 200) == []
    ch, cap, _ = follow_changes(p, [0, 0, 9, 9], 10, 11, 1000, caps=set())
    assert ch[11] == [0, 0, 9, 9] and cap == 12 and ch[12] is None
    _apply(p, ch)
    assert person_boxes(p, 200) == [] and person_boxes(p, 11)


def test_follow_backward():
    from app.core.mask import follow_changes
    p = Person(id=1, manual={50: [0, 0, 9, 9]})
    ch, _, _ = follow_changes(p, [0, 0, 9, 9], 50, 40, 100)
    assert sorted(ch) == list(range(40, 50))


def test_hold_manual_person():
    from app.core.mask import REMOVE, hold_changes
    p = Person(id=1, manual={150: [5, 5, 5, 5]})
    ch = hold_changes(p, [1, 2, 30, 40], 200, 100, 1000)
    assert ch[100] == ch[200] == [1, 2, 30, 40] and ch[150] == REMOVE
    assert sum(1 for v in ch.values() if v not in (None, REMOVE)) == 2      # 키 2개만
    _apply(p, ch)
    assert all(person_boxes(p, f)[0][:4] == [1, 2, 30, 40] for f in range(100, 201))
    assert person_boxes(p, 99) == [] and person_boxes(p, 201) == []


def test_hold_auto_person():
    from app.core.mask import hold_changes
    p = Person(id=1, auto={f: [[f, 0, 9, 9, "det", 0.9]] for f in range(0, 300, 7)})
    ch = hold_changes(p, [1, 2, 30, 40], 100, 200, 1000)
    _apply(p, ch)
    assert all(person_boxes(p, f)[0][:4] == [1, 2, 30, 40] for f in range(100, 201))
    assert person_boxes(p, 98)[0][4] == "det"               # 구간 밖 자동 결과 유지


def test_hold_cap_only_where_empty():
    from app.core.mask import hold_changes
    p = Person(id=1, manual={0: [0, 0, 9, 9]})
    ch = hold_changes(p, [1, 2, 30, 40], 100, 200, 1000)
    assert ch[99] is None and 201 not in ch
    _apply(p, ch)
    assert person_boxes(p, 50) == [] and person_boxes(p, 0)
    q = Person(id=2, manual={0: [0, 0, 9, 9], 99: [0, 0, 9, 9]})   # 원래 덮이던 곳은 그대로
    ch = hold_changes(q, [1, 2, 30, 40], 100, 200, 1000)
    assert 99 not in ch
    _apply(q, ch)
    assert person_boxes(q, 50)


def test_follow_hold_roundtrip(tmp_path):
    from app.core.mask import hold_changes
    pr = Project(video_path="x.mp4", folder=str(tmp_path))
    p = pr.new_person()
    p.manual = {0: [0, 0, 9, 9]}
    _apply(p, hold_changes(p, [1, 2, 3, 4], 10, 20, 100))
    pr.save()
    q = Project.load(pr.project_file, str(tmp_path))
    assert q.persons[0].manual == p.manual
