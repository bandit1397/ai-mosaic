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


@pytest.mark.parametrize("method", ["pixel", "blur", "solid"])
@pytest.mark.parametrize("shape", ["rect", "ellipse"])
def test_render_partially_outside(method, shape):
    img = np.random.default_rng(0).integers(0, 255, (100, 160, 3), dtype=np.uint8)
    out = apply_mosaic(img, [[-30, -20, 60, 60, "ext"], [140, 80, 50, 50, "det"]], Style(method=method, shape=shape))
    assert out.shape == img.shape and not np.array_equal(out, img)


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
