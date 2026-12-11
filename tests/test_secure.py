"""v0.5: 복원 방지 모자이크 + 시간 고정."""
import numpy as np

from app.core.mask import (SECURE_STEP, SecureMosaic, apply_mosaic, box_rect, eff_padding, render_frame,
                           secure_blocks, secure_colors)
from app.core.project import Person, Project, Style

W, H, FPS = 320, 240, 10.0
BOX = [100, 60, 80, 100]


def _frames(n=60, seed=0):
    r = np.random.default_rng(seed)
    return [r.integers(0, 256, (H, W, 3), dtype=np.uint8) for _ in range(n)]


def _pr(hold=2.0, n=60, move=False):
    pr = Project(video_path="x.mp4", folder=".")
    p = Person(id=1)
    p.auto = {f: [[BOX[0] + (f if move else 0), BOX[1], BOX[2], BOX[3], "det", 0.9]] for f in range(n)}
    pr.persons = [p]
    pr.style = Style(method="secure", strength=70, padding=25, hold_sec=hold)
    return pr


def test_blocks_and_quantization():
    assert [secure_blocks(s) for s in (0, 50, 100)] == [6, 5, 4]
    img = _frames(1)[0]
    c = secure_colors(img, (0, 0, 120, 60), 6)
    assert c.shape == (3, 6, 3)                                  # 긴 변 6칸, 짧은 변 비례
    assert np.all(c % SECURE_STEP == SECURE_STEP // 2)           # 16단계 양자화


def test_min_padding_enforced():
    st0 = Style(method="secure", padding=0)
    assert eff_padding(st0) == 25 and eff_padding(Style(method="pixel", padding=0)) == 0
    assert box_rect(BOX, st0, W, H) == box_rect(BOX, Style(method="secure", padding=25), W, H)


def test_time_hold_constant_within_window():
    fr = _frames()
    pr = _pr(hold=2.0)                                           # 2초 = 20프레임
    sec = SecureMosaic(pr, FPS, lambda g: fr[g], seed=1)
    out = [sec.render(fr[f], f) for f in range(45)]
    x0, y0, x1, y1 = box_rect(BOX, pr.style, W, H)
    roi = [o[y0:y1, x0:x1] for o in out]
    assert all(np.array_equal(roi[0], roi[f]) for f in range(20))        # 화면이 바뀌어도 칸 색 그대로
    assert not np.array_equal(roi[19], roi[20])                         # 다음 구간에서 한 번 바뀜
    assert all(np.array_equal(roi[20], roi[f]) for f in range(20, 40))
    # 박스 밖은 원본 그대로
    assert np.array_equal(out[5][:, :x0], fr[5][:, :x0])


def test_random_access_equals_sequential():
    fr = _frames()
    pr = _pr(hold=2.0, move=True)
    seq = SecureMosaic(pr, FPS, lambda g: fr[g], seed=7)
    a = [seq.render(fr[f], f) for f in range(30)]
    jump = SecureMosaic(pr, FPS, lambda g: fr[g], seed=7)          # 미리보기처럼 중간으로 바로 이동
    assert np.array_equal(jump.render(fr[27], 27), a[27])
    assert np.array_equal(jump.render(fr[13], 13), a[13])


def test_info_does_not_accumulate_over_frames():
    """구간 안 모든 프레임의 결과가 같으므로 프레임을 모아도 서로 다른 관측은 구간당 1개."""
    fr = _frames()
    pr = _pr(hold=3.0, move=True)
    sec = SecureMosaic(pr, FPS, lambda g: fr[g], seed=3)
    distinct = set()
    for f in range(60):
        o = sec.render(fr[f], f)
        x0, y0, x1, y1 = box_rect(pr.persons[0].auto[f][0], pr.style, W, H)
        distinct.add(o[y0:y1, x0:x1].tobytes())                   # 박스가 움직여도 칸 그림은 같음
    assert len(distinct) == 2                                   # 60프레임(6초) / 3초 구간 = 2


def test_seed_changes_pattern_and_fallback_works():
    fr = _frames(1)
    pr = _pr()
    a = SecureMosaic(pr, FPS, lambda g: fr[g]).render(fr[0], 0)
    b = SecureMosaic(pr, FPS, lambda g: fr[g]).render(fr[0], 0)
    assert not np.array_equal(a, b)                              # 씨앗은 매번 새로
    c = render_frame(pr, fr[0], 0, None)                         # 시간 고정 없이(대체 경로)
    x0, y0, x1, y1 = box_rect(BOX, pr.style, W, H)
    assert np.all(c[y0:y1, x0:x1] % SECURE_STEP == SECURE_STEP // 2)
    assert np.array_equal(apply_mosaic(fr[0], [BOX], pr.style), c)
