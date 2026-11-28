"""잔여 얼굴 검사 (v0.2): 원본 영상에서 얼굴 감지를 다시 실행해, 모자이크 영역 밖에 남는 얼굴을 찾는다.
추정 박스를 줄인 뒤 새 노출이 생기지 않았는지 보는 안전장치.

주의: 모자이크된 '결과' 영상에 감지를 돌리면 픽셀 모자이크도 얼굴로 감지되므로(강도 70 기준 다수)
      의미가 없다. 그래서 '원본'에서 감지하고, 프로젝트의 모자이크 영역(여백 포함)으로 덮이는지 계산한다.

사용:
  .venv\\Scripts\\python.exe scripts\\check_output.py <project.json> [--compare 이전project.json]
                                                    [--score 0.5] [--stride 1] [--video 원본.mp4]
판정:
  - 얼굴 면적의 50% 이상이 모자이크 영역 밖 → '모자이크 밖 얼굴' (제외 인물·포스터 얼굴도 포함되므로 목록 확인)
  - --compare: 이전 프로젝트에서는 덮였는데 이번에는 밖에 있는 얼굴 = '새 노출 의심' (0 이어야 함)
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from app.core.detect import FaceDetector  # noqa: E402
from app.core.mask import padded, render_boxes  # noqa: E402
from app.core.media import iter_frames, probe  # noqa: E402
from app.core.project import Project  # noqa: E402


def covered(pr: Project, f: int, box, W: int, H: int) -> float:
    """얼굴 박스 중 모자이크 영역(여백 포함)에 덮인 비율."""
    x, y, w, h = box
    x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
    if x1 <= x0 or y1 <= y0:
        return 1.0
    m = np.zeros((y1 - y0, x1 - x0), bool)
    for b in render_boxes(pr, f):
        bx, by, bw, bh = padded(b, pr.style.padding)
        a0, b0 = int(max(x0, bx)) - x0, int(max(y0, by)) - y0
        a1, b1 = int(min(x1, bx + bw)) - x0, int(min(y1, by + bh)) - y0
        if a1 > a0 and b1 > b0:
            m[b0:b1, a0:a1] = True
    return float(m.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    pr = Project.load(a.project, os.path.dirname(a.project))
    old = Project.load(a.compare, os.path.dirname(a.compare)) if a.compare else None
    info = probe(a.video or pr.video_path)
    W, H = info.width, info.height
    fd = FaceDetector(score=a.score)
    outside, new = [], []
    for i, img, _ in iter_frames(info, 0):
        if i % a.stride:
            continue
        for r in fd.detect(img):
            box = [float(v) for v in r[:4]]
            c = covered(pr, i, box, W, H)
            if c < 0.5:
                outside.append((i, [round(v) for v in box], round(float(r[14]), 2), round(c, 2)))
                if old is not None and covered(old, i, box, W, H) >= 0.5:
                    new.append(outside[-1])
    print(f"검사 프레임 {(info.frame_count + a.stride - 1) // a.stride} (간격 {a.stride}), 감지 임계값 {a.score}")
    fr = sorted({o[0] for o in outside})
    print(f"모자이크 밖 얼굴: {len(outside)}건 / {len(fr)}프레임 (제외 인물·포스터 얼굴 포함 — 확인용)")
    if old is not None:
        print(f"새 노출 의심 (이전 결과에서는 덮였음): {len(new)}건")
        for o in new[:100]:
            print(f"  프레임 {o[0]} 박스 {o[1]} 점수 {o[2]} 덮임 {o[3]}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
