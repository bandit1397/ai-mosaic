"""합성 영상 평가: 노출 프레임 수(최우선 0), 첫 등장 지연, 인물 매칭."""
from __future__ import annotations

import numpy as np

from app.core.mask import padded, render_boxes
from app.core.track import iou
from tests.synth import visible_mask


def match_persons(persons, gt):
    """GT 인물 → 가장 많이 겹치는 인물 ID 목록 (여러 인물로 쪼개졌을 수 있음)."""
    res = {k: set() for k in gt}
    for p in persons:
        best, bs = None, 0
        for k, boxes in gt.items():
            sc = sum(1 for f, bl in p.auto.items() for b in bl
                     if f < len(boxes) and boxes[f] is not None and iou(b, boxes[f]) > 0.2)
            if sc > bs:
                best, bs = k, sc
        if best is not None:
            res[best].add(p.id)
    return res


def exposure(pr, gt_boxes, min_frac=0.25, pad=None):
    """노출 프레임: 보이는 얼굴 면적이 전체 얼굴의 min_frac 이상인데, 그중 20% 이상이 모자이크 밖."""
    W, H = 960, 540
    bad = []
    pad = pr.style.padding if pad is None else pad
    for f, g in enumerate(gt_boxes):
        if g is None:
            continue
        vis = visible_mask(g)
        area = g[2] * g[3]
        nv = vis.sum()
        if nv < min_frac * area:
            continue
        cov = np.zeros_like(vis)
        for b in render_boxes(pr, f):
            x, y, w, h = padded(b, pad)
            x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
            if x1 > x0 and y1 > y0:
                cov[y0:y1, x0:x1] = True
        unc = (vis & ~cov).sum() / nv
        if unc > 0.2:
            bad.append((f, round(float(unc), 2)))
    return bad


def first_visible(gt_boxes, min_frac=0.05):
    for f, g in enumerate(gt_boxes):
        if g is not None and visible_mask(g).sum() >= min_frac * g[2] * g[3]:
            return f
    return None


def stale_frames(pr, gt_boxes, allow: int):
    """얼굴이 마지막으로 보인 뒤 allow 프레임이 지났는데 남아 있는 모자이크 프레임 목록."""
    vis = [f for f, g in enumerate(gt_boxes) if g is not None]
    if not vis:
        return []
    last = vis[-1]
    return [f for f in range(last + allow + 1, len(gt_boxes)) if render_boxes(pr, f)]
