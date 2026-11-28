"""최종 박스 결정(수동 > 자동, 키프레임 보간), 모자이크 렌더링, 타임라인 상태 계산."""
from __future__ import annotations

import cv2
import numpy as np

from .project import (EST_SRC, GREEN, GREY, NONE, ORANGE, RANK_STATE, RED, SRC_STATE, STALE, STALE_SEC,
                      STATE_RANK, Person, Project, Style, nearest_keys)
from .track import iou

MAX_MANUAL_INTERP = 100000  # 수동 키프레임 보간 최대 간격(프레임)


def person_boxes(p: Person, f: int) -> list[list]:
    """해당 프레임의 최종 박스 목록 [[x,y,w,h,src], ...]"""
    if f in p.manual:
        b = p.manual[f]
        return [] if b is None else [[*b[:4], "manual"]]
    auto = p.auto.get(f)
    if auto:
        return [[*b[:4], b[4]] for b in auto]
    keys = p.manual_keys()
    if len(keys) >= 2:
        a, b = nearest_keys(keys, f)
        if a is not None and b is not None and a != b and b - a <= MAX_MANUAL_INTERP:
            ba, bb = p.manual[a], p.manual[b]
            if ba is not None and bb is not None:
                # 사이에 자동 박스가 있는 사람은 보간하지 않음(자동 우선)
                if not p.auto or not any(a < k < b for k in _auto_keys_between(p, a, b)):
                    t = (f - a) / (b - a)
                    return [[ba[i] + (bb[i] - ba[i]) * t for i in range(4)] + ["manual"]]
    return []


def _auto_keys_between(p: Person, a: int, b: int):
    if b - a < 2000:
        return (k for k in range(a + 1, b) if k in p.auto)
    return (k for k in p.auto if a < k < b)


def render_boxes(pr: Project, f: int) -> list[list]:
    """모자이크할 박스 (선택 인물 + 교차 시 보수적 처리)."""
    sel, other = [], []
    for p in pr.persons:
        bs = person_boxes(p, f)
        (sel if p.selected else other).extend(bs)
    if pr.settings.cross_safe and sel and other:
        for o in other:
            if any(iou(o, s) > 0.15 for s in sel):
                sel.append(o)
    return sel


def padded(b, pad_pct: float):
    x, y, w, h = b[:4]
    px, py = w * pad_pct / 100 / 2, h * pad_pct / 100 / 2
    return x - px, y - py, w + 2 * px, h + 2 * py


def apply_mosaic(img: np.ndarray, boxes: list, st: Style, inplace: bool = False) -> np.ndarray:
    out = img if inplace else img.copy()
    H, W = out.shape[:2]
    for b in boxes:
        x, y, w, h = padded(b, st.padding)
        x0, y0 = int(max(0, np.floor(x))), int(max(0, np.floor(y)))
        x1, y1 = int(min(W, np.ceil(x + w))), int(min(H, np.ceil(y + h)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        roi = out[y0:y1, x0:x1]
        size = max(w, h)
        if st.method == "solid":
            eff = np.empty_like(roi)
            eff[:] = st.color[::-1] if len(st.color) == 3 else (0, 0, 0)
        elif st.method == "blur":
            k = int(size * (0.15 + 0.5 * st.strength / 100)) | 1
            k = max(3, k)
            eff = cv2.GaussianBlur(cv2.GaussianBlur(roi, (k, k), 0), (k, k), 0)
        else:
            nblocks = 20 - 16 * st.strength / 100     # 얼굴 한 변을 몇 칸으로 나눌지 (4~20)
            block = max(2.0, size / nblocks)
            sw, sh = max(1, int(round(roi.shape[1] / block))), max(1, int(round(roi.shape[0] / block)))
            eff = cv2.resize(cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA),
                             (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        if st.shape == "ellipse":
            m = np.zeros(roi.shape[:2], np.uint8)
            cx, cy = x + w / 2 - x0, y + h / 2 - y0
            cv2.ellipse(m, (int(cx), int(cy)), (int(w / 2), int(h / 2)), 0, 0, 360, 255, -1)
            roi[m > 0] = eff[m > 0]
        else:
            roi[:] = eff
    return out


def _stale_frames(p: Person, n: int, lim: int) -> list:
    """얼굴 감지(det/trk)에서 lim 프레임 넘게 떨어진 추정 박스 프레임 (v0.2)."""
    dets = np.array(sorted(f for f, bs in p.auto.items() if any(b[4] in ("det", "trk") for b in bs)))
    if not len(dets):
        return []
    est = np.array(sorted(f for f, bs in p.auto.items() if 0 <= f < n and bs and
                          all(b[4] in EST_SRC for b in bs)))
    if not len(est):
        return []
    i = np.searchsorted(dets, est)
    d = np.minimum(np.abs(est - dets[np.clip(i - 1, 0, len(dets) - 1)]), np.abs(dets[np.clip(i, 0, len(dets) - 1)] - est))
    return est[d > lim].tolist()


def status_arrays(pr: Project, n: int, fps: float = 30.0) -> dict[int, np.ndarray]:
    """인물별 프레임 상태 배열 (0 없음, 1 녹, 2 주황, 3 빨강, 4 회색, 5 보라=감지에서 먼 추정)."""
    res = {}
    lim = int(STALE_SEC * fps)
    for p in pr.persons:
        a = np.zeros(n, np.uint8)
        for f, bs in p.auto.items():
            if 0 <= f < n and bs:
                a[f] = max(SRC_STATE.get(b[4], ORANGE) for b in bs) if bs else 0
        for f in _stale_frames(p, n, lim):
            a[f] = STALE
        lo, hi = p.span()
        # 등장 구간 안의 짧은 공백 = 감지 누락 의심(빨강)
        if lo is not None and p.auto:
            fs = sorted(p.auto)
            for a0, a1 in zip(fs, fs[1:]):
                if 1 < a1 - a0 <= 90:
                    a[a0 + 1:a1] = RED
        keys = p.manual_keys()
        if keys:
            for i, k in enumerate(keys):
                if 0 <= k < n:
                    a[k] = GREEN if p.manual[k] is not None else NONE
            for k0, k1 in zip(keys, keys[1:]):
                if p.manual[k0] is not None and p.manual[k1] is not None:
                    seg = a[k0 + 1:k1]
                    seg[seg == NONE] = GREEN
                    seg[seg == RED] = GREEN
                    seg[seg == STALE] = GREEN
        if not p.selected:
            a[a > 0] = GREY
        res[p.id] = a
    return res


def overall(stat: dict[int, np.ndarray], pr: Project, n: int) -> np.ndarray:
    # 상태 → 우선순위 (없음 < 회색 < 녹 < 주황 < 보라 < 빨강)
    to_rank = np.array(STATE_RANK, np.uint8)     # 인덱스 = 상태값
    to_state = np.array(RANK_STATE, np.uint8)
    r = np.zeros(n, np.uint8)
    for p in pr.persons:
        if p.selected:
            r = np.maximum(r, to_rank[stat[p.id]])
    for f, *_ in pr.issues:
        if 0 <= f < n:
            r[f] = STATE_RANK[RED]
    return to_state[r]
