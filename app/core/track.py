"""추적: ByteTrack 방식 2단계 매칭 + 등속 예측, 옵티컬 플로우 단일 박스 추적."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def visible_ratio(b, w, h) -> float:
    x0, y0 = max(0, b[0]), max(0, b[1])
    x1, y1 = min(w, b[0] + b[2]), min(h, b[1] + b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0) / max(1.0, b[2] * b[3])


class Track:
    _next = 1

    def __init__(self, f, box, score, det_ref=None):
        self.id = Track._next
        Track._next += 1
        self.boxes: dict[int, list] = {}       # frame -> [x,y,w,h,score]
        self.det_refs: dict[int, int] = {}     # frame -> detection index
        self.v = np.zeros(4, np.float32)       # cx,cy,w,h 속도(프레임당)
        self.state = np.array(self._c(box), np.float32)
        self.last = f
        self.hits = 0
        self.update(f, box, score, det_ref)

    @staticmethod
    def _c(b):
        return [b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]]

    def predict(self, f) -> list:
        dt = f - self.last
        s = self.state + self.v * dt
        w, h = max(2.0, s[2]), max(2.0, s[3])
        return [s[0] - w / 2, s[1] - h / 2, w, h]

    def update(self, f, box, score, det_ref=None):
        c = np.array(self._c(box), np.float32)
        if self.hits > 0:
            dt = max(1, f - self.last)
            nv = (c - self.state) / dt
            self.v = 0.6 * self.v + 0.4 * nv if self.hits > 1 else nv
        self.state = c
        self.last = f
        self.hits += 1
        self.boxes[f] = [float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)]
        if det_ref is not None:
            self.det_refs[f] = det_ref


def _cost(pred, det) -> float:
    i = iou(pred, det)
    size = max(pred[2], pred[3], det[2], det[3])
    d = np.hypot(pred[0] + pred[2] / 2 - det[0] - det[2] / 2, pred[1] + pred[3] / 2 - det[1] - det[3] / 2) / max(1.0, size)
    sr = abs(np.log(max(1.0, det[3]) / max(1.0, pred[3])))
    if i < 0.05 and d > 0.9:
        return 1e6
    if sr > 0.7:
        return 1e6
    return (1 - i) + 0.5 * min(d, 1.5) + 0.3 * sr


class ByteTracker:
    def __init__(self, high: float = 0.7, low: float = 0.45, max_lost: int = 15, min_hits: int = 2):
        self.high, self.low, self.max_lost, self.min_hits = high, low, max_lost, min_hits
        self.active: list[Track] = []
        self.done: list[Track] = []

    def _match(self, tracks, dets, f):
        if not tracks or not len(dets):
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = np.array([[_cost(t.predict(f), d[:4]) for d in dets] for t in tracks])
        r, c = linear_sum_assignment(C)
        m = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e5]
        mt = {i for i, _ in m}
        md = {j for _, j in m}
        return m, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(dets)) if j not in md]

    def step(self, f: int, dets: np.ndarray):
        """dets: (N, >=5) x,y,w,h,...,score(마지막 열)"""
        if len(dets):
            sc = dets[:, -1]
            hi_idx = np.where(sc >= self.high)[0]
            lo_idx = np.where((sc < self.high) & (sc >= self.low))[0]
        else:
            hi_idx = lo_idx = np.array([], int)
        hi = dets[hi_idx] if len(hi_idx) else np.zeros((0, 5))
        lo = dets[lo_idx] if len(lo_idx) else np.zeros((0, 5))
        tracks = self.active
        m1, ut, ud = self._match(tracks, hi, f)
        for i, j in m1:
            tracks[i].update(f, hi[j][:4], hi[j][-1], int(hi_idx[j]))
        rem = [tracks[i] for i in ut]
        m2, ut2, _ = self._match(rem, lo, f)
        for i, j in m2:
            rem[i].update(f, lo[j][:4], lo[j][-1], int(lo_idx[j]))
        # 새 트랙: 매칭 안 된 고신뢰 감지
        for j in ud:
            self.active.append(Track(f, hi[j][:4], hi[j][-1], int(hi_idx[j])))
        keep = []
        for t in self.active:
            if f - t.last > self.max_lost:
                self.done.append(t)
            else:
                keep.append(t)
        self.active = keep

    def finish(self, min_len: int = 1) -> list[Track]:
        self.done.extend(self.active)
        self.active = []
        return [t for t in self.done if len(t.boxes) >= min_len]


class FlowBoxTracker:
    """피라미드 Lucas-Kanade 로 박스를 프레임 간 이동. 화면 밖으로 나간 부분은 '가상 박스'로 유지."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def step(self, g0: np.ndarray, g1: np.ndarray, box) -> tuple[list | None, float]:
        """g0 에서 box 를 g1 으로 이동. 반환 (새 박스, 신뢰도 0~1)."""
        h, w = g0.shape[:2]
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(w, box[0] + box[2])), int(min(h, box[1] + box[3]))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None, 0.0
        mask = np.zeros_like(g0)
        mask[y0:y1, x0:x1] = 255
        pts = cv2.goodFeaturesToTrack(g0, maxCorners=60, qualityLevel=0.01, minDistance=3, mask=mask)
        if pts is None or len(pts) < 4:
            return None, 0.0
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **self.lk)
        if p1 is None:
            return None, 0.0
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **self.lk)
        fb = np.linalg.norm((pts - p0r).reshape(-1, 2), axis=1)
        ok = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.5)
        if ok.sum() < 4:
            return None, 0.0
        d = (p1 - pts).reshape(-1, 2)[ok]
        dx, dy = np.median(d[:, 0]), np.median(d[:, 1])
        conf = ok.sum() / len(pts)
        return [box[0] + float(dx), box[1] + float(dy), box[2], box[3]], float(conf)


def global_motion(g0: np.ndarray, g1: np.ndarray, exclude=None) -> np.ndarray | None:
    """화면 전체(카메라) 이동량 (dx, dy) — box 영역은 제외. 특징점이 부족하면 None."""
    mask = np.full_like(g0, 255)
    if exclude is not None:
        x0, y0 = int(max(0, exclude[0])), int(max(0, exclude[1]))
        x1, y1 = int(max(0, exclude[0] + exclude[2])), int(max(0, exclude[1] + exclude[3]))
        mask[y0:y1, x0:x1] = 0
    pts = cv2.goodFeaturesToTrack(g0, maxCorners=120, qualityLevel=0.01, minDistance=12, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(21, 21), maxLevel=3)
    if p1 is None:
        return None
    ok = st.reshape(-1) == 1
    if ok.sum() < 8:
        return None
    d = (p1 - pts).reshape(-1, 2)[ok]
    return np.median(d, 0)


def to_gray(img: np.ndarray, scale: float) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return g
