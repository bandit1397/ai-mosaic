"""AI 분석 파이프라인 (멀티 패스).

Pass 1  프레임별 감지: 얼굴(YuNet) + 사람(YOLOX) + 얼굴 특징(SFace)  → 캐시(중단 후 재개)
Pass 2  ByteTrack 정방향 추적 → 얼굴 트랙렛 / 사람 트랙렛
Pass 3  트랙렛 양끝 확장: 역방향·정방향 옵티컬 플로우 + 가장자리 외삽 (부분 등장/퇴장)
Pass 4  트랙렛 연결(가림·재등장): 얼굴 특징 + 운동 예측, 헝가리안 매칭
Pass 5  인물 클러스터링 (동시 등장 금지 제약)
Pass 6  전신 기반 머리 추정, 공백 보간, 시간 여유, 대표 썸네일
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import defaultdict
from dataclasses import asdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import FaceDetector, FaceEmbedder, PersonDetector
from .media import VideoInfo, VideoReader, iter_frames
from .project import AnalysisSettings, Person, Project
from .track import ByteTracker, FlowBoxTracker, Track, iou, to_gray, visible_ratio


class Cancelled(Exception):
    pass


def _key(info: VideoInfo, s: AnalysisSettings) -> str:
    d = dict(path=os.path.abspath(info.path), n=info.frame_count, size=os.path.getsize(info.path),
             fs=s.face_score, ms=s.max_side, tile=s.tile, ps=s.person_stride, es=s.embed_stride)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ Pass 1
def detect_all(info: VideoInfo, s: AnalysisSettings, cache_dir: str | None, progress, cancelled):
    key = _key(info, s)
    cache = os.path.join(cache_dir, f"det_{key}.pkl") if cache_dir else None
    faces, embeds, bodies, start = {}, {}, {}, 0
    if cache and os.path.exists(cache):
        try:
            with open(cache, "rb") as fp:
                faces, embeds, bodies, start = pickle.load(fp)
        except Exception:
            faces, embeds, bodies, start = {}, {}, {}, 0
    n = info.frame_count
    if start >= n:
        return faces, embeds, bodies
    fd = FaceDetector(score=s.face_score, max_side=s.max_side, tile=s.tile)
    em = FaceEmbedder()
    pdx = PersonDetector()

    def checkpoint(nxt):
        if cache:
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache + ".tmp", "wb") as fp:
                pickle.dump((faces, embeds, bodies, nxt), fp)
            os.replace(cache + ".tmp", cache)

    last = start
    for i, img, _ in iter_frames(info, start):
        if cancelled():
            checkpoint(i)
            raise Cancelled()
        f = fd.detect(img)
        faces[i] = f
        if i % s.embed_stride == 0 or i == n - 1:
            for j, row in enumerate(f):
                if row[2] >= 24 and row[3] >= 24 and row[14] >= 0.6 and visible_ratio(row, info.width, info.height) > 0.95:
                    e = em.embed(img, row)
                    if e is not None:
                        embeds[(i, j)] = e
        if i % s.person_stride == 0 or i == n - 1:
            bodies[i] = pdx.detect(img)
        last = i
        if i % 10 == 0:
            progress(0.70 * (i + 1) / n, f"[1/6] 얼굴·사람 감지 {i + 1}/{n} 프레임")
        if i % 300 == 299:
            checkpoint(i + 1)
    checkpoint(n)
    return faces, embeds, bodies


# ------------------------------------------------------------------ 보조
class Tracklet:
    def __init__(self, t: Track, embeds: dict):
        self.boxes: dict[int, list] = {}    # frame -> [x,y,w,h,src,conf]
        self.det_frames = sorted(t.boxes)
        self.s0, self.e0 = self.det_frames[0], self.det_frames[-1]
        es = []
        for f, b in t.boxes.items():
            self.boxes[f] = [b[0], b[1], b[2], b[3], "det" if b[4] >= 0.7 else "trk", b[4]]
            j = t.det_refs.get(f)
            if j is not None and (f, j) in embeds:
                es.append((f, embeds[(f, j)]))
        self.embeds = es
        self.max_score = max(b[4] for b in t.boxes.values())
        self._stabilize()

    def _stabilize(self, k: int = 15):
        """부분 가림·가장자리로 감지 박스가 갑자기 작아지면, 직전 안정 크기 박스와 합집합으로 확대."""
        hist_w, hist_h = [], []
        for f in self.det_frames:
            b = self.boxes[f]
            if len(hist_h) >= 3:
                mw, mh = float(np.median(hist_w[-k:])), float(np.median(hist_h[-k:]))
                if b[3] < 0.8 * mh or b[2] < 0.8 * mw:
                    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                    x0 = min(b[0], cx - mw / 2); y0 = min(b[1], cy - mh / 2)
                    x1 = max(b[0] + b[2], cx + mw / 2); y1 = max(b[1] + b[3], cy + mh / 2)
                    self.boxes[f] = [x0, y0, x1 - x0, y1 - y0, b[4], b[5]]
                    continue      # 작아진 박스는 기준 크기에 반영하지 않음
            hist_w.append(b[2]); hist_h.append(b[3])

    def emb(self, where: str = "all"):
        if not self.embeds:
            return None
        es = self.embeds
        if where == "head":
            es = es[:8]
        elif where == "tail":
            es = es[-8:]
        m = np.mean([e for _, e in es], 0)
        nn = np.linalg.norm(m)
        return m / nn if nn > 0 else None

    def vel(self, end: str, k: int = 6):
        fs = self.det_frames
        if len(fs) < 2:
            return np.zeros(4)
        if end == "head":
            a, b = fs[0], fs[min(len(fs) - 1, k)]
        else:
            a, b = fs[max(0, len(fs) - 1 - k)], fs[-1]
        ba, bb = np.array(self.boxes[a][:4]), np.array(self.boxes[b][:4])
        return (bb - ba) / max(1, b - a)


def _center(b):
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


# ------------------------------------------------------------------ Pass 3
def extend_tracklets(info: VideoInfo, tls: list[Tracklet], faces: dict, s: AnalysisSettings, progress, cancelled):
    W, H = info.width, info.height
    E = max(3, int(s.ext_sec * info.fps))
    scale = min(1.0, 960 / max(W, H))
    flow = FlowBoxTracker()
    reader = VideoReader(info, cache_size=E + 8)
    # 다른 '유효 트랙렛'의 감지 박스 (잡음 감지는 제외)
    owner = defaultdict(list)
    for ti, t in enumerate(tls):
        for f in t.det_frames:
            owner[f].append((ti, t.boxes[f][:4]))
    try:
        for ti, t in enumerate(tls):
            if cancelled():
                raise Cancelled()
            progress(0.72 + 0.13 * ti / max(1, len(tls)), f"[3/6] 부분 등장·퇴장 역/정방향 추적 {ti + 1}/{len(tls)}")
            for direction in (-1, +1):
                f0 = t.s0 if direction < 0 else t.e0
                lim = max(0, f0 - E) if direction < 0 else min(info.frame_count - 1, f0 + E)
                if lim == f0:
                    continue
                a, b = (lim, f0) if direction < 0 else (f0, lim)
                frames = reader.get_range(a, b)
                order = list(range(len(frames)))[::-1] if direction < 0 else list(range(len(frames)))
                grays = {}
                box = [v * scale for v in t.boxes[f0][:4]]
                prev_k = order[0]
                stopped_near_edge = False
                for k in order[1:]:
                    f = a + k
                    if prev_k not in grays:
                        grays[prev_k] = to_gray(frames[prev_k], scale)
                    grays[k] = to_gray(frames[k], scale)
                    nb, conf = flow.step(grays[prev_k], grays[k], box)
                    prev_k = k
                    if nb is None or conf < 0.35:
                        stopped_near_edge = visible_ratio([v / scale for v in box], W, H) < 0.98 or \
                            _near_edge([v / scale for v in box], W, H)
                        break
                    full = [v / scale for v in nb]
                    vis = visible_ratio(full, W, H)
                    if vis < 0.03:
                        break
                    # 다른 감지와 부딪히면(다른 트랙렛 영역) 중단 → 연결 단계에서 처리
                    if f in owner and f not in t.boxes:
                        if any(oi != ti and iou(full, d) > 0.3 for oi, d in owner[f]):
                            break
                    if f not in t.boxes:
                        t.boxes[f] = [*full, "flow", conf]
                    box = nb
                    grays.pop(k - 2 * direction, None)
                else:
                    stopped_near_edge = _near_edge([v / scale for v in box], W, H)
                # 가장자리 외삽: 화면 밖으로 완전히 나갈 때까지 등속 연장
                if stopped_near_edge:
                    _extrapolate(t, direction, E, W, H, info.frame_count)
    finally:
        reader.close()


def _near_edge(b, W, H, m=0.6):
    return b[0] < b[2] * m or b[1] < b[3] * m or b[0] + b[2] > W - b[2] * m or b[1] + b[3] > H - b[3] * m


def _extrapolate(t: Tracklet, direction: int, E: int, W, H, n):
    fs = sorted(t.boxes)
    edge_f = fs[0] if direction < 0 else fs[-1]
    ref = fs[:8] if direction < 0 else fs[-8:]
    if len(ref) >= 2:
        fa, fb = ref[0], ref[-1]          # 시간 순방향 속도
        v = (np.array(t.boxes[fb][:4]) - np.array(t.boxes[fa][:4])) / max(1, fb - fa)
    else:
        v = np.zeros(4)
    # 이동이 거의 없으면 가장 가까운 화면 경계 방향으로 천천히 이동한다고 가정
    b = np.array(t.boxes[edge_f][:4], float)
    speed = np.hypot(v[0], v[1])
    if speed < 0.5:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        d = [cx, W - cx, cy, H - cy]
        k = int(np.argmin(d))
        u = [(-1, 0), (1, 0), (0, -1), (0, 1)][k]
        sp = max(1.0, b[2] * 0.05)
        v = np.array([u[0] * sp, u[1] * sp, 0, 0]) * (1 if direction > 0 else -1)
    step = v * direction
    step[2:] = 0
    grow = 1.0
    for i in range(1, E + 1):
        f = edge_f + i * direction
        if f < 0 or f >= n:
            break
        b = b + step
        grow = min(1.35, grow + 0.02)
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        w2, h2 = b[2] * grow, b[3] * grow
        nb = [cx - w2 / 2, cy - h2 / 2, w2, h2]
        if visible_ratio(nb, W, H) <= 0.0:
            break
        if f not in t.boxes:
            t.boxes[f] = [*nb, "ext", 0.3]


# ------------------------------------------------------------------ Pass 4
def stitch(tls: list[Tracklet], fps: float, s: AnalysisSettings):
    G = int(s.stitch_gap_sec * fps)
    nA = len(tls)
    C = np.full((nA, nA), 1e6)
    for i, A in enumerate(tls):
        ea = A.emb("tail")
        va = A.vel("tail")
        ba = np.array(A.boxes[A.e0][:4])
        for j, B in enumerate(tls):
            gap = B.s0 - A.e0
            if i == j or gap <= 0 or gap > G:
                continue
            bb = np.array(B.boxes[B.s0][:4])
            pred = ba + va * min(gap, fps)         # 긴 가림은 속도 외삽을 1초로 제한
            size = max(ba[2], ba[3], bb[2], bb[3])
            dm = np.linalg.norm(_center(pred) - _center(bb)) / size / (1 + gap / fps)
            sr = abs(np.log(bb[3] / max(1, ba[3])))
            eb = B.emb("head")
            if ea is not None and eb is not None:
                sim = float(ea @ eb)
                if sim < 0.30 or dm > 6:
                    continue
                c = (1 - sim) + 0.15 * min(dm, 4) + 0.3 * sr
            else:
                if dm > 1.2 or sr > 0.6 or gap > fps * 1.5:
                    continue
                c = 0.75 + 0.3 * dm + 0.3 * sr
            C[i, j] = c
    links = []
    if nA:
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            if C[i, j] < 1e5:
                links.append((i, j, float(C[i, j])))
    nxt = {i: j for i, j, _ in links}
    prv = {j: i for i, j, _ in links}
    review = {(i, j) for i, j, cst in links if cst > 0.75}
    chains = []
    for i in range(nA):
        if i in prv:
            continue
        ch = [i]
        while ch[-1] in nxt:
            ch.append(nxt[ch[-1]])
        chains.append(ch)
    return chains, review


# ------------------------------------------------------------------ Pass 5
def cluster(chains, tls: list[Tracklet], s: AnalysisSettings):
    groups = []
    for ch in chains:
        es = [e for t in ch for _, e in tls[t].embeds]
        m = np.mean(es, 0) if es else None
        if m is not None:
            m /= max(1e-6, np.linalg.norm(m))
        det = set().union(*[set(tls[t].det_frames) for t in ch])
        groups.append({"chains": [ch], "emb": m, "n": len(es), "det": det})
    while True:
        best, bi, bj = s.cluster_sim, -1, -1
        for i in range(len(groups)):
            gi = groups[i]
            if gi["emb"] is None:
                continue
            for j in range(i + 1, len(groups)):
                gj = groups[j]
                if gj["emb"] is None:
                    continue
                sim = float(gi["emb"] @ gj["emb"])
                if sim > best and len(gi["det"] & gj["det"]) <= 2:
                    best, bi, bj = sim, i, j
        if bi < 0:
            break
        gi, gj = groups[bi], groups[bj]
        m = gi["emb"] * gi["n"] + gj["emb"] * gj["n"]
        gi["emb"] = m / max(1e-6, np.linalg.norm(m))
        gi["n"] += gj["n"]
        gi["chains"] += gj["chains"]
        gi["det"] |= gj["det"]
        groups.pop(bj)
    return groups


# ------------------------------------------------------------------ Pass 6
def _interp_box(b0, b1, t):
    return [b0[i] + (b1[i] - b0[i]) * t for i in range(4)]


def body_head_fill(boxes: dict, body_tracks: list, n: int):
    """얼굴이 안 보이는 프레임에서 연결된 전신 박스로 머리 위치 추정."""
    face_frames = [f for f, b in boxes.items() if b[4] in ("det", "trk")]
    if len(face_frames) < 3:
        return
    best = None
    need = max(5, int(0.3 * len(face_frames)))
    for bt in body_tracks:
        rel = []
        for f in face_frames:
            bb = bt.get(f)
            if bb is None:
                continue
            fb = boxes[f]
            cx, cy = fb[0] + fb[2] / 2, fb[1] + fb[3] / 2
            if bb[0] <= cx <= bb[0] + bb[2] and bb[1] <= cy <= bb[1] + bb[3] * 0.45:
                rel.append(((cx - bb[0]) / bb[2], (cy - bb[1]) / bb[2], fb[2] / bb[2], fb[3] / bb[2]))
        if len(rel) >= need and (best is None or len(rel) > len(best[1])):
            r = np.array(rel)
            if r[:, 0].std() < 0.15 and r[:, 2].std() < 0.15:
                best = (bt, rel)
    if best is None:
        return
    bt, rel = best
    rx, ry, rw, rh = np.median(np.array(rel), 0)
    for f, bb in bt.items():
        if f in boxes or not (0 <= f < n):
            continue
        w, h = rw * bb[2] * 1.15, rh * bb[2] * 1.15
        cx, cy = bb[0] + rx * bb[2], bb[1] + ry * bb[2]
        boxes[f] = [cx - w / 2, cy - h / 2, w, h, "body", 0.4]


def body_tracks_dense(bodies: dict, fps: float) -> list[dict]:
    bt = ByteTracker(high=0.55, low=0.35, max_lost=int(fps), min_hits=2)
    for f in sorted(bodies):
        d = bodies[f]
        bt.step(f, d if len(d) else np.zeros((0, 5)))
    out = []
    for t in bt.finish(min_len=3):
        fs = sorted(t.boxes)
        dense = {}
        for a, b in zip(fs, fs[1:]):
            dense[a] = t.boxes[a][:4]
            if b - a <= 8:
                for k in range(a + 1, b):
                    dense[k] = _interp_box(t.boxes[a], t.boxes[b], (k - a) / (b - a))
        dense[fs[-1]] = t.boxes[fs[-1]][:4]
        out.append(dense)
    return out


def finalize_person(boxes: dict, n: int, fps: float, s: AnalysisSettings, review_gaps: list,
                    extra: dict, body_tracks: list | None = None):
    """공백 보간 → 가림 구간 안전 박스 → 전신 기반 추정 → 시간 여유.
    extra: frame -> [추가 박스...] (한 프레임에 박스 여러 개 = 안전 우선)"""
    fill = int(s.fill_gap_sec * fps)
    fs = sorted(boxes)
    for a, b in zip(fs, fs[1:]):
        g = b - a
        if 1 < g and (g <= fill or (a, b) in review_gaps):
            for k in range(a + 1, b):
                boxes[k] = [*_interp_box(boxes[a], boxes[b], (k - a) / g), "interp", 0.3]
    # 감지(det) 프레임 사이에 추적/추정 박스만 있는 구간(부분 가림) → 보간 박스도 함께 적용
    dets = sorted(f for f, b in boxes.items() if b[4] == "det")
    for a, b in zip(dets, dets[1:]):
        g = b - a
        if 1 < g <= fill:
            for k in range(a + 1, b):
                if boxes.get(k, [0] * 5)[4] in ("flow", "trk", "body", "ext"):
                    extra.setdefault(k, []).append([*_interp_box(boxes[a], boxes[b], (k - a) / g), "interp", 0.3])
    if body_tracks:
        body_head_fill(boxes, body_tracks, n)
    fs = sorted(boxes)
    if not fs:
        return
    runs, st = [], fs[0]
    for a, b in zip(fs, fs[1:]):
        if b != a + 1:
            runs.append((st, a))
            st = b
    runs.append((st, fs[-1]))
    for r0, r1 in runs:
        for k in range(1, s.pad_frames + 1):
            for f, ref in ((r0 - k, r0), (r1 + k, r1)):
                if 0 <= f < n and f not in boxes:
                    b = boxes[ref]
                    g = 1.15
                    boxes[f] = [b[0] - b[2] * (g - 1) / 2, b[1] - b[3] * (g - 1) / 2, b[2] * g, b[3] * g, "pad", 0.2]


# ------------------------------------------------------------------ 전체
def analyze(info: VideoInfo, s: AnalysisSettings, cache_dir: str | None = None,
            thumbs_dir: str | None = None, progress=lambda p, m: None, cancelled=lambda: False) -> list[Person]:
    n, fps = info.frame_count, info.fps
    faces, embeds, bodies = detect_all(info, s, cache_dir, progress, cancelled)

    progress(0.70, "[2/6] 인물 추적(ByteTrack)")
    bt = ByteTracker(high=s.high_score, low=s.face_score, max_lost=max(3, int(fps * 0.5)))
    for f in range(n):
        rows = faces.get(f)
        d = rows[:, [0, 1, 2, 3, 14]] if rows is not None and len(rows) else np.zeros((0, 5))
        bt.step(f, d)
    raw = [t for t in bt.finish() if len(t.boxes) >= 3 or max(b[4] for b in t.boxes.values()) >= 0.8]
    tls = [Tracklet(t, embeds) for t in raw]
    if cancelled():
        raise Cancelled()

    extend_tracklets(info, tls, faces, s, progress, cancelled)

    progress(0.86, "[4/6] 가림·재등장 연결")
    chains, review = stitch(tls, fps, s)
    progress(0.88, "[5/6] 인물 분류")
    groups = cluster(chains, tls, s)

    progress(0.90, "[6/6] 전신 기반 추정·보간·시간 여유")
    btr = body_tracks_dense(bodies, fps)
    persons: list[Person] = []
    misc = Person(id=0, misc=True)
    pid = 1
    groups.sort(key=lambda g: min(min(tls[t].s0 for t in ch) for ch in g["chains"]))
    for g in groups:
        boxes: dict = {}
        review_gaps = []
        for ch in g["chains"]:
            for a, b in zip(ch, ch[1:]):
                if (a, b) in review:
                    review_gaps.append((tls[a].e0, tls[b].s0))
            for t in ch:
                for f, b in tls[t].boxes.items():
                    if f not in boxes or b[4] in ("det", "trk"):
                        boxes[f] = b
        n_det = len(g["det"])
        if n_det < max(4, int(fps * 0.2)) and g["emb"] is None:
            for f, b in boxes.items():
                misc.auto.setdefault(f, []).append(list(b))
            continue
        extra: dict = {}
        finalize_person(boxes, n, fps, s, review_gaps, extra, btr)
        p = Person(id=pid)
        pid += 1
        p.auto = {f: [list(b)] + extra.get(f, []) for f, b in boxes.items()}
        p._best = max(((f, b) for f, b in boxes.items() if b[4] == "det"),
                      key=lambda fb: fb[1][5] * min(fb[1][2], 160), default=None)
        persons.append(p)
    if misc.auto:
        misc.id = pid
        persons.append(misc)
    if thumbs_dir:
        progress(0.97, "대표 썸네일 생성")
        _thumbs(info, persons, thumbs_dir)
    progress(1.0, "분석 완료")
    return persons


def _thumbs(info: VideoInfo, persons: list[Person], folder: str):
    os.makedirs(folder, exist_ok=True)
    r = VideoReader(info, cache_size=4)
    try:
        for p in persons:
            best = getattr(p, "_best", None)
            if best is None:
                fs = sorted(p.auto)
                if not fs:
                    continue
                best = (fs[len(fs) // 2], p.auto[fs[len(fs) // 2]][0])
            f, b = best
            img = r.get(f)
            x, y, w, h = b[:4]
            m = 0.3
            x0, y0 = int(max(0, x - w * m)), int(max(0, y - h * m))
            x1, y1 = int(min(info.width, x + w * (1 + m))), int(min(info.height, y + h * (1 + m)))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            crop = cv2.resize(img[y0:y1, x0:x1], (96, int(96 * (y1 - y0) / (x1 - x0))))
            path = os.path.join(folder, f"person_{p.id:03d}.png")
            cv2.imencode(".png", crop)[1].tofile(path)
            p.thumb = path
    finally:
        r.close()


def merge_reanalysis(pr: Project, new_persons: list[Person]):
    """재분석 시 기존 수동 수정·선택·이름을 새 인물에 옮긴다. 수동 전용 인물은 그대로 유지."""
    old = pr.persons
    used = set()
    for op in old:
        if not op.auto:      # 수동으로 만든 인물
            continue
        best, bs = None, 0
        for np_ in new_persons:
            if np_.id in used:
                continue
            common = set(op.auto) & set(np_.auto)
            sc = sum(1 for f in list(common)[:400] if iou(op.auto[f][0], np_.auto[f][0]) > 0.3)
            if sc > bs:
                best, bs = np_, sc
        if best is not None and bs >= 3:
            used.add(best.id)
            best.manual = dict(op.manual)
            best.selected = op.selected
            best.label = op.label
            best.touch()
    keep_manual = [p for p in old if not p.auto and p.manual]
    pr.persons = list(new_persons)
    nid = max([p.id for p in pr.persons] + [0]) + 1
    for p in keep_manual:
        p.id = nid
        nid += 1
        pr.persons.append(p)
    pr.next_pid = nid
    pr.analyzed = True
