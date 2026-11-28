"""AI 분석 파이프라인 (멀티 패스).

Pass 1  프레임별 감지: 얼굴(YuNet) + 사람(YOLOX) + 얼굴 특징(SFace)  → 캐시(중단 후 재개)
Pass 2  ByteTrack 정방향 추적 → 얼굴 트랙렛 / 사람 트랙렛
Pass 3  트랙렛 양끝 확장: 역방향·정방향 옵티컬 플로우 + 가장자리 외삽 (부분 등장/퇴장)
Pass 4  트랙렛 연결(가림·재등장): 얼굴 특징 + 운동 예측, 헝가리안 매칭
Pass 5  인물 클러스터링 (동시 등장 금지 제약)
Pass 6  전신 기반 머리 추정(배타 연결·범위 제한), 공백 보간, 시간 여유, 대표 썸네일
Pass 7  (v0.2) 얼굴 감지에서 너무 먼 추정 박스 정리 — 사라진 뒤 남는 모자이크 방지
"""
from __future__ import annotations

import bisect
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
from .track import ByteTracker, FlowBoxTracker, Track, global_motion, iou, to_gray, visible_ratio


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
def _body_near(bodies: dict, f: int, stride: int):
    for d in range(0, stride + 1):
        for g in (f - d, f + d):
            if g in bodies:
                return bodies[g]
    return None


def _in_torso(box, bodies_f, top: float = 0.3) -> bool:
    """박스 중심이 어떤 사람 전신 박스의 '몸통'(위 30% 아래)에 있는가 → 앞사람 몸을 따라가는 중."""
    if bodies_f is None or not len(bodies_f):
        return False
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    for bb in bodies_f:
        if bb[0] <= cx <= bb[0] + bb[2] and bb[1] + bb[3] * top <= cy <= bb[1] + bb[3]:
            return True
    return False


def extend_tracklets(info: VideoInfo, tls: list[Tracklet], faces: dict, s: AnalysisSettings, progress, cancelled,
                     bodies: dict | None = None):
    """트랙렛 양끝을 옵티컬 플로우로 확장.
    v0.2: 얼굴이 사라진 뒤 배경·앞사람을 따라가지 않도록 수명(TTL)과 소멸 검증을 둔다.
      - 확장 길이: 소멸 검증 사용 시 최대 flow_max_sec, 아니면 flow_ttl_sec
      - flow_ttl_sec 이후에는 최근 0.3초 안에 얼굴 재검사(낮은 임계값)가 성공해야 계속
      - 얼굴 재검사 실패가 0.2초 이어지는 동안 박스가 배경(카메라 이동)과 같이 움직이거나
        다른 사람의 몸통 위에 있으면 중단"""
    W, H = info.width, info.height
    fps = info.fps
    check = s.stale_check
    E = max(3, int(min(s.ext_sec, s.flow_max_sec if check else s.flow_ttl_sec) * fps))
    TTL = max(2, int(s.flow_ttl_sec * fps))
    MISS = max(2, int(0.3 * fps))
    STUCK = max(2, int(0.2 * fps))
    scale = min(1.0, 960 / max(W, H))
    flow = FlowBoxTracker()
    fd = FaceDetector(score=0.3, max_side=s.max_side) if check else None
    reader = VideoReader(info, cache_size=E + 8)
    bodies = bodies or {}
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
                miss = stuck = 0
                for step_i, k in enumerate(order[1:], 1):
                    f = a + k
                    if prev_k not in grays:
                        grays[prev_k] = to_gray(frames[prev_k], scale)
                    grays[k] = to_gray(frames[k], scale)
                    nb, conf = flow.step(grays[prev_k], grays[k], box)
                    gk0 = prev_k
                    prev_k = k
                    if nb is None or conf < 0.35:
                        stopped_near_edge = visible_ratio([v / scale for v in box], W, H) < 0.98 or                             _near_edge([v / scale for v in box], W, H)
                        break
                    full = [v / scale for v in nb]
                    vis = visible_ratio(full, W, H)
                    if vis < 0.03:
                        break
                    # 다른 감지와 부딪히면(다른 트랙렛 영역) 중단 → 연결 단계에서 처리
                    if f in owner and f not in t.boxes:
                        if any(oi != ti and iou(full, d) > 0.3 for oi, d in owner[f]):
                            break
                    if check:
                        # 소멸 검증: 얼굴이 아직 있는가 (화면에 충분히 보일 때만 의미 있음)
                        if vis > 0.6 and fd.detect_roi(frames[k], full):
                            miss = stuck = 0
                        else:
                            miss += 1
                            if vis > 0.6:
                                gm = global_motion(grays[gk0], grays[k], nb)
                                dx, dy = nb[0] - box[0], nb[1] - box[1]
                                bg = gm is not None and abs(dx - gm[0]) < 0.5 and abs(dy - gm[1]) < 0.5
                                torso = _in_torso(full, _body_near(bodies, f, s.person_stride))
                                stuck = stuck + 1 if (bg or torso) else 0
                        if step_i > TTL and miss > MISS:
                            break
                        if stuck >= STUCK and miss >= STUCK:
                            break
                    if f not in t.boxes:
                        t.boxes[f] = [*full, "flow", conf]
                    box = nb
                    grays.pop(k - 2 * direction, None)
                else:
                    stopped_near_edge = _near_edge([v / scale for v in box], W, H)
                # 가장자리 외삽: 화면 밖으로 완전히 나갈 때까지 등속 연장
                if stopped_near_edge:
                    _extrapolate(t, direction, max(3, int(s.ext_sec * fps)), W, H, info.frame_count,
                                 still_cap=max(2, int(0.3 * fps)))
    finally:
        reader.close()


def _near_edge(b, W, H, m=0.6):
    return b[0] < b[2] * m or b[1] < b[3] * m or b[0] + b[2] > W - b[2] * m or b[1] + b[3] > H - b[3] * m


def _extrapolate(t: Tracklet, direction: int, E: int, W, H, n, still_cap: int | None = None):
    """가장자리에서 등속 연장 — 화면 밖으로 완전히 나가면 끝.
    v0.2: 화면 밖을 향해 움직이지 않는 경우(거의 정지·안쪽으로 이동)는 still_cap 프레임까지만."""
    fs = sorted(t.boxes)
    edge_f = fs[0] if direction < 0 else fs[-1]
    ref = fs[:8] if direction < 0 else fs[-8:]
    if len(ref) >= 2:
        fa, fb = ref[0], ref[-1]          # 시간 순방향 속도
        v = (np.array(t.boxes[fb][:4]) - np.array(t.boxes[fa][:4])) / max(1, fb - fa)
    else:
        v = np.zeros(4)
    b = np.array(t.boxes[edge_f][:4], float)
    step = v * direction
    step[2:] = 0
    # 진행 방향이 화면 밖(가까운 경계)을 향하는가
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    outward = (step[0] < -0.5 and cx < W / 2) or (step[0] > 0.5 and cx > W / 2) or               (step[1] < -0.5 and cy < H / 2) or (step[1] > 0.5 and cy > H / 2)
    if not outward:
        # 이동이 거의 없으면 가장 가까운 화면 경계 방향으로 천천히 이동한다고 가정 (짧게만)
        d = [cx, W - cx, cy, H - cy]
        k = int(np.argmin(d))
        u = [(-1, 0), (1, 0), (0, -1), (0, 1)][k]
        sp = max(1.0, b[2] * 0.05)
        step = np.array([u[0] * sp, u[1] * sp, 0, 0], float)
        if still_cap is not None:
            E = min(E, still_cap)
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
    SIM = {}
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
                SIM[(i, j)] = sim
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
    # 검토 필요 연결 → 얼굴 유사도(없으면 None). 긴 공백 보간은 유사도가 높을 때만 (v0.2)
    review = {(i, j): SIM.get((i, j)) for i, j, cst in links if cst > 0.75}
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


def _face_frames(boxes: dict) -> list:
    return sorted(f for f, b in boxes.items() if b[4] in ("det", "trk"))


def body_match(boxes: dict, bt: dict, fps: float):
    """얼굴 박스와 전신 트랙의 연결 점수와 상대 위치. 조건을 만족하지 않으면 None (v0.2 강화)."""
    face_frames = _face_frames(boxes)
    if len(face_frames) < 3 or not bt:
        return None
    lo, hi = min(bt), max(bt)
    inside = [f for f in face_frames if lo <= f <= hi]
    need = max(8, int(0.5 * len(inside)))
    rel = []
    for f in inside:
        bb = bt.get(f)
        if bb is None:
            continue
        fb = boxes[f]
        cx, cy = fb[0] + fb[2] / 2, fb[1] + fb[3] / 2
        if bb[0] <= cx <= bb[0] + bb[2] and bb[1] <= cy <= bb[1] + bb[3] * 0.25:   # 머리는 전신 위 25% 안
            rel.append(((cx - bb[0]) / bb[2], (cy - bb[1]) / bb[2], fb[2] / bb[2], fb[3] / bb[2]))
    if len(rel) < need:
        return None
    r = np.array(rel)
    if r[:, 0].std() >= 0.10 or r[:, 2].std() >= 0.10:
        return None
    # 정지 전신(포스터·사람 모양 물체): 얼굴이 전신 구간의 절반 이상에서 보일 때만 사용
    cs = np.array([[v[0] + v[2] / 2, v[1] + v[3] / 2] for v in bt.values()])
    mw = float(np.median([v[2] for v in bt.values()]))
    if len(bt) > fps and np.ptp(cs, 0).max() < 0.05 * mw and len(inside) < 0.5 * len(bt):
        return None
    return len(rel), np.median(r, 0)


def assign_bodies(box_sets: list, body_tracks: list, fps: float) -> list:
    """인물 ↔ 전신 트랙 배타적 연결 (한 전신 트랙은 한 인물에만). 반환: 인물별 (트랙, 상대위치) 또는 None."""
    out = [None] * len(box_sets)
    if not box_sets or not body_tracks:
        return out
    C = np.full((len(box_sets), len(body_tracks)), 1e6)
    rels = {}
    for i, bx in enumerate(box_sets):
        for j, bt in enumerate(body_tracks):
            m = body_match(bx, bt, fps)
            if m is not None:
                C[i, j] = -m[0]
                rels[(i, j)] = m[1]
    r, c = linear_sum_assignment(C)
    for i, j in zip(r, c):
        if C[i, j] < 1e5:
            out[i] = (body_tracks[j], rels[(i, j)])
    return out


def body_head_fill(boxes: dict, body, n: int, fps: float, s: AnalysisSettings):
    """얼굴이 안 보이는 프레임에서 연결된 전신 박스로 머리 위치 추정.
    v0.2: ① 같은 인물의 두 얼굴 감지 사이 공백(≤ stitch_gap_sec) ② 얼굴 감지에서 body_reach_sec 이내만."""
    if body is None:
        return
    bt, (rx, ry, rw, rh) = body
    dets = _face_frames(boxes)
    if not dets:
        return
    reach = int(s.body_reach_sec * fps)
    gap_max = int(s.stitch_gap_sec * fps)
    for f, bb in bt.items():
        if f in boxes or not (0 <= f < n):
            continue
        i = bisect.bisect_left(dets, f)
        prv = dets[i - 1] if i > 0 else None
        nxt = dets[i] if i < len(dets) else None
        near = min(abs(f - x) for x in (prv, nxt) if x is not None)
        bridged = prv is not None and nxt is not None and nxt - prv <= gap_max
        if near > reach and not bridged:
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
                    extra: dict, body=None):
    """공백 보간 → 가림 구간 안전 박스 → 전신 기반 추정 → 시간 여유.
    extra: frame -> [추가 박스...] (한 프레임에 박스 여러 개 = 안전 우선)
    body: assign_bodies 가 정한 (전신 트랙, 상대 위치) 또는 None"""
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
    body_head_fill(boxes, body, n, fps, s)
    fs = sorted(boxes)
    if not fs:
        return
    runs, st = [], fs[0]
    for a, b in zip(fs, fs[1:]):
        if b != a + 1:
            runs.append((st, a))
            st = b
    runs.append((st, fs[-1]))
    # 시간 여유는 실제 얼굴 근거(감지·추적·플로우·외삽)로 끝나는 구간에만 — 추정이 추정을 늘리지 않게 (v0.2)
    for r0, r1 in runs:
        for k in range(1, s.pad_frames + 1):
            for f, ref in ((r0 - k, r0), (r1 + k, r1)):
                if 0 <= f < n and f not in boxes and boxes[ref][4] in ("det", "trk", "flow", "ext"):
                    b = boxes[ref]
                    g = 1.15
                    boxes[f] = [b[0] - b[2] * (g - 1) / 2, b[1] - b[3] * (g - 1) / 2, b[2] * g, b[3] * g, "pad", 0.2]


EST = ("flow", "ext", "body", "interp", "pad")


def prune_stale(boxes: dict, fps: float, s: AnalysisSettings, weak: bool = False) -> int:
    """Pass 7 (v0.2 안전망): 실제 얼굴 감지에서 너무 멀리 떨어진 추정 박스 제거. 제거 수 반환.
    - 같은 인물의 두 감지 사이 공백(≤ stitch_gap_sec, 가림)의 보간·전신·플로우 박스는 유지
    - 그 밖: flow·ext 는 max(flow_max, ext)초, body 는 body_reach_sec, interp 는 fill_gap_sec 까지 (+시간 여유)
    - weak(근거 약한 인물): 모든 추정 박스를 flow_ttl_sec 이내로"""
    dets = _face_frames(boxes)
    if not dets:
        return 0
    pad = s.pad_frames
    gap_max = int(s.stitch_gap_sec * fps)
    lim = {"flow": max(s.flow_max_sec, s.ext_sec), "ext": max(s.flow_max_sec, s.ext_sec),
           "body": s.body_reach_sec, "interp": s.fill_gap_sec, "pad": max(s.flow_max_sec, s.ext_sec)}
    removed = 0
    for f in [f for f, b in boxes.items() if b[4] in EST]:
        src = boxes[f][4]
        i = bisect.bisect_left(dets, f)
        prv = dets[i - 1] if i > 0 else None
        nxt = dets[i] if i < len(dets) else None
        near = min(abs(f - x) for x in (prv, nxt) if x is not None)
        bridged = prv is not None and nxt is not None and nxt - prv <= gap_max
        if weak and src != "ext":      # 가장자리 외삽(화면 밖으로 나가는 중)은 근거 약한 인물도 유지
            keep = near <= s.flow_ttl_sec * fps + pad
        else:
            keep = near <= lim[src] * fps + pad or (bridged and src in ("interp", "body", "flow"))
        if not keep:
            del boxes[f]
            removed += 1
    return removed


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

    extend_tracklets(info, tls, faces, s, progress, cancelled, bodies)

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
    weak_n = max(10, int(0.3 * fps))
    cands = []
    for g in groups:
        boxes: dict = {}
        review_gaps = []
        for ch in g["chains"]:
            for a, b in zip(ch, ch[1:]):
                if (a, b) in review:
                    sim = review[(a, b)]
                    if sim is not None and sim >= 0.5:   # 얼굴이 같은 인물로 확신될 때만 긴 공백 보간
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
        cands.append((g, boxes, review_gaps))
    weak_flags = [len(_face_frames(c[1])) < weak_n for c in cands]
    bodies_of = assign_bodies([c[1] for c, w in zip(cands, weak_flags) if not w], btr, fps)
    it = iter(bodies_of)
    for (g, boxes, review_gaps), weak in zip(cands, weak_flags):
        body = None if weak else next(it)
        extra: dict = {}
        finalize_person(boxes, n, fps, s, review_gaps, extra, body)
        pruned = prune_stale(boxes, fps, s, weak)
        if not boxes:
            continue
        p = Person(id=pid, weak=weak, pruned=pruned)
        pid += 1
        p.auto = {f: [list(b)] + [e for e in extra.get(f, [])] for f, b in boxes.items()}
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
