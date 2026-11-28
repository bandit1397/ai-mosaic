"""동영상 입출력: 프레임 인덱스(PTS 기반, VFR 대응), 정확한 탐색, LRU 캐시."""
from __future__ import annotations

import bisect
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction

import av
import cv2
import numpy as np

VIDEO_EXTS = [".mp4", ".m4v", ".mov", ".avi", ".mkv", ".wmv", ".mpg", ".mpeg", ".mts",
              ".m2ts", ".ts", ".webm", ".3gp", ".flv", ".vob", ".ogv", ".asf"]


@dataclass
class VideoInfo:
    path: str
    width: int            # 회전 적용 후
    height: int
    fps: float
    frame_count: int
    duration: float
    time_base: Fraction
    pts: list[int] = field(repr=False)
    has_audio: bool
    codec: str
    rotation: int         # 시계방향 회전 각도(0/90/180/270)

    def time_of(self, n: int) -> float:
        n = max(0, min(n, self.frame_count - 1))
        return float((self.pts[n] - self.pts[0]) * self.time_base)

    def frame_at_time(self, t: float) -> int:
        target = self.pts[0] + int(round(t / float(self.time_base)))
        i = bisect.bisect_left(self.pts, target)
        if i >= len(self.pts):
            return len(self.pts) - 1
        if i > 0 and abs(self.pts[i - 1] - target) < abs(self.pts[i] - target):
            return i - 1
        return i


def _rotation_of(frame) -> int:
    """PyAV 의 표시 행렬 회전(반시계) → 화면에 맞게 돌릴 시계방향 각도."""
    rot = getattr(frame, "rotation", 0) or 0
    return int(round(-rot)) % 360


def apply_rotation(img: np.ndarray, cw: int) -> np.ndarray:
    if cw == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if cw == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if cw == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def frame_to_bgr(frame, cw: int) -> np.ndarray:
    return apply_rotation(frame.to_ndarray(format="bgr24"), cw)


def probe(path: str) -> VideoInfo:
    """패킷을 스캔해 표시 순서(PTS) 프레임 인덱스를 만든다. 디코딩은 첫 프레임만."""
    with av.open(path) as c:
        if not c.streams.video:
            raise ValueError("영상 스트림이 없는 파일입니다.")
        vs = c.streams.video[0]
        has_audio = len(c.streams.audio) > 0
        codec = vs.codec_context.name
        tb = vs.time_base or Fraction(1, 90000)
        pts = [p.pts for p in c.demux(vs) if p.pts is not None and p.size > 0]
    pts_ok = len(pts) > 0
    if pts_ok:
        pts = sorted(set(pts))
    # 첫 프레임 디코딩으로 회전/크기 확인 (+PTS 가 없는 형식이면 전체 디코딩으로 인덱스 생성)
    with av.open(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        first = None
        dec_pts = []
        for i, fr in enumerate(c.decode(vs)):
            if first is None:
                first = fr
                if pts_ok:
                    break
            dec_pts.append(fr.pts if fr.pts is not None else i)
        if first is None:
            raise ValueError("프레임을 디코딩할 수 없습니다. (손상 또는 지원되지 않는 코덱)")
        cw = _rotation_of(first)
        img = frame_to_bgr(first, cw)
    if not pts_ok:
        pts = dec_pts
        tb = tb if dec_pts and first.pts is not None else Fraction(1, int(round(float(vs.average_rate or 30))))
    # 디코더가 실제로 처음 내보내는 프레임보다 앞의 PTS(편집 리스트로 버려지는 프레임)는 제거
    if first.pts is not None and pts_ok:
        pts = [p for p in pts if p >= first.pts] or pts
    h, w = img.shape[:2]
    n = len(pts)
    if n > 1:
        dur = float((pts[-1] - pts[0]) * tb)
        fps = (n - 1) / dur if dur > 0 else float(vs.average_rate or 30)
        dur += 1.0 / fps
    else:
        fps = float(vs.average_rate or 30)
        dur = 1.0 / fps
    return VideoInfo(path, w, h, fps, n, dur, tb, pts, has_audio, codec, cw)


class VideoReader:
    """임의 프레임 접근. 순차 접근은 디코더를 이어 쓰고, 그 외에는 키프레임 탐색 후 전진 디코딩."""

    def __init__(self, info: VideoInfo, cache_size: int = 240):
        self.info = info
        self.c = av.open(info.path)
        self.vs = self.c.streams.video[0]
        self.vs.thread_type = "AUTO"
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_size = cache_size
        self._it = None
        self._last = -10
        self.seek_broken = False      # 일부 MPEG-TS 등 탐색 불가 파일 → 처음부터 순차 디코딩
        self.lock = threading.RLock()

    def _restart(self):
        """컨테이너를 다시 열어 처음부터 디코딩."""
        self.c.close()
        self.c = av.open(self.info.path)
        self.vs = self.c.streams.video[0]
        self.vs.thread_type = "AUTO"
        self._it = self.c.decode(self.vs)
        self._last = -10

    def close(self):
        with self.lock:
            self.c.close()

    def idx_of_pts(self, p) -> int:
        pts = self.info.pts
        if p is None:
            return self._last + 1
        i = bisect.bisect_left(pts, p)
        if i < len(pts) and pts[i] == p:
            return i
        if i >= len(pts):
            return len(pts) - 1
        if i > 0 and (p - pts[i - 1]) < (pts[i] - p):
            return i - 1
        return i

    def _put(self, i, img):
        self.cache[i] = img
        self.cache.move_to_end(i)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    def _seek(self, n: int, back_extra: int = 0):
        target = self.info.pts[max(0, n - back_extra)]
        self.c.seek(target, stream=self.vs, backward=True, any_frame=False)
        self._it = self.c.decode(self.vs)
        self._last = -10

    def _advance_to(self, n: int) -> np.ndarray | None:
        for fr in self._it:
            i = self.idx_of_pts(fr.pts)
            if i <= self._last:   # 중복/역행 PTS 방지
                i = self._last + 1
            self._last = i
            img = frame_to_bgr(fr, self.info.rotation)
            self._put(i, img)
            if i >= n:
                return self.cache.get(n, img)
        return None

    def get(self, n: int) -> np.ndarray:
        n = max(0, min(n, self.info.frame_count - 1))
        with self.lock:
            if n in self.cache:
                self.cache.move_to_end(n)
                return self.cache[n]
            if self._it is not None and self._last < n <= self._last + 48:
                img = self._advance_to(n)
                if img is not None and n in self.cache:
                    return self.cache[n]
            if self.seek_broken and self._it is not None and self._last < n:
                self._advance_to(n)
                if n in self.cache:
                    return self.cache[n]
            if not self.seek_broken:
                for extra in (0, 30, 120):
                    self._seek(n, extra)
                    try:
                        self._advance_to(n)
                    except av.error.EOFError:
                        pass
                    if n in self.cache:
                        return self.cache[n]
                self.seek_broken = True
            self._restart()
            try:
                self._advance_to(n)
            except av.error.EOFError:
                pass
            if n in self.cache:
                return self.cache[n]
            # 최후 수단: 가장 가까운 캐시 프레임
            if self.cache:
                k = min(self.cache, key=lambda k: abs(k - n))
                return self.cache[k]
            raise RuntimeError(f"프레임 {n} 을 읽을 수 없습니다.")

    def get_range(self, a: int, b: int) -> list[np.ndarray]:
        """a..b (포함) 프레임을 순서대로 반환."""
        a, b = max(0, a), min(b, self.info.frame_count - 1)
        out = []
        with self.lock:
            for i in range(a, b + 1):
                out.append(self.get(i))
        return out


def iter_frames(info: VideoInfo, start: int = 0, end: int | None = None):
    """start..end 프레임을 순차적으로 (idx, bgr, av_frame) 로 내보낸다."""
    end = info.frame_count - 1 if end is None else min(end, info.frame_count - 1)
    if start > 0:
        # 탐색이 동작하는지 확인 (일부 TS 파일은 탐색 후 프레임이 나오지 않음)
        with av.open(info.path) as c:
            vs = c.streams.video[0]
            c.seek(info.pts[start], stream=vs, backward=True, any_frame=False)
            ok = next(iter(c.decode(vs)), None) is not None
        if not ok:
            for item in iter_frames(info, 0, end):
                if item[0] >= start:
                    yield item
            return
    with av.open(info.path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        if start > 0:
            c.seek(info.pts[start], stream=vs, backward=True, any_frame=False)
        r = VideoReader.__new__(VideoReader)
        r.info = info
        r._last = -10
        last = -1
        for k, fr in enumerate(c.decode(vs)):
            i = r.idx_of_pts(fr.pts) if fr.pts is not None else (start + k)
            if i <= last:
                i = last + 1
            last = i
            r._last = i
            if i < start:
                continue
            if i > end:
                break
            yield i, frame_to_bgr(fr, info.rotation), fr
