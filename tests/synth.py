"""합성 테스트 영상 생성기 (정답 박스 포함).

시나리오 (960x540, 30fps, 음성 포함):
  A: 왼쪽 가장자리에서 조금씩 등장 → 기둥 뒤로 가려짐 → 재등장 → 오른쪽으로 퇴장 (모자이크 대상)
  B: 오른쪽에 머무르며 천천히 위아래 이동 (제외 대상)
  C: 오른쪽 가장자리에서 등장해 왼쪽 아래로 이동, 화면 밖으로 퇴장 (모자이크 대상)
"""
from __future__ import annotations

import os
from fractions import Fraction

import av
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = os.path.join(HERE, "data", "group.jpg")
# 단체 사진에서 잘라낼 얼굴 (x, y, w, h) — YuNet 감지 결과 상위 얼굴
FACES = [(1129, 868, 150, 188), (1429, 764, 134, 172), (858, 787, 111, 124)]
W, H, FPS = 960, 540, 30
PILLAR = (430, 0, 80, H)   # 가림막 (x, y, w, h)


def _sprites(scale=0.75):
    img = cv2.imread(GROUP)
    out = []
    for x, y, w, h in FACES:
        m = 0.25
        x0, y0 = int(x - w * m), int(y - h * m)
        crop = img[y0:int(y + h * (1 + m)), x0:int(x + w * (1 + m))]
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        # 정답 얼굴 박스 = 스프라이트 안에서의 얼굴 위치
        face = (w * m * scale, h * m * scale, w * scale, h * scale)
        out.append((crop, face))
    return out


def _background(rng):
    bg = np.zeros((H, W, 3), np.uint8)
    for x in range(W):
        bg[:, x] = (60 + x * 60 // W, 90, 120 - x * 40 // W)
    noise = rng.integers(0, 25, (H, W, 1), dtype=np.uint8)
    return cv2.add(bg, np.repeat(noise, 3, 2))


def positions(n):
    """프레임별 스프라이트 좌상단 위치 {name: [(x,y) or None]}"""
    pos = {"A": [], "B": [], "C": []}
    for f in range(n):
        pos["A"].append((-150 + 6.5 * f, 70.0))
        pos["B"].append((720.0, 260 + 30 * np.sin(f / 20)))
        pos["C"].append((W + 10 - 5.0 * (f - 30), 300 + 0.8 * (f - 30)) if f >= 30 else None)
    return pos


def make(path: str, n: int = 190, with_audio: bool = True, vfr: bool = False) -> dict:
    rng = np.random.default_rng(0)
    sp = _sprites()
    names = ["A", "B", "C"]
    pos = positions(n)
    bg = _background(rng)
    pillar_tex = rng.integers(40, 200, (PILLAR[3], PILLAR[2], 3), dtype=np.uint8)
    gt = {k: [] for k in names}     # 프레임별 정답 얼굴 박스 (화면 밖 포함 가상좌표) 또는 None
    occl = []
    c = av.open(path, "w")
    vs = c.add_stream("libx264", rate=FPS)
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    vs.options = {"crf": "18", "preset": "veryfast"}
    tb = Fraction(1, 90000)
    vs.time_base = tb
    if with_audio:
        aus = c.add_stream("aac", rate=48000)
        aus.layout = "mono"
    t = 0
    a_samples = 0
    for f in range(n):
        img = bg.copy()
        for k, (crop, face) in zip(names, sp):
            p = pos[k][f]
            if p is None:
                gt[k].append(None)
                continue
            x, y = int(p[0]), int(p[1])
            h, w = crop.shape[:2]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = crop[y0 - y:y1 - y, x0 - x:x1 - x]
            gt[k].append((x + face[0], y + face[1], face[2], face[3]))
        px, py, pw, ph = PILLAR
        img[py:py + ph, px:px + pw] = pillar_tex
        fr = av.VideoFrame.from_ndarray(img, format="bgr24")
        fr.pts = t
        fr.time_base = tb
        for pkt in vs.encode(fr):
            c.mux(pkt)
        dt = 3000 if not vfr else (3000 if f % 3 else 6000)   # VFR: 일부 프레임 간격 2배
        t += dt
        if with_audio:
            need = int(t / 90000 * 48000) - a_samples
            while need > 0:
                k = min(1024, need)
                ts = (np.arange(a_samples, a_samples + k) / 48000.0)
                arr = (0.2 * np.sin(2 * np.pi * 440 * ts)).astype(np.float32)[None]
                af = av.AudioFrame.from_ndarray(arr, format="fltp", layout="mono")
                af.sample_rate = 48000
                af.pts = a_samples
                af.time_base = Fraction(1, 48000)
                for pkt in aus.encode(af):
                    c.mux(pkt)
                a_samples += k
                need -= k
    for pkt in vs.encode(None):
        c.mux(pkt)
    if with_audio:
        for pkt in aus.encode(None):
            c.mux(pkt)
    c.close()
    return {"gt": gt, "n": n, "pillar": PILLAR, "size": (W, H)}


def visible_mask(box, pillar=PILLAR, size=(W, H)):
    """정답 얼굴 중 화면 안 + 가림막에 가려지지 않은 픽셀 마스크."""
    m = np.zeros((size[1], size[0]), bool)
    x, y, w, h = box
    x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(size[0], x + w)), int(min(size[1], y + h))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    px, py, pw, ph = pillar
    m[py:py + ph, px:px + pw] = False
    return m


if __name__ == "__main__":
    out = os.path.join(HERE, "data", "synthetic.mp4")
    make(out)
    print("생성:", out)
