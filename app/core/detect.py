"""무료 모델 기반 감지기: YuNet(얼굴, MIT), SFace(얼굴 특징, Apache-2.0), YOLOX(사람, Apache-2.0).
onnxruntime 없이 OpenCV DNN 으로 실행한다."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np


def models_dir() -> str:
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "models")


YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
YOLOX = "object_detection_yolox_2022nov.onnx"
XS = [0, 4, 6, 8, 10, 12]   # x 좌표 열 (x, 랜드마크 x)
YS = [1, 5, 7, 9, 11, 13]


def model_path(name: str) -> str:
    p = os.path.join(models_dir(), name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"모델 파일이 없습니다: {p}\nscripts\\install.ps1 을 실행해 모델을 내려받으세요.")
    return p


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    if len(boxes) == 0:
        return []
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, thr)
    return [int(i) for i in np.array(idx).reshape(-1)]


def _ort_session(path: str):
    """onnxruntime-directml(무료, Windows 의 모든 GPU) 이 설치되어 있으면 GPU 로 실행."""
    try:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        provs = ort.get_available_providers()
        for p, name in (("CUDAExecutionProvider", "CUDA GPU"), ("DmlExecutionProvider", "DirectML GPU")):
            if p in provs:
                return ort.InferenceSession(path, providers=[p, "CPUExecutionProvider"]), name
    except Exception:
        pass
    return None, "OpenCV CPU"


class FaceDetector:
    """YuNet. 반환: (N,15) = x,y,w,h, 랜드마크 10개, score (원본 좌표)."""

    def __init__(self, score: float = 0.45, max_side: int = 1280, pad_ratio: float = 0.08, tile: bool = False):
        self.score = score
        self.max_side = max_side
        self.pad_ratio = pad_ratio
        self.tile = tile
        self.net = cv2.FaceDetectorYN.create(model_path(YUNET), "", (320, 320), score, 0.3, 5000)

    def _run(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        self.net.setInputSize((w, h))
        _, f = self.net.detect(img)
        return np.zeros((0, 15), np.float32) if f is None else f.astype(np.float32)

    def _detect_scaled(self, img: np.ndarray, max_side: int) -> np.ndarray:
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
        # 가장자리에 걸친 얼굴 감지율 향상을 위한 경계 패딩
        p = int(max(small.shape[:2]) * self.pad_ratio)
        if p > 0:
            small = cv2.copyMakeBorder(small, p, p, p, p, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        f = self._run(small)
        if len(f):
            f[:, XS] -= p
            f[:, YS] -= p
            f[:, :14] /= s
        return f

    def detect(self, img: np.ndarray) -> np.ndarray:
        f = self._detect_scaled(img, self.max_side)
        if self.tile:
            h, w = img.shape[:2]
            th, tw = int(h * 0.6), int(w * 0.6)
            parts = [f]
            for y0 in (0, h - th):
                for x0 in (0, w - tw):
                    t = self._detect_scaled(img[y0:y0 + th, x0:x0 + tw], self.max_side)
                    if len(t):
                        t[:, XS] += x0
                        t[:, YS] += y0
                        parts.append(t)
            f = np.concatenate(parts, 0)
            keep = nms(f[:, :4], f[:, 14], 0.35)
            f = f[keep]
        if len(f):
            # 화면 안에 거의 없는 박스 제거
            h, w = img.shape[:2]
            x0 = np.clip(f[:, 0], 0, w); y0 = np.clip(f[:, 1], 0, h)
            x1 = np.clip(f[:, 0] + f[:, 2], 0, w); y1 = np.clip(f[:, 1] + f[:, 3], 0, h)
            vis = (x1 - x0) * (y1 - y0) / np.maximum(1, f[:, 2] * f[:, 3])
            f = f[(vis > 0.1) & (f[:, 2] > 4) & (f[:, 3] > 4)]
        return f


    def detect_roi(self, img: np.ndarray, box, score: float = 0.3, expand: float = 1.6) -> bool:
        """box 주변만 잘라 낮은 임계값으로 얼굴이 아직 있는지 재검사 (v0.2 소멸 검증).
        box 와 중심이 가까운 얼굴이 하나라도 있으면 True."""
        H, W = img.shape[:2]
        x, y, w, h = box[:4]
        cx, cy = x + w / 2, y + h / 2
        ew, eh = w * expand, h * expand
        x0, y0 = int(max(0, cx - ew / 2)), int(max(0, cy - eh / 2))
        x1, y1 = int(min(W, cx + ew / 2)), int(min(H, cy + eh / 2))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return False
        crop = img[y0:y1, x0:x1]
        # 얼굴이 너무 작으면 키우고(최소 64px), 너무 크면 줄임(최대 320px)
        s = min(4.0, max(64.0 / max(1.0, min(w, h)), 1.0))
        s = min(s, 320.0 / max(crop.shape[:2]))
        if abs(s - 1.0) > 1e-3:
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        p = int(max(crop.shape[:2]) * 0.15)
        crop = cv2.copyMakeBorder(crop, p, p, p, p, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        old = self.score
        self.net.setScoreThreshold(score)
        try:
            f = self._run(crop)
        finally:
            self.net.setScoreThreshold(old)
        for r in f:
            fx = (r[0] - p) / s + x0 + r[2] / s / 2
            fy = (r[1] - p) / s + y0 + r[3] / s / 2
            if abs(fx - cx) < w * 0.6 and abs(fy - cy) < h * 0.6 and r[2] / s > w * 0.3:
                return True
        return False


class FaceEmbedder:
    def __init__(self):
        self.net = cv2.FaceRecognizerSF.create(model_path(SFACE), "")

    def embed(self, img: np.ndarray, face_row: np.ndarray) -> np.ndarray | None:
        try:
            crop = self.net.alignCrop(img, face_row.reshape(1, -1)[:, :15])
            f = self.net.feature(crop).reshape(-1).astype(np.float32)
        except cv2.error:
            return None
        n = np.linalg.norm(f)
        return f / n if n > 0 else None


class PersonDetector:
    """YOLOX-S (COCO). person 클래스만 반환: (N,5) = x,y,w,h,score."""

    def __init__(self, score: float = 0.4, size: int = 640, use_gpu: bool = True):
        self.sess = None
        self.backend = "OpenCV CPU"
        if use_gpu:
            self.sess, self.backend = _ort_session(model_path(YOLOX))
        if self.sess is None:
            self.net = cv2.dnn.readNet(model_path(YOLOX))
        self.score = score
        self.size = size
        grids, strides = [], []
        for s in (8, 16, 32):
            hs = size // s
            xv, yv = np.meshgrid(np.arange(hs), np.arange(hs))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((hs * hs, 1), s))
        self.grids = np.concatenate(grids, 0).astype(np.float32)
        self.strides = np.concatenate(strides, 0).astype(np.float32)

    def detect(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        rs = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:rs.shape[0], :rs.shape[1]] = rs
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)
        if self.sess is not None:
            out = self.sess.run(None, {self.sess.get_inputs()[0].name: blob})[0][0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()[0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        score = out[:, 4] * out[:, 5]
        m = score > self.score
        if not m.any():
            return np.zeros((0, 5), np.float32)
        xy, wh, score = xy[m], wh[m], score[m]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r
        keep = nms(boxes, score, 0.45)
        return np.concatenate([boxes[keep], score[keep, None]], 1).astype(np.float32)
