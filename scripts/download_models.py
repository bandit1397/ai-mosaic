"""무료 모델 다운로드 + SHA-256 검증 (최초 설치 시 1회. 이후 인터넷 불필요).

- YuNet 얼굴 감지 (MIT)          — OpenCV Zoo
- SFace 얼굴 특징 (Apache-2.0)    — OpenCV Zoo
- YOLOX-S 사람 감지 (Apache-2.0) — OpenCV Zoo
"""
import hashlib
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = [
    ("models", "face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("models", "face_recognition_sface/face_recognition_sface_2021dec.onnx",
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
    ("models", "object_detection_yolox/object_detection_yolox_2022nov.onnx",
     "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
]
# 테스트 전용(합성 영상 생성용 단체 사진) — 프로그램 실행에는 필요 없음
TEST_FILES = [
    ("tests/data", "face_detection_yunet/example_outputs/largest_selfie.jpg", None, "group.jpg"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(folder, rel, digest, name=None):
    d = os.path.join(ROOT, folder)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, name or os.path.basename(rel))
    if os.path.exists(dst) and (digest is None or sha256(dst) == digest):
        print(f"[있음] {os.path.relpath(dst, ROOT)}")
        return True
    print(f"[다운로드] {rel}")
    tmp = dst + ".part"
    req = urllib.request.Request(BASE + rel, headers={"User-Agent": "model-downloader"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fp:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fp.write(b)
    if digest and sha256(tmp) != digest:
        os.remove(tmp)
        print(f"[오류] 해시 불일치: {rel}")
        return False
    os.replace(tmp, dst)
    return True


if __name__ == "__main__":
    ok = all(fetch(*f) for f in FILES)
    if "--tests" in sys.argv:
        for f in TEST_FILES:
            fetch(*f)
    print("완료" if ok else "일부 모델을 받지 못했습니다.")
    sys.exit(0 if ok else 1)
