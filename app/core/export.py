"""내보내기(모자이크 영상), 구간 자르기, 누락 검사. 원본은 읽기 전용으로만 연다."""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import subprocess
from fractions import Fraction

import av
import numpy as np

from .detect import FaceDetector
from .mask import (SECURE_MIN_PAD, SECURE_STEP, SecureMosaic, eff_padding, padded, render_boxes, render_frame,
                   secure_blocks)
from .media import VideoInfo, VideoReader, iter_frames
from .project import Project, sha256_file, unique_path

ENCODERS = ["libx264", "h264_mf", "mpeg4"]


class Cancelled(Exception):
    pass


def pick_encoder(prefer: str = "libx264") -> str:
    for c in [prefer] + ENCODERS:
        try:
            av.codec.Codec(c, "w")
            return c
        except Exception:
            continue
    raise RuntimeError("사용 가능한 H.264/MPEG-4 인코더가 없습니다.")


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.abspath(a).lower() == os.path.abspath(b).lower()


def _chain(first, rest):
    yield first
    yield from rest


class _AudioPump:
    """원본 음성을 AAC 로 재인코딩하며 영상과 교차(interleave) 기록."""

    def __init__(self, path: str, out, t0: float, t1: float, offset: float = 0.0):
        """t0, t1: 영상 첫 프레임 기준 시간(초). offset: 영상 첫 프레임의 절대 시간(초)."""
        self.offset = offset
        self.c = av.open(path)
        self.ias = self.c.streams.audio[0]
        rate = self.ias.rate or 48000
        layout = self.ias.layout.name if self.ias.layout else "stereo"
        if layout not in ("mono", "stereo"):
            layout = "stereo"
        self.oas = out.add_stream("aac", rate=rate)
        self.oas.layout = layout
        self.oas.bit_rate = 192000
        self.res = av.AudioResampler(format="fltp", layout=layout, rate=rate)
        self.out = out
        self.rate = rate
        self.t0, self.t1 = t0, t1
        self.samples = 0
        self.it = self.c.decode(self.ias)
        self.done = False
        if t0 > 1:
            try:
                self.c.seek(int(max(0.0, t0 + offset - 1) / self.ias.time_base), stream=self.ias, backward=True)
                self.it = self.c.decode(self.ias)
                fr = next(self.it, None)
                if fr is None:
                    raise ValueError("seek failed")
                self.it = _chain(fr, self.it)
            except Exception:
                self.c.close()
                self.c = av.open(path)
                self.ias = self.c.streams.audio[0]
                self.it = self.c.decode(self.ias)

    def pump_until(self, t: float):
        while not self.done and self.samples / self.rate < t:
            try:
                fr = next(self.it)
            except (StopIteration, av.error.EOFError):
                self.done = True
                break
            ft = float(fr.pts * self.ias.time_base) - self.offset if fr.pts is not None else self.t0 + self.samples / self.rate
            fend = ft + fr.samples / (fr.sample_rate or self.rate)
            if fend <= self.t0:
                continue
            if ft >= self.t1:
                self.done = True
                break
            for r in self.res.resample(fr):
                arr = r.to_ndarray()
                # 시작/끝 경계를 샘플 단위로 자르기
                off = int(round((self.t0 - ft) * self.rate)) if ft < self.t0 else 0
                end = int(round((self.t1 - ft) * self.rate)) if fend > self.t1 else arr.shape[1]
                arr = arr[:, max(0, off):max(0, end)]
                if arr.shape[1] == 0:
                    continue
                nf = av.AudioFrame.from_ndarray(np.ascontiguousarray(arr), format="fltp", layout=self.oas.layout.name)
                nf.sample_rate = self.rate
                nf.pts = self.samples
                nf.time_base = Fraction(1, self.rate)
                self.samples += arr.shape[1]
                for pkt in self.oas.encode(nf):
                    self.out.mux(pkt)

    def close(self):
        self.pump_until(1e12)
        for pkt in self.oas.encode(None):
            self.out.mux(pkt)
        self.c.close()


def encode_video(info: VideoInfo, out_path: str, start: int = 0, end: int | None = None,
                 render=None, progress=lambda p, m: None, cancelled=lambda: False,
                 codec: str = "libx264", crf: int = 18) -> dict:
    """start..end 프레임을 재인코딩. render(img, frame_no) -> img. 원본 PTS 를 유지(VFR 보존).
    선택한 인코더를 열 수 없으면(예: GPU 드라이버 미지원) 다음 인코더로 자동 전환."""
    if os.path.exists(out_path) and _same_file(info.path, out_path):
        raise PermissionError("원본 파일에 덮어쓸 수 없습니다.")
    tried = []
    for c in dict.fromkeys([codec] + ENCODERS):
        try:
            av.codec.Codec(c, "w")
        except Exception:
            continue
        try:
            return _encode(info, out_path, start, end, render, progress, cancelled, c, crf)
        except _OpenFailed as e:
            tried.append(f"{c}: {e}")
            progress(0.0, f"{c} 인코더를 열 수 없어 다른 인코더로 전환")
    raise RuntimeError("사용 가능한 인코더가 없습니다. " + " / ".join(tried))


class _OpenFailed(Exception):
    pass


def _encode(info, out_path, start, end, render, progress, cancelled, codec, crf):
    end = info.frame_count - 1 if end is None else min(end, info.frame_count - 1)
    W, H = info.width - info.width % 2, info.height - info.height % 2
    tmp = out_path + ".part" + os.path.splitext(out_path)[1]
    out = av.open(tmp, "w")
    n_written = 0
    try:
        rate = Fraction(round(info.fps * 1000), 1000) if info.fps > 0 else Fraction(30)
        ovs = out.add_stream(codec, rate=rate)
        ovs.width, ovs.height = W, H
        ovs.pix_fmt = "yuv420p"
        ovs.time_base = info.time_base
        ctb = info.time_base
        if codec == "mpeg4" and ctb.denominator > 65535:     # MPEG-4 는 16비트 시간 단위
            ctb = Fraction(1, min(65535, int(round(info.fps * 1000))))
        ovs.codec_context.time_base = ctb   # 인코더가 PTS 를 1/fps 로 반올림하지 않도록(VFR 보존)
        if codec == "libx264":
            ovs.options = {"crf": str(crf), "preset": "medium"}
        else:
            ovs.bit_rate = max(2_000_000, int(W * H * info.fps * 0.15))
        t0, t1 = info.time_of(start), info.time_of(end) + 1.0 / max(1.0, info.fps)
        audio = _AudioPump(info.path, out, t0, t1, float(info.pts[0] * info.time_base)) if info.has_audio else None
        p0 = info.pts[start]
        last_pts = -1
        total = end - start + 1
        for i, img, _ in iter_frames(info, start, end):
            if cancelled():
                raise Cancelled()
            if render is not None:
                img = render(img, i)
            if img.shape[1] != W or img.shape[0] != H:
                img = img[:H, :W]
            fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
            pts = info.pts[i] - p0
            if pts <= last_pts:
                pts = last_pts + 1
            last_pts = pts
            fr.pts = pts
            fr.time_base = info.time_base
            try:
                pkts = ovs.encode(fr)
            except (av.error.FFmpegError, OSError, ValueError) as e:
                if n_written == 0:
                    raise _OpenFailed(str(e)) from e
                raise
            for pkt in pkts:
                out.mux(pkt)
            n_written += 1
            if audio:
                audio.pump_until(float(pts * info.time_base) + 0.5)
            if n_written % 10 == 0:
                progress(n_written / total, f"저장 중 {n_written}/{total} 프레임")
        for pkt in ovs.encode(None):
            out.mux(pkt)
        if audio:
            audio.close()
        out.close()
        os.replace(tmp, out_path)
    except BaseException:
        try:
            out.close()
        except Exception:
            pass
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    progress(1.0, "저장 완료")
    return {"frames": n_written, "codec": codec}


def same_file(a: str, b: str) -> bool:
    """두 경로가 같은 파일인지 (대소문자·상대경로·바로가기 경로 차이 무시)."""
    try:
        if os.path.exists(a) and os.path.exists(b):
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def check_out_path(info: VideoInfo, out: str, ext: str) -> str:
    """v0.4.1: 사용자가 지정한 저장 경로 확인 — 확장자 맞춤, 원본 덮어쓰기 금지, 폴더 생성."""
    out = os.path.abspath(out)
    if os.path.splitext(out)[1].lower() != ext.lower():
        out += ext
    if same_file(out, info.path) or same_file(os.path.splitext(out)[0] + "_report.json", info.path):
        raise ValueError("원본 영상과 같은 파일에는 저장할 수 없습니다. 다른 이름이나 폴더를 고르세요.")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    return out


def default_export_path(pr: Project, info: VideoInfo, folder: str | None = None) -> str:
    stem = os.path.splitext(os.path.basename(info.path))[0]
    return unique_path(folder or pr.sub("03_Mosaic"), stem, "mosaic", ".mp4")


def trim_ext(info: VideoInfo, fast: bool) -> str:
    return (os.path.splitext(info.path)[1].lower() or ".mp4") if fast else ".mp4"


def default_trim_path(pr: Project, info: VideoInfo, fast: bool, folder: str | None = None) -> str:
    stem = os.path.splitext(os.path.basename(info.path))[0]
    return unique_path(folder or pr.sub("02_Trimmed"), stem, "trimmed", trim_ext(info, fast))


def secure_for(pr: Project, info: VideoInfo):
    """복원 방지 방식이면 SecureMosaic (기준 프레임은 필요할 때만 따로 읽음). 반환: (객체|None, 닫기 함수)."""
    if pr.style.method != "secure":
        return None, lambda: None
    box = {}

    def get(g):
        if "r" not in box:
            box["r"] = VideoReader(info)
        return box["r"].get(g)

    def close():
        if "r" in box:
            box["r"].close()
    return SecureMosaic(pr, info.fps, get), close


def export_mosaic(pr: Project, info: VideoInfo, progress=lambda p, m: None, cancelled=lambda: False,
                  start: int = 0, end: int | None = None, codec: str = "libx264", out_path: str | None = None) -> str:
    """모자이크 영상 저장. out_path 를 주면 그 경로(확인된 덮어쓰기 포함), 없으면 03_Mosaic 에 번호 붙여 저장."""
    out = check_out_path(info, out_path, ".mp4") if out_path else default_export_path(pr, info)
    before = pr.sha256 or sha256_file(info.path)

    sec, closer = secure_for(pr, info)

    def render(img, f):
        return render_frame(pr, img, f, sec, inplace=True)

    try:
        r = encode_video(info, out, start, end, render, progress, cancelled, codec)
    finally:
        closer()
    after = sha256_file(info.path)
    rep = {
        "생성일시": _dt.datetime.now().isoformat(timespec="seconds"),
        "원본": info.path, "원본_SHA256_작업전": before, "원본_SHA256_작업후": after,
        "원본_변경없음": before == after,
        "출력": out, "출력_SHA256": sha256_file(out), "프레임수": r["frames"], "인코더": r["codec"],
        "모자이크_대상_인물": [p.name() for p in pr.persons if p.selected],
        "제외_인물": [p.name() for p in pr.persons if not p.selected],
        "수동_키프레임_수": sum(len(p.manual) for p in pr.persons),
        "수동_전용_인물_수": sum(1 for p in pr.persons if not p.auto and p.manual),
        "추정박스_정리": {p.name(): p.pruned for p in pr.persons if p.pruned},
        "근거약한_인물": [p.name() for p in pr.persons if p.weak],
        "미확인_누락검사_경고": len(pr.issues),
        "모자이크_방식": pr.style.method, "강도": pr.style.strength, "여백": pr.style.padding,
    }
    if pr.style.method == "secure":     # 무늬 씨앗은 기록하지 않음(복원 단서가 되므로)
        rep["복원방지"] = {"긴변_칸수": secure_blocks(pr.style.strength), "색단계": 256 // SECURE_STEP,
                       "시간고정_초": pr.style.hold_sec, "적용_여백": eff_padding(pr.style),
                       "최소_여백": SECURE_MIN_PAD, "고정무늬": "인물별 무작위(씨앗 저장 안 함)"}
    with open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8") as fp:
        json.dump(rep, fp, ensure_ascii=False, indent=2)
    pr.exports.append({"path": out, "time": rep["생성일시"]})
    return out


def find_ffmpeg() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    for c in (r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"):
        if os.path.exists(c):
            return c
    return None


def trim(pr: Project, info: VideoInfo, a: int, b: int, fast: bool = False,
         progress=lambda p, m: None, cancelled=lambda: False, out_path: str | None = None) -> str:
    """구간 자르기. 정밀(기본): 프레임 단위 재인코딩 / 빠른: 스트림 복사(키프레임 단위).
    out_path 를 주면 그 경로, 없으면 02_Trimmed 에 번호 붙여 저장."""
    if a > b:
        a, b = b, a
    out = (check_out_path(info, out_path, trim_ext(info, fast)) if out_path
           else default_trim_path(pr, info, fast))
    if fast:
        ff = find_ffmpeg()
        if not ff:
            raise RuntimeError("빠른 자르기에는 FFmpeg 실행 파일이 필요합니다. 정밀 자르기를 사용하세요.")
        t0, t1 = info.time_of(a), info.time_of(b) + 1.0 / info.fps
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-ss", f"{t0:.6f}", "-i", info.path,
               "-t", f"{t1 - t0:.6f}", "-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero", "-y"]
        # 임시 파일에 쓰고 끝나면 바꿔 넣음 (덮어쓰기 확인을 받은 기존 파일도 실패 시 그대로 남음)
        tmp = out + ".part" + os.path.splitext(out)[1]
        progress(0.1, "빠른 자르기(스트림 복사) 중")
        try:
            subprocess.run(cmd + [tmp], check=True, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            os.replace(tmp, out)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        progress(1.0, "자르기 완료")
        return out
    encode_video(info, out, a, b, None, progress, cancelled)
    return out


def verify(pr: Project, info: VideoInfo, stride: int = 1, progress=lambda p, m: None, cancelled=lambda: False,
           start: int = 0, end: int | None = None) -> list:
    """누락 검사: 모자이크 적용 후 프레임에서 낮은 임계값으로 얼굴을 다시 찾는다.
    모자이크 밖에서 발견되고, 제외 인물의 박스와도 겹치지 않는 얼굴 = 경고."""
    from .mask import person_boxes
    from .track import iou
    fd = FaceDetector(score=0.35, max_side=max(1280, max(info.width, info.height) // 2 * 2), tile=False)
    end = info.frame_count - 1 if end is None else end
    issues = []
    total = end - start + 1
    sec, closer = secure_for(pr, info)
    try:
        issues = _verify_loop(pr, info, fd, sec, stride, progress, cancelled, start, end, total)
    finally:
        closer()
    progress(1.0, f"누락 검사 완료: 경고 {len(issues)}건")
    return issues


def _verify_loop(pr, info, fd, sec, stride, progress, cancelled, start, end, total) -> list:
    from .mask import person_boxes
    from .track import iou
    issues = []
    for k, (i, img, _) in enumerate(iter_frames(info, start, end)):
        if cancelled():
            raise Cancelled()
        if (i - start) % stride:
            continue
        boxes = render_boxes(pr, i)
        img = render_frame(pr, img, i, sec, inplace=True)       # 건너뛴 기준 프레임은 secure 가 따로 읽음
        excl = [b for p in pr.persons if not p.selected for b in person_boxes(p, i)]
        masked = [padded(b, eff_padding(pr.style)) for b in boxes]
        for row in fd.detect(img):
            fb = row[:4]
            if any(_covered(fb, m) > 0.5 for m in masked):
                continue
            if any(iou(fb, e) > 0.3 for e in excl):
                continue
            issues.append([int(i), float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3])])
        if k % 10 == 0:
            progress((k + 1) / total, f"누락 검사 {k + 1}/{total} 프레임 (경고 {len(issues)})")
    return issues


def _covered(a, m) -> float:
    iw = max(0.0, min(a[0] + a[2], m[0] + m[2]) - max(a[0], m[0]))
    ih = max(0.0, min(a[1] + a[3], m[1] + m[3]) - max(a[1], m[1]))
    return iw * ih / max(1.0, a[2] * a[3])
