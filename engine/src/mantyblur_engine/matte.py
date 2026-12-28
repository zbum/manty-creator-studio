"""Matte export: the regions a render would cover, as a greyscale video for an editor.

White = apply the effect, black = leave alone, grey = the soft edge. The matte uses exactly the
render's geometry (same per-object timelines, gap fill, expansion and feathering, via
``effects.region_alpha_full``), so applying a mosaic through it in DaVinci Resolve (or Premiere,
After Effects...) covers what MantyBlur's own render would.

Output: Apple ProRes 422 (.mov), 10-bit limited range, in the source's coded size with its
rotation tag, the source's frame count and frame rate, and its timecode track copied, so the
matte lines up with the original clip frame for frame (Resolve expects a clip matte to match the
clip's length and timecode). Variable-frame-rate sources are refused: a constant-rate matte
cannot line up with them frame for frame. Only the timecode is taken from the source (no other
metadata such as GPS location).
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .effects import EffectSettings, region_alpha_full
from .masks import MaskStore
from .media import FFMPEG, VideoInfo, count_video_packets, display_mask_to_coded, timed_metadata_args
from .render import FrameCountMismatch, ObjectTimeline, RenderCancelled, _bbox_to_coded

Y_BLACK, Y_WHITE, C_NEUTRAL = 64, 940, 512  # 10-bit limited range


class MatteEncodeError(RuntimeError):
    """ffmpeg failed to encode (e.g. VideoToolbox ProRes unavailable): retried in software."""


@dataclass
class MatteStats:
    frames: int = 0
    seconds: float = 0.0
    covered_frames: int = 0
    box_fallback_frames: dict[int, int] | None = None

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def matte_cmd(info: VideoInfo, out_path: Path, hardware: bool = True) -> list[str]:
    rate = info.frame_rate  # constant-rate sources only (VFR is refused before this)
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
           "-s", f"{info.width}x{info.height}", "-framerate", str(rate)]
    if info.rotation:
        cmd += ["-display_rotation", str(info.rotation), "-noautorotate"]
    cmd += ["-i", "-", "-i", str(info.path), "-map", "0:v:0"]
    # timecode only: GoPro telemetry (gpmd) carries the GPS track, which a matte must not leak
    cmd += timed_metadata_args(info, out_path, source_input=1, tags={"tmcd"})
    if hardware:
        cmd += ["-c:v", "prores_videotoolbox", "-profile:v", "standard"]
    else:
        cmd += ["-c:v", "prores_ks", "-profile:v", "2"]
    cmd += ["-vf", "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-tag:v", "apcn", str(out_path)]
    return cmd


def export_matte(
    info: VideoInfo,
    store: MaskStore,
    settings: dict[int, EffectSettings],
    out_path: Path,
    num_frames: int,
    work_range: tuple[int, int] | None = None,
    hardware: bool = True,
    progress: Callable[[int, int], bool] | None = None,
) -> MatteStats:
    """Write the matte of all objects in ``settings`` over the whole clip (black outside
    ``work_range``). The source is not decoded: frames come from the analysis (``num_frames``),
    checked against the source's packet count. A failed or cancelled export deletes the partial
    file. If the VideoToolbox ProRes encoder fails, the export is retried once in software."""
    if out_path.suffix.lower() != ".mov":
        raise ValueError("matte must be a .mov (ProRes)")
    if info.is_vfr:
        raise ValueError("variable frame rate source: a constant-rate matte would drift")
    if info.width % 2 or info.height % 2:
        raise ValueError(f"odd frame size {info.width}x{info.height} is not supported")
    packets = count_video_packets(info.path)
    if packets is not None and packets != num_frames:
        raise FrameCountMismatch(f"source has {packets} frames, analysis {num_frames}: re-open the video")
    try:
        return _export(info, store, settings, out_path, num_frames, work_range, hardware, progress)
    except MatteEncodeError:
        if not hardware:
            raise
        return _export(info, store, settings, out_path, num_frames, work_range, False, progress)


def _export(info, store, settings, out_path, num_frames, work_range, hardware, progress) -> MatteStats:
    metas = {oid: store.load_meta(oid) for oid in settings}
    if any(m.num_frames != num_frames for m in metas.values()):
        raise FrameCountMismatch("objects were analysed with a different frame count")
    timelines = {oid: ObjectTimeline(store, metas[oid], s) for oid, s in settings.items()}
    lo, hi = work_range if work_range is not None else (0, num_frames - 1)
    W, H = info.width, info.height
    black_y = np.full((H, W), Y_BLACK, np.uint16).tobytes()
    chroma = np.full((H, W // 2), C_NEUTRAL, np.uint16).tobytes()
    cmd = matte_cmd(info, out_path, hardware)
    err = tempfile.TemporaryFile()  # a file, not a pipe: ffmpeg can never block on its stderr
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
    st = MatteStats()
    t0 = time.perf_counter()
    ok = False

    def ffmpeg_error() -> str:
        err.seek(0)
        return err.read().decode(errors="replace").strip()[-500:]

    try:
        assert proc.stdin is not None
        for t in range(num_frames):
            alpha = None
            if lo <= t <= hi:
                for oid, tl in timelines.items():
                    res = tl.at(t)
                    if res is None:
                        continue
                    m, bbox = res
                    if info.rotation:
                        m = display_mask_to_coded(m, info.rotation)
                        bbox = _bbox_to_coded(bbox, m.shape, info.rotation)
                    s = settings[oid]
                    region = region_alpha_full(H, W, m, s, bbox if s.region != "mask" else None)
                    if region is None:
                        continue
                    y0, x0, a = region
                    if alpha is None:
                        alpha = np.zeros((H, W), np.float32)
                    roi = alpha[y0 : y0 + a.shape[0], x0 : x0 + a.shape[1]]
                    np.maximum(roi, a, out=roi)
            try:
                if alpha is None:
                    proc.stdin.write(black_y)
                else:
                    st.covered_frames += 1
                    y = (Y_BLACK + np.rint(alpha * (Y_WHITE - Y_BLACK))).astype(np.uint16)
                    proc.stdin.write(y.tobytes())
                proc.stdin.write(chroma)
                proc.stdin.write(chroma)
            except BrokenPipeError:
                proc.wait()
                raise MatteEncodeError(f"matte encode failed: {ffmpeg_error()}") from None
            st.frames += 1
            if progress and not progress(st.frames, num_frames):
                raise RenderCancelled()
        proc.stdin.close()
        if proc.wait() != 0:
            raise MatteEncodeError(f"matte encode failed: {ffmpeg_error()}")
        st.box_fallback_frames = {oid: tl.mask_meta_mismatch for oid, tl in timelines.items()
                                  if tl.mask_meta_mismatch}
        ok = True
    finally:
        if not ok:
            proc.kill()
            proc.wait()
            out_path.unlink(missing_ok=True)
        err.close()
    st.seconds = time.perf_counter() - t0
    return st
