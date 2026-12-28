"""FFmpeg/ffprobe helpers: probing, analysis-frame extraction, raw YUV decode/encode pipes.

Orientation: analysis frames (and therefore masks and user prompts) are in *display*
orientation, i.e. upright as the user sees it; decoding/encoding for the render works on the
*coded* orientation (``-noautorotate``) and re-attaches the rotation tag, so pixels are never
resampled. :func:`display_mask_to_coded` maps between the two.

Rendering works directly on planar YUV (8-bit ``yuv420p`` or 10-bit ``yuv420p10le``) so that the
original colour values are never converted to RGB and back. Pixels outside the effect mask are
therefore bit-identical before encoding, and HDR (PQ/HLG) code values are untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    frame_rate: Fraction  # r_frame_rate
    avg_frame_rate: Fraction
    num_frames: int
    duration: float
    codec: str
    pix_fmt: str
    bit_depth: int
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    color_range: str | None
    has_audio: bool
    rotation: int
    # (stream index, codec tag) of timed-metadata tracks, e.g. (2, "tmcd"), (3, "gpmd")
    data_streams: tuple[tuple[int, str], ...] = ()

    @property
    def is_vfr(self) -> bool:
        return self.frame_rate != self.avg_frame_rate

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in ("smpte2084", "arib-std-b67")

    @property
    def display_size(self) -> tuple[int, int]:
        """(width, height) as displayed, i.e. after applying the rotation tag."""
        if self.rotation % 180:
            return self.height, self.width
        return self.width, self.height

    @property
    def raw_pix_fmt(self) -> str:
        """Planar YUV format used for the processing pipe."""
        return "yuv420p10le" if self.bit_depth > 8 else "yuv420p"


def _frac(s: str | None) -> Fraction:
    if not s or s in ("0/0", "N/A"):
        return Fraction(0)
    return Fraction(s)


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    data = json.loads(out)
    vstreams = [s for s in data["streams"] if s["codec_type"] == "video"]
    if not vstreams:
        raise ValueError(f"{path}: no video stream")
    v = vstreams[0]
    rotation = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    pix_fmt = v.get("pix_fmt", "")
    bit_depth = int(v.get("bits_per_raw_sample") or (10 if "10" in pix_fmt else 8))
    duration = float(v.get("duration") or data["format"].get("duration") or 0)
    rate = _frac(v.get("r_frame_rate"))
    nb = v.get("nb_frames")
    num_frames = int(nb) if nb and nb != "N/A" else round(duration * float(rate))
    width, height = int(v["width"]), int(v["height"])
    if width % 2 or height % 2:
        # 4:2:0 planes of odd-sized frames are ceil-sized; not worth supporting for camera footage.
        raise ValueError(f"{path}: odd frame size {width}x{height} is not supported")
    return VideoInfo(
        path=path,
        width=width,
        height=height,
        frame_rate=rate,
        avg_frame_rate=_frac(v.get("avg_frame_rate")),
        num_frames=num_frames,
        duration=duration,
        codec=v["codec_name"],
        pix_fmt=pix_fmt,
        bit_depth=bit_depth,
        color_primaries=v.get("color_primaries"),
        color_transfer=v.get("color_transfer"),
        color_space=v.get("color_space"),
        color_range=v.get("color_range"),
        has_audio=any(s["codec_type"] == "audio" for s in data["streams"]),
        rotation=rotation,
        data_streams=tuple((s["index"], s.get("codec_tag_string", "")) for s in data["streams"]
                           if s["codec_type"] == "data"),
    )


def analysis_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Downscaled (even) size whose longer side is at most ``max_side``."""
    scale = min(1.0, max_side / max(width, height))
    w = max(2, int(round(width * scale / 2)) * 2)
    h = max(2, int(round(height * scale / 2)) * 2)
    return w, h


class ExtractCancelled(Exception):
    pass


def extract_analysis_frames(
    info: VideoInfo,
    out_dir: Path,
    max_side: int,
    jpeg_quality: int = 2,
    progress: Callable[[int, int], bool] | None = None,
) -> tuple[int, int, int]:
    """Write every frame as ``00000.jpg``… (SAM2's naming), upright. Returns (w, h, count).

    The count is what ffmpeg actually decoded — the container's ``nb_frames`` is not trusted.
    HDR sources are converted to SDR for analysis only; the render never goes through this path.
    ``progress(done, expected)`` is polled about twice a second; returning False stops ffmpeg and
    raises :class:`ExtractCancelled` (the caller owns cleaning up ``out_dir``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = analysis_size(*info.display_size, max_side)
    vf = []
    if info.is_hdr:
        # Analysis only needs plausible SDR luminance; zscale is not in every build, so a simple
        # colorspace conversion is used. The rendered output never goes through this path.
        vf.append("colorspace=all=bt709:iall=bt2020:fast=1")
    vf.append(f"scale={w}:{h}:flags=area")
    cmd = [
        FFMPEG, "-v", "error", "-y", "-i", str(info.path), "-map", "0:v:0",
        "-vf", ",".join(vf), "-fps_mode", "passthrough",
        "-q:v", str(jpeg_quality), "-start_number", "0",
        str(out_dir / "%05d.jpg"),
    ]
    # stderr goes to a file: a pipe could fill up (a damaged file logs per frame) and stall ffmpeg
    errf = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stderr=errf)
    try:
        while True:
            try:
                proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if progress is not None:
                    done = sum(1 for _ in os.scandir(out_dir))
                    if not progress(min(done, info.num_frames), info.num_frames):
                        raise ExtractCancelled()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    errf.seek(0)
    err = errf.read()[-20000:].decode(errors="replace")
    errf.close()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, stderr=err)
    return w, h, len(list(out_dir.glob("*.jpg")))


def display_mask_to_coded(mask: np.ndarray, rotation: int) -> np.ndarray:
    """Map a mask from display (autorotated) orientation back to the coded frame orientation.

    ``rotation`` is ffprobe's display-matrix rotation in degrees (e.g. -90 for iPhone portrait).
    Verified against ffmpeg's autorotate in tests/test_core.py::test_display_mask_to_coded.
    """
    k = (rotation // 90) % 4
    return np.rot90(mask, k=-k) if k else mask


# ---------------------------------------------------------------------------- raw YUV pipes


@dataclass
class YuvFrame:
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray


def _plane_shapes(w: int, h: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (h, w), (h // 2, w // 2)


def decode_yuv(info: VideoInfo) -> Iterator[YuvFrame]:
    """Stream decoded frames (coded orientation) as planar YUV 4:2:0 arrays (uint8 or uint16).

    Raises if ffmpeg exits with an error, so a truncated decode cannot pass as a full render.
    """
    dtype = np.uint16 if info.bit_depth > 8 else np.uint8
    (yh, yw), (ch, cw) = _plane_shapes(info.width, info.height)
    ysz, csz = yh * yw, ch * cw
    frame_bytes = (ysz + 2 * csz) * np.dtype(dtype).itemsize
    proc = subprocess.Popen(
        [
            FFMPEG, "-v", "error", "-noautorotate", "-i", str(info.path), "-map", "0:v:0",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", info.raw_pix_fmt, "-",
        ],
        stdout=subprocess.PIPE,
        bufsize=frame_bytes,
    )
    assert proc.stdout is not None
    finished = False
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                finished = True
                break
            arr = np.frombuffer(buf, dtype=dtype).copy()
            yield YuvFrame(
                arr[:ysz].reshape(yh, yw),
                arr[ysz : ysz + csz].reshape(ch, cw),
                arr[ysz + csz :].reshape(ch, cw),
            )
    finally:
        if not finished:  # consumer stopped early (cancel/error): don't wait for a full decode
            proc.kill()
        proc.stdout.close()
        rc = proc.wait()
    if finished and rc != 0:
        raise RuntimeError(f"ffmpeg decode of {info.path} failed (exit {rc})")


COPYABLE_DATA_TAGS = {"tmcd", "gpmd"}

VIDEO_ENCODERS = {
    # (codec, hw) -> ffmpeg encoder
    ("hevc", True): "hevc_videotoolbox",
    ("h264", True): "h264_videotoolbox",
    ("hevc", False): "libx265",
    ("h264", False): "libx264",
}


@dataclass
class EncodeSettings:
    codec: str = "hevc"  # "hevc" | "h264"
    hardware: bool = True
    bitrate: str | None = None  # e.g. "80M"; None -> derive from source
    quality: int | None = None  # VideoToolbox -q:v (1-100) when bitrate is None


def timed_metadata_args(info: VideoInfo, out_path: Path, source_input: int,
                        tags: frozenset[str] | set[str] = COPYABLE_DATA_TAGS) -> list[str]:
    """ffmpeg args that stream-copy the source's timecode/telemetry tracks into a .mov output.

    GoPro timecode (tmcd) and GPMF telemetry (gpmd) re-mux byte-identical (measured, Phase 1).
    iPhone "mebx" tracks are NOT copied: ffmpeg rewrites their sample description with a bogus
    tag. MP4 output can hold none of these.
    """
    if out_path.suffix.lower() != ".mov":
        return []
    keep = [i for i, tag in info.data_streams if tag in COPYABLE_DATA_TAGS and tag in tags]
    args: list[str] = []
    for i in keep:
        args += ["-map", f"{source_input}:{i}"]
    if keep:
        args += ["-c:d", "copy", "-copy_unknown"]
    return args


class YuvEncoder:
    """Encodes planar YUV frames from a pipe, muxing the source audio with ``-c:a copy``."""

    def __init__(self, info: VideoInfo, out_path: Path, settings: EncodeSettings, source_bitrate: int | None):
        if settings.codec == "h264" and info.bit_depth > 8:
            raise ValueError("H.264 output of 10-bit/HDR sources is not supported; use HEVC")
        self.info = info
        enc = VIDEO_ENCODERS[(settings.codec, settings.hardware)]
        rate = info.frame_rate if not info.is_vfr else info.avg_frame_rate
        cmd = [
            FFMPEG, "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", info.raw_pix_fmt,
            "-s", f"{info.width}x{info.height}", "-framerate", str(rate),
        ]
        if info.rotation:
            # Input options: tag the raw stream, and keep ffmpeg from autorotating the pixels so
            # the tag is passed through to the output instead.
            cmd += ["-display_rotation", str(info.rotation), "-noautorotate"]
        cmd += [
            "-i", "-",
            "-i", str(info.path),
            "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy",
        ]
        cmd += timed_metadata_args(info, out_path, source_input=1)
        cmd += [
            "-c:v", enc,
        ]
        if settings.bitrate:
            cmd += ["-b:v", settings.bitrate]
        elif settings.quality is not None and settings.hardware:
            cmd += ["-q:v", str(settings.quality)]
        elif source_bitrate:
            cmd += ["-b:v", str(int(source_bitrate * 1.1))]
        if info.bit_depth > 8:
            if settings.hardware:
                cmd += ["-profile:v", "main10", "-pix_fmt", "p010le"]
            else:
                cmd += ["-pix_fmt", "yuv420p10le"]
        else:
            cmd += ["-pix_fmt", "yuv420p"]
        if settings.codec == "hevc":
            cmd += ["-tag:v", "hvc1"]  # QuickTime / Resolve friendly
        # Colour tags: a raw pipe carries none. Output-level -color_* flags alone were measured to
        # be dropped for primaries/transfer (ffmpeg 9.1, both VideoToolbox and x265), so the
        # values are stamped onto the frames with setparams, which the encoders then honour.
        params = []
        for key, val in (
            ("color_primaries", info.color_primaries),
            ("color_trc", info.color_transfer),
            ("colorspace", info.color_space),
            ("range", {"tv": "limited", "pc": "full"}.get(info.color_range or "", None)),
        ):
            if val and val != "unknown":
                params.append(f"{key}={val}")
        if params:
            cmd += ["-vf", "setparams=" + ":".join(params)]
        cmd += ["-movflags", "+faststart", str(out_path)]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: YuvFrame) -> None:
        assert self.proc.stdin is not None
        for plane in (frame.y, frame.u, frame.v):
            self.proc.stdin.write(np.ascontiguousarray(plane).tobytes())

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed: {' '.join(self.cmd)}")


def count_video_packets(path: Path) -> int | None:
    """Number of packets (= frames) in the first video stream, read without decoding."""
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    return int(out) if out.isdigit() else None


def source_video_bitrate(path: Path) -> int | None:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=bit_rate",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    return int(out) if out.isdigit() else None
