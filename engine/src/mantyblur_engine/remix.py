"""Replace a clip's sound: music removed / speech emphasised, written into a new file.

The video stream is copied untouched (no re-encode); only the audio is replaced. The new audio
is the separated stems (see ``audio``) mixed with per-stem gains inside the separated part and the
original sound everywhere else, so a clip with a work range keeps its own sound outside it. The
output keeps the source's length, timecode track and frame timing, so it can replace the source
in an editor. Audio-only sources give a WAV.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .audio import HANDLE_S, STEMS, AudioExportError, AudioSource, Separator, export_stems, stem_paths
from .media import FFMPEG, FFPROBE, VideoInfo, timed_metadata_args
from .render import RenderCancelled

# Gains in dB; None mutes the stem. Default: the music gone, speech forward, ambience a bit down.
DEFAULT_GAINS_DB: dict[str, float | None] = {"speech": 4.0, "effects": -6.0, "music": None}
FADE_S = 0.02        # crossfade between the original and the remix at the separated part's edges
BLOCK = 48000        # samples per mixing block


@dataclass
class RemixStats:
    out: Path
    seconds: float = 0.0
    audio_seconds: float = 0.0
    separated: tuple[float, float] = (0.0, 0.0)  # seconds on the video timeline
    clipped: int = 0                             # samples limited to full scale
    warning: str | None = None
    level_db: dict[str, float] = field(default_factory=dict)

    @property
    def speed(self) -> float:
        return self.audio_seconds / self.seconds if self.seconds else 0.0


def gains_linear(gains_db: dict[str, float | None]) -> dict[str, float]:
    out = {}
    for s in STEMS:
        g = gains_db.get(s, DEFAULT_GAINS_DB[s])
        if g is not None and (isinstance(g, bool) or not isinstance(g, (int, float))):
            raise AudioExportError(f"{s} 음량은 숫자(dB) 또는 null이어야 합니다: {g!r}")
        if g is not None and not -60.0 <= float(g) <= 24.0:
            raise AudioExportError(f"{s} 음량이 범위(-60–+24 dB)를 벗어났습니다: {g}")
        out[s] = 0.0 if g is None else float(10 ** (float(g) / 20))
    return out


def check_not_source(out: Path, source: Path) -> None:
    """Refuse to write onto the source (also through another case on APFS, or a hard link)."""
    if out.resolve() == source.resolve() or (out.exists() and out.samefile(source)):
        raise AudioExportError("원본 파일에는 덮어쓸 수 없습니다. 다른 이름으로 저장하세요.")


def mix_weight(idx: np.ndarray, a: int, b: int, n: int, fade: int) -> np.ndarray:
    """Weight of the remix (vs the original) at sample ``idx``: 1 inside [a, b), 0 outside, with
    linear ramps of ``fade`` samples just inside an edge that is not the file's start or end."""
    left = np.ones(len(idx)) if a <= 0 else np.clip((idx - a + 1) / fade, 0.0, 1.0)
    right = np.ones(len(idx)) if b >= n else np.clip((b - idx) / fade, 0.0, 1.0)
    w = np.minimum(left, right)
    w[(idx < a) | (idx >= b)] = 0.0
    return w


def output_suffix(has_video: bool, requested: Path) -> Path:
    """Videos become .mov (holds the timecode track and PCM sound), audio becomes .wav."""
    return requested.with_suffix(".mov" if has_video else ".wav")


def _decoder(path: Path, n: int, sr: int, original: bool) -> list[str]:
    """f32le stereo at ``sr``, exactly ``n`` samples (padded / trimmed like the stems)."""
    pre = ["-map", "0:a:0", "-vn", "-sn", "-dn"] if original else []
    return [FFMPEG, "-nostdin", "-v", "error", "-i", str(path), *pre,
            "-af", f"aresample=async=1,aresample={sr},apad=whole_len={n},atrim=end_sample={n}",
            "-ac", "2", "-f", "f32le", "-"]


def _format_start(path: Path) -> float:
    """The container's start time: ffmpeg shifts an input by it, so copied streams keep only
    their start relative to it."""
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=start_time", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    try:
        return float(json.loads(out)["format"].get("start_time") or 0)
    except (ValueError, KeyError):
        return 0.0


def _muxer(src: AudioSource, video: VideoInfo | None, out: Path) -> list[str]:
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-y"]
    if video is not None:
        cmd += ["-i", str(src.path)]
    cmd += ["-f", "f32le", "-ar", str(src.sample_rate), "-ac", "2", "-i", "-"]
    if video is None:
        return cmd + ["-c:a", "pcm_s24le", "-rf64", "auto", "-f", "wav", str(out)]
    # The new sound starts where the source's audio did, relative to the copied video. (-itsoffset
    # is ignored for a raw pipe input — measured, ffmpeg 9.1 — so the timestamps are shifted.)
    off = max(0.0, src.audio_start - _format_start(Path(src.path)))
    cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s24le"]
    if off > 1e-6:
        cmd += ["-filter:a", f"asetpts=PTS+{off:.6f}/TB"]
    cmd += timed_metadata_args(video, out, source_input=0)
    cmd += ["-map_metadata", "0", "-movflags", "+faststart", "-f", "mov", str(out)]
    return cmd


def remix(
    src: AudioSource,
    video: VideoInfo | None,
    separate: Separator | None,
    out: Path,
    gains_db: dict[str, float | None] | None = None,
    time_range: tuple[float, float] | None = None,
    progress: Callable[[int, int], bool] | None = None,
    overwrite: bool = True,
    stems: dict[str, Path] | None = None,
) -> RemixStats:
    """Write ``src`` with its sound replaced to ``out`` (.mov for a video, .wav for audio only).
    ``stems``: full-length stems already separated (see ``stem_cache``); then nothing is
    separated and ``separate`` is unused. Progress is in seconds of separated audio then one last
    step for writing the file; with ``stems``, in seconds of mixed audio."""
    gains = gains_linear(gains_db or {})
    check_not_source(out, Path(src.path))
    if out.is_dir():
        raise AudioExportError(f"{out.name}: 같은 이름의 폴더가 있습니다.")
    if out.exists() and not overwrite:
        raise AudioExportError(f"이미 있는 파일: {out.name}")
    t0 = time.perf_counter()
    n, sr = src.num_samples, src.sample_rate
    part = out.with_name(out.name + ".part")
    stats = RemixStats(out=out)

    off = src.video_start - src.audio_start  # video timeline -> audio stream time
    with tempfile.TemporaryDirectory(prefix=".mb-remix-", dir=out.parent) as td:
        steps: list[int] = [1]
        cached = stems is not None
        if stems is not None:
            paths = stems
            if time_range is None:
                a, b = 0, n
            else:
                a = max(0, round((time_range[0] - HANDLE_S + off) * sr))
                b = min(n, round((time_range[1] + HANDLE_S + off) * sr))
            if b <= a:
                raise AudioExportError("작업 구간에 오디오가 없습니다.")
            stats.separated = (a / sr - off, b / sr - off)
            steps[0] = n // sr + 1
            stats.audio_seconds = n / sr
        else:
            paths = stem_paths(Path(td), "stem")

            def sep_progress(done: int, total: int) -> bool:
                steps[0] = total + 1
                return progress(done, total + 1) if progress else True

            st = export_stems(src, separate, paths, time_range, progress=sep_progress)
            stats.separated, stats.audio_seconds, stats.warning = st.separated, st.audio_seconds, st.warning
            stats.level_db = st.level_db
            # the separated part in samples of the source's audio stream
            a = max(0, round((st.separated[0] + off) * sr))
            b = min(n, round((st.separated[1] + off) * sr))
        fade = max(1, round(FADE_S * sr))

        procs: list[subprocess.Popen] = []
        errs: list = []

        def spawn(cmd, **kw) -> subprocess.Popen:
            ef = tempfile.TemporaryFile()
            errs.append(ef)
            p = subprocess.Popen(cmd, stderr=ef, **kw)
            procs.append(p)
            return p

        def err(i: int) -> str:
            errs[i].seek(0)
            return errs[i].read().decode(errors="replace").strip()[-400:]

        ok = False
        try:
            orig = spawn(_decoder(Path(src.path), n, sr, original=True), stdout=subprocess.PIPE)
            stem_procs = {s: spawn(_decoder(paths[s], n, sr, original=False), stdout=subprocess.PIPE) for s in STEMS}
            mux = spawn(_muxer(src, video, part), stdin=subprocess.PIPE)
            pos = 0
            while pos < n:
                m = min(BLOCK, n - pos)

                def read(p: subprocess.Popen) -> np.ndarray:
                    raw = p.stdout.read(m * 8)
                    x = np.frombuffer(raw[: len(raw) // 8 * 8], np.float32).reshape(-1, 2)
                    if len(x) < m:  # decoders pad to n: a short read means one failed
                        if p.poll() not in (None, 0):
                            raise AudioExportError(f"오디오 읽기 실패: {err(procs.index(p))}")
                        x = np.concatenate([x, np.zeros((m - len(x), 2), np.float32)])
                    return x

                o = read(orig)
                mix = sum(read(stem_procs[s]) * gains[s] for s in STEMS)
                w = mix_weight(np.arange(pos, pos + m), a, b, n, fade)[:, None]
                y = (w * mix + (1.0 - w) * o).astype(np.float32)
                over = np.abs(y) > 1.0
                if over.any():
                    stats.clipped += int(over.any(axis=1).sum())  # sample frames, not channels
                    np.clip(y, -1.0, 1.0, out=y)
                try:
                    mux.stdin.write(np.ascontiguousarray(y).tobytes())
                except BrokenPipeError:
                    mux.wait()
                    raise AudioExportError(f"파일 저장 실패: {err(len(procs) - 1)}") from None
                pos += m
                # the mixing / muxing step: cancellable, shown as the last step
                if progress and pos // BLOCK % 20 == 0:
                    done = min(pos // sr, steps[0] - 1) if cached else steps[0] - 1
                    if not progress(done, steps[0]):
                        raise RenderCancelled()
            for i, p in enumerate(procs[:-1]):
                if p.wait() != 0:
                    raise AudioExportError(f"오디오 읽기 실패: {err(i)}")
            mux.stdin.close()
            if mux.wait() != 0:
                raise AudioExportError(f"파일 저장 실패: {err(len(procs) - 1)}")
            if progress and not progress(steps[0], steps[0]):
                raise RenderCancelled()
            check_not_source(out, Path(src.path))
            if not overwrite and out.exists():
                raise AudioExportError(f"저장하는 동안 같은 이름의 파일이 생겼습니다: {out.name}")
            os.replace(part, out)
            ok = True
        finally:
            for p in procs:
                if not ok:
                    p.kill()
                for f in (p.stdin, p.stdout):
                    if f is not None:
                        try:
                            f.close()
                        except OSError:
                            pass
                p.wait()
            for f in errs:
                f.close()
            if not ok:
                part.unlink(missing_ok=True)
    if stats.clipped > sr // 10:  # more than 0.1 s worth of samples at full scale
        msg = "음성을 키워 일부 소리가 최대 음량을 넘었습니다(잘림). 음성 음량을 조금 낮춰 다시 만들어 보세요."
        stats.warning = f"{stats.warning}\n{msg}" if stats.warning else msg
    stats.seconds = time.perf_counter() - t0
    return stats
