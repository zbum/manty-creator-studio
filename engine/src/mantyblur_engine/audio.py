"""Audio stem export: split a clip's sound into speech / effects (ambience) / music WAVs.

For editors who remove background music (copyright claims) or lift dialogue in their editor
(DaVinci Resolve free has no voice isolation): MantyBlur writes three Broadcast WAVs that line up
with the source clip by timecode, the editor syncs them to the clip and mixes them (e.g. music
muted, ambience down). The separation model is BandIt Plus trained on Divide-and-Remaster
(``bandit`` package); everything runs locally.

Output, per stem: 32-bit float PCM, stereo, the source's sample rate, as many samples as the
source audio stream, and a BWF ``bext`` time reference equal to the source's start timecode, so
"Auto Sync Audio → Based on Timecode" (or any timecode sync) places it exactly on the clip. Only
the time reference is written: no other metadata from the source (GoPro files carry GPS).

Work range: only the part the user edits with (plus ``HANDLE_S`` on each side) is separated; the
rest of each stem is silence. The model needs context, so up to ``CONTEXT`` samples around that
part are fed to it as well (their output is discarded).

Pipeline (streaming, constant memory): ffmpeg decodes the first audio stream to 44.1 kHz stereo
float; 6-second chunks with 50 % overlap go through the model and are overlap-added with a
triangular window; each stem is piped to its own ffmpeg that resamples back to the source rate
and writes the WAV. Partial files are written next to the target and renamed only when all three
succeed; a failed or cancelled export leaves nothing behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from .media import FFMPEG, FFPROBE
from .render import RenderCancelled

MODEL_SR = 44100
CHUNK = 264600          # 6 s at 44.1 kHz: the model's training chunk
STEP = CHUNK // 2       # 50 % overlap (measured: same quality as 75 %, twice as fast)
CONTEXT = CHUNK // 2    # model context fed around the separated part
HANDLE_S = 0.5          # separated audio extends this far past each end of the work range
STEMS = ("speech", "effects", "music")        # output order
MODEL_STEMS = ("speech", "music", "effects")  # the checkpoint's order

CHECKPOINT = "bandit_plus_dnr_sdr_11.47.chpt"
CHECKPOINT_URL = ("https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/"
                  "v.1.0.3/model_bandit_plus_dnr_sdr_11.47.chpt")
CHECKPOINT_SHA256 = "c48284779f7d1258a6527d3aaa18a532d45c1f506e2dcc25d5ab179a8c5e2573"

Separator = Callable[[np.ndarray], np.ndarray]  # (2, CHUNK) float32 -> (3, 2, CHUNK) in MODEL_STEMS order


class AudioExportError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------- probing

@dataclass(frozen=True)
class AudioSource:
    path: Path
    sample_rate: int
    channels: int
    num_samples: int          # samples per channel of the first audio stream
    audio_start: float        # stream start times (s)
    video_start: float
    frame_rate: Fraction      # video r_frame_rate
    timecode: str | None      # start timecode, e.g. "12:39:48;23" (";" = drop frame)


def probe_audio(path: str | Path) -> AudioSource | None:
    """The first audio stream of ``path`` (None if it has none)."""
    path = Path(path)
    out = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                         check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if a is None:
        return None
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    sr = int(a["sample_rate"])

    def start(s) -> float:
        try:
            return float(s.get("start_time") or 0)
        except (TypeError, ValueError):
            return 0.0

    if a.get("duration_ts") not in (None, "N/A") and a.get("time_base"):
        n = round(int(a["duration_ts"]) * Fraction(a["time_base"]) * sr)
    else:
        n = round(float(a.get("duration") or data.get("format", {}).get("duration") or 0) * sr)
    tc = (data.get("format", {}).get("tags") or {}).get("timecode")
    for s in ([v] if v else []) + streams:  # video stream first, then tmcd/audio
        tc = tc or (s.get("tags") or {}).get("timecode")
    rate = Fraction(v["r_frame_rate"]) if v and v.get("r_frame_rate") not in (None, "0/0") else Fraction(0)
    return AudioSource(path, sr, int(a.get("channels") or 2), int(n), start(a), start(v) if v else start(a),
                       rate, tc)


def timecode_seconds(tc: str, rate: Fraction) -> float:
    """Seconds since midnight of SMPTE timecode ``tc`` at frame rate ``rate``.

    ``HH:MM:SS:FF`` counts frames at the nominal rate (30 for 29.97); ``HH:MM:SS;FF`` is drop
    frame (labels 0 and 1 — 0-3 at 59.94 — skipped each minute except every tenth). Real time is
    frames / rate, which is how an editor maps a BWF sample count back to the clip's timecode."""
    drop = ";" in tc or "." in tc
    fields = tc.replace(";", ":").replace(".", ":").split(":")
    if len(fields) != 4:
        raise ValueError(f"bad timecode {tc!r}")
    hh, mm, ss, ff = (int(x) for x in fields)
    if rate <= 0:
        raise ValueError(f"no frame rate for timecode {tc}")
    nominal = round(rate)
    if not (0 <= mm < 60 and 0 <= ss < 60 and 0 <= ff < nominal):
        raise ValueError(f"timecode {tc} does not fit {float(rate):.3f} fps")
    frames = ((hh * 60 + mm) * 60 + ss) * nominal + ff
    if drop:
        if nominal % 30:
            raise ValueError(f"drop-frame timecode at {float(rate):.3f} fps")
        per_min = 2 * nominal // 30
        minutes = hh * 60 + mm
        frames -= per_min * (minutes - minutes // 10)
    return float(frames / rate)


def time_reference(src: AudioSource) -> tuple[int, str | None]:
    """BWF time reference (samples since midnight at the source rate) of the first audio sample,
    and a warning when the clip's timecode could not be used (then 0: the stems still export,
    but must be lined up by hand)."""
    if not src.timecode:
        return 0, None
    try:
        t = timecode_seconds(src.timecode, src.frame_rate) + (src.audio_start - src.video_start)
    except ValueError as e:
        return 0, f"타임코드 {src.timecode}를 해석할 수 없어 기록하지 않았습니다({e}). 다빈치에서 클립 시작에 맞춰 직접 배치하세요."
    return max(0, round(t * src.sample_rate)), None


def video_frame_times(path: str | Path) -> list[float]:
    """Presentation times (s) of the first video stream's frames in display order, from packet
    timestamps (no decoding). For variable-frame-rate clips, where frame index / fps drifts."""
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    return sorted(float(x) for x in out.split() if x not in ("", "N/A"))


# ---------------------------------------------------------------------------------------- model

def checkpoint_path(ckpt_dir: Path) -> Path:
    return Path(ckpt_dir) / CHECKPOINT


def verify_checkpoint(path: Path) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != CHECKPOINT_SHA256:
        raise AudioExportError(f"{path.name}: checksum mismatch (incomplete or different file); download it again")


def load_separator(ckpt_dir: Path, device) -> Separator:
    """The BandIt DnR model as a :data:`Separator` on ``device`` (checksum verified)."""
    import torch

    from .bandit import load_dnr

    path = checkpoint_path(ckpt_dir)
    verify_checkpoint(path)
    model = load_dnr(path, device)

    def separate(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            y = model(torch.from_numpy(np.ascontiguousarray(x))[None].to(device))[0]
            return y.float().cpu().numpy()

    return separate


# ---------------------------------------------------------------------------------------- streaming

class OverlapAdd:
    """Streaming overlap-add separation of a finite signal.

    ``push`` takes the next input samples (2, k); ``finish`` marks the end. Both return the
    finished output for the next samples in order, (3, 2, m) in MODEL_STEMS order; in total
    exactly as many samples as were pushed. Every input sample is covered by CHUNK/STEP windows
    (the signal is zero-padded by one chunk at each end), so the result does not depend on how
    the input was split into pushes."""

    def __init__(self, separate: Separator, chunk: int = CHUNK, step: int = STEP):
        self.separate, self.chunk, self.step = separate, chunk, step
        self.win = np.bartlett(chunk + 2)[1:-1].astype(np.float32)  # no zeros: every sample weighted
        self.buf = np.zeros((2, chunk), np.float32)                  # leading pad
        self.acc = np.zeros((3, 2, chunk), np.float32)
        self.wacc = np.zeros(chunk, np.float32)
        self.skip = chunk          # leading-pad outputs still to drop
        self.pushed = 0
        self.emitted = 0
        self.chunks = 0

    def _run(self) -> list[np.ndarray]:
        out = []
        c, s = self.chunk, self.step
        while self.buf.shape[1] >= c:
            seg = self.buf[:, :c]
            y = np.zeros((3, 2, c), np.float32) if not np.any(seg) else self.separate(seg)
            self.chunks += 1
            self.acc += y * self.win
            self.wacc += self.win
            done = self.acc[:, :, :s] / self.wacc[:s]
            self.acc = np.concatenate([self.acc[:, :, s:], np.zeros((3, 2, s), np.float32)], axis=2)
            self.wacc = np.concatenate([self.wacc[s:], np.zeros(s, np.float32)])
            self.buf = self.buf[:, s:]
            if self.skip:
                k = min(self.skip, s)
                self.skip -= k
                done = done[:, :, k:]
            take = min(done.shape[2], self.pushed - self.emitted)
            if take > 0:
                out.append(done[:, :, :take])
                self.emitted += take
        return out

    def push(self, x: np.ndarray) -> np.ndarray:
        self.buf = np.concatenate([self.buf, x.astype(np.float32, copy=False)], axis=1)
        self.pushed += x.shape[1]
        return _cat(self._run())

    def finish(self) -> np.ndarray:
        # trailing pad: one chunk of zeros (rounded up to whole steps) flushes every real sample
        pad = self.chunk + (-(self.buf.shape[1]) % self.step)
        self.buf = np.concatenate([self.buf, np.zeros((2, pad), np.float32)], axis=1)
        out = _cat(self._run())
        if self.emitted != self.pushed:
            raise AudioExportError(f"internal: {self.emitted} of {self.pushed} samples separated")
        return out


def _cat(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts, axis=2) if parts else np.zeros((3, 2, 0), np.float32)


# ---------------------------------------------------------------------------------------- export

@dataclass
class StemStats:
    seconds: float = 0.0
    audio_seconds: float = 0.0          # length of the separated part
    sample_rate: int = 0
    num_samples: int = 0
    time_reference: int = 0
    warning: str | None = None
    separated: tuple[float, float] = (0.0, 0.0)  # seconds on the video timeline (frame 0 = 0)
    level_db: dict[str, float] = field(default_factory=dict)  # RMS of each stem in the separated part, dBFS

    @property
    def speed(self) -> float:
        return self.audio_seconds / self.seconds if self.seconds else 0.0


def stem_paths(out_dir: Path, base: str) -> dict[str, Path]:
    return {s: Path(out_dir) / f"{base}_{s}.wav" for s in STEMS}


def _encoder_cmd(src: AudioSource, out: Path, tref: int) -> list[str]:
    n = src.num_samples
    return [FFMPEG, "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(MODEL_SR), "-ac", "2", "-i", "-",
            "-af", f"aresample={src.sample_rate},apad=whole_len={n},atrim=end_sample={n}",
            "-c:a", "pcm_f32le", "-fflags", "+bitexact", "-write_bext", "1",
            "-metadata", f"time_reference={tref}", "-rf64", "auto", "-f", "wav", str(out)]


def export_stems(
    src: AudioSource,
    separate: Separator,
    paths: dict[str, Path],
    time_range: tuple[float, float] | None = None,
    progress: Callable[[int, int], bool] | None = None,
    overwrite: bool = True,
) -> StemStats:
    """Write the stems of ``src`` to ``paths`` (stem -> .wav). ``time_range`` is (start, end) in
    seconds of the *video* timeline; None = the whole clip. Progress is in seconds of audio.
    With ``overwrite`` false, a target that appeared meanwhile fails the export (nothing renamed)."""
    for p in paths.values():
        if p.is_dir():
            raise AudioExportError(f"{p.name}: 같은 이름의 폴더가 있습니다.")
    t0 = time.perf_counter()
    total44 = round(src.num_samples * MODEL_SR / src.sample_rate)
    if time_range is None:
        s0, s1 = 0, total44
    else:
        a, b = time_range
        off = src.video_start - src.audio_start
        s0 = max(0, int(np.floor((a + off - HANDLE_S) * MODEL_SR)))
        s1 = min(total44, int(np.ceil((b + off + HANDLE_S) * MODEL_SR)))
    if s1 <= s0:
        raise AudioExportError("작업 구간에 오디오가 없습니다.")
    p0, p1 = max(0, s0 - CONTEXT), min(total44, s1 + CONTEXT)
    tref, warning = time_reference(src)
    off = src.video_start - src.audio_start
    st = StemStats(sample_rate=src.sample_rate, num_samples=src.num_samples, time_reference=tref, warning=warning,
                   separated=(s0 / MODEL_SR - off, s1 / MODEL_SR - off), audio_seconds=(s1 - s0) / MODEL_SR)

    parts = {s: p.with_name(p.name + ".part") for s, p in paths.items()}
    err_files = []
    procs: list[subprocess.Popen] = []
    ok = False

    def spawn(cmd, **kw) -> subprocess.Popen:
        ef = tempfile.TemporaryFile()  # files, not pipes: ffmpeg never blocks on stderr
        err_files.append(ef)
        p = subprocess.Popen(cmd, stderr=ef, **kw)
        procs.append(p)
        return p

    def ffmpeg_error(i: int) -> str:
        err_files[i].seek(0)
        return err_files[i].read().decode(errors="replace").strip()[-400:]

    sumsq = {s: 0.0 for s in STEMS}
    try:
        dec = spawn([FFMPEG, "-nostdin", "-v", "error", "-i", str(src.path), "-map", "0:a:0", "-vn", "-sn", "-dn",
                     "-af", "aresample=async=1", "-ac", "2", "-ar", str(MODEL_SR), "-f", "f32le", "-"],
                    stdout=subprocess.PIPE)
        encs = {s: spawn(_encoder_cmd(src, parts[s], tref), stdin=subprocess.PIPE) for s in STEMS}
        order = [MODEL_STEMS.index(s) for s in STEMS]
        ola = OverlapAdd(separate)
        pos = 0        # next input sample (44.1 kHz) read from the decoder
        written = 0    # next output sample written to the encoders

        def write(y: np.ndarray) -> None:
            """Write stems (3, 2, m) in MODEL_STEMS order for samples [written, written + m),
            silenced outside [s0, s1)."""
            nonlocal written
            m = y.shape[2]
            idx = np.arange(written, written + m)
            keep = (idx >= s0) & (idx < s1)
            for k, s in zip(order, STEMS):
                part = np.where(keep, y[k], 0.0).astype(np.float32)
                sumsq[s] += float(np.sum(part.astype(np.float64) ** 2))
                try:
                    encs[s].stdin.write(np.ascontiguousarray(part.T).tobytes())
                except BrokenPipeError:
                    encs[s].wait()
                    raise AudioExportError(f"오디오 저장 실패: {ffmpeg_error(1 + STEMS.index(s))}") from None
            written += m

        finished = False
        total_s = max(1, (p1 - p0) // MODEL_SR)
        tail = b""
        assert dec.stdout is not None
        while True:
            raw = dec.stdout.read(MODEL_SR * 8)  # ~1 s of stereo float32
            if not raw:
                break
            raw = tail + raw
            cut = len(raw) // 8 * 8
            raw, tail = raw[:cut], raw[cut:]
            x = np.frombuffer(raw, np.float32).reshape(-1, 2).T
            a, b = pos, pos + x.shape[1]
            pos = b
            if a < min(b, p0):                      # before the processed part: silence
                write(np.zeros((3, 2, min(b, p0) - a), np.float32))
            lo, hi = max(a, p0), min(b, p1)
            if lo < hi:                             # the processed part
                write(ola.push(x[:, lo - a: hi - a]))
                if hi == p1:
                    write(ola.finish())
                    finished = True
            if max(a, p1) < b:                      # after it: silence
                write(np.zeros((3, 2, b - max(a, p1)), np.float32))
            if progress and not progress(min(ola.emitted // MODEL_SR, total_s), total_s):
                raise RenderCancelled()
        if ola.pushed and not finished:  # the stream ended inside the processed part (shorter than probed)
            write(ola.finish())
        if dec.wait() != 0:
            raise AudioExportError(f"오디오 디코딩 실패: {ffmpeg_error(0)}")
        if ola.pushed == 0:
            raise AudioExportError("오디오가 예상보다 짧아 사용 구간에 소리가 없습니다.")
        if written == 0:
            raise AudioExportError("오디오 스트림이 비어 있습니다.")
        for i, s in enumerate(STEMS):
            try:
                encs[s].stdin.close()
            except BrokenPipeError:
                pass  # the encoder died: its exit code and stderr say why
            if encs[s].wait() != 0:
                raise AudioExportError(f"오디오 저장 실패 ({s}): {ffmpeg_error(1 + i)}")
        if not overwrite and any(p.exists() for p in paths.values()):
            raise AudioExportError("저장하는 동안 같은 이름의 파일이 생겼습니다: "
                                   + ", ".join(p.name for p in paths.values() if p.exists()))
        for s in STEMS:
            os.replace(parts[s], paths[s])
        ok = True
    finally:
        if not ok:
            for proc in procs:
                proc.kill()
                proc.wait()
            for part in parts.values():
                part.unlink(missing_ok=True)
        for proc in procs:
            for f in (proc.stdin, proc.stdout):
                if f is not None:
                    try:
                        f.close()
                    except OSError:
                        pass
        for f in err_files:
            f.close()
    n = max(1, s1 - s0) * 2
    st.level_db = {s: float(round(10 * np.log10(sumsq[s] / n + 1e-20), 1)) for s in STEMS}
    st.seconds = time.perf_counter() - t0
    return st
