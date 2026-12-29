"""Separated sound of a whole media file, kept on disk for listening and mixing.

The app plays these files on a timeline (speech / effects / music plus the original sound) and
mixes them live; exporting a clip with its sound replaced then only mixes, without separating
again. Entries are keyed by the file's path, size and modification time, so an edited or replaced
file is separated afresh. Layout of an entry::

    <root>/<key>/speech.wav, effects.wav, music.wav   float32, source rate, stereo, full length
                 original.wav                          16-bit, same rate and length
                 meta.json                             written last: an entry without it is partial
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from .audio import STEMS, AudioExportError, AudioSource, Separator, export_stems
from .media import FFMPEG
from .remix import _format_start

VERSION = 2
MAX_BYTES = 20 * 1024 ** 3      # least recently used entries go beyond this
PARTIAL_AGE_S = 6 * 3600        # a half-written entry this old belongs to no running build


def _key(media: Path) -> str:
    st = media.stat()
    raw = f"v{VERSION}|{media.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def entry_dir(root: Path, media: Path) -> Path:
    return Path(root) / _key(Path(media))


def lookup(root: Path, media: Path) -> dict | None:
    """The cached entry of ``media`` (see :func:`describe`), or None."""
    d = entry_dir(root, media)
    try:
        meta = json.loads((d / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    files = [d / f"{s}.wav" for s in STEMS] + [d / "original.wav"]
    if meta.get("version") != VERSION or not all(f.is_file() for f in files):
        return None
    try:
        os.utime(d / "meta.json")  # recently used: kept by `evict`
    except OSError:
        pass
    return describe(d, meta)


def describe(d: Path, meta: dict) -> dict:
    return {"dir": str(d), "stems": {s: str(d / f"{s}.wav") for s in STEMS}, "original": str(d / "original.wav"),
            "sample_rate": meta["sample_rate"], "num_samples": meta["num_samples"],
            "offset": meta["offset"], "video_origin": meta.get("video_origin", 0.0),
            "level_db": meta.get("level_db", {})}


def stem_paths(entry: dict) -> dict[str, Path]:
    return {s: Path(p) for s, p in entry["stems"].items()}


def _decode_original(src: AudioSource, out: Path) -> None:
    n = src.num_samples
    r = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(src.path), "-map", "0:a:0",
                        "-vn", "-sn", "-dn", "-af", f"aresample=async=1,apad=whole_len={n},atrim=end_sample={n}",
                        "-ac", "2", "-c:a", "pcm_s16le", "-rf64", "auto", "-f", "wav", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise AudioExportError(f"원본 소리 읽기 실패: {r.stderr.strip()[-300:]}")


def build(root: Path, src: AudioSource, separate: Separator,
          progress: Callable[[int, int], bool] | None = None) -> dict:
    """Separate the whole of ``src`` into a new entry (replacing a partial one) and return it."""
    media = Path(src.path)
    d = entry_dir(root, media)
    Path(root).mkdir(parents=True, exist_ok=True)
    try:  # cheap, and before minutes of separating
        video_origin = max(0.0, src.video_start - _format_start(media))
    except (subprocess.CalledProcessError, OSError):
        raise AudioExportError(f"파일 정보를 읽을 수 없습니다: {media.name}") from None
    tmp = Path(tempfile.mkdtemp(prefix=f".{d.name}-", dir=root))
    try:
        st = export_stems(src, separate, {s: tmp / f"{s}.wav" for s in STEMS}, None, progress=progress)
        _decode_original(src, tmp / "original.wav")
        meta = {"version": VERSION, "media": str(media.resolve()), "sample_rate": src.sample_rate,
                "num_samples": src.num_samples,
                # where sample 0 of these files sits on the video timeline (seconds)
                "offset": src.audio_start - src.video_start,
                # movie time of the first video frame, as a player counts it (the container start is 0)
                "video_origin": video_origin,
                "level_db": st.level_db,
                "seconds": round(st.seconds, 1), "warning": st.warning}
        (tmp / "meta.json").write_text(json.dumps(meta))
        if d.exists():
            shutil.rmtree(d)
        os.replace(tmp, d)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    evict(root, keep=d)
    out = describe(d, meta)
    out.update(seconds=meta["seconds"], warning=meta["warning"])
    return out


def sweep_partial(root: Path, age_s: float = PARTIAL_AGE_S) -> None:
    """Remove entries left half-written by an engine that was killed (old ones only: another
    engine may be building one right now)."""
    if Path(root).is_dir():
        now = time.time()
        for p in Path(root).iterdir():
            try:
                if p.name.startswith(".") and p.is_dir() and now - p.stat().st_mtime > age_s:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass


def _size(d: Path) -> int:
    return sum(f.stat().st_size for f in d.iterdir() if f.is_file())


def evict(root: Path, keep: Path | None = None, max_bytes: int = MAX_BYTES) -> list[str]:
    """Delete the least recently used entries until the cache fits ``max_bytes`` (never ``keep``)."""
    if not Path(root).is_dir():
        return []
    entries = []
    for d in Path(root).iterdir():
        try:
            if d.is_dir() and not d.name.startswith("."):
                m = d / "meta.json"
                entries.append((m.stat().st_mtime if m.exists() else 0.0, _size(d), d))
        except OSError:
            continue  # removed meanwhile (another engine)
    total = sum(e[1] for e in entries)
    gone = []
    for _, size, d in sorted(entries, key=lambda e: e[0]):
        if total <= max_bytes:
            break
        if keep is not None and d == keep:
            continue
        shutil.rmtree(d, ignore_errors=True)
        total -= size
        gone.append(d.name)
    return gone
