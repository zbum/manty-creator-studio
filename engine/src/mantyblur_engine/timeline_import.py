"""Read an edited timeline exported from DaVinci Resolve (File > Export > Timeline).

The app works *after* the edit: it needs to know which source files the edit uses and which
part of each, so mosaic tracking, review and subtitles cover only what viewers will see.

Supported: OpenTimelineIO (``.otio``, JSON) and Final Cut Pro X XML (``.fcpxml``, also inside an
``.fcpxmld`` bundle). EDL is not read: it names reels, not files.

Times returned are seconds. ``source_in``/``source_out`` are counted from the start of the
media file (its first sample/frame = 0, whatever its timecode), ``record_in``/``record_out`` from the
start of the timeline.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote


class TimelineError(Exception):
    pass


@dataclass
class TimelineClip:
    track: str              # "V1", "A2"
    kind: str               # "video" | "audio"
    name: str
    path: str | None        # absolute path of the media file (None: not a file)
    source_in: float
    source_out: float
    record_in: float
    record_out: float
    # extra source seconds shown by a transition (dissolve) before the in / after the out point:
    # visible to viewers, so they count as used
    handle_in: float = 0.0
    handle_out: float = 0.0

    @property
    def exists(self) -> bool:
        return bool(self.path) and Path(self.path).is_file()


@dataclass
class Timeline:
    name: str
    fps: float
    duration: float
    clips: list[TimelineClip] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        files: dict[str, list[list[float]]] = {}
        video: dict[str, list[list[float]]] = {}
        for c in self.clips:
            if c.path:
                r = [max(0.0, c.source_in - c.handle_in), c.source_out + c.handle_out]
                files.setdefault(c.path, []).append(r)
                if c.kind == "video":  # what viewers see of it: the mosaic's work range
                    video.setdefault(c.path, []).append(list(r))
        return {
            "name": self.name, "fps": self.fps, "duration": self.duration,
            "clips": [{**asdict(c), "exists": c.exists} for c in self.clips],
            "warnings": self.warnings,
            # per media file: the merged source ranges the edit uses, in seconds
            "files": [{"path": p, "exists": Path(p).is_file(), "used": merge_ranges(r),
                       "used_video": merge_ranges(video.get(p, []))}
                      for p, r in sorted(files.items())],
        }


def merge_ranges(ranges: list[list[float]], gap: float = 0.0) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 6), round(b, 6)] for a, b in out]


def _path_from_url(url: str | None) -> str | None:
    if not url:
        return None
    if url.startswith("file:"):
        # not urlparse: an unencoded '#' or '?' in a file name is part of the path
        rest = url[len("file:"):]
        if rest.startswith("//"):
            host, _, path = rest[2:].partition("/")
            path = "/" + path
            if host not in ("", "localhost"):
                path = f"//{host}{path}"
        else:
            path = rest
        # as written (not NFC-normalized): the engine keys a video's analysis by its path text
        return unquote(path)
    if url.startswith("/"):
        return url
    return None


def load(path: str | Path) -> Timeline:
    path = Path(path)
    if path.is_dir() and path.suffix.lower() == ".fcpxmld":
        path = path / "Info.fcpxml"
    suffix = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise TimelineError(f"타임라인 파일을 읽을 수 없습니다: {path.name} ({e})") from None
    if suffix == ".otio":
        return load_otio(text, path.stem)
    if suffix == ".fcpxml":
        return load_fcpxml(text, path.stem)
    if suffix == ".otioz":
        raise TimelineError(".otioz(미디어 포함 묶음)는 읽지 않습니다. 다빈치에서 .otio로 내보내세요.")
    if suffix == ".edl":
        raise TimelineError("EDL에는 파일 경로가 없습니다. 다빈치에서 .otio 또는 .fcpxml로 내보내세요.")
    raise TimelineError(f"지원하지 않는 타임라인 형식입니다: {path.suffix} (.otio, .fcpxml)")


# ---------------------------------------------------------------------------------------- OTIO

def _rt(t: dict | None) -> float:
    """RationalTime -> seconds."""
    if not t:
        return 0.0
    rate = float(t.get("rate") or 1)
    return float(t.get("value") or 0) / rate


def _range(r: dict | None) -> tuple[float, float] | None:
    if not r:
        return None
    return _rt(r.get("start_time")), _rt(r.get("duration"))


def _otio_media(clip: dict) -> dict | None:
    refs = clip.get("media_references")
    if isinstance(refs, dict) and refs:
        key = clip.get("active_media_reference_key") or "DEFAULT_MEDIA"
        return refs.get(key) or next(iter(refs.values()))
    return clip.get("media_reference")


def load_otio(text: str, fallback_name: str = "timeline") -> Timeline:
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise TimelineError(f"OTIO 파일 형식 오류: {e}") from None
    if not isinstance(doc, dict) or not str(doc.get("OTIO_SCHEMA", "")).startswith("Timeline"):
        raise TimelineError("OTIO 타임라인이 아닙니다.")
    stack = doc.get("tracks") or {}
    fps = 0.0
    tl = Timeline(name=doc.get("name") or fallback_name, fps=0.0, duration=0.0)
    counters = {"video": 0, "audio": 0}
    skipped = 0
    unknown_start = 0
    for track in stack.get("children") or []:  # bottom track first (V1, then V2 …)
        if not str(track.get("OTIO_SCHEMA", "")).startswith("Track"):
            continue
        kind = "audio" if str(track.get("kind", "")).lower() == "audio" else "video"
        counters[kind] += 1
        tname = f"{'A' if kind == 'audio' else 'V'}{counters[kind]}"
        pos = 0.0
        prev: TimelineClip | None = None
        pending_in = 0.0  # handle the next clip gets from a transition before it
        for item in track.get("children") or []:
            schema = str(item.get("OTIO_SCHEMA", ""))
            if schema.startswith("Transition"):
                # overlaps its neighbours, takes no room; both play during it
                a = _rt(item.get("in_offset")) + _rt(item.get("out_offset"))
                if prev is not None:
                    prev.handle_out = max(prev.handle_out, a)
                pending_in = a
                continue
            rng = _range(item.get("source_range"))
            if schema.startswith("Clip"):
                ref = _otio_media(item) or {}
                avail = _range(ref.get("available_range"))
                if rng is None:  # no trim: the whole media
                    rng = avail or (0.0, 0.0)
                start, dur = rng
                if avail is None and start > 0:
                    unknown_start += 1
                rate = float(((item.get("source_range") or {}).get("start_time") or {}).get("rate") or 0)
                fps = fps or rate
                src_in = max(0.0, start - (avail[0] if avail else 0.0))  # the media's timecode start is its 0
                c = TimelineClip(
                    track=tname, kind=kind, name=item.get("name") or "",
                    path=_path_from_url(ref.get("target_url")),
                    source_in=round(src_in, 6), source_out=round(src_in + dur, 6),
                    record_in=round(pos, 6), record_out=round(pos + dur, 6),
                    handle_in=round(pending_in, 6))
                tl.clips.append(c)
                prev = c
            else:
                if not schema.startswith("Gap"):
                    skipped += 1  # nested stack (compound clip) or unknown item
                prev = None
                dur = rng[1] if rng else 0.0
            pending_in = 0.0
            pos += dur
        tl.duration = max(tl.duration, round(pos, 6))
    tl.fps = fps
    if skipped:
        tl.warnings.append(f"읽지 못한 항목 {skipped}개(컴파운드 클립 등) — 그 안의 클립은 목록에 없습니다.")
    if unknown_start:
        tl.warnings.append(f"원본 시작 시간을 모르는 클립 {unknown_start}개 — 사용 구간이 어긋날 수 있습니다.")
    return tl


# -------------------------------------------------------------------------------------- FCPXML

def _t(v: str | None) -> Fraction:
    """FCPXML time ("1001/30000s", "5s", "0s") -> seconds as a Fraction."""
    if not v:
        return Fraction(0)
    v = v.strip()
    if v.endswith("s"):
        v = v[:-1]
    try:
        return Fraction(v)
    except (ValueError, ZeroDivisionError):
        raise TimelineError(f"FCPXML 시간 값 오류: {v!r}") from None


MEDIA = ("asset-clip", "video", "audio", "clip")
CONTAINERS = ("sync-clip", "spine")   # their children are placed in their own time
UNSUPPORTED = ("ref-clip", "mc-clip")


def load_fcpxml(text: str, fallback_name: str = "timeline") -> Timeline:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise TimelineError(f"FCPXML 형식 오류: {e}") from None
    if root.tag != "fcpxml":
        raise TimelineError("FCPXML 파일이 아닙니다.")
    formats = {f.get("id"): f for f in root.iter("format")}
    assets = {}
    for a in root.iter("asset"):
        src = a.get("src")
        rep = a.find("media-rep")
        if rep is not None and rep.get("src"):
            src = rep.get("src")
        assets[a.get("id")] = {
            "path": _path_from_url(src), "start": _t(a.get("start")), "name": a.get("name") or "",
            # hasVideo when given; otherwise only video assets carry a format
            "video": a.get("hasVideo") == "1" if a.get("hasVideo") is not None else a.get("format") is not None,
        }
    seq = next(root.iter("sequence"), None)
    if seq is None:
        raise TimelineError("FCPXML에 시퀀스(타임라인)가 없습니다.")
    project = next(root.iter("project"), None)
    name = (project.get("name") if project is not None else None) or fallback_name
    fmt = formats.get(seq.get("format"))
    fps = float(1 / _t(fmt.get("frameDuration"))) if fmt is not None and fmt.get("frameDuration") else 0.0
    spine = seq.find("spine")
    if spine is None:
        raise TimelineError("FCPXML에 spine이 없습니다.")
    tc_start = _t(seq.get("tcStart"))  # Resolve: 01:00:00:00 — timeline times count from here
    tl = Timeline(name=name, fps=round(fps, 6), duration=0.0)
    skipped = 0

    def emit(el: ET.Element, record_in: Fraction, lane: int, handle_in: Fraction, handle_out: Fraction):
        """One media story element placed at `record_in` (timeline seconds from tcStart)."""
        nonlocal skipped
        dur = _t(el.get("duration"))
        if el.tag == "clip":  # wrapper: its media is the inner video/audio, in the clip's own time
            inner = el.find("video")
            if inner is None:
                inner = el.find("audio")
            if inner is None:
                skipped += 1
                return
            a = assets.get(inner.get("ref"))
            start = _t(inner.get("start")) + (_t(el.get("start")) - _t(inner.get("offset")))
            is_audio = inner.tag == "audio"
        else:
            a = assets.get(el.get("ref"))
            start = _t(el.get("start"))
            is_audio = el.tag == "audio"
        if a is None:
            skipped += 1
            return
        is_audio = is_audio or lane < 0 or not a["video"]
        if is_audio:
            # audio on the primary storyline is A1; connected audio lanes go below it
            track = f"A{abs(lane) + 1 if lane < 0 else 1}"
        else:
            track = f"V{lane + 1}"
        src_in = max(Fraction(0), start - a["start"])
        tl.clips.append(TimelineClip(
            track=track, kind="audio" if is_audio else "video", name=el.get("name") or a["name"], path=a["path"],
            source_in=round(float(src_in), 6), source_out=round(float(src_in + dur), 6),
            record_in=round(float(record_in), 6), record_out=round(float(record_in + dur), 6),
            handle_in=round(float(handle_in), 6), handle_out=round(float(handle_out), 6)))

    def place(items: list[ET.Element], to_record, lane: int):
        """Story elements of one storyline. `to_record(offset)` maps an element's offset (in the
        container's time) to timeline seconds."""
        nonlocal skipped
        for i, el in enumerate(items):
            if el.tag == "transition":
                continue
            # a dissolve next to this element shows more of it than its own range
            before = items[i - 1] if i > 0 else None
            after = items[i + 1] if i + 1 < len(items) else None
            h_in = _t(before.get("duration")) if before is not None and before.tag == "transition" else Fraction(0)
            h_out = _t(after.get("duration")) if after is not None and after.tag == "transition" else Fraction(0)
            rec = to_record(_t(el.get("offset")))
            if el.tag in MEDIA:
                emit(el, rec, lane, h_in, h_out)
            elif el.tag in UNSUPPORTED:
                skipped += 1
            elif el.tag == "sync-clip":
                # its own primary contents, in the sync clip's time
                base = _t(el.get("start"))
                place([c for c in el if c.get("lane") is None and c.tag in MEDIA + CONTAINERS + UNSUPPORTED + ("transition",)],
                      lambda off, rec=rec, base=base: rec + (off - base), lane)
            elif el.tag == "spine":  # secondary storyline: items in the parent's time
                place(list(el), to_record, lane)
                continue
            # connected clips and storylines: offset in this element's source time
            base = _t(el.get("start"))
            for child in el:
                if child.get("lane") is None:
                    continue
                child_lane = int(child.get("lane"))
                if child.tag == "spine":
                    place(list(child), lambda off, rec=rec, base=base: rec + (off - base), child_lane)
                else:
                    place([child], lambda off, rec=rec, base=base: rec + (off - base), child_lane)

    place(list(spine), lambda off: off - tc_start, 0)
    seq_dur = float(_t(seq.get("duration")))
    tl.duration = round(max([seq_dur] + [c.record_out for c in tl.clips]), 6)
    tl.clips.sort(key=lambda c: (c.kind != "video", c.track, c.record_in))
    if skipped:
        tl.warnings.append(f"읽지 못한 항목 {skipped}개(컴파운드·멀티캠 클립 등) — 그 안의 클립은 목록에 없습니다.")
    return tl
