"""Reading DaVinci Resolve timeline exports (OTIO / FCPXML) into used source ranges."""

import json
from pathlib import Path

import pytest

from mantyblur_engine import timeline_import as ti

FPS = 30000 / 1001


def _rt(frames, rate=FPS):
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": frames}


def _otio_clip(name, url, src_start, dur, avail_start):
    return {
        "OTIO_SCHEMA": "Clip.2", "name": name,
        "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": _rt(src_start), "duration": _rt(dur)},
        "media_references": {"DEFAULT_MEDIA": {
            "OTIO_SCHEMA": "ExternalReference.1", "target_url": url,
            "available_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": _rt(avail_start), "duration": _rt(6000)}}},
        "active_media_reference_key": "DEFAULT_MEDIA",
    }


def _otio(tmp_path, a: Path, b: Path) -> Path:
    tc = 1366000  # the media's start timecode in frames: source times are counted from it
    doc = {
        "OTIO_SCHEMA": "Timeline.1", "name": "춘천 박물관",
        "tracks": {"OTIO_SCHEMA": "Stack.1", "children": [
            {"OTIO_SCHEMA": "Track.1", "kind": "Video", "children": [
                _otio_clip("A", a.as_uri(), tc + 300, 150, tc),
                {"OTIO_SCHEMA": "Transition.1", "in_offset": _rt(10), "out_offset": _rt(10)},
                {"OTIO_SCHEMA": "Gap.1", "source_range": {"start_time": _rt(0), "duration": _rt(60)}},
                _otio_clip("B", b.as_uri(), 90, 30, 0),
                _otio_clip("A again", a.as_uri(), tc + 420, 90, tc),
            ]},
            {"OTIO_SCHEMA": "Track.1", "kind": "Audio", "children": [
                _otio_clip("A", a.as_uri(), tc + 300, 150, tc)]},
        ]},
    }
    p = tmp_path / "edit.otio"
    p.write_text(json.dumps(doc, ensure_ascii=False))
    return p


def test_otio_clips_and_used_ranges(tmp_path):
    a, b = tmp_path / "GX01 a.MP4", tmp_path / "b.mov"
    a.write_bytes(b""); b.write_bytes(b"")
    tl = ti.load(_otio(tmp_path, a, b))
    assert tl.name == "춘천 박물관" and tl.fps == pytest.approx(FPS)
    v = [c for c in tl.clips if c.kind == "video"]
    assert [c.name for c in v] == ["A", "B", "A again"]
    assert v[0].path == str(a) and v[0].track == "V1"           # file URL with a space decoded
    assert v[0].source_in == pytest.approx(300 / FPS)            # counted from the media's start, not its timecode
    assert v[0].source_out == pytest.approx(450 / FPS)
    assert v[1].record_in == pytest.approx(210 / FPS)            # after the clip and the gap; transition takes no room
    assert v[2].record_in == pytest.approx(240 / FPS)
    assert [c.track for c in tl.clips if c.kind == "audio"] == ["A1"]
    j = tl.to_json()
    files = {f["path"]: f for f in j["files"]}
    # A is used twice, overlapping (300–450 and 420–510): one merged range; audio use included
    assert files[str(a)]["used"] == [[pytest.approx(300 / FPS), pytest.approx(510 / FPS)]]
    assert files[str(b)]["exists"] and all(c["exists"] for c in j["clips"])


FCPXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r0" frameDuration="1001/30000s" width="3840" height="2160"/>
    <asset id="r1" name="GX01" start="45588543/1000s" duration="188655/1000s" hasVideo="1" hasAudio="1" format="r0">
      <media-rep kind="original-media" src="{a}"/>
    </asset>
    <asset id="r2" name="b" start="0s" duration="60s" hasVideo="1" src="{b}"/>
  </resources>
  <library>
    <event name="e">
      <project name="여행 편집">
        <sequence format="r0" duration="12012/1000s" tcStart="3600s">
          <spine>
            <asset-clip ref="r1" offset="3600s" start="{a_in}s" duration="5005/1000s" name="GX01">
              <asset-clip ref="r2" lane="1" offset="{conn}s" start="2s" duration="1001/1000s" name="b over"/>
            </asset-clip>
            <gap offset="18005/5s" duration="1001/1000s"/>
            <clip offset="18010/5s" duration="3003/1000s" name="wrapped">
              <video ref="r2" offset="0s" start="10s" duration="3003/1000s"/>
            </clip>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""


def test_fcpxml_clips_connected_and_wrapped(tmp_path):
    a, b = tmp_path / "GX01.MP4", tmp_path / "b.mov"
    a.write_bytes(b"")
    a_in = 45588543 / 1000 + 10   # 10 s into the file
    conn = a_in + 1               # connected 1 s after the parent's in-point
    p = tmp_path / "edit.fcpxml"
    p.write_text(FCPXML.format(a=a.as_uri(), b=b.as_uri(), a_in=a_in, conn=conn))
    tl = ti.load(p)
    assert tl.name == "여행 편집" and tl.fps == pytest.approx(FPS)
    by = {c.name: c for c in tl.clips}
    g = by["GX01"]
    assert g.path == str(a) and g.track == "V1"
    assert g.source_in == pytest.approx(10, abs=1e-3) and g.source_out == pytest.approx(15.005, abs=1e-3)
    assert g.record_in == pytest.approx(0)                        # timeline time counted from tcStart
    o = by["b over"]
    assert o.track == "V2" and o.record_in == pytest.approx(1, abs=1e-3) and o.source_in == pytest.approx(2)
    w = by["wrapped"]
    assert w.path == str(b) and w.source_in == pytest.approx(10) and w.record_in == pytest.approx(2)
    assert tl.duration == pytest.approx(12.012)
    j = tl.to_json()
    assert {f["path"]: f["exists"] for f in j["files"]} == {str(a): True, str(b): False}


def test_rejects_other_formats(tmp_path):
    for name, text in [("x.edl", "TITLE: x"), ("x.otioz", ""), ("x.txt", "")]:
        (tmp_path / name).write_text(text)
        with pytest.raises(ti.TimelineError):
            ti.load(tmp_path / name)
    (tmp_path / "bad.otio").write_text("{nope")
    with pytest.raises(ti.TimelineError):
        ti.load(tmp_path / "bad.otio")


def test_server_import_timeline(tmp_path):
    from test_audio import InProcess
    a, b = tmp_path / "a.MP4", tmp_path / "b.mov"
    a.write_bytes(b""); b.write_bytes(b"")
    eng = InProcess(tmp_path)
    r, _ = eng.call("import_timeline", path=str(_otio(tmp_path, a, b)))
    assert r["event"] == "result" and len(r["files"]) == 2 and r["name"] == "춘천 박물관"
    r, _ = eng.call("import_timeline", path=str(tmp_path / "none.otio"))
    assert r["event"] == "error"


RESOLVE_LIKE = """<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.10">
  <resources>
    <format id="r0" frameDuration="1/25s"/>
    <asset id="v" name="v" start="0s" duration="100s" hasVideo="1" hasAudio="1" format="r0" src="{v}"/>
    <asset id="w" name="mic" start="0s" duration="100s" hasAudio="1" src="{w}"/>
  </resources>
  <library><event><project name="p">
    <sequence format="r0" duration="20s" tcStart="3600s">
      <spine>
        <gap offset="3600s" start="3600s" duration="4s">
          <asset-clip ref="v" lane="1" offset="3601s" start="50s" duration="2s" name="broll on empty V1"/>
          <asset-clip ref="w" lane="-1" offset="3600s" start="7s" duration="4s" name="mic"/>
        </gap>
        <asset-clip ref="v" offset="3604s" start="10s" duration="5s" name="a"/>
        <transition offset="3608s" duration="2s"/>
        <asset-clip ref="v" offset="3609s" start="30s" duration="5s" name="b"/>
        <asset-clip ref="w" offset="3614s" start="60s" duration="1s" name="wav on spine"/>
      </spine>
    </sequence>
  </project></event></library>
</fcpxml>
"""


def test_fcpxml_resolve_like(tmp_path):
    v, w = tmp_path / "clip #1.mov", tmp_path / "마이크.wav"
    v.write_bytes(b""); w.write_bytes(b"")
    p = tmp_path / "r.fcpxml"
    # unencoded '#' as some writers leave it; Korean name percent-encoded
    p.write_text(RESOLVE_LIKE.format(v="file://" + str(v), w=w.as_uri()))
    tl = ti.load(p)
    by = {c.name: c for c in tl.clips}
    # connected to a gap: kept (an overlay over an empty V1, a mic track under it)
    br = by["broll on empty V1"]
    assert br.path == str(v) and br.track == "V2" and br.record_in == pytest.approx(1) and br.source_in == pytest.approx(50)
    mic = by["mic"]
    assert mic.kind == "audio" and mic.track == "A2" and mic.record_in == pytest.approx(0) and mic.path == str(w)
    # audio-only asset on the spine is audio, not V1
    assert by["wav on spine"].kind == "audio" and by["wav on spine"].track == "A1"
    assert by["a"].record_in == pytest.approx(4) and by["a"].handle_out == pytest.approx(2)
    assert by["b"].handle_in == pytest.approx(2)
    used = {f["path"]: f["used"] for f in tl.to_json()["files"]}
    # a: 10–15 plus 2 s of dissolve after; b: 30–35 plus 2 s before; broll 50–52
    assert used[str(v)] == [[10, 17], [28, 35], [50, 52]]
    files = {f["path"]: f for f in tl.to_json()["files"]}
    assert files[str(w)]["used_video"] == [] and files[str(v)]["used_video"] == used[str(v)]
    assert tl.duration == pytest.approx(20)


def test_otio_untrimmed_clip_and_transition_handles(tmp_path):
    a = tmp_path / "a.mov"
    a.write_bytes(b"")
    whole = _otio_clip("whole", a.as_uri(), 0, 0, 0)
    whole["source_range"] = None  # OTIO: no trim = the media's available range (6000 frames)
    doc = {"OTIO_SCHEMA": "Timeline.1", "name": "t", "tracks": {"OTIO_SCHEMA": "Stack.1", "children": [
        {"OTIO_SCHEMA": "Track.1", "kind": "Video", "children": [
            _otio_clip("x", a.as_uri(), 0, 300, 0),
            {"OTIO_SCHEMA": "Transition.1", "in_offset": _rt(15), "out_offset": _rt(15)},
            _otio_clip("y", a.as_uri(), 3000, 300, 0),
            {"OTIO_SCHEMA": "Stack.1", "source_range": {"start_time": _rt(0), "duration": _rt(30)}},
            whole]}]}}
    p = tmp_path / "t.otio"
    p.write_text(json.dumps(doc))
    tl = ti.load(p)
    x, y, w = tl.clips
    assert x.handle_out == pytest.approx(30 / FPS) and y.handle_in == pytest.approx(30 / FPS)
    assert w.record_in == pytest.approx(630 / FPS)  # after x, y and the 30-frame nested stack
    assert w.source_out == pytest.approx(6000 / FPS)
    assert tl.warnings and "컴파운드" in tl.warnings[0]
