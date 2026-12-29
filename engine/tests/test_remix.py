"""Replacing a clip's sound (remix): exact mix, original outside the work range, video copied."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mantyblur_engine.remix import gains_linear, mix_weight
from mantyblur_engine.audio import AudioExportError
from test_audio import FRACTIONS, InProcess, _audio_file, _clip, _source_audio, fake_separate

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _streams(path: Path) -> list[dict]:
    return json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                                      str(path)], capture_output=True, text=True, check=True).stdout)


def _video_packets(path: Path) -> list[str]:
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,size",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.split()


def _audio(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def _snr(ref, x) -> float:
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    return 10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - x) ** 2) + 1e-20))


def test_gains_and_weight():
    g = gains_linear({"speech": 6.0, "effects": 0.0, "music": None})
    assert g["speech"] == pytest.approx(10 ** 0.3) and g["effects"] == 1.0 and g["music"] == 0.0
    with pytest.raises(AudioExportError):
        gains_linear({"speech": 40.0})
    w = mix_weight(np.arange(20), 5, 15, 20, 4)
    assert list(w[:5]) == [0] * 5 and list(w[15:]) == [0] * 5
    assert w[5] == 0.25 and w[8] == 1.0 and w[14] == 0.25      # ramps just inside the edges
    assert mix_weight(np.arange(4), 0, 4, 4, 100).tolist() == [1.0] * 4  # no ramp at the file's ends


@needs_ffmpeg
def test_remix_video_mixes_exactly_and_copies_video(tmp_path):
    clip = _clip(tmp_path / "clip.mov", seconds=2)
    eng = InProcess(tmp_path, separator=fake_separate)
    eng.call("open", video=str(clip))
    # unity gains: the stems add back up to the original sound
    r, events = eng.call("remix", out=str(tmp_path / "same.mp4"),
                         gains={"speech": 0.0, "effects": 0.0, "music": 0.0})
    assert r["event"] == "result", r
    out = Path(r["out"])
    assert out.name == "same.mov" and r["has_video"]  # a video gives a .mov (timecode track, PCM)
    assert any(e["event"] == "progress" and e["stage"] == "audio" for e in events)
    orig, same = _source_audio(clip), _audio(out)
    assert len(same) == len(orig) and _snr(orig, same) > 25
    # video copied, not re-encoded; timecode kept
    assert _video_packets(out) == _video_packets(clip)
    info = _streams(out)
    assert any(s.get("codec_tag_string") == "tmcd" for s in info["streams"])
    assert (info["format"].get("tags") or {}).get("timecode") == "01:00:00:00" or any(
        (s.get("tags") or {}).get("timecode") == "01:00:00:00" for s in info["streams"])
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert a["codec_name"] == "pcm_s24le" and int(a["sample_rate"]) == 48000

    # default: music muted, speech +4 dB, effects -6 dB
    r, _ = eng.call("remix", out=str(tmp_path / "default.mov"))
    expect = orig * (FRACTIONS["speech"] * 10 ** (4 / 20) + FRACTIONS["effects"] * 10 ** (-6 / 20))
    assert _snr(expect, _audio(Path(r["out"]))) > 25

    r, _ = eng.call("remix", out=str(tmp_path / "default.mov"))
    assert r["code"] == "exists"
    r, _ = eng.call("remix", out=str(clip))
    assert r["event"] == "error"  # never onto the source
    r, _ = eng.call("remix", out=str(tmp_path / "x.mov"), gains={"voice": 3})
    assert r["event"] == "error"


@needs_ffmpeg
def test_remix_keeps_original_sound_outside_work_range(tmp_path):
    clip = _clip(tmp_path / "clip.mov", seconds=4)
    eng = InProcess(tmp_path, separator=fake_separate)
    eng.call("open", video=str(clip))
    eng.call("set_range", range=[60, 89])  # 2.0–3.0 s: separated 1.5–3.5 s with the handles
    r, _ = eng.call("remix", out=str(tmp_path / "r.mov"), gains={"music": None, "speech": 0.0, "effects": 0.0},
                    work_range=[60, 89])
    assert r["event"] == "result", r
    a, b = r["separated"]
    assert a == pytest.approx(1.5, abs=1e-3) and b == pytest.approx(3.5, abs=1e-3)
    orig, y = _source_audio(clip), _audio(Path(r["out"]))
    sr = 48000
    assert len(y) == len(orig)
    assert _snr(orig[: int(1.4 * sr)], y[: int(1.4 * sr)]) > 25          # before: the original
    assert _snr(orig[int(3.6 * sr):], y[int(3.6 * sr):]) > 25            # after: the original
    inside = slice(int(1.6 * sr), int(3.4 * sr))
    assert _snr(orig[inside] * 0.7, y[inside]) > 25                       # inside: music (0.3) gone


@needs_ffmpeg
def test_remix_audio_file_gives_wav(tmp_path):
    src = _audio_file(tmp_path / "song.m4a", seconds=2, cover=True)
    eng = InProcess(tmp_path, separator=fake_separate)
    r, _ = eng.call("remix", source=str(src), out=str(tmp_path / "song_clean.m4a"))
    assert r["event"] == "result", r
    out = Path(r["out"])
    assert out.name == "song_clean.wav" and not r["has_video"]
    info = _streams(out)
    assert [s["codec_type"] for s in info["streams"]] == ["audio"]  # the cover is not carried over as video
    ref = _audio(src)
    assert len(_audio(out)) == len(ref)


def _late_audio_clip(path: Path, audio_delay: float) -> Path:
    """A video whose audio stream starts ``audio_delay`` s after the video (negative: video late)."""
    vdelay, adelay = (max(0.0, -audio_delay), max(0.0, audio_delay))
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-itsoffset", str(vdelay), "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2",
                    "-itsoffset", str(adelay), "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    return path


def _starts(path: Path) -> dict[str, float]:
    info = _streams(path)
    fmt = float(info["format"].get("start_time") or 0)
    return {s["codec_type"]: float(s.get("start_time") or 0) - fmt for s in info["streams"]
            if s["codec_type"] in ("video", "audio")}


@needs_ffmpeg
@pytest.mark.parametrize("delay", [0.5, -0.5])
def test_remix_keeps_audio_video_offset(tmp_path, delay):
    clip = _late_audio_clip(tmp_path / "late.mov", delay)
    want = _starts(clip)
    assert abs((want["audio"] - want["video"]) - delay) < 0.05  # the fixture really is offset
    eng = InProcess(tmp_path, separator=fake_separate)
    r, _ = eng.call("remix", source=str(clip), out=str(tmp_path / "out.mov"))
    assert r["event"] == "result", r
    got = _starts(Path(r["out"]))
    assert got["audio"] - got["video"] == pytest.approx(want["audio"] - want["video"], abs=0.01)


@needs_ffmpeg
def test_remix_refuses_source_in_other_case(tmp_path):
    clip = _clip(tmp_path / "IMG.MOV", seconds=1)
    other = tmp_path / "img.mov"
    if not other.exists():
        pytest.skip("case-sensitive file system")
    eng = InProcess(tmp_path, separator=fake_separate)
    r, _ = eng.call("remix", source=str(clip), out=str(other), overwrite=True)
    assert r["event"] == "error" and "원본" in r["message"]
    r, _ = eng.call("remix", source=str(clip), out=str(tmp_path / "x.mov"), gains={"speech": True})
    assert r["event"] == "error"
    r, _ = eng.call("remix", source=str(clip))
    assert r["event"] == "error"
