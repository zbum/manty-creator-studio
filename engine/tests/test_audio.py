"""Audio stem export: timecode maths, streaming overlap-add, the WAV pipeline and the server command.

The pipeline tests use a fake linear "separator" (fixed fractions of the input per stem), so the
stems must add back up to the source exactly up to resampling; the real BandIt model is exercised
only when its checkpoint is installed."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from mantyblur_engine import audio
from mantyblur_engine.audio import (MODEL_STEMS, STEMS, AudioExportError, OverlapAdd, export_stems, probe_audio,
                                    stem_paths, time_reference, timecode_seconds, video_frame_times)
from mantyblur_engine.render import RenderCancelled

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

FRACTIONS = {"speech": 0.5, "music": 0.3, "effects": 0.2}


def fake_separate(x: np.ndarray) -> np.ndarray:
    return np.stack([x * FRACTIONS[s] for s in MODEL_STEMS]).astype(np.float32)


def _clip(path: Path, seconds=4, timecode="01:00:00:00", audio=True, rate="30"):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={rate}:duration={seconds}"]
    if audio:  # noise: every sample differs, so any misalignment shows. Band-limited below the
        # model rate's Nyquist (22.05 kHz), which a 48 -> 44.1 -> 48 kHz round trip cannot carry.
        cmd += ["-f", "lavfi", "-i", f"anoisesrc=color=pink:sample_rate=48000:amplitude=0.3:duration={seconds}:seed=7",
                "-af", "lowpass=f=15000,lowpass=f=15000,lowpass=f=15000", "-ac", "2", "-c:a", "pcm_s24le"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest"]
    if timecode:
        cmd += ["-timecode", timecode]
    subprocess.run(cmd + [str(path)], check=True)
    return path


def _read_wav(path: Path) -> tuple[np.ndarray, int, dict]:
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels,codec_name:format_tags",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    st = info["streams"][0]
    return np.frombuffer(raw, np.float32).reshape(-1, st["channels"]), int(st["sample_rate"]), {
        **st, **(info.get("format", {}).get("tags") or {})}


def _source_audio(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def _db(x) -> float:
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20)


# ------------------------------------------------------------------------------- timecode

def test_timecode_seconds_non_drop_and_drop_frame():
    assert timecode_seconds("01:00:00:00", Fraction(25)) == 3600
    assert timecode_seconds("00:00:01:12", Fraction(24)) == 1.5
    # 29.97 non-drop: labels count 30 frames a second, real time runs 0.1 % slower
    assert timecode_seconds("01:00:00:00", Fraction(30000, 1001)) == pytest.approx(108000 * 1001 / 30000)
    # drop frame: 00:01:00;02 is the 1800th frame (labels ;00 and ;01 skipped)
    assert timecode_seconds("00:01:00;02", Fraction(30000, 1001)) == pytest.approx(1800 * 1001 / 30000)
    # ... except every tenth minute; one DF hour is 107892 frames, i.e. almost exactly an hour
    assert timecode_seconds("01:00:00;00", Fraction(30000, 1001)) == pytest.approx(107892 * 1001 / 30000)
    assert abs(timecode_seconds("01:00:00;00", Fraction(30000, 1001)) - 3600) < 0.004
    assert timecode_seconds("00:10:00;00", Fraction(60000, 1001)) == pytest.approx(35964 * 1001 / 60000)
    # high-frame-rate drop frame (119.88): 8 labels dropped per minute
    assert timecode_seconds("00:01:00;08", Fraction(120000, 1001)) == pytest.approx(7200 * 1001 / 120000)
    for bad, rate in (("00:00:00;00", Fraction(25)), ("00:00:00:30", Fraction(30)), ("12:00", Fraction(30)),
                      ("aa:bb:cc:dd", Fraction(30))):
        with pytest.raises(ValueError):
            timecode_seconds(bad, rate)


def test_unusable_timecode_falls_back_to_zero_with_a_warning():
    src = audio.AudioSource(Path("x"), 48000, 2, 48000, 0.0, 0.0, Fraction(25), "01:00:00;00")
    tref, warning = time_reference(src)
    assert tref == 0 and "01:00:00;00" in warning
    ok = audio.AudioSource(Path("x"), 48000, 2, 48000, 0.0, 0.0, Fraction(25), "01:00:00:00")
    assert time_reference(ok) == (3600 * 48000, None)


# ------------------------------------------------------------------------------- overlap-add

def test_overlap_add_reconstructs_and_does_not_depend_on_push_sizes():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 5000)).astype(np.float32)
    outs = []
    for sizes in ([5000], [1, 999, 7, 3993], [400] * 12 + [200]):
        ola = OverlapAdd(fake_separate, chunk=400, step=200)
        parts, pos = [], 0
        for n in sizes:
            parts.append(ola.push(x[:, pos:pos + n]))
            pos += n
        parts.append(ola.finish())
        y = np.concatenate(parts, axis=2)
        assert y.shape == (3, 2, 5000)
        outs.append(y)
    for y in outs[1:]:
        np.testing.assert_allclose(y, outs[0], atol=1e-6)
    np.testing.assert_allclose(outs[0].sum(axis=0), x, atol=1e-5)  # windows add up to one everywhere
    np.testing.assert_allclose(outs[0][MODEL_STEMS.index("music")], 0.3 * x, atol=1e-5)


def test_overlap_add_short_input_and_silence_skips_the_model():
    calls = []

    def sep(x):
        calls.append(1)
        return fake_separate(x)

    ola = OverlapAdd(sep, chunk=400, step=200)
    y = np.concatenate([ola.push(np.zeros((2, 1000), np.float32)), ola.finish()], axis=2)
    assert y.shape == (3, 2, 1000) and not y.any() and not calls
    ola = OverlapAdd(sep, chunk=400, step=200)
    x = np.ones((2, 3), np.float32)
    y = np.concatenate([ola.push(x), ola.finish()], axis=2)
    np.testing.assert_allclose(y.sum(axis=0), x, atol=1e-6)


# ------------------------------------------------------------------------------- export pipeline

@needs_ffmpeg
def test_export_stems_full_clip_lines_up_with_the_source(tmp_path):
    src_path = _clip(tmp_path / "src.mov", seconds=3)
    src = probe_audio(src_path)
    assert src.sample_rate == 48000 and src.timecode == "01:00:00:00" and src.frame_rate == 30
    paths = stem_paths(tmp_path / "out", "src")
    (tmp_path / "out").mkdir()
    st = export_stems(src, fake_separate, paths)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["src_effects.wav", "src_music.wav", "src_speech.wav"]
    orig = _source_audio(src_path)
    total = np.zeros_like(orig)
    for s in STEMS:
        y, sr, tags = _read_wav(paths[s])
        assert sr == 48000 and tags["codec_name"] == "pcm_f32le"
        assert len(y) == len(orig) == src.num_samples  # exactly as long as the source audio
        assert int(tags["time_reference"]) == 3600 * 48000 == st.time_reference
        assert set(tags) <= {"sample_rate", "channels", "codec_name", "time_reference", "encoded_by",
                             "origination_date", "origination_time", "coding_history"}  # nothing else from the source
        total += y
    # stems add back up to the source: resampled 48k -> 44.1k -> 48k, but not shifted
    assert _db(orig) - _db(orig - total) > 25
    a, b = orig[4800:-4800, 0], total[4800:-4800, 0]
    lags = range(-20, 21)
    assert max(lags, key=lambda L: float(np.dot(a, np.roll(b, L)))) == 0
    y, _, _ = _read_wav(paths["music"])
    assert _db(y) == pytest.approx(_db(0.3 * orig), abs=0.5)
    assert st.level_db["music"] == pytest.approx(_db(0.3 * orig), abs=0.5)


@needs_ffmpeg
def test_export_stems_work_range_is_separated_and_the_rest_silent(tmp_path):
    src_path = _clip(tmp_path / "src.mov", seconds=4)
    src = probe_audio(src_path)
    paths = stem_paths(tmp_path, "src")
    st = export_stems(src, fake_separate, paths, time_range=(2.0, 3.0))
    a, b = 2.0 - audio.HANDLE_S, 3.0 + audio.HANDLE_S
    assert st.separated == pytest.approx((a, b), abs=1e-4)
    y, sr, _ = _read_wav(paths["speech"])
    orig = _source_audio(src_path)
    assert len(y) == len(orig)
    edge = int(0.005 * sr)  # resampler ringing at the cut
    i0, i1 = int(a * sr), int(b * sr)
    assert not y[: i0 - edge].any() and not y[i1 + edge:].any()
    inside = slice(i0 + edge, i1 - edge)
    assert _db(orig[inside] * 0.5) - _db(orig[inside] * 0.5 - y[inside]) > 25


@needs_ffmpeg
def test_export_stems_without_timecode_and_cancel_leaves_nothing(tmp_path):
    src = probe_audio(_clip(tmp_path / "src.mp4", seconds=2, timecode=None))
    assert src.timecode is None and time_reference(src) == (0, None)
    paths = stem_paths(tmp_path / "out", "src")
    (tmp_path / "out").mkdir()
    with pytest.raises(RenderCancelled):
        export_stems(src, fake_separate, paths, progress=lambda d, t: False)
    assert list((tmp_path / "out").iterdir()) == []
    assert probe_audio(_clip(tmp_path / "silent.mov", seconds=1, audio=False)) is None

    # a file that appears under a target name while exporting (no overwrite) fails the export
    def sneaky(d, t):
        paths["music"].write_bytes(b"user file")
        return True

    with pytest.raises(AudioExportError):
        export_stems(src, fake_separate, paths, progress=sneaky, overwrite=False)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["src_music.wav"]
    assert paths["music"].read_bytes() == b"user file"


@needs_ffmpeg
def test_video_frame_times(tmp_path):
    times = video_frame_times(_clip(tmp_path / "c.mov", seconds=1))
    assert len(times) == 30 and times[1] - times[0] == pytest.approx(1 / 30, abs=1e-3)


# ------------------------------------------------------------------------------- server command

class InProcess:
    """The server without a child process, so a fake separator can be put in."""

    def __init__(self, tmp_path, separator=None):
        from mantyblur_engine.server.main import Server

        self.buf = io.StringIO()
        self.srv = Server(self.buf, tmp_path / "projects", ckpt_dir=tmp_path / "no-models", device="cpu")
        self.srv._separator = separator
        self.n = 0

    def call(self, cmd, **params):
        self.n += 1
        start = len(self.buf.getvalue())
        self.srv._run({"id": self.n, "cmd": cmd, "params": params})
        events = [json.loads(line) for line in self.buf.getvalue()[start:].splitlines()]
        return events[-1], events


@needs_ffmpeg
def test_server_export_audio(tmp_path):
    clip = _clip(tmp_path / "clip.mov", seconds=2)
    out = tmp_path / "stems"
    eng = InProcess(tmp_path)
    r, _ = eng.call("open", video=str(clip))
    assert r["event"] == "result" and r["objects"] == []
    r, _ = eng.call("export_audio", out_dir=str(out))
    assert r["event"] == "error" and r["code"] == "model_missing" and "bandit_plus_dnr" in r["message"]

    eng.srv._separator = fake_separate
    r, _ = eng.call("export_audio", out_dir=str(out), work_range=[0, 10])  # the app saw another range
    assert r["code"] == "range_changed"
    r, events = eng.call("export_audio", out_dir=str(out), work_range=[0, 59])  # no person needed
    assert r["event"] == "result", r
    assert {k: Path(v).name for k, v in r["paths"].items()} == {
        "speech": "clip_speech.wav", "effects": "clip_effects.wav", "music": "clip_music.wav"}
    assert r["time_reference"] == 3600 * 48000 and r["timecode"] == "01:00:00:00" and r["num_samples"] == 96000
    assert r["separated"] == [0.0, 2.0] and set(r["level_db"]) == set(STEMS) and r["warning"] is None
    assert any(e["event"] == "progress" and e["stage"] == "audio" for e in events)

    before = (out / "clip_speech.wav").stat().st_mtime_ns
    r, _ = eng.call("export_audio", out_dir=str(out))
    assert r["code"] == "exists" and "clip_speech.wav" in r["message"]
    assert (out / "clip_speech.wav").stat().st_mtime_ns == before  # untouched
    r, _ = eng.call("export_audio", out_dir=str(out), overwrite=True, base="take2")
    assert r["event"] == "result" and (out / "take2_music.wav").is_file()
    for bad in ("../evil", "a/b", "nul\x00", ".."):
        r, _ = eng.call("export_audio", out_dir=str(out), base=bad)
        assert r["event"] == "error" and "code" not in r, bad
    (tmp_path / "afile").write_text("x")
    r, _ = eng.call("export_audio", out_dir=str(tmp_path / "afile"))
    assert r["event"] == "error" and "폴더" in r["message"]

    r, _ = eng.call("set_range", range=[30, 44])
    r, _ = eng.call("export_audio", out_dir=str(out), overwrite=True, work_range=[30, 44])
    assert r["separated"] == pytest.approx([1.0 - audio.HANDLE_S, 1.5 + audio.HANDLE_S], abs=1e-3)

    r, _ = eng.call("open", video=str(_clip(tmp_path / "mute.mov", seconds=1, audio=False)))
    r, _ = eng.call("export_audio", out_dir=str(out))
    assert r["code"] == "no_audio"


@needs_ffmpeg
def test_server_export_audio_maps_vfr_work_range_by_real_frame_times(tmp_path):
    # 60 frames: 0-29 at 30 fps (0-1 s), 30-59 at 15 fps (1-3 s); average 20 fps would put frame 50 at 2.5 s
    clip = tmp_path / "vfr.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:duration=2",
                    "-f", "lavfi", "-i", "anoisesrc=sample_rate=48000:amplitude=0.2:duration=3", "-ac", "2",
                    "-vf", "setpts='if(lt(N,30),N/30,1+(N-30)/15)/TB'", "-fps_mode", "vfr", "-video_track_timescale", "600",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-t", "3", str(clip)], check=True)
    from mantyblur_engine.media import probe
    assert probe(clip).is_vfr
    eng = InProcess(tmp_path, fake_separate)
    r, _ = eng.call("open", video=str(clip))
    assert r["num_frames"] == 60
    eng.call("set_range", range=[45, 50])
    r, _ = eng.call("export_audio", out_dir=str(tmp_path / "o"), work_range=[45, 50])
    assert r["event"] == "result", r
    # frame 45 starts at 2.0 s, frame 51 at 2.4 s (not 45/20 = 2.25 s and 51/20 = 2.55 s)
    assert r["separated"] == pytest.approx([2.0 - audio.HANDLE_S, 2.4 + audio.HANDLE_S], abs=0.01)


# ------------------------------------------------------------------------------- the real model

CKPT_DIR = Path.home() / ".cache/mantyblur/checkpoints"


@pytest.mark.skipif(not audio.checkpoint_path(CKPT_DIR).is_file(), reason="BandIt checkpoint not installed")
def test_bandit_separates_a_tone_from_noise():
    """Smoke test of the vendored model with the real weights: one chunk, stems add up."""
    sep = audio.load_separator(CKPT_DIR, "cpu")
    t = np.arange(audio.CHUNK) / audio.MODEL_SR
    rng = np.random.default_rng(1)
    x = np.stack([0.2 * np.sin(2 * np.pi * 440 * t) + 0.05 * rng.standard_normal(t.size)] * 2).astype(np.float32)
    y = sep(x)
    assert y.shape == (3, 2, audio.CHUNK) and np.isfinite(y).all()
    assert _db(x) - _db(x - y.sum(axis=0)) > 20


def _audio_file(path: Path, seconds=2, cover=False):
    """An audio-only file (``cover``: MP3-style attached picture, which is not a video)."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
           "-i", f"anoisesrc=color=pink:sample_rate=44100:amplitude=0.3:duration={seconds}:seed=3"]
    if cover:
        cmd += ["-f", "lavfi", "-i", "color=red:size=64x64:duration=1", "-map", "0:a", "-map", "1:v",
                "-frames:v", "1", "-c:v", "mjpeg", "-disposition:v", "attached_pic"]
    cmd += ["-ac", "2", "-c:a", "aac" if path.suffix == ".m4a" else "pcm_s16le", str(path)]
    subprocess.run(cmd, check=True)
    return path


@needs_ffmpeg
def test_server_probe_tells_video_from_audio(tmp_path):
    eng = InProcess(tmp_path)
    r, _ = eng.call("probe", path=str(_clip(tmp_path / "v.mov", seconds=1)))
    assert r["has_video"] and r["has_audio"] and r["timecode"] == "01:00:00:00"
    r, _ = eng.call("probe", path=str(_audio_file(tmp_path / "a.wav")))
    assert not r["has_video"] and r["has_audio"] and r["sample_rate"] == 44100 and r["duration"] == pytest.approx(2, abs=0.05)
    r, _ = eng.call("probe", path=str(_audio_file(tmp_path / "song.m4a", cover=True)))
    assert not r["has_video"] and r["has_audio"]  # cover art is not a video
    r, _ = eng.call("probe", path=str(_clip(tmp_path / "mute.mov", seconds=1, audio=False)))
    assert r["has_video"] and not r["has_audio"]
    (tmp_path / "notes.txt").write_text("hello")
    r, _ = eng.call("probe", path=str(tmp_path / "notes.txt"))
    assert r["event"] == "error"
    r, _ = eng.call("probe", path=str(tmp_path / "missing.wav"))
    assert r["event"] == "error"


@needs_ffmpeg
def test_server_export_audio_from_audio_file_without_project(tmp_path):
    src = _audio_file(tmp_path / "narration.wav", seconds=2)
    out = tmp_path / "stems"
    eng = InProcess(tmp_path, separator=fake_separate)
    r, _ = eng.call("export_audio", source=str(src), out_dir=str(out))
    assert r["event"] == "result", r
    assert {k: Path(v).name for k, v in r["paths"].items()} == {
        "speech": "narration_speech.wav", "effects": "narration_effects.wav", "music": "narration_music.wav"}
    assert r["sample_rate"] == 44100 and r["num_samples"] == 88200 and r["time_reference"] == 0
    assert r["separated"] == [0.0, 2.0] and r["warning"] is None
    speech, sr, _ = _read_wav(out / "narration_speech.wav")
    assert sr == 44100 and len(speech) == 88200
    r, _ = eng.call("export_audio", source=str(tmp_path / "missing.wav"), out_dir=str(out))
    assert r["event"] == "error"
