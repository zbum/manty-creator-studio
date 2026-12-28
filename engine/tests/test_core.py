"""Model-free tests for chunk planning, mask storage, effects and the render pipeline."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mantyblur_engine.effects import EffectSettings, apply_effect_yuv, mosaic_plane, region_alpha
from mantyblur_engine.masks import FrameResult, MaskStore, TrackMeta, bbox_of
from mantyblur_engine.media import EncodeSettings, analysis_size, display_mask_to_coded, probe
from mantyblur_engine.render import FrameCountMismatch, ObjectTimeline, render
from mantyblur_engine.tracking import ChunkedTracker, first_chunk, next_chunk

# ----------------------------------------------------------------------------- chunk planning


def _walk(anchor, lo, hi, chunk, overlap, reverse):
    rng, out = first_chunk(anchor, lo, hi, chunk, reverse), []
    while rng is not None:
        out.append(rng)
        assert len(out) < 1000, "no progress"
        rng = next_chunk(rng, lo, hi, chunk, overlap, reverse)
    return out


def test_chunks_forward_cover_range_with_overlap():
    plan = _walk(100, 0, 399, 64, 8, reverse=False)
    assert plan[0] == (100, 163) and plan[-1][1] == 399
    for (_, b0), (a1, _) in zip(plan, plan[1:]):
        assert b0 - a1 + 1 == 8
    assert all(b - a + 1 <= 64 for a, b in plan)


def test_chunks_reverse_reach_lo():
    plan = _walk(100, 10, 399, 64, 8, reverse=True)
    assert plan[0] == (37, 100) and plan[-1][0] == 10
    for (a0, _), (_, b1) in zip(plan, plan[1:]):
        assert b1 - a0 + 1 == 8


def test_chunks_reject_bad_overlap():
    with pytest.raises(ValueError):
        next_chunk((0, 7), 0, 100, chunk=8, overlap=8, reverse=False)


class _FakePredictor:
    device = None


def test_collect_carry_keeps_only_confident_boundary_masks(tmp_path):
    store = MaskStore(tmp_path)
    tr = ChunkedTracker(_FakePredictor(), tmp_path, store, (8, 8), 100, chunk_size=40, overlap=4,
                        carry_min_score=4.0)
    meta = TrackMeta(1, 8, 8, 100)
    scores = {36: 9.0, 37: 1.2, 38: 3.9, 39: 6.0}  # 37/38: weak fragments (e.g. during occlusion)
    for t in range(40):
        m = np.zeros((8, 8), bool); m[2:4, 2:4] = True
        store.put(1, t, m)
        meta.frames[t] = FrameResult(True, 4, scores.get(t, 8.0), (2, 2, 4, 4))
    assert sorted(tr._collect_carry({1: meta}, 0, 39, reverse=False)[1]) == [36, 39]
    assert sorted(tr._collect_carry({1: meta}, 0, 39, reverse=True)[1]) == [0, 1, 2, 3]


# ------------------------------------------------------------------------------- mask store


def test_mask_store_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    store = MaskStore(tmp_path, block=4)
    masks = {t: rng.random((37, 53)) > 0.5 for t in range(10)}
    for t, m in masks.items():
        store.put(3, t, m)
    store.flush()
    fresh = MaskStore(tmp_path, block=4)
    for t, m in masks.items():
        np.testing.assert_array_equal(fresh.get(3, t, m.shape), m)
    assert fresh.get(3, 99, (37, 53)) is None


def test_lost_ranges():
    meta = TrackMeta(1, 10, 10, 8)
    for t in (0, 1, 4, 5):
        meta.frames[t] = FrameResult(True, 5, 3.0, (0, 0, 1, 1))
    meta.frames[2] = FrameResult(False, 0, -2.0, None)
    meta.frames[3] = FrameResult(False, 0, -1.0, None)
    assert meta.lost_ranges() == [(2, 3)]
    assert meta.unanalysed_ranges() == [(6, 7)]


def test_bbox_of():
    m = np.zeros((10, 10), bool)
    m[2:5, 3:7] = True
    assert bbox_of(m) == (3, 2, 7, 5)
    assert bbox_of(np.zeros((4, 4), bool)) is None


def test_analysis_size_even_and_bounded():
    assert analysis_size(3840, 2160, 1024) == (1024, 576)
    w, h = analysis_size(1920, 1080, 4096)  # never upscales
    assert (w, h) == (1920, 1080)
    w, h = analysis_size(2160, 3840, 1000)  # portrait
    assert max(w, h) <= 1000 and w % 2 == 0 and h % 2 == 0


# ----------------------------------------------------------------------------------- effects


def test_region_alpha_full_inside_expanded_region_and_ramp_outside():
    m = np.zeros((101, 101), bool)
    m[45:56, 45:56] = True
    a = region_alpha(m, expand_px=10, feather_px=5)
    assert (a[m] == 1.0).all()
    # every pixel within 10px of the mask is fully covered (privacy: feather never eats coverage)
    assert a[50, 55 + 10] == 1.0 and a[45 - 10, 50] == 1.0
    assert 0.0 < a[50, 55 + 13] < 1.0  # in the ramp
    assert a[50, 100] == 0.0


def test_mosaic_is_blockwise_constant():
    rng = np.random.default_rng(1)
    roi = rng.integers(0, 255, (64, 96), dtype=np.uint8)
    out = mosaic_plane(roi, 16)
    for by in range(0, 64, 16):
        for bx in range(0, 96, 16):
            blk = out[by : by + 16, bx : bx + 16]
            assert (blk == blk[0, 0]).all()


@pytest.mark.parametrize("region", ["mask", "ellipse", "rect"])
@pytest.mark.parametrize("effect", ["mosaic", "blur"])
@pytest.mark.parametrize("dtype,maxv", [(np.uint8, 255), (np.uint16, 1023)])
def test_apply_effect_changes_face_and_leaves_far_pixels_untouched(region, effect, dtype, maxv):
    rng = np.random.default_rng(2)
    H, W = 432, 768  # "source"
    y = rng.integers(0, maxv, (H, W)).astype(dtype)
    u = rng.integers(0, maxv, (H // 2, W // 2)).astype(dtype)
    v = rng.integers(0, maxv, (H // 2, W // 2)).astype(dtype)
    y0, u0, v0 = y.copy(), u.copy(), v.copy()
    am = np.zeros((144, 256), bool)  # analysis res = 1/3
    am[40:60, 100:120] = True  # -> source y 120:180, x 300:360
    s = EffectSettings(effect=effect, region=region, block_px=16, blur_sigma_px=12, expand=0.1,
                       expand_min_px=8, feather_px=6)
    apply_effect_yuv(y, u, v, am, s, shape_bbox=(100, 40, 120, 60) if region != "mask" else None)
    face = (slice(125, 175), slice(305, 355))
    assert (y[face] != y0[face]).mean() > 0.9
    far = (slice(0, 60), slice(0, 200))
    np.testing.assert_array_equal(y[far], y0[far])
    np.testing.assert_array_equal(u[:30, :100], u0[:30, :100])
    np.testing.assert_array_equal(v[:30, :100], v0[:30, :100])
    assert y.dtype == dtype and y.max() <= maxv


def test_mosaic_grid_is_frame_aligned():
    """Blocks must not crawl when the object moves by less than a block."""
    H, W = 256, 256
    base = np.tile(np.arange(W, dtype=np.uint8), (H, 1))
    s = EffectSettings(effect="mosaic", region="rect", block_px=32, expand=0, expand_min_px=0, feather_px=0)
    outs = []
    for dx in (0, 4):
        y = base.copy(); u = np.zeros((128, 128), np.uint8); v = u.copy()
        am = np.zeros((256, 256), bool)
        am[64:192, 64 + dx : 192 + dx] = True
        apply_effect_yuv(y, u, v, am, s, shape_bbox=(64 + dx, 64, 192 + dx, 192))
        outs.append(y)
    # Inside the area covered in both cases, block values are identical.
    np.testing.assert_array_equal(outs[0][96:160, 96:160], outs[1][96:160, 96:160])


# --------------------------------------------------------------------------- object timeline


def _timeline(tmp_path, present_frames, n=12, gap=3):
    store = MaskStore(tmp_path)
    meta = TrackMeta(1, 20, 20, n)
    for t in range(n):
        m = np.zeros((20, 20), bool)
        if t in present_frames:
            m[5:10, 5:10] = True
            meta.frames[t] = FrameResult(True, 25, 5.0, (5, 5, 10, 10))
        else:
            meta.frames[t] = FrameResult(False, 0, -1.0, None)
        store.put(1, t, m)
    store.flush()
    store.save_meta(meta)
    return ObjectTimeline(store, meta, EffectSettings(max_gap_fill=gap, temporal_window=0))


def test_timeline_fills_short_gaps_only(tmp_path):
    tl = _timeline(tmp_path, present_frames={0, 1, 2, 5, 6, 11}, gap=3)
    assert tl.at(3) is not None and tl.at(4) is not None  # 2-frame gap held
    assert all(tl.at(t) is None for t in range(7, 11))  # 4-frame gap: really gone -> no effect


def test_timeline_gap_covers_moving_object_path(tmp_path):
    store = MaskStore(tmp_path)
    meta = TrackMeta(1, 40, 10, 5)
    for t in range(5):
        m = np.zeros((10, 40), bool)
        if t in (0, 4):
            x = 0 if t == 0 else 30
            m[2:6, x : x + 6] = True
            meta.frames[t] = FrameResult(True, 24, 5.0, (x, 2, x + 6, 6))
        else:
            meta.frames[t] = FrameResult(False, 0, -1.0, None)
        store.put(1, t, m)
    store.flush()
    tl = ObjectTimeline(store, meta, EffectSettings(max_gap_fill=3, temporal_window=0, bbox_smooth=1))
    m2, _ = tl.at(2)
    assert m2[3, 15:21].all()  # interpolated midpoint (x=15..21) is covered


# ------------------------------------------------------------------------ render integration

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
@pytest.mark.parametrize("ten_bit", [False, True])
def test_render_keeps_frames_audio_and_colour_tags(tmp_path, ten_bit):
    src = tmp_path / "src.mov"
    vf = "format=yuv420p10le" if ten_bit else "format=yuv420p"
    colour = (["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc"]
              if ten_bit else ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"])
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
         "-vf", vf, "-c:v", "libx265", "-x265-params", "log-level=error", *colour,
         "-c:a", "aac", "-shortest", str(src)],
        check=True,
    )
    info = probe(src)
    store = MaskStore(tmp_path / "masks")
    meta = TrackMeta(1, 160, 120, info.num_frames)
    for t in range(info.num_frames):
        m = np.zeros((120, 160), bool)
        m[40:80, 60:100] = True
        store.put(1, t, m)
        meta.frames[t] = FrameResult(True, int(m.sum()), 5.0, bbox_of(m))
    store.flush()
    store.save_meta(meta)
    out = tmp_path / "out.mov"
    st = render(info, store, {1: EffectSettings(block_px=16)}, out, EncodeSettings(codec="hevc", hardware=False))
    assert st.frames == info.num_frames
    o = probe(out)
    assert o.num_frames == info.num_frames and o.frame_rate == info.frame_rate
    assert o.has_audio and o.bit_depth == info.bit_depth
    assert (o.color_primaries, o.color_transfer, o.color_space) == (
        info.color_primaries, info.color_transfer, info.color_space)

    def audio_md5(p):
        return subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a", "-c", "copy", "-f", "md5", "-"],
                              capture_output=True, text=True, check=True).stdout
    assert audio_md5(src) == audio_md5(out)  # audio is stream-copied, never re-encoded


# ------------------------------------------------------------------- rotation & frame counts


def _make_clip(path, extra=(), vf="format=yuv420p", seconds=1):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=30:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
         "-vf", vf, "-c:v", "libx264", "-c:a", "aac", "-shortest", *extra, str(path)],
        check=True,
    )


@needs_ffmpeg
@pytest.mark.parametrize("rotation", [90, -90, 180])
def test_display_mask_to_coded(tmp_path, rotation):
    """Displayed (autorotated) frame mapped back with display_mask_to_coded == coded frame."""
    src = tmp_path / "plain.mp4"
    _make_clip(src)
    rot = tmp_path / "rot.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", str(rotation), "-i", str(src),
                    "-c", "copy", str(rot)], check=True)
    info = probe(rot)
    assert info.rotation != 0

    def gray(extra):
        w, h = (info.width, info.height) if "-noautorotate" in extra else info.display_size
        raw = subprocess.run(["ffmpeg", "-v", "error", *extra, "-i", str(rot), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(h, w)

    coded, shown = gray(["-noautorotate"]), gray([])
    np.testing.assert_array_equal(display_mask_to_coded(shown, info.rotation), coded)


@needs_ffmpeg
def test_render_rotated_source_keeps_rotation_and_masks_right_pixels(tmp_path):
    # High-texture noise, near-lossless, so "changed by the mosaic" is unambiguous.
    plain, src = tmp_path / "plain.mov", tmp_path / "rot.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "nullsrc=s=320x240:r=30:d=0.5,geq=lum='random(1)*255':cb=128:cr=128",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(plain)], check=True)
    # -display_rotation is an input option: tag while stream-copying
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(plain), "-c", "copy",
                    str(src)], check=True)
    info = probe(src)
    assert info.rotation == 90
    dw, dh = info.display_size
    assert (dw, dh) == (240, 320)
    store = MaskStore(tmp_path / "m")
    meta = TrackMeta(1, dw, dh, info.num_frames)
    disp = np.zeros((dh, dw), bool)
    disp[16:64, 32:96] = True  # region as displayed (upright)
    for t in range(info.num_frames):
        store.put(1, t, disp)
        meta.frames[t] = FrameResult(True, int(disp.sum()), 5.0, bbox_of(disp))
    store.flush(); store.save_meta(meta)
    out = tmp_path / "out.mov"
    render(info, store, {1: EffectSettings(block_px=16, expand=0, expand_min_px=0, feather_px=0)}, out,
           EncodeSettings(codec="h264", hardware=False, bitrate="200M"))
    o = probe(out)
    assert o.rotation == info.rotation and (o.width, o.height) == (info.width, info.height)

    def shown(p):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(dh, dw).astype(int)

    diff = np.abs(shown(out) - shown(src))
    assert diff[16:64, 32:96].mean() > 30  # masked region (as displayed) is mosaicked
    assert diff[120:, :].mean() < 8  # elsewhere only encoder noise


@needs_ffmpeg
def test_render_refuses_frame_count_mismatch_and_leaves_no_file(tmp_path):
    src = tmp_path / "src.mov"
    _make_clip(src)
    info = probe(src)
    store = MaskStore(tmp_path / "m")
    meta = TrackMeta(1, 160, 120, info.num_frames - 5)  # analysis saw fewer frames
    store.save_meta(meta)
    out = tmp_path / "out.mov"
    with pytest.raises(FrameCountMismatch):
        render(info, store, {1: EffectSettings()}, out, EncodeSettings(codec="h264", hardware=False))
    assert not out.exists()


@needs_ffmpeg
def test_render_mov_keeps_timecode_track(tmp_path):
    src = tmp_path / "src.mov"
    _make_clip(src, extra=("-timecode", "12:16:49:00"))
    info = probe(src)
    store = MaskStore(tmp_path / "m")
    meta = TrackMeta(1, 160, 120, info.num_frames)
    for t in range(info.num_frames):
        meta.frames[t] = FrameResult(False, 0, -1.0, None)
    store.save_meta(meta)
    out = tmp_path / "out.mov"
    render(info, store, {1: EffectSettings()}, out, EncodeSettings(codec="h264", hardware=False))
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:stream_tags=timecode",
                           "-of", "compact", str(out)], capture_output=True, text=True, check=True).stdout
    assert "codec_type=data" in tags and "timecode=12:16:49:00" in tags


@needs_ffmpeg
def test_cli_render_refuses_partially_tracked_video(tmp_path):
    """Frames never tracked would ship with the person exposed: render must refuse unless told."""
    import json

    from mantyblur_engine.poc.cli import main

    src = tmp_path / "src.mov"
    _make_clip(src)
    info = probe(src)
    work = tmp_path / "work"
    work.mkdir()
    (work / "work.json").write_text(json.dumps({"video": str(src), "num_frames": info.num_frames}))
    store = MaskStore(work / "masks")
    meta = TrackMeta(1, 160, 120, info.num_frames)
    for t in range(info.num_frames // 2):  # only the first half was tracked
        meta.frames[t] = FrameResult(False, 0, -1.0, None)
    store.save_meta(meta)
    out = tmp_path / "out.mov"
    args = ["render", "--work", str(work), "--out", str(out), "--codec", "h264", "--software"]
    with pytest.raises(SystemExit, match="refusing to render"):
        main(args)
    assert not out.exists()
    assert main([*args, "--allow-partial"]) == 0
    assert probe(out).num_frames == info.num_frames


def test_region_alpha_fills_holes_inside_mask():
    """A face mask with a hole (e.g. glasses lens left out by SAM) must still cover the hole."""
    m = np.zeros((200, 200), bool)
    m[40:160, 40:160] = True
    m[70:130, 70:130] = False  # hole far larger than the expansion could close
    a = region_alpha(m, expand_px=2, feather_px=0)
    assert a[100, 100] == 1.0 and a[75, 75] == 1.0
    assert a[5, 5] == 0.0  # outside stays untouched


def test_fill_holes_closes_holes_open_to_the_frame_edge():
    """A face cut off by the frame edge with its lens hole touching that edge stays covered."""
    from mantyblur_engine.effects import fill_holes

    m = np.zeros((100, 100), bool)
    m[20:80, 0:50] = True
    m[40:60, 0:20] = False  # notch open to the left border
    f = fill_holes(m)
    assert f[50, 0] and f[50, 10]
    assert not f[5, 5] and not f[90, 90]  # outside the face stays untouched
    # a plain hole is still filled and nothing else changes
    r = np.zeros((50, 50), bool); r[10:40, 10:40] = True; r[20:30, 20:30] = False
    assert fill_holes(r).sum() == 900


def test_timeline_covers_recorded_box_when_mask_is_missing(tmp_path):
    """Meta says "found" but no mask on disk (engine died between mask flush and meta save):
    the frame must still be covered — by its recorded box — never rendered without effect."""
    store = MaskStore(tmp_path / "m")
    meta = TrackMeta(1, 64, 48, 3)
    for t in range(3):
        meta.frames[t] = FrameResult(True, 100, 5.0, (10.0, 8.0, 30.0, 28.0))
    store.put(1, 0, np.zeros((48, 64), bool))  # frame 0: empty mask; frames 1-2: no mask at all
    store.flush()
    tl = ObjectTimeline(store, meta, EffectSettings(temporal_window=0, bbox_smooth=1))
    for t in range(3):
        res = tl.at(t)
        assert res is not None
        m, _ = res
        assert m[8:28, 10:30].all() and not m[40:, :].any()
    assert tl.mask_meta_mismatch == 3


def _meta_with(store, masks, n=None):
    """masks: {t: bool mask or None (lost)}; frames not given are unanalysed."""
    first = next(m for m in masks.values() if m is not None)
    h, w = first.shape
    meta = TrackMeta(1, w, h, n or (max(masks) + 1))
    for t, m in masks.items():
        if m is None:
            store.put(1, t, np.zeros((h, w), bool))
            meta.frames[t] = FrameResult(False, 0, -1.0, None)
        else:
            store.put(1, t, m)
            meta.frames[t] = FrameResult(True, int(m.sum()), 9.0, bbox_of(m))
    store.flush()
    return meta


def _box(x, y, s=6, shape=(20, 40)):
    m = np.zeros(shape, bool)
    m[y:y + s, x:x + s] = True
    return m


def test_segments_split_at_jumps_and_long_reacquires(tmp_path):
    from mantyblur_engine.masks import CONT_MAX_GAP, segments, update_continuity

    store = MaskStore(tmp_path)
    gap = CONT_MAX_GAP + 1
    masks = {}
    for t in range(0, 5):
        masks[t] = _box(2 + t, 2)           # one person drifting slowly: continuous
    for t in range(5, 8):
        masks[t] = _box(30, 10)             # mask jumps elsewhere
    for t in range(8, 8 + gap):
        masks[t] = None                     # lost longer than the dropout window
    for t in range(8 + gap, 12 + gap):
        masks[t] = _box(30, 10)             # re-acquired
    meta = _meta_with(store, masks, n=14 + gap)  # last 2 frames unanalysed
    update_continuity(store, meta)
    meta.prompts = [{"frame": 2}]
    segs = segments(meta)
    assert [(s["range"], s["reason"], s["status"]) for s in segs] == [
        ([0, 4], "start", "anchor"), ([5, 7], "jump", "suspect"), ([8 + gap, 11 + gap], "reacquire", "suspect")]

    meta.reviewed = [[5, 7]]
    assert [s["status"] for s in segments(meta)] == ["anchor", "reviewed", "suspect"]
    meta.reviewed = [[5, 6]]  # partly reviewed is not reviewed
    assert segments(meta)[1]["status"] == "suspect"


def test_short_dropout_of_the_same_mask_stays_one_segment(tmp_path):
    from mantyblur_engine.masks import segments, update_continuity

    store = MaskStore(tmp_path)
    masks = {t: _box(5, 5) for t in range(0, 4)}
    masks.update({t: None for t in range(4, 7)})
    masks.update({t: _box(6, 5) for t in range(7, 10)})
    meta = _meta_with(store, masks)
    update_continuity(store, meta)
    meta.prompts = [{"frame": 1}]
    assert [(s["range"], s["status"]) for s in segments(meta)] == [([0, 9], "anchor")]


def test_segments_without_continuity_split_only_at_gaps(tmp_path):
    from mantyblur_engine.masks import segments

    store = MaskStore(tmp_path)
    masks = {t: _box(2, 2) if t < 3 else _box(30, 10) for t in range(6)}
    masks[3] = None
    meta = _meta_with(store, masks)
    assert meta.continuity == 0
    assert [(s["range"], s["reason"]) for s in segments(meta)] == [([0, 2], "start"), ([4, 5], "reacquire")]


def test_meta_roundtrip_keeps_review_state_and_reads_old_files(tmp_path):
    import json

    from mantyblur_engine.masks import merge_ranges, subtract_range

    store = MaskStore(tmp_path)
    meta = TrackMeta(1, 4, 4, 3, prompts=[{"frame": 1, "model": "small"}], reviewed=[[0, 2]], continuity=1)
    meta.frames[1] = FrameResult(True, 4, 3.0, (0, 0, 2, 2), 0.5)
    store.save_meta(meta)
    back = store.load_meta(1)
    assert back.prompts == meta.prompts and back.reviewed == [[0, 2]] and back.continuity == 1
    assert back.frames[1].iou_prev == 0.5
    old = json.loads((tmp_path / "obj_1" / "meta.json").read_text())
    for k in ("prompts", "reviewed", "continuity"):
        del old[k]
    del old["frames"]["1"]["iou_prev"]
    (tmp_path / "obj_1" / "meta.json").write_text(json.dumps(old))
    back = store.load_meta(1)
    assert back.prompts == [] and back.continuity == 0 and back.frames[1].iou_prev is None
    assert merge_ranges([[5, 7], [0, 2], [3, 4], [9, 9]]) == [[0, 7], [9, 9]]
    assert subtract_range([[0, 10], [20, 30]], 5, 22) == [[0, 4], [23, 30]]


def test_track_records_prompt_and_forgets_overwritten_review_state(tmp_path, monkeypatch):
    from mantyblur_engine.tracking import ChunkStat, Prompt

    store = MaskStore(tmp_path)
    tr = ChunkedTracker(_FakePredictor(), tmp_path, store, (8, 8), 100, chunk_size=40, overlap=4)

    def fake_chunk(a, b, reverse, prompts, carry, refs, anchor, metas, written, stats):
        for t in range(a, b + 1):
            for oid in metas:
                if t not in written[oid]:
                    m = np.zeros((8, 8), bool); m[2:4, 2:4] = True
                    store.put(oid, t, m)
                    metas[oid].frames[t] = FrameResult(True, 4, 8.0, (2, 2, 4, 4))
                    written[oid].add(t)
        return ChunkStat("reverse" if reverse else "forward", a, b, b - a + 1, 0.0, 0.0)

    monkeypatch.setattr(tr, "_run_chunk", fake_chunk)
    tr.track([Prompt(1, 50, box=(1, 1, 5, 5))], note={"model": "small"})
    meta = store.load_meta(1)
    assert meta.continuity >= 1 and meta.frames[51].iou_prev == 1.0
    assert meta.prompts == [{"frame": 50, "range": [0, 99], "box": [1, 1, 5, 5], "points": [], "labels": [],
                             "model": "small"}]
    meta.reviewed = [[0, 10], [60, 99]]
    store.save_meta(meta)

    # a correction over [55, 80]: older prompts outside stay, reviews inside are forgotten
    tr.track([Prompt(1, 70, points=[(3, 3)], labels=[1])], 55, 80, note={"model": "tiny"})
    meta = store.load_meta(1)
    assert [p["frame"] for p in meta.prompts] == [50, 70] and meta.prompts[1]["range"] == [55, 80]
    assert meta.reviewed == [[0, 10], [81, 99]]
    tr.track([Prompt(1, 52, box=(1, 1, 5, 5))], 40, 60)
    assert [p["frame"] for p in store.load_meta(1).prompts] == [70, 52]


def test_back_to_back_suspect_segments_merge_into_one_review(tmp_path):
    from mantyblur_engine.masks import segments, update_continuity

    store = MaskStore(tmp_path)
    masks = {t: _box(2, 2) for t in range(0, 3)}
    masks.update({t: _box(2 + 8 * (t % 3), 10) for t in range(3, 8)})  # flicker: jump every frame
    meta = _meta_with(store, masks)
    update_continuity(store, meta)
    meta.prompts = [{"frame": 0}]
    assert [(s["range"], s["status"]) for s in segments(meta)] == [([0, 2], "anchor"), ([3, 7], "suspect")]


def test_failed_correction_does_not_turn_the_old_segment_into_an_anchor(tmp_path, monkeypatch):
    """Review finding C1: the new prompt is trusted only once its frame holds the new result."""
    from mantyblur_engine.masks import segments, update_continuity
    from mantyblur_engine.tracking import Prompt

    store = MaskStore(tmp_path)
    masks = {t: _box(2, 2) if t < 50 else _box(30, 10) for t in range(100)}  # A, then B
    meta = _meta_with(store, masks)
    meta.prompts = [{"frame": 10}]
    update_continuity(store, meta)
    store.save_meta(meta)
    assert [s["status"] for s in segments(store.load_meta(1))] == ["anchor", "suspect"]

    tr = ChunkedTracker(_FakePredictor(), tmp_path, store, (40, 20), 100, chunk_size=40, overlap=4)

    def boom(*a, **k):
        raise MemoryError("MPS out of memory")

    monkeypatch.setattr(tr, "_run_chunk", boom)
    with pytest.raises(MemoryError):
        tr.track([Prompt(1, 70, box=(1, 1, 5, 5))], 50, 99)
    meta = store.load_meta(1)
    assert [p["frame"] for p in meta.prompts] == [10]
    assert [s["status"] for s in segments(meta)] == ["anchor", "suspect"]


def test_long_back_to_back_suspects_stay_apart(tmp_path):
    """Review finding M1: one "ok" must not approve both sides of a jump."""
    from mantyblur_engine.masks import segments, update_continuity

    store = MaskStore(tmp_path)
    masks = {t: _box(2, 2) for t in range(0, 20)}
    masks.update({t: None for t in range(20, 40)})
    masks.update({t: _box(2, 2) for t in range(40, 60)})     # A re-acquired
    masks.update({t: _box(30, 10) for t in range(60, 80)})   # jump to B
    meta = _meta_with(store, masks)
    update_continuity(store, meta)
    meta.prompts = [{"frame": 5}]
    assert [(s["range"], s["reason"]) for s in segments(meta)] == [
        ([0, 19], "start"), ([40, 59], "reacquire"), ([60, 79], "jump")]


def test_short_dropout_reacquire_must_match_closely_to_continue(tmp_path):
    """Review finding M2: someone else stepping into roughly the same place is a new segment."""
    from mantyblur_engine.masks import segments, update_continuity

    store = MaskStore(tmp_path)
    masks = {t: _box(5, 5) for t in range(0, 4)}
    masks.update({t: None for t in range(4, 7)})
    masks.update({t: _box(8, 5) for t in range(7, 10)})  # overlaps, IoU 0.33 < 0.5
    meta = _meta_with(store, masks)
    update_continuity(store, meta)
    meta.prompts = [{"frame": 1}]
    assert [(s["range"], s["status"]) for s in segments(meta)] == [([0, 3], "anchor"), ([7, 9], "suspect")]


def test_partial_continuity_update_on_uncomputed_meta_recomputes_everything(tmp_path):
    """Review finding m1."""
    from mantyblur_engine.masks import segments, update_continuity

    store = MaskStore(tmp_path)
    masks = {t: _box(2, 2) if t < 30 else _box(30, 10) for t in range(45)}
    meta = _meta_with(store, masks)
    update_continuity(store, meta, 0, 5)
    assert meta.frames[30].iou_prev == 0.0
    assert [s["range"] for s in segments(meta)] == [[0, 29], [30, 44]]


# ----------------------------------------------------------------- matte export & work range


def _decode_gray(path, extra=()):
    info = probe(path)
    w, h = (info.width, info.height) if "-noautorotate" in extra else info.display_size
    raw = subprocess.run(["ffmpeg", "-v", "error", *extra, "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def _box_track(tmp_path, n, frames, box=(40, 80, 60, 100), shape=(120, 160)):
    store = MaskStore(tmp_path / "masks")
    meta = TrackMeta(1, shape[1], shape[0], n)
    y0, y1, x0, x1 = box
    for t in range(n):
        m = np.zeros(shape, bool)
        if t in frames:
            m[y0:y1, x0:x1] = True
        store.put(1, t, m)
        meta.frames[t] = FrameResult(bool(m.any()), int(m.sum()), 5.0 if m.any() else -1.0, bbox_of(m))
    store.flush()
    store.save_meta(meta)
    return store


@needs_ffmpeg
@pytest.mark.parametrize("hardware", [False, True])
def test_matte_matches_clip_and_covers_the_render_region(tmp_path, hardware):
    from mantyblur_engine.matte import export_matte

    if hardware and sys.platform != "darwin":
        pytest.skip("VideoToolbox ProRes is macOS only")
    src = tmp_path / "src.mov"
    _make_clip(src, extra=("-timecode", "12:16:49:00"))
    info = probe(src)
    n = info.num_frames
    store = _box_track(tmp_path, n, frames=set(range(n)))
    out = tmp_path / "matte.mov"
    st = export_matte(info, store, {1: EffectSettings(feather_px=6)}, out, n, work_range=(5, 20), hardware=hardware)
    assert st.frames == n and st.covered_frames == 16
    o = probe(out)
    assert o.codec == "prores" and (o.width, o.height) == (info.width, info.height)
    assert o.num_frames == n and o.frame_rate == info.frame_rate and not o.has_audio
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:stream_tags=timecode",
                           "-of", "compact", str(out)], capture_output=True, text=True, check=True).stdout
    assert "timecode=12:16:49:00" in tags
    g = _decode_gray(out)  # full-range gray: limited-range white 940/1023 -> ~255, black -> ~0
    assert g[0].max() < 8 and g[25].max() < 8          # outside the work range: black
    inside = g[10]
    assert inside[100:140, 140:180].min() > 245          # the object (analysis 40..80 x 60..100, x2)
    assert inside[5:20, 5:20].max() < 8                  # far away: untouched
    soft = inside[(inside > 20) & (inside < 235)]
    assert soft.size > 0                                  # feathered edge exists outside the region


@needs_ffmpeg
def test_matte_of_rotated_source_keeps_rotation_and_lands_on_the_object(tmp_path):
    from mantyblur_engine.matte import export_matte

    plain, src = tmp_path / "plain.mov", tmp_path / "rot.mov"
    _make_clip(plain)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(plain),
                    "-c", "copy", str(src)], check=True)
    info = probe(src)
    dw, dh = info.display_size
    # object in the displayed (portrait) frame's top-left quadrant, at analysis = display/2
    store = _box_track(tmp_path, info.num_frames, frames={3}, box=(10, 40, 10, 40), shape=(dh // 2, dw // 2))
    out = tmp_path / "matte.mov"
    export_matte(info, store, {1: EffectSettings(feather_px=0, expand=0, expand_min_px=0)}, out, info.num_frames,
                 hardware=False)
    o = probe(out)
    assert o.rotation == info.rotation
    shown = _decode_gray(out)[3]  # autorotated, like an editor displays it
    assert shown.shape == (dh, dw)
    assert shown[24:76, 24:76].min() > 245 and shown[dh - 40:, dw - 40:].max() < 8


@needs_ffmpeg
def test_render_applies_effects_only_inside_the_work_range(tmp_path):
    src = tmp_path / "src.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "nullsrc=s=320x240:r=30:d=1,geq=lum='random(1)*255':cb=128:cr=128",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(src)], check=True)
    info = probe(src)
    store = _box_track(tmp_path, info.num_frames, frames=set(range(info.num_frames)))
    out = tmp_path / "out.mov"
    render(info, store, {1: EffectSettings(block_px=16)}, out, EncodeSettings(codec="h264", hardware=False),
           work_range=(10, 19))
    a, b = _decode_gray(src), _decode_gray(out)
    diff = np.abs(a.astype(int) - b.astype(int))[:, 90:150, 130:190].mean(axis=(1, 2))
    assert diff[10:20].min() > 30            # mosaic over noise: large change
    assert max(diff[:10].max(), diff[20:].max()) < 15  # outside: only encode noise


@needs_ffmpeg
def test_matte_refuses_vfr_sources_and_copies_no_location(tmp_path):
    from mantyblur_engine.matte import export_matte

    src = tmp_path / "loc.mov"
    _make_clip(src, extra=("-metadata", "location=+37.5665+126.9780/", "-timecode", "01:00:00:00"))
    info = probe(src)
    store = _box_track(tmp_path, info.num_frames, frames={3})
    out = tmp_path / "m.mov"
    export_matte(info, store, {1: EffectSettings()}, out, info.num_frames, hardware=False)
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(out)],
                          capture_output=True, text=True, check=True).stdout
    assert "37.5665" not in tags and "01:00:00:00" in tags  # timecode only, never GPS
    from mantyblur_engine.matte import matte_cmd
    from mantyblur_engine.media import timed_metadata_args
    gopro = dataclasses.replace(info, data_streams=((2, "tmcd"), (3, "gpmd")))
    assert timed_metadata_args(gopro, out, 1) == ["-map", "1:2", "-map", "1:3", "-c:d", "copy", "-copy_unknown"]
    cmd = matte_cmd(gopro, out, hardware=False)
    assert "1:2" in cmd and "1:3" not in cmd  # the matte never carries GoPro telemetry (GPS)

    with pytest.raises(FrameCountMismatch):  # analysis count must match the source
        export_matte(info, store, {1: EffectSettings()}, tmp_path / "m2.mov", info.num_frames - 1, hardware=False)
    assert not (tmp_path / "m2.mov").exists()

    vfr = tmp_path / "vfr.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=2",
                    "-vf", "select='not(eq(n\\,5)+eq(n\\,9))'", "-fps_mode", "vfr", "-c:v", "libx264", str(vfr)],
                   check=True)
    vi = probe(vfr)
    assert vi.is_vfr
    with pytest.raises(ValueError, match="variable frame rate"):
        export_matte(vi, store, {1: EffectSettings()}, tmp_path / "m3.mov", vi.num_frames, hardware=False)
