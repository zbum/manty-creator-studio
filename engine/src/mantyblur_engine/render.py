"""Offline render: source video + tracked masks -> effected video with original audio."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .effects import EffectSettings, apply_effect_yuv
from .masks import MaskStore, TrackMeta
from .media import (EncodeSettings, VideoInfo, YuvEncoder, decode_yuv, display_mask_to_coded,
                    source_video_bitrate)


class RenderCancelled(Exception):
    pass


class FrameCountMismatch(RuntimeError):
    """Decoded frame count differs from the analysed one: masks would land on wrong frames."""


class ObjectTimeline:
    """Per-object resolved mask/bbox per frame, with temporal union, gap fill and bbox smoothing."""

    def __init__(self, store: MaskStore, meta: TrackMeta, settings: EffectSettings):
        self.store, self.meta, self.s = store, meta, settings
        self.shape = (meta.height, meta.width)
        self.mask_meta_mismatch = 0  # frames covered by their box because the mask was missing
        n = meta.num_frames
        present = np.zeros(n, bool)
        boxes = np.full((n, 4), np.nan)
        for t, r in meta.frames.items():
            if r.present and r.bbox is not None:
                present[t] = True
                boxes[t] = r.bbox
        # Gap fill: a short lost run between two present frames is covered by its neighbours.
        self.source = np.full(n, -1, int)  # frame whose mask(s) to use; -1 = none
        self.source[present] = np.nonzero(present)[0]
        self.fill_pair: dict[int, tuple[int, int]] = {}
        idx = np.nonzero(present)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= settings.max_gap_fill + 1:
                for t in range(a + 1, b):
                    self.fill_pair[t] = (a, b)
                    boxes[t] = boxes[a] + (boxes[b] - boxes[a]) * (t - a) / (b - a)
        self.active = present.copy()
        for t in self.fill_pair:
            self.active[t] = True
        # Centred moving average of the bbox (only over active frames).
        k = max(1, settings.bbox_smooth)
        self.smooth = boxes.copy()
        if k > 1:
            half = k // 2
            for t in np.nonzero(self.active)[0]:
                lo, hi = max(0, t - half), min(n, t + half + 1)
                w = boxes[lo:hi]
                w = w[~np.isnan(w[:, 0])]
                avg = w.mean(axis=0)
                # never shrink below the raw box (privacy): union of raw and smoothed
                raw = boxes[t]
                self.smooth[t] = [min(avg[0], raw[0]), min(avg[1], raw[1]), max(avg[2], raw[2]), max(avg[3], raw[3])]

    def _mask(self, t: int) -> np.ndarray | None:
        return self.store.get(self.meta.obj_id, t, self.shape)

    def at(self, t: int) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
        if not self.active[t]:
            return None
        frames = list(self.fill_pair.get(t, ()))
        k = self.s.temporal_window
        frames += [u for u in range(t - k, t + k + 1) if 0 <= u < len(self.active) and self.meta.frames.get(u) and self.meta.frames[u].present]
        m = np.zeros(self.shape, bool)
        own_empty = True
        for u in set(frames):
            mu = self._mask(u)
            if mu is not None:
                m |= mu
                if u == t and mu.any():
                    own_empty = False
        r = self.meta.frames.get(t)
        if r is not None and r.present and own_empty:
            # Meta says "found here" but the stored mask is missing/empty (e.g. the engine died
            # between flushing masks and saving meta). Never skip the effect: cover the recorded box.
            self.mask_meta_mismatch += 1
            x0, y0, x1, y1 = self.smooth[t]
            m = m.copy()
            m[int(np.floor(y0)) : int(np.ceil(y1)), int(np.floor(x0)) : int(np.ceil(x1))] = True
        if t in self.fill_pair:
            # The object moved during the gap: also cover its interpolated box so the effect
            # follows it instead of sitting on the two endpoint positions only.
            x0, y0, x1, y1 = self.smooth[t]
            m = m.copy()
            m[int(np.floor(y0)) : int(np.ceil(y1)), int(np.floor(x0)) : int(np.ceil(x1))] = True
        if not m.any():
            return None
        return m, tuple(self.smooth[t])


@dataclass
class RenderStats:
    frames: int = 0
    seconds: float = 0.0
    effect_s: float = 0.0
    out_path: Path | None = None
    encoder_cmd: list[str] = field(default_factory=list)
    # per object: frames analysed as "not present" / never analysed -> rendered without effect
    lost_ranges: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    # per object: frames marked found whose mask was missing -> covered by the recorded box
    box_fallback_frames: dict[int, int] = field(default_factory=dict)
    unanalysed_ranges: dict[int, list[tuple[int, int]]] = field(default_factory=dict)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def render(
    info: VideoInfo,
    store: MaskStore,
    settings: dict[int, EffectSettings],
    out_path: Path,
    encode: EncodeSettings,
    progress: Callable[[int, int], bool] | None = None,
    work_range: tuple[int, int] | None = None,
) -> RenderStats:
    """Render ``info`` with effects. Any failure (including a frame-count mismatch between the
    analysis and the decode, or cancellation) deletes the partial output file, so a file that
    exists is always a complete render.

    ``work_range`` [lo, hi]: effects only on those frames (the part the user edits with); the
    output is still the full clip, frame- and timecode-aligned with the source, so an editor can
    swap it in for the original."""
    lo, hi = work_range if work_range is not None else (0, 1 << 62)
    metas = {oid: store.load_meta(oid) for oid in settings}
    counts = {m.num_frames for m in metas.values()}
    if len(counts) > 1:
        raise FrameCountMismatch(f"objects were analysed with different frame counts: {counts}")
    expected = counts.pop() if counts else None
    timelines = {oid: ObjectTimeline(store, metas[oid], s) for oid, s in settings.items()}
    enc = YuvEncoder(info, out_path, encode, source_video_bitrate(info.path))
    st = RenderStats(out_path=out_path, encoder_cmd=enc.cmd)
    st.lost_ranges = {oid: m.lost_ranges() for oid, m in metas.items()}
    st.unanalysed_ranges = {oid: m.unanalysed_ranges() for oid, m in metas.items()}
    t0 = time.perf_counter()
    ok = False
    try:
        for t, fr in enumerate(decode_yuv(info)):
            if expected is not None and t >= expected:
                raise FrameCountMismatch(f"decoded more frames than the {expected} analysed")
            te = time.perf_counter()
            for oid, tl in (timelines.items() if lo <= t <= hi else ()):
                res = tl.at(t)
                if res is None:
                    continue
                m, bbox = res
                if info.rotation:
                    m = display_mask_to_coded(m, info.rotation)
                    bbox = _bbox_to_coded(bbox, m.shape, info.rotation)
                s = settings[oid]
                apply_effect_yuv(fr.y, fr.u, fr.v, m, s, shape_bbox=bbox if s.region != "mask" else None)
            st.effect_s += time.perf_counter() - te
            enc.write(fr)
            st.frames += 1
            if progress and not progress(st.frames, info.num_frames):
                raise RenderCancelled()
        st.box_fallback_frames = {oid: tl.mask_meta_mismatch for oid, tl in timelines.items() if tl.mask_meta_mismatch}
        if expected is not None and st.frames != expected:
            raise FrameCountMismatch(f"decoded {st.frames} frames, analysed {expected}")
        ok = True
    finally:
        try:
            enc.close()
        finally:
            if not ok:
                out_path.unlink(missing_ok=True)
    st.seconds = time.perf_counter() - t0
    return st


def _bbox_to_coded(bbox, coded_shape: tuple[int, int], rotation: int):
    """Rotate an (x0, y0, x1, y1) display-space box into coded orientation (via its mask)."""
    if not bbox or np.isnan(bbox[0]):
        return bbox
    h, w = coded_shape
    dh, dw = (w, h) if rotation % 180 else (h, w)
    box = np.zeros((dh, dw), np.uint8)
    x0, y0, x1, y1 = (int(round(v)) for v in bbox)
    cv2.rectangle(box, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), 1, -1)
    ys, xs = np.nonzero(display_mask_to_coded(box.astype(bool), rotation))
    if len(xs) == 0:
        return bbox
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
