"""Mosaic / blur effects applied to planar YUV 4:2:0 frames inside an object's region.

Privacy rules baked in:
* The alpha is exactly 1.0 over the (expanded) object region; feathering only adds a soft ramp
  *outside* it, so a soft edge can never reveal pixels that the hard region would have covered.
* Expansion has both a relative (fraction of object size) and an absolute pixel floor.
* Mosaic blocks are aligned to the frame grid, not the moving region, so blocks don't "crawl".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EffectSettings:
    effect: str = "mosaic"  # "mosaic" | "blur"
    region: str = "mask"  # "mask" | "ellipse" | "rect"
    block_px: int = 48  # mosaic block size in source pixels (luma)
    blur_sigma_px: float = 40.0  # gaussian sigma in source pixels
    expand: float = 0.12  # region growth, fraction of max(object w, h)
    expand_min_px: int = 16  # absolute floor for growth (source pixels)
    feather_px: int = 12  # soft ramp width *outside* the expanded region
    temporal_window: int = 1  # mask union over [t-k, t+k] (stabilises + hides 1-frame misses)
    bbox_smooth: int = 5  # centred moving-average window for ellipse/rect geometry (frames)
    max_gap_fill: int = 6  # hold the effect through lost gaps up to this many frames


def _even(x: int) -> int:
    return max(2, x + (x & 1))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """``mask`` with every enclosed background region filled.

    Holes that open onto the image border (a face cut off by the frame edge, with the glasses
    lens touching it) count as enclosed too: along each border, the stretch between the first
    and last mask pixel is closed before filling. That can over-cover between two separate
    parts touching the same edge, which is the safe direction."""
    h, w = mask.shape
    m = np.zeros((h + 2, w + 2), np.uint8)
    m[1:-1, 1:-1] = mask
    for line, border in ((m[1, 1:-1], m[0, 1:-1]), (m[-2, 1:-1], m[-1, 1:-1]),
                         (m[1:-1, 1], m[1:-1, 0]), (m[1:-1, -2], m[1:-1, -1])):
        idx = np.flatnonzero(line)
        if len(idx):
            border[idx[0] : idx[-1] + 1] = 1
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, contours, -1, 1, thickness=cv2.FILLED)
    return m[1:-1, 1:-1].astype(bool) | mask


def region_alpha(
    mask_roi: np.ndarray, expand_px: float, feather_px: float
) -> np.ndarray:
    """float32 alpha in [0, 1]: 1 inside ``mask_roi`` (holes filled) grown by ``expand_px``,
    linear ramp of ``feather_px`` beyond that, 0 elsewhere.

    Holes are filled because SAM often leaves glasses lenses or a hand in front of the face out
    of a face mask; an exposed eye region is a privacy failure, extra coverage is not."""
    if not mask_roi.any():
        return np.zeros(mask_roi.shape, np.float32)
    mask_roi = fill_holes(mask_roi)
    # distance (px) from each pixel to the nearest mask pixel; 0 inside the mask
    dist = cv2.distanceTransform((~mask_roi).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if feather_px <= 0:
        return (dist <= expand_px).astype(np.float32)
    return np.clip((expand_px + feather_px - dist) / feather_px, 0.0, 1.0).astype(np.float32)


def shape_mask(shape: tuple[int, int], bbox: tuple[float, float, float, float], kind: str) -> np.ndarray:
    """Filled ellipse/rect (bool) for ``bbox`` = (x0, y0, x1, y1) in ``shape`` coordinates."""
    out = np.zeros(shape, np.uint8)
    x0, y0, x1, y1 = bbox
    if kind == "rect":
        cv2.rectangle(out, (int(np.floor(x0)), int(np.floor(y0))), (int(np.ceil(x1)) - 1, int(np.ceil(y1)) - 1), 1, -1)
    else:
        c = (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2)))
        # Ellipse circumscribing the box (axes * sqrt(2)) so the box corners stay covered.
        ax = (int(np.ceil((x1 - x0) / 2 * 1.4143)), int(np.ceil((y1 - y0) / 2 * 1.4143)))
        cv2.ellipse(out, c, ax, 0, 0, 360, 1, -1)
    return out.astype(bool)


def mosaic_plane(roi: np.ndarray, block: int) -> np.ndarray:
    """Block-average mosaic. ``roi`` must already be aligned to the block grid."""
    h, w = roi.shape
    bh, bw = max(1, -(-h // block)), max(1, -(-w // block))
    small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (bw * block, bh * block), interpolation=cv2.INTER_NEAREST)
    return big[:h, :w]


def blur_plane(roi: np.ndarray, sigma: float) -> np.ndarray:
    """Large-sigma gaussian done at reduced resolution (same look, far cheaper at 4K)."""
    f = max(1, int(sigma // 8))
    h, w = roi.shape
    if f > 1:
        small = cv2.resize(roi, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(roi, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _blend_inplace(plane: np.ndarray, y0: int, x0: int, effected: np.ndarray, alpha: np.ndarray) -> None:
    h, w = alpha.shape
    src = plane[y0 : y0 + h, x0 : x0 + w]
    out = src.astype(np.float32) * (1.0 - alpha) + effected.astype(np.float32) * alpha
    plane[y0 : y0 + h, x0 : x0 + w] = np.clip(np.rint(out), 0, np.iinfo(plane.dtype).max).astype(plane.dtype)


def region_alpha_full(
    H: int,
    W: int,
    analysis_mask: np.ndarray,
    settings: EffectSettings,
    shape_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[int, int, np.ndarray] | None:
    """The effect region of one object on a ``W`` x ``H`` frame: ``(y0, x0, alpha)`` where
    ``alpha`` covers a block-aligned ROI starting at (y0, x0), or None if nothing is covered.

    Shared by the renderer and the matte export, so a matte covers exactly what a render would.
    """
    ah, aw = analysis_mask.shape
    sx, sy = W / aw, H / ah
    ys, xs = np.nonzero(analysis_mask)
    if len(xs) == 0:
        return None
    bx0, by0, bx1, by1 = (shape_bbox if shape_bbox is not None
                          else (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    obj_px = max((bx1 - bx0) * sx, (by1 - by0) * sy)
    expand_px = max(settings.expand * obj_px, settings.expand_min_px)
    margin = expand_px + settings.feather_px + 2

    block = _even(settings.block_px)
    # ROI in luma pixels, snapped to the mosaic grid (multiples of block, hence even for chroma).
    if shape_bbox is not None:
        fx0, fy0, fx1, fy1 = bx0 * sx, by0 * sy, bx1 * sx, by1 * sy
        # ellipse circumscribes the box: extend margin by the ellipse overhang
        if settings.region == "ellipse":
            ox, oy = (fx1 - fx0) * 0.21, (fy1 - fy0) * 0.21
            fx0, fx1, fy0, fy1 = fx0 - ox, fx1 + ox, fy0 - oy, fy1 + oy
    else:
        fx0, fy0, fx1, fy1 = bx0 * sx, by0 * sy, bx1 * sx, by1 * sy
    rx0 = max(0, int((fx0 - margin) // block) * block)
    ry0 = max(0, int((fy0 - margin) // block) * block)
    rx1 = min(W, int(-(-(fx1 + margin) // block)) * block)
    ry1 = min(H, int(-(-(fy1 + margin) // block)) * block)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw <= 0 or rh <= 0:
        return None

    # Object region at full res inside the ROI.
    if settings.region == "mask":
        # Map ROI pixel centres to analysis pixel-index coordinates (half-pixel corrected) and
        # upsample bilinearly; any non-zero weight counts as covered (errs toward more coverage).
        M = np.float32([[1 / sx, 0, (rx0 + 0.5) / sx - 0.5], [0, 1 / sy, (ry0 + 0.5) / sy - 0.5]])
        hard = cv2.warpAffine(analysis_mask.astype(np.float32), M, (rw, rh),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
    else:
        bb = (bx0 * sx - rx0, by0 * sy - ry0, bx1 * sx - rx0, by1 * sy - ry0)
        hard = shape_mask((rh, rw), bb, settings.region)

    alpha = region_alpha(hard, expand_px, settings.feather_px)
    if not alpha.any():
        return None
    return ry0, rx0, alpha


def apply_effect_yuv(
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    analysis_mask: np.ndarray,
    settings: EffectSettings,
    shape_bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Apply the effect in place to full-resolution planes.

    ``analysis_mask`` is the object's boolean mask at analysis resolution; ``shape_bbox`` (analysis
    coords, optional) overrides the geometry for ellipse/rect regions (used for smoothing).
    """
    region = region_alpha_full(*y.shape, analysis_mask, settings, shape_bbox)
    if region is None:
        return
    ry0, rx0, alpha = region
    rh, rw = alpha.shape
    ry1, rx1 = ry0 + rh, rx0 + rw
    block = _even(settings.block_px)

    def effect(plane_roi: np.ndarray, scale: int) -> np.ndarray:
        if settings.effect == "mosaic":
            return mosaic_plane(plane_roi, max(1, block // scale))
        return blur_plane(plane_roi, settings.blur_sigma_px / scale)

    _blend_inplace(y, ry0, rx0, effect(y[ry0:ry1, rx0:rx1], 1), alpha)
    # ROI origin and size are even (block-aligned, frame size even), so chroma maps 2x2 -> 1.
    cy0, cx0, ch, cw = ry0 // 2, rx0 // 2, rh // 2, rw // 2
    # Chroma alpha = max over its 2x2 luma group: a chroma sample touching any covered luma
    # pixel is covered at least as strongly.
    alpha_c = alpha[: 2 * ch, : 2 * cw].reshape(ch, 2, cw, 2).max(axis=(1, 3))
    for plane in (u, v):
        _blend_inplace(plane, cy0, cx0, effect(plane[cy0 : cy0 + ch, cx0 : cx0 + cw], 2), alpha_c)
