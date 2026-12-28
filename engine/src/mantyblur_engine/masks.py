"""On-disk per-object mask track storage (analysis resolution, bit-packed, chunked)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FrameResult:
    present: bool  # object judged visible (mask non-empty and object score > 0)
    area: int  # mask pixel count at analysis resolution
    score: float  # SAM2 object_score_logits (>0: object present)
    bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 (inclusive-exclusive) at analysis res
    # IoU of this frame's mask with the last present frame at most ``CONT_MAX_GAP`` frames back
    # (None: no such frame, or not computed). A low value marks a jump to another object/part.
    iou_prev: float | None = None


@dataclass
class TrackMeta:
    obj_id: int
    width: int  # analysis width
    height: int
    num_frames: int
    frames: dict[int, FrameResult] = field(default_factory=dict)
    # Every prompt the user tracked from (analysis px), newest last; a prompt whose frame a later
    # track overwrote is dropped. Their frames are the user-verified anchors of the track.
    prompts: list[dict] = field(default_factory=list)
    # [a, b] ranges the user reviewed and confirmed as the right person.
    reviewed: list[list[int]] = field(default_factory=list)
    # Version of the ``iou_prev`` computation (0: never computed, e.g. tracked before it existed).
    continuity: int = 0

    def to_json(self) -> dict:
        return {
            "obj_id": self.obj_id,
            "width": self.width,
            "height": self.height,
            "num_frames": self.num_frames,
            "prompts": self.prompts,
            "reviewed": self.reviewed,
            "continuity": self.continuity,
            "frames": {str(k): asdict(v) for k, v in sorted(self.frames.items())},
        }

    @classmethod
    def from_json(cls, d: dict) -> "TrackMeta":
        frames = {
            int(k): FrameResult(v["present"], v["area"], v["score"], tuple(v["bbox"]) if v["bbox"] else None,
                                v.get("iou_prev"))
            for k, v in d["frames"].items()
        }
        return cls(d["obj_id"], d["width"], d["height"], d["num_frames"], frames,
                   list(d.get("prompts") or []), [list(r) for r in d.get("reviewed") or []],
                   int(d.get("continuity", 0)))

    def _ranges(self, pred) -> list[tuple[int, int]]:
        out, start = [], None
        for t in range(self.num_frames):
            hit = pred(self.frames.get(t))
            if hit and start is None:
                start = t
            elif not hit and start is not None:
                out.append((start, t - 1))
                start = None
        if start is not None:
            out.append((start, self.num_frames - 1))
        return out

    def present_ranges(self) -> list[tuple[int, int]]:
        """Contiguous [a, b] ranges where the object was found (and gets the effect)."""
        return self._ranges(lambda r: r is not None and r.present)

    def lost_ranges(self) -> list[tuple[int, int]]:
        """Contiguous [a, b] ranges that were analysed and the object was not found."""
        return self._ranges(lambda r: r is not None and not r.present)

    def unanalysed_ranges(self) -> list[tuple[int, int]]:
        """Contiguous [a, b] ranges outside every tracked range so far."""
        return self._ranges(lambda r: r is None)


def bbox_of(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class MaskStore:
    """Stores boolean masks per (object, frame) under ``root/obj_<id>/``.

    Masks are bit-packed into one ``.npz`` per block of ``block`` frames so a long video never has
    to be resident in memory and random access during preview stays cheap.
    """

    def __init__(self, root: Path, block: int = 256):
        self.root = Path(root)
        self.block = block
        self._cache: dict[tuple[int, int], dict[int, np.ndarray]] = {}
        self._dirty: set[tuple[int, int]] = set()

    def _obj_dir(self, obj_id: int) -> Path:
        return self.root / f"obj_{obj_id}"

    def _block_path(self, obj_id: int, b: int) -> Path:
        return self._obj_dir(obj_id) / f"block_{b:05d}.npz"

    def _load_block(self, obj_id: int, b: int) -> dict[int, np.ndarray]:
        key = (obj_id, b)
        if key not in self._cache:
            p = self._block_path(obj_id, b)
            blk: dict[int, np.ndarray] = {}
            if p.exists():
                with np.load(p) as z:
                    blk = {int(k[1:]): z[k] for k in z.files}
            self._cache[key] = blk
        return self._cache[key]

    def put(self, obj_id: int, frame: int, mask: np.ndarray) -> None:
        b = frame // self.block
        self._load_block(obj_id, b)[frame] = np.packbits(mask.astype(bool), axis=None)
        self._dirty.add((obj_id, b))

    def get_packed(self, obj_id: int, frame: int) -> np.ndarray | None:
        return self._load_block(obj_id, frame // self.block).get(frame)

    def drop_cache(self, obj_id: int, below_block: int) -> None:
        """Forget clean cached blocks of ``obj_id`` before ``below_block`` (bounded sequential scans)."""
        for key in [k for k in self._cache if k[0] == obj_id and k[1] < below_block and k not in self._dirty]:
            del self._cache[key]

    def get(self, obj_id: int, frame: int, shape: tuple[int, int]) -> np.ndarray | None:
        packed = self._load_block(obj_id, frame // self.block).get(frame)
        if packed is None:
            return None
        return np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)

    def flush(self) -> None:
        for obj_id, b in sorted(self._dirty):
            self._obj_dir(obj_id).mkdir(parents=True, exist_ok=True)
            blk = self._cache[(obj_id, b)]
            path = self._block_path(obj_id, b)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                np.savez_compressed(f, **{f"f{k}": v for k, v in blk.items()})
            os.replace(tmp, path)  # readers (and a crash) never see a half-written block
        self._dirty.clear()
        self._cache.clear()

    def save_meta(self, meta: TrackMeta) -> None:
        self._obj_dir(meta.obj_id).mkdir(parents=True, exist_ok=True)
        path = self._obj_dir(meta.obj_id) / "meta.json"
        tmp = path.with_name("meta.json.tmp")
        tmp.write_text(json.dumps(meta.to_json(), indent=1))
        os.replace(tmp, path)

    def load_meta(self, obj_id: int) -> TrackMeta:
        return TrackMeta.from_json(json.loads((self._obj_dir(obj_id) / "meta.json").read_text()))

    def object_ids(self) -> list[int]:
        return sorted(int(p.name[4:]) for p in self.root.glob("obj_*") if (p / "meta.json").exists())

    def object_dirs(self) -> list[int]:
        """Every object with anything on disk, including ones whose first track never finished."""
        return sorted(int(p.name[4:]) for p in self.root.glob("obj_*") if p.is_dir() and p.name[4:].isdigit())


# ---------------------------------------------------------------------------- identity review
#
# SAM2 cannot tell when it has latched onto a *different* person: after the target leaves the
# frame it re-acquires whoever is nearby with high confidence, and a track can slide from a head to
# a coat (measured in docs/phase1-report.md §6.5). Nothing in the model output reliably detects
# that, but the switches happen where the mask track breaks: the object is re-acquired after being
# lost, or the mask jumps (low IoU with the previous frame). The track is therefore split into
# segments at those breaks; only segments that contain a user prompt frame (or that the user
# reviewed) are trusted, every other segment is "suspect" and must be reviewed before rendering.

CONT_VERSION = 1
CONT_MAX_GAP = 15  # a re-acquire after at most this many lost frames is compared with the mask before
JUMP_IOU = 0.2     # consecutive-mask IoU below this splits the track (wrong person/part measured < 0.2)
GAP_MERGE_IOU = 0.5  # a re-acquire after a short dropout continues the segment only if this similar
FLICKER_FRAMES = 10  # back-to-back suspect segments merge only if one of them is at most this long


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.bitwise_count(np.bitwise_and(a, b)).sum())
    union = int(np.bitwise_count(np.bitwise_or(a, b)).sum())
    return inter / union if union else 0.0


def update_continuity(store: MaskStore, meta: TrackMeta, lo: int = 0, hi: int | None = None) -> None:
    """(Re)compute ``iou_prev`` for frames affected by a change of frames [lo, hi].

    A meta whose continuity was never (fully) computed is recomputed whole: a window would leave
    the rest uncomputed while the version flag claims otherwise.
    """
    n = meta.num_frames
    if meta.continuity < CONT_VERSION:
        lo, hi = 0, None
    hi = n - 1 if hi is None else hi
    end = min(n - 1, hi + CONT_MAX_GAP + 1)
    oid = meta.obj_id
    for t in range(max(lo, 0), end + 1):
        r = meta.frames.get(t)
        if r is None:
            continue
        r.iou_prev = None
        if not r.present:
            continue
        p = t - 1
        while p >= 0 and t - p - 1 <= CONT_MAX_GAP:
            q = meta.frames.get(p)
            if q is None:
                break  # unanalysed: no continuity across it
            if q.present:
                cur, prev = store.get_packed(oid, t), store.get_packed(oid, p)
                if cur is not None and prev is not None and cur.shape == prev.shape:
                    r.iou_prev = round(_iou(cur, prev), 4)
                else:
                    r.iou_prev = 0.0  # meta says present but the mask is missing: not continuous
                break
            p -= 1
        store.drop_cache(oid, (t - CONT_MAX_GAP - 1) // store.block)
    meta.continuity = CONT_VERSION


def _covered(ranges: list[list[int]], a: int, b: int) -> bool:
    need = a
    for x, y in sorted(ranges):
        if x > need:
            return False
        need = max(need, y + 1)
        if need > b:
            return True
    return need > b


def merge_ranges(ranges: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def subtract_range(ranges: list[list[int]], lo: int, hi: int) -> list[list[int]]:
    out = []
    for a, b in ranges:
        if b < lo or a > hi:
            out.append([a, b])
            continue
        if a < lo:
            out.append([a, lo - 1])
        if b > hi:
            out.append([hi + 1, b])
    return out


def segments(meta: TrackMeta) -> list[dict]:
    """Present frames split at identity-break candidates, each with a review status.

    ``reason`` says why a segment starts: ``start`` (first frame tracked / after an unanalysed
    stretch), ``reacquire`` (found again after being lost) or ``jump`` (mask moved to a different
    place/shape). ``status`` is ``anchor`` (contains a prompt frame), ``reviewed`` (user confirmed)
    or ``suspect``.
    """
    anchors = sorted({int(p["frame"]) for p in meta.prompts})
    segs: list[dict] = []
    cur: dict | None = None
    computed = meta.continuity >= CONT_VERSION
    for t in range(meta.num_frames):
        r = meta.frames.get(t)
        if r is None or not r.present:
            cur = None
            continue
        reason = None
        if cur is None:
            prev = meta.frames.get(t - 1) if t > 0 else None
            if computed and r.iou_prev is not None and r.iou_prev >= GAP_MERGE_IOU:
                reason = None  # short dropout of the same mask: one segment across the gap
                cur = segs[-1] if segs else None
                if cur is None:
                    reason = "start"
            else:
                reason = "start" if prev is None else "reacquire"
        elif computed and r.iou_prev is not None and r.iou_prev < JUMP_IOU:
            reason = "jump"
        if reason is not None:
            cur = {"range": [t, t], "reason": reason}
            segs.append(cur)
        else:
            cur["range"][1] = t
    for s in segs:
        a, b = s["range"]
        if any(a <= f <= b for f in anchors):
            s["status"] = "anchor"
        elif _covered(meta.reviewed, a, b):
            s["status"] = "reviewed"
        else:
            s["status"] = "suspect"
    # A flickering mask splits a stretch into many 1-frame segments; those are merged into their
    # suspect neighbour. Two long back-to-back segments stay apart: the break between them is a
    # possible identity switch, and one "this is the right person" must not approve both sides.
    def short(seg):
        return seg["range"][1] - seg["range"][0] + 1 <= FLICKER_FRAMES

    merged: list[dict] = []
    for s in segs:
        prev = merged[-1] if merged else None
        if (prev is not None and prev["status"] == s["status"] == "suspect"
                and s["range"][0] == prev["range"][1] + 1 and (short(prev) or short(s))):
            prev["range"][1] = s["range"][1]
        else:
            merged.append(s)
    return merged
