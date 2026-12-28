"""Chunked bidirectional object tracking on top of SAM 2.1's video predictor.

SAM2's ``init_state`` loads *every* frame of its input as a 1024x1024 float32 tensor
(~12 MB/frame), so a whole 4K/60fps clip cannot be handed to it at once. The tracker therefore
works on chunks of ``chunk_size`` analysis frames, walking forward and backward from the prompt
frame, and carries identity across chunk boundaries with two kinds of conditioning frames:

* **Reference frame** — the user's prompt frame and its mask are added to *every* later chunk
  (before the chunk when tracking forward, after it in reverse, so SAM2 sees it as "past").
  SAM2 gives conditioning frames a position-independent memory encoding, so the reference acts
  exactly like the original prompt does inside one long chunk: the object can be re-acquired
  after an occlusion that spans a boundary.
* **Boundary masks** — the previous chunk's masks on its last ``overlap`` frames, but only where
  SAM2 was confident (``object_score_logits >= carry_min_score``). Measured in Phase 1: carrying
  low-confidence fragments during an occlusion locked the track onto a different person.

Precision: on MPS, fp32 single-head attention in SAM2's memory attention is ~7x slower than fp16
(measured, see docs/phase1-report.md), so ``precision="fp16"`` runs the model under
``torch.autocast`` — the same mechanism upstream uses with bfloat16 on CUDA.
"""

from __future__ import annotations

import contextlib
import gc
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from .device import PeakMemory, sync
from .masks import FrameResult, MaskStore, TrackMeta, bbox_of, subtract_range, update_continuity

MODEL_CONFIGS = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
}


def build_predictor(model: str, checkpoint_dir: Path, device: torch.device):
    from sam2.build_sam import build_sam2_video_predictor

    cfg, ckpt = MODEL_CONFIGS[model]
    return build_sam2_video_predictor(cfg, str(checkpoint_dir / ckpt), device=device)


@dataclass
class Prompt:
    """User prompt for one object on one frame, in *analysis-frame* pixel coordinates."""

    obj_id: int
    frame: int
    points: Sequence[tuple[float, float]] = ()
    labels: Sequence[int] = ()  # 1 = positive, 0 = negative
    box: tuple[float, float, float, float] | None = None


@dataclass
class ChunkStat:
    direction: str
    first: int
    last: int
    frames: int
    load_s: float
    track_s: float


@dataclass
class TrackStats:
    chunks: list[ChunkStat] = field(default_factory=list)
    prompt_s: float = 0.0

    @property
    def frames_tracked(self) -> int:
        return sum(c.frames for c in self.chunks)

    @property
    def track_s(self) -> float:
        return sum(c.track_s for c in self.chunks)

    @property
    def load_s(self) -> float:
        return sum(c.load_s for c in self.chunks)


ProgressFn = Callable[[int, int], bool]  # (done, total) -> keep_going


PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


class CancelledError(Exception):
    pass


def first_chunk(anchor: int, lo: int, hi: int, chunk: int, reverse: bool) -> tuple[int, int]:
    return (max(anchor - chunk + 1, lo), anchor) if reverse else (anchor, min(anchor + chunk - 1, hi))


def next_chunk(prev: tuple[int, int], lo: int, hi: int, chunk: int, overlap: int,
               reverse: bool) -> tuple[int, int] | None:
    """Next inclusive range after ``prev`` re-including its last ``overlap`` frames, or None."""
    if not 0 < overlap < chunk:
        raise ValueError("need 0 < overlap < chunk")
    a, b = prev
    if not reverse:
        if b >= hi:
            return None
        start = b - overlap + 1
        return start, min(start + chunk - 1, hi)
    if a <= lo:
        return None
    end = a + overlap - 1
    return max(end - chunk + 1, lo), end


class ChunkedTracker:
    def __init__(
        self,
        predictor,
        frames_dir: Path,
        store: MaskStore,
        analysis_wh: tuple[int, int],
        num_frames: int,
        chunk_size: int = 240,
        overlap: int = 8,
        offload_video_to_cpu: bool = True,
        progress: ProgressFn | None = None,
        memory: PeakMemory | None = None,
        precision: str = "fp16",
        carry_min_score: float = 4.0,
    ):
        self.predictor = predictor
        self.frames_dir = Path(frames_dir)
        self.store = store
        self.w, self.h = analysis_wh
        self.num_frames = num_frames
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.offload_video_to_cpu = offload_video_to_cpu
        self.progress = progress
        self.memory = memory or PeakMemory()
        self.device = predictor.device
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
        self.dtype = PRECISIONS[precision]
        self.carry_min_score = carry_min_score
        self._tick: tuple[int, int, int, int] | None = None  # (done at chunk start, writes then, total, n objects)
        self._new_prompts: dict[int, list[dict]] = {}  # set per track() call, committed by _save
        self._anchor = -1
        self._written: dict[int, set[int]] = {}

    def _autocast(self):
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    # ------------------------------------------------------------------ public

    def track(self, prompts: Sequence[Prompt], lo: int | None = None, hi: int | None = None,
              note: dict | None = None) -> TrackStats:
        """Track the prompted objects forward and backward from the prompt frame within [lo, hi].

        Results overwrite previous results for those objects inside [lo, hi], so this is also the
        "re-analyse a wrong segment" operation. Frames are replaced only as new results arrive:
        on cancel or error, frames not yet reached keep their previous (consistent) results.

        Each object's meta records the prompt (plus ``note``, e.g. the model) as a verified anchor
        and forgets reviews and older prompts inside [lo, hi], whose results this call replaces.
        """
        if not prompts:
            raise ValueError("no prompts")
        anchors = {p.frame for p in prompts}
        if len(anchors) != 1:
            raise ValueError("all prompts of one track() call must be on the same frame")
        anchor = anchors.pop()
        lo = 0 if lo is None else lo
        hi = self.num_frames - 1 if hi is None else hi
        if not lo <= anchor <= hi:
            raise ValueError(f"prompt frame {anchor} outside range [{lo}, {hi}]")

        metas: dict[int, TrackMeta] = {}
        for oid in sorted({p.obj_id for p in prompts}):
            try:
                metas[oid] = self.store.load_meta(oid)
            except FileNotFoundError:
                metas[oid] = TrackMeta(oid, self.w, self.h, self.num_frames)
        # The prompt becomes a trusted anchor only once its own frame holds the new result: if the
        # first chunk fails, the anchor frame still has the old (possibly wrong-person) mask.
        new_prompts: dict[int, list[dict]] = {}
        for oid, meta in metas.items():
            new_prompts[oid] = [q for q in meta.prompts if not lo <= int(q["frame"]) <= hi] + [
                {"frame": pr.frame, "range": [lo, hi], "box": list(pr.box) if pr.box is not None else None,
                 "points": [list(map(float, xy)) for xy in pr.points], "labels": list(map(int, pr.labels)),
                 **(note or {})}
                for pr in prompts if pr.obj_id == oid]
            meta.reviewed = subtract_range(meta.reviewed, lo, hi)  # only ever makes more frames suspect
        written: dict[int, set[int]] = {oid: set() for oid in metas}

        self._new_prompts, self._anchor, self._written = new_prompts, anchor, written
        stats = TrackStats()
        total = (hi - anchor + 1) + (anchor - lo)
        done = 0
        completed = False
        try:
            refs: dict[int, np.ndarray] = {}
            for reverse in (False, True):
                if reverse and anchor == lo:
                    break
                rng: tuple[int, int] | None = first_chunk(anchor, lo, hi, self.chunk_size, reverse)
                carry: dict[int, dict[int, np.ndarray]] | None = None
                while rng is not None:
                    a, b = rng
                    before = sum(len(w) for w in written.values())
                    # per-frame progress/cancel inside the chunk (a chunk takes ~25 s at 4K)
                    self._tick = (done, before, total, max(1, len(metas)))
                    cs = self._run_chunk(a, b, reverse, prompts=prompts if carry is None else None,
                                         carry=carry, refs=refs, anchor=anchor, metas=metas,
                                         written=written, stats=stats)
                    # Bound memory (finished chunks live on disk only) and commit the chunk:
                    # masks first, then meta, so a crash never leaves meta claiming frames that
                    # the masks on disk do not back (render also guards against that).
                    self._save(metas)
                    stats.chunks.append(cs)
                    if not refs:
                        refs = self._reference_masks(metas, anchor)
                    done += (sum(len(w) for w in written.values()) - before) // max(1, len(metas))
                    if self.progress and not self.progress(min(done, total), total):
                        raise CancelledError()
                    rng = next_chunk((a, b), lo, hi, self.chunk_size, self.overlap, reverse)
                    carry = self._collect_carry(metas, a, b, reverse)
                    if not refs and not carry:
                        break  # nothing left to condition on (prompt produced an empty mask)
            completed = True
        finally:
            if completed:
                # Frames in [lo, hi] without a result (e.g. the prompt gave an empty mask, so the
                # object had nothing to condition on) are lost, not "unanalysed": the user asked
                # for this range and must see the gap.
                for oid, meta in metas.items():
                    for t in range(lo, hi + 1):
                        if t not in written[oid]:
                            self.store.put(oid, t, np.zeros((self.h, self.w), bool))
                            meta.frames[t] = FrameResult(False, 0, float("nan"), None)
                            if t % self.store.block == self.store.block - 1:
                                self.store.flush()  # bound memory on long ranges
            for meta in metas.values():
                try:
                    update_continuity(self.store, meta, lo, hi)
                except Exception:  # never lose the tracked frames over it; review falls back
                    meta.continuity = 0  # to splitting at lost gaps only
            self._save(metas)
        return stats

    # ----------------------------------------------------------------- internals

    def _save(self, metas: dict[int, TrackMeta]) -> None:
        if self._new_prompts:
            for oid, meta in metas.items():
                if self._anchor in self._written.get(oid, ()):
                    meta.prompts = self._new_prompts[oid]
        self.store.flush()
        for m in metas.values():
            self.store.save_meta(m)

    def _reference_masks(self, metas, anchor: int) -> dict[int, np.ndarray]:
        """The prompt-frame mask of each object (non-empty only)."""
        refs = {}
        for oid in metas:
            m = self.store.get(oid, anchor, (self.h, self.w))
            if m is not None and m.any():
                refs[oid] = m
        return refs

    def _collect_carry(self, metas, a: int, b: int, reverse: bool) -> dict[int, dict[int, np.ndarray]]:
        """Confident masks on the ``overlap`` frames at the far end of the chunk, per object."""
        frames = range(a, a + self.overlap) if reverse else range(b - self.overlap + 1, b + 1)
        carry: dict[int, dict[int, np.ndarray]] = {}
        for oid, meta in metas.items():
            for t in frames:
                r = meta.frames.get(t)
                if r is not None and r.present and r.score >= self.carry_min_score:
                    m = self.store.get(oid, t, (self.h, self.w))
                    if m is not None:
                        carry.setdefault(oid, {})[t] = m
        return carry

    def _chunk_dir(self, frames: list[int]) -> Path:
        d = Path(tempfile.mkdtemp(prefix=f"mb_chunk_{frames[0]}_"))
        for i, t in enumerate(frames):
            os.symlink(self.frames_dir / f"{t:05d}.jpg", d / f"{i:05d}.jpg")
        return d

    def _run_chunk(self, a, b, reverse, prompts, carry, refs, anchor, metas, written,
                   stats: TrackStats) -> ChunkStat:
        with torch.inference_mode(), self._autocast():
            return self._run_chunk_inner(a, b, reverse, prompts, carry, refs, anchor, metas, written, stats)

    def _run_chunk_inner(self, a, b, reverse, prompts, carry, refs, anchor, metas, written,
                         stats: TrackStats) -> ChunkStat:
        p = self.predictor
        # Local frame list. Later chunks get the reference (prompt) frame as an extra
        # conditioning frame on the "past" side: before the chunk forward, after it in reverse.
        use_ref = prompts is None and bool(refs)
        offset = 1 if (use_ref and not reverse) else 0
        local_of = {t: i + offset for i, t in enumerate(range(a, b + 1))}
        ref_local = (b - a + 1 if reverse else 0) if use_ref else None
        frames = list(range(a, b + 1))
        if use_ref:
            frames = frames + [anchor] if reverse else [anchor] + frames
        d = self._chunk_dir(frames)
        state = None
        try:
            t0 = time.perf_counter()
            state = p.init_state(str(d), offload_video_to_cpu=self.offload_video_to_cpu)
            sync(self.device)
            load_s = time.perf_counter() - t0
            self.memory.sample()

            t1 = time.perf_counter()
            if prompts is not None:
                start_local = local_of[prompts[0].frame]
                for pr in prompts:
                    pts = np.array(pr.points, dtype=np.float32) if pr.points else None
                    lbl = np.array(pr.labels, dtype=np.int32) if pr.points else None
                    box = np.array(pr.box, dtype=np.float32) if pr.box is not None else None
                    p.add_new_points_or_box(state, frame_idx=start_local, obj_id=pr.obj_id,
                                            points=pts, labels=lbl, box=box)
            else:
                for oid in metas:  # fixed registration order (obj_idx) for every chunk
                    if oid in refs:
                        p.add_new_mask(state, frame_idx=ref_local, obj_id=oid, mask=refs[oid])
                    for t, m in (carry or {}).get(oid, {}).items():
                        p.add_new_mask(state, frame_idx=local_of[t], obj_id=oid, mask=m)
                start_local = local_of[b] if reverse else local_of[a]
            sync(self.device)
            stats.prompt_s += time.perf_counter() - t1

            t2 = time.perf_counter()
            n = 0
            global_of = {i: t for t, i in local_of.items()}
            for local_t, obj_ids, logits in p.propagate_in_video(state, start_frame_idx=start_local, reverse=reverse):
                if local_t not in global_of:
                    continue  # the reference frame
                t = global_of[local_t]
                masks = (logits[:, 0] > 0.0).cpu().numpy()
                for k, oid in enumerate(obj_ids):
                    score = self._object_score(state, k, local_t)
                    m = masks[k]
                    area = int(m.sum())
                    present = area > 0 and score > 0
                    # Frames re-included from the previous chunk keep that chunk's result.
                    if t in written[oid]:
                        continue
                    self.store.put(oid, t, m if present else np.zeros_like(m))
                    metas[oid].frames[t] = FrameResult(present, area, score, bbox_of(m) if present else None)
                    written[oid].add(t)
                n += 1
                if n % 30 == 0:
                    self.memory.sample()
                if self.progress and n % 5 == 0 and self._tick is not None:
                    base, before, total, k = self._tick
                    cur = base + (sum(len(w) for w in written.values()) - before) // k
                    if not self.progress(min(cur, total), total):
                        raise CancelledError()
            sync(self.device)
            track_s = time.perf_counter() - t2
            self.memory.sample()
            return ChunkStat("reverse" if reverse else "forward", a, b, n, load_s, track_s)
        finally:
            # Drop the chunk's frame tensor (~12 MB/frame) and features before the next chunk
            # allocates its own, on success and on error/cancel alike.
            if state is not None:
                state.clear()
                state = None
            gc.collect()
            if self.device.type == "mps":
                torch.mps.empty_cache()
            shutil.rmtree(d, ignore_errors=True)

    @staticmethod
    def _object_score(state, obj_idx: int, local_t: int) -> float:
        out = state["output_dict_per_obj"][obj_idx]
        cur = out["cond_frame_outputs"].get(local_t) or out["non_cond_frame_outputs"].get(local_t)
        if cur is None or cur.get("object_score_logits") is None:
            return float("nan")
        return float(cur["object_score_logits"].flatten()[0])


def predict_frame(predictor, frame_path: Path, prompt: Prompt, precision: str = "fp16") -> tuple[np.ndarray, float]:
    """Segment one object on one frame (no propagation): the "is this the right person?" preview.

    Uses the same predictor and prompt semantics as :class:`ChunkedTracker`, so what the user
    confirms here is exactly what tracking will start from. Returns ``(mask, object_score)``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    dtype = PRECISIONS[precision]
    device = predictor.device
    d = Path(tempfile.mkdtemp(prefix="mb_preview_"))
    state = None
    try:
        os.symlink(Path(frame_path).resolve(), d / "00000.jpg")
        cast = contextlib.nullcontext() if dtype is None else torch.autocast(device.type, dtype=dtype)
        with torch.inference_mode(), cast:
            state = predictor.init_state(str(d), offload_video_to_cpu=True)
            pts = np.array(prompt.points, dtype=np.float32) if prompt.points else None
            lbl = np.array(prompt.labels, dtype=np.int32) if prompt.points else None
            box = np.array(prompt.box, dtype=np.float32) if prompt.box is not None else None
            _, _, logits = predictor.add_new_points_or_box(state, frame_idx=0, obj_id=prompt.obj_id,
                                                           points=pts, labels=lbl, box=box)
            mask = (logits[0, 0] > 0.0).cpu().numpy()
            out = state["temp_output_dict_per_obj"][0]["cond_frame_outputs"].get(0)
            score = float("nan")
            if out is not None and out.get("object_score_logits") is not None:
                score = float(out["object_score_logits"].flatten()[0])
        return mask, score
    finally:
        if state is not None:
            state.clear()
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        shutil.rmtree(d, ignore_errors=True)
