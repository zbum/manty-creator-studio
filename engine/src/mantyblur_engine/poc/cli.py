"""Phase 1 PoC command line.

    mantyblur-poc prepare  --video V --work W [--max-side 1024]
    mantyblur-poc track    --work W --frame F --obj 1 --point X,Y [--neg X,Y] [--box X0,Y0,X1,Y1]
                           [--range A,B] [--model small] [--chunk 240 --overlap 8]
    mantyblur-poc sheet    --work W --out sheet.jpg [--frames 0,50,100]
    mantyblur-poc render   --work W --out out.mov [--effect mosaic|blur] [--region mask|ellipse|rect]
                           [--codec hevc|h264] [--software]
    mantyblur-poc status   --work W
    mantyblur-poc suggest  --work W [--samples 60]   # largest face via Apple Vision -> frame + box

All prompt coordinates are in *source video* pixels; they are scaled to analysis frames here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .. import device as dev
from ..effects import EffectSettings
from ..faces import detect_faces
from ..masks import MaskStore
from ..media import EncodeSettings, extract_analysis_frames, probe
from ..render import render
from ..tracking import ChunkedTracker, Prompt, build_predictor

DEFAULT_CKPT_DIR = Path.home() / ".cache/mantyblur/checkpoints"


def _xy(s: str) -> tuple[float, float]:
    x, y = s.split(",")
    return float(x), float(y)


def _work_info(work: Path) -> dict:
    return json.loads((work / "work.json").read_text())


def cmd_prepare(a) -> dict:
    info = probe(a.video)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    w, h, n = extract_analysis_frames(info, work / "frames", a.max_side)
    dt = time.perf_counter() - t0
    if n != info.num_frames:
        print(f"note: decoded {n} frames, container reports {info.num_frames}; using {n}", file=sys.stderr)
    dw, dh = info.display_size
    meta = {
        "video": str(Path(a.video).resolve()), "analysis_w": w, "analysis_h": h, "num_frames": n,
        "display_w": dw, "display_h": dh,
        "source": {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v)
                   for k, v in asdict(info).items()},
        "extract_s": dt,
        "frames_bytes": sum(p.stat().st_size for p in (work / "frames").glob("*.jpg")),
    }
    (work / "work.json").write_text(json.dumps(meta, indent=1))
    return meta


def cmd_track(a) -> dict:
    work = Path(a.work)
    wi = _work_info(work)
    # prompts are in displayed (upright) source pixels, like the analysis frames
    sx = wi["analysis_w"] / wi["display_w"]
    sy = wi["analysis_h"] / wi["display_h"]
    pts = [(x * sx, y * sy) for x, y in map(_xy, a.point or [])]
    neg = [(x * sx, y * sy) for x, y in map(_xy, a.neg or [])]
    box = None
    if a.box:
        x0, y0, x1, y1 = map(float, a.box.split(","))
        box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
    prompt = Prompt(a.obj, a.frame, points=pts + neg, labels=[1] * len(pts) + [0] * len(neg), box=box)
    lo = hi = None
    if a.range:
        lo, hi = map(int, a.range.split(","))

    device = dev.select_device(a.device)
    mem = dev.PeakMemory()
    t0 = time.perf_counter()
    predictor = build_predictor(a.model, Path(a.ckpt_dir), device)
    dev.sync(device)
    model_load_s = time.perf_counter() - t0
    mem.sample()

    def progress(done, total):
        print(f"\rtracking {done}/{total}", end="", file=sys.stderr, flush=True)
        return True

    tracker = ChunkedTracker(
        predictor, work / "frames", MaskStore(work / a.masks), (wi["analysis_w"], wi["analysis_h"]),
        wi["num_frames"], chunk_size=a.chunk, overlap=a.overlap, progress=progress, memory=mem,
        precision=a.precision,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = tracker.track([prompt], lo, hi)
    print(file=sys.stderr)
    fallbacks = sorted({str(w.message) for w in caught if "MPS" in str(w.message) or "fall back" in str(w.message)})
    meta = MaskStore(work / a.masks).load_meta(a.obj)
    result = {
        "model": a.model, "device": str(device), "precision": a.precision, "obj": a.obj,
        "model_load_s": round(model_load_s, 2),
        "frames_tracked": stats.frames_tracked,
        "frame_load_s": round(stats.load_s, 2),
        "track_s": round(stats.track_s, 2),
        "track_fps": round(stats.frames_tracked / stats.track_s, 2) if stats.track_s else None,
        "peak_rss_mb": round(mem.peak.rss_mb), "peak_mps_driver_mb": round(mem.peak.mps_driver_mb),
        "chunks": [asdict(c) for c in stats.chunks],
        "lost_ranges": meta.lost_ranges(),
        "unanalysed_ranges": meta.unanalysed_ranges(),
        "mps_fallback_warnings": fallbacks,
    }
    return result


def cmd_sheet(a) -> dict:
    """Contact sheet with mask overlays, for eyeballing tracking quality."""
    work = Path(a.work)
    wi = _work_info(work)
    store = MaskStore(work / a.masks)
    oids = store.object_ids()
    n = wi["num_frames"]
    frames = [int(x) for x in a.frames.split(",")] if a.frames else list(np.linspace(0, n - 1, 12).astype(int))
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    tiles = []
    for t in frames:
        img = cv2.imread(str(work / "frames" / f"{t:05d}.jpg"))
        for i, oid in enumerate(oids):
            m = store.get(oid, t, img.shape[:2])
            if m is not None and m.any():
                over = img.copy()
                over[m] = colors[i % len(colors)]
                img = cv2.addWeighted(img, 0.5, over, 0.5, 0)
        cv2.putText(img, f"#{t}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1]))))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(a.out, sheet)
    return {"sheet": a.out, "frames": frames}


def cmd_render(a) -> dict:
    work = Path(a.work)
    wi = _work_info(work)
    info = probe(wi["video"])
    store = MaskStore(work / a.masks)
    s = EffectSettings(effect=a.effect, region=a.region, block_px=a.block, blur_sigma_px=a.sigma,
                       expand=a.expand, feather_px=a.feather)
    if not store.object_ids():
        raise SystemExit(f"no tracked objects in {work / a.masks}; run 'track' first")
    gaps = {oid: store.load_meta(oid).unanalysed_ranges() for oid in store.object_ids()}
    gaps = {oid: r for oid, r in gaps.items() if r}
    if gaps and not a.allow_partial:
        # Unanalysed frames get NO effect: the person would be fully exposed there.
        n = wi["num_frames"]
        detail = "; ".join(f"obj {oid}: {sum(b - a_ + 1 for a_, b in r)}/{n} frames unanalysed {r[:4]}"
                           f"{' ...' if len(r) > 4 else ''}" for oid, r in gaps.items())
        raise SystemExit(f"refusing to render: tracking does not cover the whole video ({detail}). "
                         f"Track the full range first, or pass --allow-partial to render anyway.")
    settings = {oid: s for oid in store.object_ids()}
    enc = EncodeSettings(codec=a.codec, hardware=not a.software, bitrate=a.bitrate)
    st = render(info, store, settings, Path(a.out), enc)
    return {"out": a.out, "frames": st.frames, "seconds": round(st.seconds, 2), "fps": round(st.fps, 2),
            "effect_s": round(st.effect_s, 2), "encoder": " ".join(st.encoder_cmd),
            # frames rendered WITHOUT an effect for that object — review before publishing
            "lost_ranges": st.lost_ranges, "unanalysed_ranges": st.unanalysed_ranges}


def cmd_suggest(a) -> dict:
    """Pick a prompt for benchmarking: the largest face over sampled analysis frames.

    The box is grown by --grow on each side (head/hair, privacy margin) and returned in
    displayed source pixels, ready for ``track --frame F --box ...``.
    """
    work = Path(a.work)
    wi = _work_info(work)
    n = wi["num_frames"]
    frames = sorted({int(t) for t in np.linspace(0, n - 1, min(a.samples, n))})
    paths = [work / "frames" / f"{t:05d}.jpg" for t in frames]
    best = None
    for faces, t in zip(detect_faces(paths), frames):
        for x0, y0, x1, y1, conf in faces:
            area = (x1 - x0) * (y1 - y0)
            if conf >= 0.5 and (best is None or area > best[0]):
                best = (area, t, (x0, y0, x1, y1), conf)
    if best is None:
        raise SystemExit("no face found in sampled frames; pass --frame/--box manually")
    _, t, (x0, y0, x1, y1), conf = best
    gx, gy = (x1 - x0) * a.grow, (y1 - y0) * a.grow
    sx = wi["display_w"] / wi["analysis_w"]
    sy = wi["display_h"] / wi["analysis_h"]
    box = [max(0, (x0 - gx) * sx), max(0, (y0 - gy) * sy),
           min(wi["display_w"], (x1 + gx) * sx), min(wi["display_h"], (y1 + gy) * sy)]
    box = [int(round(v)) for v in box]
    return {"frame": t, "box": ",".join(map(str, box)), "confidence": round(conf, 3),
            "sampled_frames": len(frames)}


def cmd_status(a) -> dict:
    work = Path(a.work)
    store = MaskStore(work / a.masks)
    return {oid: {"lost_ranges": store.load_meta(oid).lost_ranges(),
                  "unanalysed_ranges": store.load_meta(oid).unanalysed_ranges()} for oid in store.object_ids()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mantyblur-poc")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--work", required=True)
        sp.add_argument("--masks", default="masks")

    sp = sub.add_parser("prepare"); sp.add_argument("--video", required=True); sp.add_argument("--work", required=True)
    sp.add_argument("--max-side", type=int, default=1024)

    sp = sub.add_parser("track"); common(sp)
    sp.add_argument("--frame", type=int, required=True); sp.add_argument("--obj", type=int, default=1)
    sp.add_argument("--point", action="append"); sp.add_argument("--neg", action="append"); sp.add_argument("--box")
    sp.add_argument("--range"); sp.add_argument("--model", default="small",
                                                choices=["tiny", "small", "base_plus", "large"])
    sp.add_argument("--chunk", type=int, default=240); sp.add_argument("--overlap", type=int, default=8)
    sp.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "bf16"])
    sp.add_argument("--device", default="auto"); sp.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))

    sp = sub.add_parser("sheet"); common(sp); sp.add_argument("--out", required=True); sp.add_argument("--frames")

    sp = sub.add_parser("render"); common(sp); sp.add_argument("--out", required=True)
    sp.add_argument("--effect", default="mosaic", choices=["mosaic", "blur"])
    sp.add_argument("--region", default="mask", choices=["mask", "ellipse", "rect"])
    sp.add_argument("--block", type=int, default=48); sp.add_argument("--sigma", type=float, default=40)
    sp.add_argument("--expand", type=float, default=0.12); sp.add_argument("--feather", type=int, default=12)
    sp.add_argument("--codec", default="hevc", choices=["hevc", "h264"]); sp.add_argument("--software", action="store_true")
    sp.add_argument("--bitrate")
    sp.add_argument("--allow-partial", action="store_true",
                    help="render even if some frames were never tracked (they get no effect)")

    sp = sub.add_parser("status"); common(sp)

    sp = sub.add_parser("suggest"); sp.add_argument("--work", required=True)
    sp.add_argument("--samples", type=int, default=60); sp.add_argument("--grow", type=float, default=0.25)

    a = p.parse_args(argv)
    fn = {"prepare": cmd_prepare, "track": cmd_track, "sheet": cmd_sheet, "render": cmd_render, "status": cmd_status,
          "suggest": cmd_suggest}[a.cmd]
    print(json.dumps(fn(a), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
