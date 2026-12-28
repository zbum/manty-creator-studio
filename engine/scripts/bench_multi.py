"""Tracking throughput with N objects prompted in one call (dev diagnostic).

usage: bench_multi.py WORK MODEL BOX1 [BOX2 ...]   (boxes in source pixels, x0,y0,x1,y1)
"""
import json, sys, tempfile
from pathlib import Path
import mantyblur_engine  # noqa: F401
from mantyblur_engine.device import select_device
from mantyblur_engine.masks import MaskStore
from mantyblur_engine.tracking import ChunkedTracker, Prompt, build_predictor

work, model, boxes = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
wi = json.loads((work / "work.json").read_text())
s = wi["analysis_w"] / wi["display_w"]
dev = select_device()
p = build_predictor(model, Path.home() / ".cache/mantyblur/checkpoints", dev)
prompts = [Prompt(i + 1, 0, box=tuple(float(v) * s for v in b.split(","))) for i, b in enumerate(boxes)]
with tempfile.TemporaryDirectory() as td:
    tr = ChunkedTracker(p, work / "frames", MaskStore(Path(td)), (wi["analysis_w"], wi["analysis_h"]), wi["num_frames"])
    st = tr.track(prompts)
print(json.dumps({"objects": len(prompts), "model": model, "frames": st.frames_tracked,
                  "track_s": round(st.track_s, 2), "fps": round(st.frames_tracked / st.track_s, 2)}))
