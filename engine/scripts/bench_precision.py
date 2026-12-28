"""Compare tracking speed and mask agreement across autocast precisions (dev diagnostic).

usage: bench_precision.py FRAMES_DIR MODEL DEVICE N X Y
"""
import contextlib, os, shutil, sys, tempfile, time
from pathlib import Path
import mantyblur_engine  # noqa: F401
import numpy as np, torch
from mantyblur_engine.tracking import build_predictor
from mantyblur_engine.device import select_device, sync

frames_dir, model, dev, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
pt = np.array([[float(sys.argv[5]), float(sys.argv[6])]], np.float32)
device = select_device(dev)
p = build_predictor(model, Path.home() / ".cache/mantyblur/checkpoints", device)
d = Path(tempfile.mkdtemp())
for i in range(n):
    os.symlink(frames_dir / f"{i:05d}.jpg", d / f"{i:05d}.jpg")

def run(dtype):
    ctx = torch.autocast(device.type, dtype=dtype) if dtype else contextlib.nullcontext()
    masks = []
    with torch.inference_mode(), ctx:
        st = p.init_state(str(d), offload_video_to_cpu=True)
        p.add_new_points_or_box(st, 0, 1, points=pt, labels=np.array([1], np.int32))
        sync(device); t = time.perf_counter()
        for _, _, lg in p.propagate_in_video(st):
            masks.append((lg[0, 0] > 0).cpu().numpy())
        sync(device); dt = time.perf_counter() - t
    return np.stack(masks), n / dt

ref, fps32 = run(None)
print(f"{model} fp32: {fps32:.2f} fps, mean area {ref.sum((1,2)).mean():.0f}px")
for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
    try:
        m, fps = run(dt)
    except Exception as e:  # report unsupported dtypes instead of aborting the comparison
        print(f"{model} {name}: FAILED {type(e).__name__}: {e}")
        continue
    inter = (m & ref).sum((1, 2)); union = (m | ref).sum((1, 2))
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    print(f"{model} {name}: {fps:.2f} fps, IoU vs fp32 mean {iou.mean():.4f} min {iou.min():.4f}")
shutil.rmtree(d)
