"""Profile SAM2 propagation hot spots on a short frame range (dev diagnostic)."""
import cProfile, pstats, sys, time, os, shutil, tempfile
from pathlib import Path
import mantyblur_engine  # noqa: F401  (sets MPS env)
import numpy as np, torch
from mantyblur_engine.tracking import build_predictor
from mantyblur_engine.device import select_device, sync

frames_dir, model, dev, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
device = select_device(dev)
p = build_predictor(model, Path.home() / ".cache/mantyblur/checkpoints", device)
d = Path(tempfile.mkdtemp())
for i in range(n):
    os.symlink(frames_dir / f"{i:05d}.jpg", d / f"{i:05d}.jpg")
with torch.inference_mode():
    st = p.init_state(str(d), offload_video_to_cpu=True)
    p.add_new_points_or_box(st, 0, 1, points=np.array([[432, 69]], np.float32), labels=np.array([1], np.int32))
    pr = cProfile.Profile(); pr.enable()
    t = time.perf_counter()
    for _ in p.propagate_in_video(st):
        pass
    sync(device)
    pr.disable()
    print(f"{model} {dev}: {n/(time.perf_counter()-t):.2f} fps")
pstats.Stats(pr).sort_stats("cumulative").print_stats(28)
shutil.rmtree(d)
