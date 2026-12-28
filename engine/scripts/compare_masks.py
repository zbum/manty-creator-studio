"""Per-frame IoU between two mask stores for one object (dev diagnostic).

usage: compare_masks.py WORK MASKS_A MASKS_B OBJ [BOUNDARY_FRAMES...]
"""
import json, sys
from pathlib import Path
import numpy as np
from mantyblur_engine.masks import MaskStore

work, a, b, obj = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
bounds = [int(x) for x in sys.argv[5:]]
wi = json.loads((work / "work.json").read_text())
shape = (wi["analysis_h"], wi["analysis_w"])
sa, sb = MaskStore(work / a), MaskStore(work / b)
ious = []
for t in range(wi["num_frames"]):
    ma, mb = sa.get(obj, t, shape), sb.get(obj, t, shape)
    if ma is None or mb is None:
        ious.append(np.nan); continue
    u = (ma | mb).sum()
    ious.append(1.0 if u == 0 else (ma & mb).sum() / u)
ious = np.array(ious)
print(f"frames compared {np.isfinite(ious).sum()}, mean IoU {np.nanmean(ious):.4f}, "
      f"p05 {np.nanpercentile(ious, 5):.4f}, min {np.nanmin(ious):.4f} @ {int(np.nanargmin(ious))}")
for f in bounds:
    w = ious[max(0, f - 3): f + 4]
    print(f"  around boundary {f}: {np.round(w, 3).tolist()}")
