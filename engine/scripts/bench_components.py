"""Time SAM2 components in isolation on a device (dev diagnostic)."""
import sys, time
from pathlib import Path
import mantyblur_engine  # noqa: F401
import torch
from mantyblur_engine.tracking import build_predictor
from mantyblur_engine.device import select_device, sync

model, dev = sys.argv[1], sys.argv[2]
device = select_device(dev)
p = build_predictor(model, Path.home() / ".cache/mantyblur/checkpoints", device)

def timeit(name, fn, n=5):
    fn(); sync(device)
    t = time.perf_counter()
    for _ in range(n):
        fn()
    sync(device)
    print(f"{name}: {(time.perf_counter()-t)/n*1000:.1f} ms")

x = torch.randn(1, 3, 1024, 1024, device=device)
with torch.inference_mode():
    timeit("image_encoder", lambda: p.forward_image(x))
    out = p.forward_image(x)
    _, vision_feats, vision_pos, sizes = p._prepare_backbone_features(out)
    # memory attention with 7 memory frames (num_maskmem default)
    C = p.hidden_dim; mem_dim = p.mem_dim
    curr = vision_feats[-1]; curr_pos = vision_pos[-1]
    HW = curr.shape[0]
    mem = torch.randn(HW * 7 + 16, 1, mem_dim, device=device)
    mem_pos = torch.randn_like(mem)
    timeit("memory_attention(7 mem)", lambda: p.memory_attention(curr=[curr], curr_pos=[curr_pos], memory=mem, memory_pos=mem_pos, num_obj_ptr_tokens=16))
    a = torch.randn(1, 8, HW, 32, device=device)
    timeit("sdpa 4096x4096", lambda: torch.nn.functional.scaled_dot_product_attention(a, a, a), n=20)
    k = torch.randn(1, 8, HW * 7, 32, device=device)
    timeit("sdpa 4096x28672", lambda: torch.nn.functional.scaled_dot_product_attention(a, k, k), n=20)
