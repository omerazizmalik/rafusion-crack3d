"""Step 1: crack probability maps for every posed image of a building.

    python scripts/segment.py CH2 weights/model_topo.pt
Writes out/pred/<building>/<image>.png (8-bit probability). Resumable.
"""
import os, sys, time, json
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rafusion import geometry, model, config

bld, weights = sys.argv[1], sys.argv[2]
cams = geometry.load_cameras(bld)
m, mean, std = model.load(weights)
times = []
for k in sorted(cams):
    o = config.out("pred", bld, os.path.splitext(k)[0] + ".png")
    if os.path.exists(o):
        continue
    t = time.time()
    p = model.predict(m, mean, std, Image.open(cams[k]["path"]), config.PRED_LONG_SIDE)
    times.append(time.time() - t)
    Image.fromarray((p * 255).astype(np.uint8)).save(o)
    print(k, f"{times[-1]:.1f}s", flush=True)
if times:
    print(f"{len(times)} images, mean {np.mean(times):.1f} s per image")
