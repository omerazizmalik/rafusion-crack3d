"""Figures 2 and 4: crack labels on the mesh / point cloud, rendered from the mesh vertices (orthographic splats).

    python scripts/render_maps.py CH2 210      # out/fig_CH2_210.png  (needs out/fuse_CH2.npz)
    python scripts/render_maps.py SELA 30
    python scripts/render_maps.py 5CB 30       # needs out/fuse_5CB.npz and out/pc_5CB.npz
"""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rafusion import config as C, geometry as g


def render(P, N, col, crack, B, az, el, fn, W=1400, rad=2, crad=2, cull=True):
    a, e = np.radians(az), np.radians(el); X = (P - P.mean(0)) @ B.T; Nn = N @ B.T
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = np.cross([0, 0, 1], d); r /= np.linalg.norm(r); u = np.cross(d, r)
    sx, sy, dep = X @ r, X @ u, X @ d
    lo, hi = np.percentile(sx, [0.5, 99.5]); lo2, hi2 = np.percentile(sy, [0.5, 99.5]); s = (W - 40) / (hi - lo)
    H = int((hi2 - lo2) * s) + 40
    px = ((sx - lo) * s + 20).astype(int); py = (H - ((sy - lo2) * s + 20)).astype(int)
    ok = (px >= rad) & (px < W - rad) & (py >= rad) & (py < H - rad)
    if cull: ok &= (Nn @ d) > -0.05
    shade = np.clip(np.abs(Nn @ d) * 0.7 + 0.3, 0, 1)
    img = np.full((H, W, 3), 255, np.uint8); zb = np.full((H, W), -np.inf); c = (col * shade[:, None]).astype(np.uint8)
    idx = np.where(ok)[0][np.argsort(dep[ok])]
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            img[py[idx] + dy, px[idx] + dx] = c[idx]; zb[py[idx] + dy, px[idx] + dx] = dep[idx]
    ci = np.where(ok & crack)[0]; ci = ci[dep[ci] >= zb[py[ci], px[ci]] - 0.01 * (dep.max() - dep.min())]
    for dy in range(-crad, crad + 1):
        for dx in range(-crad, crad + 1):
            img[np.clip(py[ci] + dy, 0, H - 1), np.clip(px[ci] + dx, 0, W - 1)] = [220, 20, 20]
    Image.fromarray(img).save(fn); print(fn, img.shape)


bld, az = sys.argv[1], float(sys.argv[2])
if bld == "5CB":
    pc = np.load(C.out("pc_5CB.npz")); P = pc["xyz"].astype(float) + pc["offset"]; N = pc["normal"].astype(float)
    d = np.load(C.out("fuse_5CB.npz")); crack = np.zeros(len(P), bool)
    crack[d["idx"][g.ra_label(d["nq"], d["cq"], C.PHI_MAIN)]] = True
    sub = np.zeros(len(P), bool); sub[::3] = True; sub |= crack
    render(P[sub], N[sub], np.full((sub.sum(), 3), 200.), crack[sub], np.eye(3), az, 25, C.out(f"fig_5CB_{int(az)}.png"),
           rad=1, crad=3, cull=False)
else:
    V, F, N = g.load_mesh(bld); N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
    d = np.load(C.out(f"fuse_{bld}.npz")); i = list(d["KS"]).index(C.K_MAIN)
    ra = g.ra_label(d["nq"][i].astype(int), d["cq"][i].astype(int), C.PHI_MAIN) & d["wall"]
    up = d["up"]; x = np.cross(up, [1, 0, 0]); x /= np.linalg.norm(x); B = np.stack([x, np.cross(up, x), up])
    render(V, N, np.full((len(V), 3), 200.), ra, B, az, 20, C.out(f"fig_{bld}_{int(az)}.png"))
