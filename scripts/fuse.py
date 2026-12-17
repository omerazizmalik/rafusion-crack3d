"""Steps 2-5: project, check visibility and fuse the per-image predictions on the mesh vertices.

    python scripts/fuse.py CH2                       # fuse all images (maps of Fig. 2)
    python scripts/fuse.py CH2 tracings/gt_first.json   # hold out the traced photographs (evaluation)

Writes out/fuse_<building>[_holdout].npz with, per vertex:
  wall, single (single-image projection of the DADT reference images 'im1'), seen1,
  nv, nc (plain vote: views that see the vertex / that call it crack),
  nq[K], cq[K] (resolution-aware vote for each K in config.K_GRID), bestg (finest surface GSD, mm per prediction px).
"""
import os, sys, json, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rafusion import geometry as g, config as C

bld = sys.argv[1]; holdout = sys.argv[2] if len(sys.argv) > 2 else None; T0 = time.time()
cams = g.load_cameras(bld); V, F, N = g.load_mesh(bld); n = len(V); scale = C.BUILDINGS[bld]["scale"]
up = np.array(C.UP[bld]) if bld in C.UP else g.up_vector(cams); up = up / np.linalg.norm(up); wall = g.wall_mask(N, up, C.WALL_MAX_COS)
held = set()
if holdout:
    G = json.load(open(holdout))
    held = {p["photo"] for p in G["photos"] if p["id"].startswith(bld + "_")}
pred = lambda k: C.out("pred", bld, os.path.splitext(k)[0] + ".png")
use = [k for k in sorted(cams) if k not in held and os.path.exists(pred(k))]


def per_view(k):
    c = cams[k]; p = np.asarray(Image.open(pred(k)), np.float32) / 255
    u, v, z, vis = g.visible_in(c, V)
    s = g.sample(p, c, u, v, vis)
    cosi, gsd = g.surface_gsd(c, V, N, vis, z, scale, p.shape[1])
    return vis, s, cosi, gsd


# pass 1: finest surface GSD per vertex over views with incidence <= 60 deg
bestg = np.full(n, np.inf, np.float32)
for k in use:
    vis, s, cosi, gsd = per_view(k)
    gg = np.where(cosi >= C.COS_MIN, gsd, np.inf); b = gg < bestg[vis]; bestg[vis[b]] = gg[b]
t1 = time.time() - T0
# pass 2: votes
KS = C.K_GRID
nv = np.zeros(n, np.uint16); nc = np.zeros(n, np.uint16)
nq = np.zeros((len(KS), n), np.uint16); cq = np.zeros((len(KS), n), np.uint16)
for k in use:
    vis, s, cosi, gsd = per_view(k); cr = s > .5
    nv[vis] += 1; nc[vis] += cr
    for i, K in enumerate(KS):
        q = (cosi >= C.COS_MIN) & (gsd <= K * bestg[vis]); nq[i, vis[q]] += 1; cq[i, vis[q]] += cr[q]
t2 = time.time() - T0
# single-image baseline: the reference images distributed with the DADT dataset
im1dir = os.path.join(C.DATA_ROOT, "data", C.BUILDINGS[bld]["data"], "images", "im1")
im1 = sorted(f for f in os.listdir(im1dir) if not f.startswith("."))
seen1 = np.zeros(n, bool); single = np.zeros(n, bool)
for k in im1:
    c = cams[k]; p = np.asarray(Image.open(pred(k)), np.float32) / 255
    u, v, z, vis = g.visible_in(c, V); s = g.sample(p, c, u, v, vis)
    seen1[vis] = True; single[vis[s > .5]] = True
name = f"fuse_{bld}" + ("_holdout" if holdout else "")
np.savez(C.out(name + ".npz"), KS=KS, wall=wall, single=single, seen1=seen1, nv=nv, nc=nc, nq=nq, cq=cq, bestg=bestg,
         held=np.array(sorted(held)), up=up)
i = KS.index(C.K_MAIN); ra = g.ra_label(nq[i], cq[i], C.PHI_MAIN)
fin = np.isfinite(bestg[wall])
summary = dict(building=bld, views_used=len(use), held_out=len(held), wall_vertices=int(wall.sum()),
               wall_seen_any=float((nv[wall] > 0).mean()), wall_seen_im1=float(seen1[wall].mean()),
               median_views_per_wall_vertex=float(np.median(nv[wall])),
               median_finest_gsd_mm=float(np.median(bestg[wall][fin])),
               crack_wall_vertices=dict(single=int((single & wall).sum()), plain=int((g.plain_label(nv, nc) & wall).sum()),
                                        ra=int((ra & wall).sum())),
               time_s=dict(pass1=round(t1, 1), pass1_and_2=round(t2, 1)))
json.dump(summary, open(C.out(name + ".json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
