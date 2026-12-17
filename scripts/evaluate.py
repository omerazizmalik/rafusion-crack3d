"""Score 2D and 3D crack maps against the hand tracings of the held-out photographs (Section 4).

    python scripts/evaluate.py CH2 tracings/gt_first.json [--figs]

Every map is compared in the photograph's 2400-px display frame, inside the wall region the mesh shows in that
photograph, ignoring a 10-px zone around lines traced as 'unsure'. 3D labels are rendered as the mesh faces with at
least two crack vertices. Predictions and tracings are thinned to 1-px centrelines; precision = share of predicted
centreline within tol px (Euclidean) of a traced line, recall = share of traced line within tol px of a prediction.
Writes out/eval_<building>.json (per-photo counts, resumable) and, with --figs, out/eval_<building>/<photo>.jpg.
"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rafusion import geometry as g, config as C

bld, gtfile = sys.argv[1], sys.argv[2]; figs = "--figs" in sys.argv
G = json.load(open(gtfile)); meta = {p["id"]: p for p in G["photos"] if p["id"].startswith(bld + "_")}
cams = g.load_cameras(bld); V, F, N = g.load_mesh(bld)
H = np.load(C.out(f"fuse_{bld}_holdout.npz")); wall = H["wall"]; KS = list(H["KS"])
methods = {"single": H["single"] & wall, "plain": g.plain_label(H["nv"].astype(int), H["nc"].astype(int)) & wall}
for i, K in enumerate(KS):
    for phi in C.PHI_GRID:
        methods[f"ra_K{K:g}_phi{phi}"] = g.ra_label(H["nq"][i].astype(int), H["cq"][i].astype(int), phi) & wall
MAIN = f"ra_K{C.K_MAIN:g}_phi{C.PHI_MAIN}"


def lines_mask(lines, w, h, typ):
    im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
    for l in lines:
        if l["type"] == typ and len(l["pts"]) > 1:
            d.line([tuple(p) for p in l["pts"]], fill=255, width=1)
    return np.asarray(im) > 0


def counts(pred, gt, ign, tol, dgt):
    pred = pred & ~ign; gt = gt & ~ign
    dp = ndi.distance_transform_edt(~pred) if pred.any() else np.full(pred.shape, 1e9)
    return [float((pred & (dgt <= tol)).sum()), float(pred.sum()), float((gt & (dp <= tol)).sum()), float(gt.sum())]


cache = C.out(f"eval_{bld}.json"); done = json.load(open(cache)) if os.path.exists(cache) else {}
for pid, m in meta.items():
    if pid in done:
        continue
    c = cams[m["photo"]]; w, h = m["w"], m["h"]; sc = w / c["w"]; lab = G["labels"][pid]
    gt = lines_mask(lab["lines"], w, h, "crack")
    u, v, z, vis = g.visible_in(c, V)
    ud, vd = u * sc, v * sc; isvis = np.zeros(len(V), bool); isvis[vis] = True
    reg = np.zeros((h, w), bool); wv = vis[wall[vis]]
    reg[np.clip(vd[wv].astype(int), 0, h - 1), np.clip(ud[wv].astype(int), 0, w - 1)] = True
    reg = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_dilation(reg, iterations=4), iterations=8))
    ign = ndi.binary_dilation(lines_mask(lab["lines"], w, h, "unsure"), iterations=10) | ~reg
    gtc = gt & reg
    p2 = np.asarray(Image.open(C.out("pred", bld, os.path.splitext(m["photo"])[0] + ".png")).resize((w, h), Image.BILINEAR)) > 127
    preds = {"2d": skeletonize(p2)}
    for name, lab3 in methods.items():
        fm = isvis[F].all(1) & (lab3[F].sum(1) >= 2)
        im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
        for f in F[fm]:
            d.polygon([(ud[i], vd[i]) for i in f], fill=255)
        preds[name] = skeletonize(np.asarray(im) > 0)
    gi = gtc & ~ign
    dgt = ndi.distance_transform_edt(~gi) if gi.any() else np.full(gi.shape, 1e9)
    done[pid] = dict(photo=pid, gt_px=int(gi.sum()), counts={n: {str(t): counts(pm, gtc, ign, t, dgt) for t in C.TOLS}
                                                              for n, pm in preds.items()})
    json.dump(done, open(cache, "w"))
    r = done[pid]["counts"]
    print(pid, {n: round(2 * r[n]["5"][0] * r[n]["5"][2] / max(r[n]["5"][0] * r[n]["5"][3] + r[n]["5"][2] * r[n]["5"][1], 1e-9), 3)
                for n in ("2d", "single", "plain", MAIN)}, flush=True)
    if figs:
        base = np.asarray(Image.open(c["path"]).convert("L").convert("RGB").resize((w, h))) // 2 + 50
        tiles = []
        for name in ("2d", "single", MAIN):
            x = base.copy(); x[~reg] = x[~reg] // 2
            gd = ndi.binary_dilation(gtc, iterations=2); pd_ = ndi.binary_dilation(preds[name], iterations=2)
            x[gd & ~pd_] = [40, 120, 255]; x[pd_ & ~gd] = [235, 40, 40]; x[pd_ & gd] = [255, 220, 0]
            tiles.append(np.asarray(Image.fromarray(x).resize((800, int(800 * h / w)))))
        Image.fromarray(np.concatenate(tiles, 1)).save(C.out(f"eval_{bld}", pid + ".jpg"), quality=85)
print(bld, len(done), "photos scored")
