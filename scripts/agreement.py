"""Agreement between two annotators on the photographs both traced (Section 5.3).

    python scripts/agreement.py tracings/gt_first.json tracings/gt_second.json
Lines marked 'unsure' by either annotator are ignored together with a margin of tol px. Euclidean tolerance.
"""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
meta = {p["id"]: p for p in B["photos"]}


def raster(lines, w, h, typ):
    im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
    for l in lines:
        if l["type"] == typ and len(l["pts"]) > 1:
            d.line([tuple(p) for p in l["pts"]], fill=255, width=1)
    return np.asarray(im) > 0


tot = {t: np.zeros(4) for t in (3, 5, 10)}
for pid, m in meta.items():
    w, h = m["w"], m["h"]; la, lb = A["labels"][pid]["lines"], B["labels"][pid]["lines"]
    a, b = raster(la, w, h, "crack"), raster(lb, w, h, "crack")
    unsure = raster(la, w, h, "unsure") | raster(lb, w, h, "unsure")
    for t in tot:
        ign = ndi.distance_transform_edt(~unsure) <= t if unsure.any() else np.zeros_like(a)
        aa, bb = a & ~ign, b & ~ign
        da = ndi.distance_transform_edt(~aa) if aa.any() else np.full(a.shape, 1e9)
        db = ndi.distance_transform_edt(~bb) if bb.any() else np.full(a.shape, 1e9)
        tot[t] += [(aa & (db <= t)).sum(), aa.sum(), (bb & (da <= t)).sum(), bb.sum()]
res = {}
for t, s in tot.items():
    pa, pb = s[0] / s[1], s[2] / s[3]
    res[t] = dict(first_covered_by_second=round(pa, 3), second_covered_by_first=round(pb, 3), F1=round(2 * pa * pb / (pa + pb), 3))
    res[t] = {k: float(v) for k, v in res[t].items()}; print(f"tol {t:2d} px:", res[t])
print(len(meta), "photographs")
