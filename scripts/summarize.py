"""Pool the per-photo counts of both buildings into Tables 3-5 and the per-photograph comparison.

    python scripts/summarize.py CH2 SELA
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rafusion import config as C

blds = sys.argv[1:] or ["CH2", "SELA"]
rows = {b: json.load(open(C.out(f"eval_{b}.json"))) for b in blds}
MAIN = f"ra_K{C.K_MAIN:g}_phi{C.PHI_MAIN}"


def prf(s):
    P, R = s[0] / max(s[1], 1), s[2] / max(s[3], 1)
    return round(P, 3), round(R, 3), round(2 * P * R / max(P + R, 1e-9), 3)


def total(rs, m, t):
    return np.sum([r["counts"][m][str(t)] for r in rs], 0)


methods = list(next(iter(next(iter(rows.values())).values()))["counts"])
allrows = [r for b in blds for r in rows[b].values()]
out = {"pooled": {}, "per_building": {}}
for m in methods:
    out["pooled"][m] = {t: prf(total(allrows, m, t)) for t in C.TOLS}
    out["per_building"][m] = {b: prf(total(rows[b].values(), m, 5)) for b in blds}
print("method                 P5     R5     F1@5   F1@10  | " + "  ".join(f"F1@5 {b}" for b in blds))
for m in ["2d", "single", "plain", MAIN] + [x for x in methods if x.startswith("ra_") and x != MAIN]:
    p5, p10 = out["pooled"][m][5], out["pooled"][m][10]
    print(f"{m:22s} {p5[0]:.3f}  {p5[1]:.3f}  {p5[2]:.3f}  {p10[2]:.3f}  | " + "  ".join(f"{out['per_building'][m][b][2]:.3f}" for b in blds))
# per photograph: resolution-aware fusion vs single-image projection (photos with traced cracks)
f1 = lambda s: 2 * s[0] * s[2] / max(s[0] * s[3] + s[2] * s[1], 1e-9)
d = np.array([f1(r["counts"][MAIN]["5"]) - f1(r["counts"]["single"]["5"]) for r in allrows if r["gt_px"] > 0])
rng = np.random.default_rng(0)
boot = np.array([rng.choice(d, len(d)).mean() for _ in range(10000)])
out["per_photo"] = dict(n=int(len(d)), mean_dF1=float(d.mean()), wins=int((d > 0).sum()),
                        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
print("per photo, RA minus single:", out["per_photo"])
# false centreline pixels on photographs with no traced cracks
fp = {m: [int(r["counts"][m]["5"][1]) for r in allrows if r["gt_px"] == 0] for m in ["2d", "single", "plain", MAIN]}
out["no_crack_photos_predicted_px"] = fp; print("predicted centreline px on crack-free photos:", fp)
json.dump(out, open(C.out("summary.json"), "w"), indent=1)
