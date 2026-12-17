"""False alarms on a crack-free building: 5_CB of the Pellis et al. dataset (Section 6.2).

    python scripts/false_alarm_5cb.py segment weights/model_topo.pt   # crack maps of the 166 photographs
    python scripts/false_alarm_5cb.py fuse                            # plain vote vs resolution-aware fusion

Expects DATA_ROOT/5_CB/1_Images/{1_RGB,3_camera_info}, DATA_ROOT/5_CB/2_PointCloud/{1_point_cloud.txt,
2_transformation_matrix.txt}. The point cloud is converted once to out/pc_5CB.npz. Every third wall point
(|n_z| < 0.35) is used.
"""
import os, sys, csv, glob, json, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rafusion import config as C, geometry as g

B = os.path.join(C.DATA_ROOT, "5_CB")
W0, H0 = 3872, 2592
# interior orientation of the 5_CB camera, as given in 1_Images/3_camera_info/1_interior_parameters.txt
fx = 3054.45715; cx = W0 / 2 + 7.11827; cy = H0 / 2 - 10.6372
k1, k2, k3 = -0.0821528, -0.00131558, 0.0190999; p1, p2 = -5.76325e-05, 0.000540635
K_RA, PHI = C.K_MAIN, C.PHI_MAIN; STEP = 3

if sys.argv[1] == "segment":
    from rafusion import model
    m, mean, std = model.load(sys.argv[2])
    for f in sorted(glob.glob(os.path.join(B, "1_Images", "1_RGB", "*.png"))):
        o = C.out("pred", "5CB", os.path.basename(f))
        if not os.path.exists(o):
            p = model.predict(m, mean, std, Image.open(f), C.PRED_LONG_SIDE)
            Image.fromarray((p * 255).astype(np.uint8)).save(o); print(os.path.basename(f), flush=True)
    sys.exit()

# georeferenced point cloud -> camera frame of the image orientation
txt = open(os.path.join(B, "2_PointCloud", "2_transformation_matrix.txt")).read()
T = np.array([float(x) for x in txt.replace("[", " ").replace("]", " ").replace(";", " ").split()]).reshape(3, 4)
pcf = C.out("pc_5CB.npz")
if not os.path.exists(pcf):
    a = np.loadtxt(os.path.join(B, "2_PointCloud", "1_point_cloud.txt"), comments="//")
    off = a[:, :3].mean(0)
    np.savez(pcf, xyz=(a[:, :3] - off).astype(np.float32), offset=off, rgb=a[:, 3:6].astype(np.uint8),
             label=a[:, 6].astype(np.uint8), normal=a[:, 7:10].astype(np.float32))
pc = np.load(pcf); Pall = pc["xyz"].astype(np.float64) + pc["offset"]; Nall = pc["normal"].astype(np.float64)
idx = np.where(np.abs(Nall[:, 2]) < C.WALL_MAX_COS)[0][::STEP]
P, Nn = Pall[idx], Nall[idx]
A, t = T[:, :3], T[:, 3]; s = abs(np.linalg.det(A)) ** (1 / 3)
Pw = (P - t) @ np.linalg.inv(A).T
cams = {}
for r in csv.DictReader(open(os.path.join(B, "1_Images", "3_camera_info", "2_exterior_parameters.txt"))):
    R = np.array([float(r[f"R{i}{j}"]) for i in (1, 2, 3) for j in (1, 2, 3)]).reshape(3, 3)
    cams[r["PhotoID"]] = dict(C=np.array([float(r["X"]), float(r["Y"]), float(r["K"])]), R=R)


def proj(name):
    c = cams[name]; Xc = ((Pw - c["C"]) @ c["R"].T) * np.array([1, -1, -1]); z = Xc[:, 2]; ok = z > 0.05
    x, y = Xc[:, 0] / z, Xc[:, 1] / z; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    u = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx
    v = fx * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy
    ok &= (u >= 0) & (u < W0) & (v >= 0) & (v < H0)
    d = P - (A @ c["C"] + t); cos = np.abs((d * Nn).sum(1)) / np.linalg.norm(d, axis=1)
    gsd = z * s / fx * (W0 / C.PRED_LONG_SIDE) / np.maximum(cos, 0.2)
    return u, v, z, ok, cos, gsd


def vis_of(u, v, z, ok, cell=8, tol=0.01):
    i = np.where(ok)[0]; W, H = W0 // cell + 1, H0 // cell + 1
    k = (v[i] // cell).astype(int) * W + (u[i] // cell).astype(int); D = np.full(H * W, np.inf)
    np.minimum.at(D, k, z[i]); Dp = np.pad(D.reshape(H, W), 1, constant_values=np.inf)
    Dm = np.min(np.stack([Dp[a:a + H, b:b + W] for a in range(3) for b in range(3)]), 0).ravel()
    return i[z[i] <= Dm[k] * (1 + tol) + 0.02]


names = sorted(n for n in cams if os.path.exists(C.out("pred", "5CB", n + ".png")))
T0 = time.time(); gstar = np.full(len(idx), np.inf)
for n in names:
    u, v, z, ok, cos, gsd = proj(n); vis = vis_of(u, v, z, ok); q = vis[cos[vis] >= C.COS_MIN]
    np.minimum.at(gstar, q, gsd[q])
nv = np.zeros(len(idx), np.int32); nc = nv.copy(); nq = nv.copy(); cq = nv.copy()
for n in names:
    p = np.asarray(Image.open(C.out("pred", "5CB", n + ".png")), np.float32) / 255
    u, v, z, ok, cos, gsd = proj(n); vis = vis_of(u, v, z, ok)
    cr = p[np.minimum((v[vis] * p.shape[0] / H0).astype(int), p.shape[0] - 1),
           np.minimum((u[vis] * p.shape[1] / W0).astype(int), p.shape[1] - 1)] > .5
    nv[vis] += 1; nc[vis] += cr
    qm = (cos[vis] >= C.COS_MIN) & (gsd[vis] <= K_RA * gstar[vis]); nq[vis[qm]] += 1; cq[vis[qm]] += cr[qm]
plain = g.plain_label(nv, nc); ra = g.ra_label(nq, cq, PHI); seen = nv >= 1
frac2d = [float((np.asarray(Image.open(C.out("pred", "5CB", n + ".png"))) > 127).mean()) for n in names]
res = dict(images=len(names), wall_points_used=int(len(idx)), median_views=float(np.median(nv[seen])),
           median_finest_gsd_mm=float(np.median(gstar[np.isfinite(gstar)]) * 1000),
           frac_2d_median=float(np.median(frac2d)), frac_2d_max=float(np.max(frac2d)),
           frac_any_view=float((nc >= 1).sum() / seen.sum()), frac_plain=float(plain.sum() / seen.sum()),
           frac_ra=float(ra.sum() / seen.sum()), time_s=round(time.time() - T0, 1))
np.savez(C.out("fuse_5CB.npz"), idx=idx, nv=nv, nc=nc, nq=nq, cq=cq, gstar=gstar)
json.dump(res, open(C.out("fuse_5CB.json"), "w"), indent=1); print(json.dumps(res, indent=1))
