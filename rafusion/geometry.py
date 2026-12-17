"""Cameras, mesh, projection, visibility and surface sampling (Sections 3.2-3.5)."""
import json, os
import numpy as np
from .config import DATA_ROOT, BUILDINGS, out


def load_cameras(bld):
    """Posed views of a DADT building from the Meshroom sfm.json. Rotation R maps world to camera: Xc = (X - C) R^T."""
    b = BUILDINGS[bld]
    s = json.load(open(os.path.join(DATA_ROOT, "data", b["data"], "sfm", "sfm.json")))
    intr = {i["intrinsicId"]: dict(type=i["type"], w=int(i["width"]), h=int(i["height"]), f=float(i["pxFocalLength"]),
                                   c=[float(x) for x in i["principalPoint"]], d=[float(x) for x in i["distortionParams"]])
            for i in s["intrinsics"]}
    poses = {p["poseId"]: p["pose"]["transform"] for p in s["poses"]}
    cams = {}
    for v in s["views"]:
        if v["poseId"] not in poses:
            continue
        T = poses[v["poseId"]]
        R = np.array([float(x) for x in T["rotation"]]).reshape(3, 3).T
        sub = v["path"].split(b["images"] + "/")[1].replace("DJI_pocket_videos", "dji_pocket_videos")
        path = os.path.join(DATA_ROOT, "images", b["images"], sub)
        cams[os.path.basename(path)] = dict(path=path, R=R, C=np.array([float(x) for x in T["center"]]), **intr[v["intrinsicId"]])
    return cams


def load_mesh(bld):
    """Vertices, triangles and area-weighted vertex normals of the textured Meshroom mesh."""
    cache = out(f"mesh_{bld}.npz")
    if os.path.exists(cache):
        m = np.load(cache)
        return m["V"].astype(float), m["F"], m["N"].astype(float)
    V, F = [], []
    with open(os.path.join(DATA_ROOT, "data", BUILDINGS[bld]["data"], "textured", "texturedMesh.obj")) as f:
        for line in f:
            if line.startswith("v "): V.append(line.split()[1:4])
            elif line.startswith("f "): F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    V = np.array(V, float).astype(np.float32).astype(float); F = np.array(F, np.int32)
    # area-weighted vertex normals
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    np.savez(cache, V=V.astype(np.float32), N=N, F=F)
    return V, F, N


def up_vector(cams):
    """Vertical direction: the mean camera 'down' axis (image y), negated."""
    d = np.mean([c["R"][1] for c in cams.values()], 0)
    return -d / np.linalg.norm(d)


def wall_mask(N, up, max_cos=0.35):
    return np.abs(N @ up) < max_cos  # N: unit vertex normals


def project(cam, P):
    """Pixel coordinates (u, v), depth z and in-image flag. Radial3 or OpenCV fisheye4 (Kannala-Brandt) distortion."""
    Xc = (P - cam["C"]) @ np.asarray(cam["R"]).T
    z = Xc[:, 2]
    x, y, d = Xc[:, 0] / z, Xc[:, 1] / z, cam["d"]
    if cam["type"] == "radial3":
        r2 = x * x + y * y
        s = 1 + d[0] * r2 + d[1] * r2 ** 2 + d[2] * r2 ** 3
    else:
        r = np.sqrt(x * x + y * y) + 1e-12
        th = np.arctan(r); t2 = th * th
        s = th * (1 + d[0] * t2 + d[1] * t2 ** 2 + d[2] * t2 ** 3 + d[3] * t2 ** 4) / r
    u = cam["f"] * x * s + cam["c"][0]
    v = cam["f"] * y * s + cam["c"][1]
    ok = (z > 1e-3) & (u >= 0) & (u < cam["w"]) & (v >= 0) & (v < cam["h"])
    return u, v, z, ok


def visible(u, v, z, ok, w, h, cell, tol=0.01):
    """Z-buffer on a grid of `cell` px (min depth over the 3x3 neighbourhood); keep points within tol of it."""
    idx = np.where(ok)[0]
    ui, vi = (u[idx] // cell).astype(int), (v[idx] // cell).astype(int)
    W, H = int(w // cell) + 1, int(h // cell) + 1
    D = np.full(H * W, np.inf); k = vi * W + ui
    np.minimum.at(D, k, z[idx])
    Dp = np.pad(D.reshape(H, W), 1, constant_values=np.inf)
    Dm = np.min(np.stack([Dp[i:i + H, j:j + W] for i in range(3) for j in range(3)]), 0).ravel()
    return idx[z[idx] <= Dm[k] * (1 + tol)]


def visible_in(cam, V):
    u, v, z, ok = project(cam, V)
    return u, v, z, visible(u, v, z, ok, cam["w"], cam["h"], cell=max(4, int(round(cam["w"] / 480))), tol=0.01)


def sample(pred, cam, u, v, vis):
    """Crack probability at the projected vertices."""
    return pred[np.minimum((v[vis] * pred.shape[0] / cam["h"]).astype(int), pred.shape[0] - 1),
                np.minimum((u[vis] * pred.shape[1] / cam["w"]).astype(int), pred.shape[1] - 1)]


def surface_gsd(cam, V, N, vis, z, scale, pred_width):
    """Eq. (1): g = z s / f (w / w') / max(cos theta, 0.2), in mm per prediction pixel; returns (cos theta, g)."""
    ray = cam["C"][None] - V[vis]
    Nn = N[vis] / (np.linalg.norm(N[vis], axis=1, keepdims=True) + 1e-12)
    cosi = np.abs((ray * Nn).sum(1)) / (np.linalg.norm(ray, axis=1) + 1e-12)
    g = z[vis] * scale * 1000 / cam["f"] * (cam["w"] / pred_width) / np.maximum(cosi, 0.2)
    return cosi, g


def ra_label(nq, cq, phi):
    """Eq. (4): crack if c >= max(1, ceil(phi n)) and (n == 1 or c >= 2)."""
    return (nq >= 1) & (cq >= np.maximum(1, np.ceil(phi * nq))) & ((nq == 1) | (cq >= 2))


def plain_label(nv, nc):
    return (nv >= 2) & (nc >= 2) & (nc >= 0.5 * nv)
