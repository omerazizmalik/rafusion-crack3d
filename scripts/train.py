"""Train a U-Net (ResNet-18, ImageNet) for building-scale crack segmentation.

Training data: TOPO-Loss training set (Pantoja-Rosero et al., 5360 patches of 256 x 256 px from facade photographs,
1-px crack centrelines, dilated here to 3 px) plus the 240 masonry patches of Dais et al. (resized to 256 px).
Validation: TOPO-Loss validation set, F1 with a 2-px tolerance, evaluated after every epoch.
The published model (weights/model_topo.pt) is the result of 4 epochs, seed 42, on 2 CPU threads (about 22 min per epoch).

    python scripts/train.py --topo <TOPO root> --masonry <Dais dataset> --epochs 4   (the published model)
"""
import os, glob, time, json, argparse
import numpy as np, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image
from scipy import ndimage as ndi

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--topo", required=True, help="TOPO-Loss dataset root (Zenodo 10.5281/zenodo.6769028), containing training_set/ and validation_set/")
ap.add_argument("--masonry", required=True, help="Dais et al. masonry crack dataset folder with crack_detection_224_images/ and crack_detection_224_masks/")
ap.add_argument("--weights", default="weights/resnet18_a1_0-d63eafa0.pth", help="timm ResNet-18 A1 ImageNet weights")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); os.makedirs("weights", exist_ok=True)
torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_topo(split):
    X, Y = [], []
    for f in sorted(glob.glob(f"{a.topo}/{split}/c_images/*.png")):
        X.append(np.asarray(Image.open(f).convert("RGB").resize((256, 256))))
        m = np.asarray(Image.open(f.replace("c_images", "c_mask")).resize((256, 256), Image.NEAREST)) > 0
        Y.append(ndi.binary_dilation(m, np.ones((3, 3), bool)))
    return np.stack(X), np.stack(Y)


def load_masonry():
    X, Y = [], []
    for f in sorted(glob.glob(f"{a.masonry}/crack_detection_224_images/*")):
        X.append(np.asarray(Image.open(f).convert("RGB").resize((256, 256))))
        g = f.replace("crack_detection_224_images", "crack_detection_224_masks")
        Y.append(np.asarray(Image.open(g).convert("L").resize((256, 256), Image.NEAREST)) > 127)
    return np.stack(X), np.stack(Y)


t0 = time.time()
Xt, Yt = load_topo("training_set"); Xm, Ym = load_masonry(); Xv, Yv = load_topo("validation_set")
X = np.concatenate([Xt, Xm]); Y = np.concatenate([Yt, Ym])
print(f"train {len(X)} (TOPO {len(Xt)} + masonry {len(Xm)}), val {len(Xv)}, loaded in {time.time()-t0:.0f}s", flush=True)


def to_t(x): return torch.tensor(((x.astype(np.float32) / 255 - MEAN) / STD)).permute(0, 3, 1, 2)


def augment(x, y):
    if np.random.rand() < .5: x, y = x.flip(-1), y.flip(-1)
    if np.random.rand() < .5: x, y = x.flip(-2), y.flip(-2)
    k = np.random.randint(4); x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    x = x * (1 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1) - .5)) + 0.2 * (torch.rand(x.shape[0], 1, 1, 1) - .5)
    return x, y


def loss_fn(logit, y):
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + dice


def f1_tol(pred, gt, tol=2):
    """Precision/recall with a tolerance of `tol` px (standard for thin cracks)."""
    se = np.ones((2 * tol + 1, 2 * tol + 1), bool)
    tp_p = (pred & ndi.binary_dilation(gt, se)).sum(); tp_r = (gt & ndi.binary_dilation(pred, se)).sum()
    return tp_p, pred.sum(), tp_r, gt.sum()


model = smp.Unet("resnet18", encoder_weights=None, classes=1)
model.encoder.load_state_dict({k: v for k, v in torch.load(a.weights, map_location="cpu").items() if not k.startswith("fc.")})
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
steps = a.epochs * int(np.ceil(len(X) / a.bs))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
log = []
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(len(X)); L = 0; te = time.time()
    for b in range(0, len(perm), a.bs):
        idx = perm[b:b + a.bs]
        x, y = augment(to_t(X[idx]), torch.tensor(Y[idx]).unsqueeze(1).float())
        l = loss_fn(model(x), y); opt.zero_grad(); l.backward(); opt.step(); sched.step(); L += l.item() * len(idx)
    model.eval(); s = np.zeros(4)
    with torch.no_grad():
        for b in range(0, len(Xv), 32):
            p = (torch.sigmoid(model(to_t(Xv[b:b + 32])))[:, 0] > .5).numpy()
            for i in range(len(p)): s += f1_tol(p[i], Yv[b + i])
    P, R = s[0] / max(s[1], 1), s[2] / max(s[3], 1); F1 = 2 * P * R / max(P + R, 1e-9)
    log.append(dict(epoch=ep + 1, loss=L / len(X), val_P=P, val_R=R, val_F1=F1, epoch_s=time.time() - te))
    print(log[-1], flush=True)
    torch.save(dict(state=model.state_dict(), arch="Unet", encoder="resnet18", mean=MEAN.tolist(), std=STD.tolist()),
               "weights/model_topo.pt")
json.dump(log, open("weights/train_log.json", "w"), indent=1)
print("done", time.time() - t0)
