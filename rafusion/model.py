"""U-Net (ResNet-18) crack segmentation: loading and tiled inference (Section 3.1)."""
import numpy as np, torch
import segmentation_models_pytorch as smp
from PIL import Image


def load(path, threads=4):
    torch.set_num_threads(threads)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = getattr(smp, ck["arch"])(ck["encoder"], encoder_weights=None, classes=1)
    m.load_state_dict(ck["state"]); m.eval()
    return m, torch.tensor(ck["mean"]).view(1, 3, 1, 1), torch.tensor(ck["std"]).view(1, 3, 1, 1)


def predict(model, mean, std, img, long_side=2000, tile=448, stride=384):
    """Crack probability map of a PIL image resized to `long_side` px; overlapping tiles are averaged."""
    sc = min(1.0, long_side / max(img.size))
    if sc != 1.0:
        img = img.resize((int(img.width * sc), int(img.height * sc)), Image.BILINEAR)
    a = torch.tensor(np.asarray(img.convert("RGB"))).permute(2, 0, 1).float()[None] / 255.
    a = (a - mean) / std
    H, W = a.shape[2:]
    prob, cnt = torch.zeros(H, W), torch.zeros(H, W)
    ys = list(range(0, max(H - tile, 0) + 1, stride)); xs = list(range(0, max(W - tile, 0) + 1, stride))
    if ys[-1] != H - tile: ys.append(H - tile)
    if xs[-1] != W - tile: xs.append(W - tile)
    with torch.no_grad():
        for y in ys:
            p = torch.sigmoid(model(torch.cat([a[:, :, y:y + tile, x:x + tile] for x in xs])))[:, 0]
            for x, pp in zip(xs, p):
                prob[y:y + tile, x:x + tile] += pp; cnt[y:y + tile, x:x + tile] += 1
    return (prob / cnt).numpy()
