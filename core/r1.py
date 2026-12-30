"""Revision (R1) experiment engine. See ANALYSIS_PLAN_R1.md.

One function, run(), trains one (model, condition, fold, seed) and saves the
test-fold predictions to  OUT/<arch>/<cond>/f<k>_s<seed>.npz.  A run whose file
already exists (in OUT or in any RESUME folder) is skipped, so a Kaggle session
that stops can be restarted with the earlier outputs attached.

For SmallCNN and ResNet-18-GN the inputs, the order of random-number use and the
training loop are those of scripts/a6e_resnet_replication.py, so seeds 1-3
reproduce the submitted runs exactly.
"""
import os, json, time, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from core import model as M
from core.seeding import set_seed

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = os.environ.get("R1_CACHE", "/kaggle/working/cache/cheng_mat224.npz")
OUT = os.environ.get("R1_OUT", "/kaggle/working/r1")
RESUME = [p for p in os.environ.get("R1_RESUME", "").split(":") if p]

# ---------------------------------------------------------------- data
_D = np.load(CACHE, allow_pickle=False)
IMGS, MASKS, LABELS = _D["images"], _D["masks"], _D["labels"]
PIDS, RAW_PIDS = _D["pids"], _D["raw_pids"]
N = len(LABELS)

ARCHS = {
    "resnet18-l4b": dict(name="resnet18", size=224,
                         kw=dict(pretrained=True, trainable="layer4b")),
    "smallcnn":     dict(name="smallcnn", size=128, kw=dict(in_size=128)),
    "wt":           dict(name="wt", size=224, kw={}),   # well-tuned, see r1_models
}
EPOCHS, BATCH, LR, WD = 30, 32, 1e-3, 1e-4               # a6e recipe


def splits(groups="merged", subset=None, k=5):
    """Subject-grouped stratified folds. groups: 'merged' (209 subjects, as
    submitted) or 'raw' (233 session ids). subset: optional index array (planes).
    Returns list of (train_idx, test_idx) as GLOBAL indices."""
    idx = np.arange(N) if subset is None else np.asarray(subset)
    g = (PIDS if groups == "merged" else RAW_PIDS)[idx]
    sgk = StratifiedGroupKFold(k, shuffle=True, random_state=0)
    return [(idx[tr], idx[te]) for tr, te in sgk.split(IMGS[idx], LABELS[idx], groups=g)]


# ------------------------------------------------- derived inputs (224 grid)
def derangement(seed=0):
    """perm[i] = an image of a DIFFERENT subject, fixed (plan C4/C5)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    for _ in range(100):
        bad = np.where(PIDS[perm] == PIDS)[0]
        if len(bad) == 0:
            return perm
        swap = rng.permutation(N)[:len(bad)]
        perm[bad], perm[swap] = perm[swap], perm[bad].copy()
    raise RuntimeError("derangement failed")


PERM = derangement(0)
_PRE = {}


def _otsu(im):
    h, _ = np.histogram(im.ravel(), bins=64, range=(0, 1))
    p = h.astype(float) / max(h.sum(), 1)
    om = np.cumsum(p); mu = np.cumsum(p * np.arange(64))
    den = om * (1 - om); den[den == 0] = 1e-12
    return (np.argmax((mu[-1] * om - mu) ** 2 / den) + 0.5) / 64


def head_boxes():
    """Square head bounding box per slice on the 224 grid (plan C8)."""
    if "boxes" in _PRE:
        return _PRE["boxes"]
    from scipy import ndimage
    boxes = np.zeros((N, 4), int)
    for i in range(N):
        im = IMGS[i] / 255.0
        fg = im > _otsu(im)
        lab, n = ndimage.label(fg)
        if n:
            big = 1 + np.argmax(ndimage.sum(fg, lab, range(1, n + 1)))
            ys, xs = np.nonzero(lab == big)
        else:
            ys, xs = np.array([0, 223]), np.array([0, 223])
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        s = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        boxes[i] = [cy - s // 2, cx - s // 2, s, s]     # may extend past the frame
    _PRE["boxes"] = boxes
    return boxes


def _crop(arr, i, nearest):
    """Crop slice i of arr (224 grid) to its head box, zero padding, back to 224."""
    y, x, s, _ = head_boxes()[i]
    pad = 224
    a = np.pad(arr[i], pad)
    c = a[y + pad:y + pad + s, x + pad:x + pad + s].astype(np.float32)
    t = torch.from_numpy(c)[None, None]
    t = F.interpolate(t, (224, 224), mode="nearest" if nearest else "bilinear",
                      align_corners=None if nearest else False)
    return t[0, 0].numpy()


def cropped():
    if "crop" not in _PRE:
        ci = np.stack([_crop(IMGS, i, False) for i in range(N)]).clip(0, 255).astype(np.uint8)
        cm = (np.stack([_crop(MASKS, i, True) for i in range(N)]) > 0.5).astype(np.uint8)
        _PRE["crop"] = (ci, cm)
    return _PRE["crop"]


def inpainted():
    if "inp" not in _PRE:
        import cv2
        _PRE["inp"] = np.stack([cv2.inpaint(IMGS[i], MASKS[i], 5, cv2.INPAINT_TELEA)
                                for i in range(N)])
    return _PRE["inp"]


def _resize_img(a, size):
    x = torch.from_numpy(a).float().div_(255)[:, None]
    return F.interpolate(x, (size, size), mode="bilinear", align_corners=False)


def _resize_mask(m, size, dilate_px=0):
    m = torch.from_numpy(m).float()[:, None]
    if dilate_px:
        k = 2 * dilate_px + 1
        m = (F.max_pool2d(m, k, stride=1, padding=dilate_px) > 0).float()
    return (F.interpolate(m, (size, size), mode="nearest") > 0.5).float()


def make_x(idx, cond, size):
    """Model input for images idx under condition cond. Condition names:
    intact | occlude | occlude+<px> | tumor_only | shuffled | union | maskonly |
    inpaint | crop_intact | crop_occlude"""
    if cond in ("intact", "occlude", "tumor_only") or cond.startswith("occlude+"):
        # identical to a6e make_x
        x = _resize_img(IMGS[idx], size)
        if cond == "intact":
            return x
        d = int(cond.split("+")[1]) if "+" in cond else 0
        m = _resize_mask(MASKS[idx], size, d)
        return x * (1 - m) if cond != "tumor_only" else x * m
    if cond in ("shuffled", "union"):
        x = _resize_img(IMGS[idx], size)
        other = MASKS[PERM[idx]]
        m = other if cond == "shuffled" else np.maximum(MASKS[idx], other)
        return x * (1 - _resize_mask(m, size))
    if cond == "maskonly":
        return _resize_mask(MASKS[idx], size)
    if cond == "inpaint":
        return _resize_img(inpainted()[idx], size)
    if cond in ("crop_intact", "crop_occlude"):
        ci, cm = cropped()
        x = _resize_img(ci[idx], size)
        return x if cond == "crop_intact" else x * (1 - _resize_mask(cm[idx], size))
    raise ValueError(cond)


# ---------------------------------------------------------------- training
def _train_simple(tr, arch, cond, seed):
    """a6e training loop, unchanged."""
    set_seed(seed)
    cfg = ARCHS[arch]
    x = make_x(tr, cond, cfg["size"]).to(DEV)
    y = torch.from_numpy(LABELS[tr]).to(DEV)
    net = M.build(cfg["name"], **cfg["kw"]).to(DEV)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=LR, weight_decay=WD)
    cnt = torch.bincount(y, minlength=3).float()
    lossf = nn.CrossEntropyLoss(weight=(cnt.sum() / (3 * cnt.clamp(min=1))).to(DEV))
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH, shuffle=True)
    net.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            opt.zero_grad(); lossf(net(xb), yb).backward(); opt.step()
    del x, y
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return net


@torch.no_grad()
def predict(net, idx, arch, cond):
    net.eval()
    size = ARCHS[arch]["size"]
    P = []
    for s in range(0, len(idx), 64):
        b = idx[s:s + 64]
        with torch.autocast(DEV, enabled=(arch == "wt" and DEV == "cuda")):
            P.append(torch.softmax(net(make_x(b, cond, size).to(DEV)).float(), 1).cpu())
    return torch.cat(P).numpy()


def _done(path):
    rel = os.path.relpath(path, OUT)
    return os.path.exists(path) or any(os.path.exists(os.path.join(r, rel)) for r in RESUME)


def run(arch, cond, seeds, groups="merged", subset=None, tag=None, wt_cfg=None,
        attribution=False):
    """Train/test every fold x seed for one model and condition; save predictions.
    tag names the output folder (default: cond, plus '_raw' for raw groups)."""
    tag = tag or (cond + ("_raw" if groups == "raw" else ""))
    folder = os.path.join(OUT, arch, tag)
    os.makedirs(folder, exist_ok=True)
    sp = splits(groups, subset)
    for k, (tr, te) in enumerate(sp):
        for s in seeds:
            path = os.path.join(folder, f"f{k}_s{s}.npz")
            if _done(path):
                continue
            t0 = time.time()
            if arch == "wt":
                from core.r1_models import train_wt
                net, info = train_wt(tr, cond, s, make_x, LABELS, PIDS, wt_cfg or {})
            else:
                net, info = _train_simple(tr, arch, cond, s), {}
            prob = predict(net, te, arch, cond)
            pred = prob.argmax(1)
            acc = float((pred == LABELS[te]).mean())
            f1 = float(f1_score(LABELS[te], pred, average="macro"))
            extra = {}
            if attribution:
                from core.r1_attr import attribute_fold
                extra = attribute_fold(net, te, arch, cond, make_x, LABELS, MASKS,
                                       with_random=(attribution == "full"))
            np.savez_compressed(path, test_idx=te, prob=prob.astype(np.float16),
                                acc=acc, f1=f1, info=json.dumps(info), **extra)
            print(f"  {arch:<12} {tag:<14} fold {k} seed {s:>2}  acc {acc:.4f}  "
                  f"F1 {f1:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            del net
            if DEV == "cuda":
                torch.cuda.empty_cache()
    return folder
