"""Well-tuned model for the revision (ANALYSIS_PLAN_R1.md, section 5.3).

Batch normalization kept, full fine-tuning, ImageNet weights, single-channel stem
(channel mean of the pretrained filters), GPU augmentation that keeps occluded
pixels at exactly zero, label smoothing, AdamW + cosine with warm-up, mixed
precision, and the checkpoint with the best inner-validation macro-F1.
"""
import copy, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from core.seeding import set_seed

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT = dict(backbone="resnet50", lr=1e-4, epochs=40, batch=32, wd=1e-4,
               warmup=2, smoothing=0.1, size=224)


def _mono_stem(conv):
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, bias=conv.bias is not None)
    new.weight.data = conv.weight.data.mean(dim=1, keepdim=True)
    if conv.bias is not None:
        new.bias.data = conv.bias.data.clone()
    return new


def build_wt(backbone="resnet50", pretrained=True, n_classes=3):
    import torchvision.models as tvm
    if backbone == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.conv1 = _mono_stem(m.conv1)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        m.gradcam_layer = m.layer4
    elif backbone == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.features[0][0] = _mono_stem(m.features[0][0])
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        m.gradcam_layer = m.features[-1]
    else:
        raise ValueError(backbone)
    return m


def augment(x, gen):
    """Random affine (±10°, translate 5%, scale 0.9-1.1, zero fill), horizontal
    flip p=0.5, multiplicative gain 0.9-1.1. x: (B,1,H,W) on DEV."""
    b = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(b, generator=gen, device="cpu")
    ang = u(-10, 10) * math.pi / 180
    sc = u(0.9, 1.1)
    tx, ty = u(-0.1, 0.1), u(-0.1, 0.1)          # 5% of width = 0.1 in [-1,1] coords
    flip = (torch.rand(b, generator=gen) < 0.5).float() * -2 + 1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1).to(x.device)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gain = u(0.9, 1.1).to(x.device).view(b, 1, 1, 1)
    return x * gain


def inner_split(tr, labels, pids, frac=0.15):
    """Subject-grouped stratified inner validation split of a training fold: one
    fold of a round(1/frac) = 7-fold split, i.e. about 14% of the training subjects."""
    k = int(round(1 / frac))
    sgk = StratifiedGroupKFold(k, shuffle=True, random_state=0)
    a, b = next(sgk.split(tr, labels[tr], groups=pids[tr]))
    return tr[a], tr[b]


@torch.no_grad()
def _eval(net, x, y, batch=64):
    net.eval()
    P = []
    for s in range(0, len(x), batch):
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            P.append(net(x[s:s + batch]).float().argmax(1).cpu())
    p = torch.cat(P).numpy()
    return f1_score(y, p, average="macro")


def train_wt(tr, cond, seed, make_x, labels, pids, cfg):
    cfg = {**DEFAULT, **cfg}
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    fit, val = inner_split(tr, labels, pids)
    xf = make_x(fit, cond, cfg["size"]).to(DEV)
    yf = torch.from_numpy(labels[fit]).to(DEV)
    xv = make_x(val, cond, cfg["size"]).to(DEV)
    net = build_wt(cfg["backbone"]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_ep = math.ceil(len(fit) / cfg["batch"])
    total, warm = cfg["epochs"] * steps_ep, cfg["warmup"] * steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else
        0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    cnt = torch.bincount(yf, minlength=3).float()
    lossf = nn.CrossEntropyLoss(weight=(cnt.sum() / (3 * cnt.clamp(min=1))).to(DEV),
                                label_smoothing=cfg["smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    best, best_state, best_ep = -1.0, None, -1
    for ep in range(cfg["epochs"]):
        net.train()
        order = torch.randperm(len(fit), generator=gen)
        for s in range(0, len(fit), cfg["batch"]):
            bi = order[s:s + cfg["batch"]].to(DEV)
            xb = augment(xf[bi], gen)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                loss = lossf(net(xb), yf[bi])
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        f1v = _eval(net, xv, labels[val])
        if f1v > best:
            best, best_ep = f1v, ep
            best_state = copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    del xf, yf, xv
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return net, dict(cfg=cfg, inner_val_f1=float(best), best_epoch=best_ep)


def select_config(make_x, labels, pids, splits, seed=1):
    """Plan 5.3: 4 configurations, intact images, seed 1, every fold's training
    part; scored by mean INNER-validation macro-F1. Test folds are not touched."""
    cands = [dict(backbone=b, lr=lr) for b in ("resnet50", "efficientnet_b0")
             for lr in (1e-4, 3e-4)]
    rows = []
    for c in cands:
        f1s = []
        for k, (tr, _te) in enumerate(splits):
            _, info = train_wt(tr, "intact", seed, make_x, labels, pids, c)
            f1s.append(info["inner_val_f1"])
            print(f"    {c} fold {k}: inner-val F1 {info['inner_val_f1']:.4f} "
                  f"(best epoch {info['best_epoch']})", flush=True)
        rows.append((float(np.mean(f1s)), c, f1s))
        print(f"  {c}: mean inner-val F1 {np.mean(f1s):.4f}", flush=True)
    rows.sort(key=lambda r: -r[0])
    return rows[0][1], rows
