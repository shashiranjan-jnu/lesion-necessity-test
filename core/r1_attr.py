"""Attribution for the revision (ANALYSIS_PLAN_R1.md, section 8).

Per test image: Grad-CAM, SmoothGrad and integrated gradients with three
baselines (zero, Gaussian-blurred input, mean of 4 uniform-noise baselines);
target = predicted class, mask resized to model resolution (as in a6k). Also the
same maps from a randomly initialized copy of the architecture: its own scores
and the Spearman correlation with the trained maps (Adebayo et al. 2018).
"""
import math
import numpy as np
import torch, torch.nn.functional as F
from captum.attr import LayerGradCam, IntegratedGradients, NoiseTunnel, Saliency
from core import xai, model as M

DEV = "cuda" if torch.cuda.is_available() else "cpu"
METHODS = ("gradcam", "smoothgrad", "ig_zero", "ig_blur", "ig_noise")
BATCH = 16
IG_BATCH = int(__import__("os").environ.get("R1_IG_BATCH", "64"))   # memory only; no effect on values


def _layer(net, arch):
    if arch == "smallcnn":
        return net.last_conv
    if arch == "resnet18-l4b":
        return net.layer4
    return net.gradcam_layer


def _blur(x, sigma):
    k = 2 * math.ceil(3 * sigma) + 1
    ax = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))


def _maps(net, arch, x, target):
    """x: (B,1,H,W). Returns dict method -> (B,H,W) numpy."""
    out = {}
    lg = LayerGradCam(net, _layer(net, arch))
    a = lg.attribute(x, target=target, relu_attributions=True)
    out["gradcam"] = F.interpolate(a, size=x.shape[-2:], mode="bilinear",
                                   align_corners=False)[:, 0].detach().cpu().numpy()
    nt = NoiseTunnel(Saliency(net))
    out["smoothgrad"] = nt.attribute(x, target=target, nt_type="smoothgrad",
                                     nt_samples=16, nt_samples_batch_size=4, stdevs=0.15, abs=True)[:, 0].detach().cpu().numpy()
    ig = IntegratedGradients(net)
    out["ig_zero"] = ig.attribute(x, target=target, n_steps=32, internal_batch_size=IG_BATCH,
                                  baselines=torch.zeros_like(x))[:, 0].detach().cpu().numpy()
    sigma = 10 * x.shape[-1] / 224
    out["ig_blur"] = ig.attribute(x, target=target, n_steps=32, internal_batch_size=IG_BATCH,
                                  baselines=_blur(x, sigma))[:, 0].detach().cpu().numpy()
    gen = torch.Generator(device="cpu").manual_seed(0)
    acc = 0
    for _ in range(4):
        b = torch.rand(x.shape, generator=gen).to(x.device)
        acc = acc + ig.attribute(x, target=target, n_steps=32, internal_batch_size=IG_BATCH, baselines=b)[:, 0].detach().cpu().numpy()
    out["ig_noise"] = acc / 4
    return out


def _random_copy(arch, seed):
    from core.seeding import set_seed
    set_seed(1000 + seed)
    if arch == "smallcnn":
        net = M.build("smallcnn", in_size=128)
    elif arch == "resnet18-l4b":
        net = M.build("resnet18", pretrained=False, trainable="all")
    else:
        from core.r1_models import build_wt
        net = build_wt(getattr(_random_copy, "backbone", "resnet50"), pretrained=False)
    return net.to(DEV).eval()


def attribute_fold(net, te, arch, cond, make_x, labels, masks, seed=0, with_random=True):
    """Returns arrays keyed attr_<model>_<method>_<metric>, one value per test
    image, plus attr_rho_<method> (trained vs random maps)."""
    torch.use_deterministic_algorithms(False)      # captum backward hooks
    net = net.float().eval()
    rnd = _random_copy(arch, seed) if with_random else None
    size = make_x(te[:1], cond, 128 if arch == "smallcnn" else 224).shape[-1]
    whos = ("trained", "random") if with_random else ("trained",)
    res = {f"attr_{w}_{m}_{q}": [] for w in whos for m in METHODS
           for q in ("point", "energy", "iou")}
    if with_random:
        res.update({f"attr_rho_{m}": [] for m in METHODS})
    for s in range(0, len(te), BATCH):
        b = te[s:s + BATCH]
        x = make_x(b, cond, size).to(DEV)
        mk = (F.interpolate(torch.from_numpy(masks[b]).float()[:, None], (size, size),
                            mode="nearest")[:, 0].numpy() > 0.5).astype(np.uint8)
        maps = {}
        for who, model in [("trained", net)] + ([("random", rnd)] if with_random else []):
            with torch.no_grad():
                tgt = model(x).argmax(1)
            maps[who] = _maps(model, arch, x.clone().requires_grad_(True), tgt)
            for m in METHODS:
                for j in range(len(b)):
                    a = maps[who][m][j]
                    res[f"attr_{who}_{m}_point"].append(xai.pointing_game(a, mk[j]))
                    res[f"attr_{who}_{m}_energy"].append(xai.energy_in_mask(a, mk[j]))
                    res[f"attr_{who}_{m}_iou"].append(xai.iou_at_mask_area(a, mk[j]))
        for m in (METHODS if with_random else ()):
            for j in range(len(b)):
                res[f"attr_rho_{m}"].append(xai.rank_correlation(maps["trained"][m][j],
                                                                 maps["random"][m][j]))
    torch.use_deterministic_algorithms(True)
    return {k: np.asarray(v, dtype=np.float32) for k, v in res.items()}
