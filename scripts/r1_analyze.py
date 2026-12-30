"""Revision (R1) analysis, exactly as fixed in ANALYSIS_PLAN_R1.md.

  python scripts/r1_analyze.py --runs <dir with r1 outputs> --cache <cheng_mat224.npz>
                               [--planes planes.csv] --out results/r1

Writes contrasts.csv (every contrast: Δ, two-stage and subject-only 95% intervals,
verdicts at δ = 2/3/5, bootstrap p, Holm-adjusted p), conditions.csv (accuracy
and macro-F1 per condition), variance.csv, reconciliation.csv, attribution.csv,
plane tables when planes.csv is given, and summary.json.
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

DELTA, SENS, B, SEED = 3.0, (2.0, 5.0), 5000, 0
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--planes", default=None)
ap.add_argument("--out", default="results/r1")
ap.add_argument("--boot", type=int, default=B)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
D = np.load(a.cache, allow_pickle=False)
LABELS, PIDS, RAW = D["labels"], D["pids"], D["raw_pids"]
N = len(LABELS)
PLANE = None
if a.planes:
    pl = pd.read_csv(a.planes)
    PLANE = np.empty(N, dtype=object); PLANE[pl["index"].values] = pl["plane"].values


# ------------------------------------------------------------------ loading
def load(arch, tag):
    """-> dict(seeds, fold[N] (-1 = not tested), C[N,S] correctness (nan untested),
    f1[fold][seed], acc[fold][seed], attr{key: [N,S]})"""
    files = sorted(glob.glob(os.path.join(a.runs, arch, tag, "f*_s*.npz")))
    if not files:
        return None
    seeds = sorted({int(f.rsplit("_s", 1)[1][:-4]) for f in files})
    folds = sorted({int(os.path.basename(f)[1:].split("_")[0]) for f in files})
    C = np.full((N, len(seeds)), np.nan); fold = np.full(N, -1)
    P = np.full((N, len(seeds)), -1)
    f1 = {k: {} for k in folds}; acc = {k: {} for k in folds}; attr = {}
    for f in files:
        k = int(os.path.basename(f)[1:].split("_")[0]); s = int(f.rsplit("_s", 1)[1][:-4])
        j = seeds.index(s); z = np.load(f)
        te = z["test_idx"]; pred = z["prob"].astype(np.float32).argmax(1)
        C[te, j] = (pred == LABELS[te]); P[te, j] = pred; fold[te] = k
        f1[k][s] = float(z["f1"]); acc[k][s] = float(z["acc"])
        for key in z.files:
            if key.startswith("attr_"):
                attr.setdefault(key, np.full((N, len(seeds)), np.nan))[te, j] = z[key]
    return dict(seeds=seeds, fold=fold, C=C, P=P, f1=f1, acc=acc, attr=attr, n_files=len(files))


def complete(r, seeds):
    """True if every fold has every one of these seeds."""
    return all(all(s in r["f1"][k] for s in seeds) for k in r["f1"])


# ------------------------------------------------------------------ bootstrap
def two_stage(ra, rb, seeds, groups, mask=None, boot=None, rng_seed=SEED, resample_seeds=True):
    """Paired Δ = A(a) - A(b) in accuracy points with a two-stage bootstrap:
    subjects with replacement, and seeds with replacement within each fold
    (same draw for both conditions). resample_seeds=False gives the subject-only
    interval of the first submission."""
    boot = boot or a.boot
    ja = [ra["seeds"].index(s) for s in seeds]; jb = [rb["seeds"].index(s) for s in seeds]
    Ca, Cb = ra["C"][:, ja], rb["C"][:, jb]
    use = (ra["fold"] >= 0) & (rb["fold"] >= 0)
    if mask is not None:
        use &= mask
    idx = np.where(use)[0]
    Ca, Cb, fold = Ca[idx], Cb[idx], ra["fold"][idx]
    assert (fold == rb["fold"][idx]).all(), "conditions do not share folds"
    g_codes, g = np.unique(groups[idx], return_inverse=True)
    G = len(g_codes); n_g = np.bincount(g, minlength=G).astype(float)
    obs = float(np.mean(Ca.mean(1) - Cb.mean(1)) * 100)
    rng = np.random.default_rng(rng_seed)
    S = len(seeds); folds = np.unique(fold)
    out = np.empty(boot)
    for b in range(boot):
        if resample_seeds:
            d = np.empty(len(idx))
            for k in folds:
                sel = fold == k
                ss = rng.integers(0, S, S)
                d[sel] = Ca[sel][:, ss].mean(1) - Cb[sel][:, ss].mean(1)
        else:
            d = Ca.mean(1) - Cb.mean(1)
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        sum_g = np.bincount(g, weights=d, minlength=G)
        out[b] = (w @ sum_g) / (w @ n_g) * 100
    lo, hi = np.percentile(out, [2.5, 97.5])
    p = float(min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean())))
    return obs, float(lo), float(hi), p, len(idx), G


def verdict_nec(lo, hi, d=DELTA):
    if lo > -d and hi < d:
        return "not necessary (loss < δ detectable)" if hi < 0 else "not necessary"
    if hi < 0:
        return "necessary (loss > δ)" if hi < -d else "necessary"
    return "inconclusive"


def verdict_suf(lo, hi, d=DELTA):
    if lo > -d:
        return "sufficient"
    if hi < 0 and lo <= -d:
        return "not sufficient"
    return "inconclusive"


def verdict_eq(lo, hi, d=DELTA):
    """Control contrasts (not a necessity or sufficiency question): the same
    thresholds as section 2, in neutral words."""
    if lo > -d and hi < d:
        return "equivalent within ±δ"
    if hi < 0:
        return "lower by > δ" if hi < -d else "lower"
    if lo > 0:
        return "higher by > δ" if lo > d else "higher"
    return "inconclusive"


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ main
ARCHS = [d for d in ("smallcnn", "resnet18-l4b", "wt") if os.path.isdir(os.path.join(a.runs, d))]
S10, S3 = list(range(1, 11)), [1, 2, 3]
SECONDARY = [  # (label, condition, reference, kind, groups)
    ("tumor only vs intact", "tumor_only", "intact", "suf", "merged"),
    ("occluded +5 px vs intact", "occlude+5", "intact", "nec", "merged"),
    ("occluded +10 px vs intact", "occlude+10", "intact", "nec", "merged"),
    ("occluded +20 px vs intact", "occlude+20", "intact", "nec", "merged"),
    ("occluded +30 px vs intact", "occlude+30", "intact", "nec", "merged"),
    ("inpainted vs intact", "inpaint", "intact", "nec", "merged"),
    ("shuffled-mask vs intact", "shuffled", "intact", "eq", "merged"),
    ("union-mask vs occluded", "union", "occlude", "eq", "merged"),
    ("mask only vs occluded", "maskonly", "occlude", "eq", "merged"),
    ("head-cropped occluded vs head-cropped intact", "crop_occlude", "crop_intact", "nec", "merged"),
    ("head-cropped intact vs intact", "crop_intact", "intact", "eq", "merged"),
    ("occluded vs intact, unmerged ids", "occlude_raw", "intact_raw", "nec", "raw"),
    ("tumor only vs intact, unmerged ids", "tumor_only_raw", "intact_raw", "suf", "raw"),
]
rows, cond_rows, var_rows, rec_rows, attr_rows, plane_rows = [], [], [], [], [], []

for arch in ARCHS:
    cache = {}
    def R(tag):
        if tag not in cache:
            cache[tag] = load(arch, tag)
        return cache[tag]

    # conditions table
    for tag in sorted(os.listdir(os.path.join(a.runs, arch))):
        r = R(tag)
        if r is None:
            continue
        per_fold_f1 = [np.mean(list(v.values())) for v in r["f1"].values()]
        per_fold_acc = [np.mean(list(v.values())) for v in r["acc"].values()]
        cond_rows.append(dict(model=arch, condition=tag, seeds=len(r["seeds"]),
                              runs=r["n_files"],
                              pooled_acc=float(np.nanmean(np.nanmean(r["C"], 1)[r["fold"] >= 0])),
                              acc_mean=np.mean(per_fold_acc), acc_sd=np.std(per_fold_acc),
                              f1_mean=np.mean(per_fold_f1), f1_sd=np.std(per_fold_f1)))

    def contrast(label, ca, cb, kind, groups, seeds, family, mask=None, extra=None):
        ra, rb = R(ca), R(cb)
        if ra is None or rb is None or not (complete(ra, seeds) and complete(rb, seeds)):
            return
        gr = PIDS if groups == "merged" else RAW
        obs, lo, hi, p, n, G = two_stage(ra, rb, seeds, gr, mask)
        _, lo1, hi1, _, _, _ = two_stage(ra, rb, seeds, gr, mask, resample_seeds=False)
        vf = {"nec": verdict_nec, "suf": verdict_suf, "eq": verdict_eq}[kind]
        row = dict(model=arch, family=family, contrast=label, condition=ca, reference=cb,
                   kind=kind, seeds=len(seeds), images=n, groups=G, delta_pts=obs,
                   ci_lo=lo, ci_hi=hi, ci_subject_only_lo=lo1, ci_subject_only_hi=hi1,
                   p_boot=p, verdict=vf(lo, hi), verdict_d2=vf(lo, hi, 2.0),
                   verdict_d5=vf(lo, hi, 5.0))
        row.update(extra or {})
        rows.append(row)

    # primary: occluded vs intact, seeds 1-10 (also 1-3 for comparison with the submission)
    contrast("occluded vs intact", "occlude", "intact", "nec", "merged", S10, "primary")
    contrast("occluded vs intact (seeds 1-3, as submitted)", "occlude", "intact", "nec",
             "merged", S3, "check")
    for lab, ca, cb, kind, gr in SECONDARY:
        contrast(lab, ca, cb, kind, gr, S3, "secondary")

    # plane-stratified (from C0/C1 predictions) and within-plane training (C10)
    if PLANE is not None:
        for p in ("axial", "coronal", "sagittal"):
            contrast(f"occluded vs intact, {p} slices (stratified)", "occlude", "intact",
                     "nec", "merged", S10, "secondary", mask=(PLANE == p), extra=dict(plane=p))
            contrast(f"occluded vs intact, trained within {p}", f"plane_{p}_occlude",
                     f"plane_{p}_intact", "nec", "merged", S3, "secondary", extra=dict(plane=p))

    # variance decomposition, intact, 10 seeds
    r = R("intact")
    if r is not None and complete(r, S10):
        tab = np.array([[r["f1"][k][s] for s in S10] for k in sorted(r["f1"])])
        K, S = tab.shape; grand = tab.mean()
        msb = S * ((tab.mean(1) - grand) ** 2).sum() / (K - 1)
        msw = ((tab - tab.mean(1, keepdims=True)) ** 2).sum() / (K * (S - 1))
        var_rows.append(dict(model=arch, seeds=S, partition_sd=np.sqrt(max(0, (msb - msw) / S)) * 100,
                             seed_sd=np.sqrt(msw) * 100))
        # reconciliation: single seed (seed 1) vs pooled seeds 1-3 and 1-10
        for name, ss in (("seed 1 only", [1]), ("seeds 1-3 pooled", S3), ("seeds 1-10 pooled", S10)):
            j = [r["seeds"].index(s) for s in ss]
            accs = [np.mean([r["acc"][k][s] for s in ss]) for k in sorted(r["acc"])]
            f1s = [np.mean([r["f1"][k][s] for s in ss]) for k in sorted(r["f1"])]
            rec_rows.append(dict(model=arch, runs=name, acc_mean=np.mean(accs) * 100,
                                 acc_sd=np.std(accs) * 100, f1_mean=np.mean(f1s),
                                 f1_sd=np.std(f1s),
                                 pooled_acc=float(np.nanmean(r["C"][:, j].mean(1))) * 100))

    # attribution
    for tag in ("intact", "tumor_only"):
        r = R(tag)
        if r is None or not r["attr"]:
            continue
        for key, M in r["attr"].items():
            parts = key.split("_")          # attr_<who>_<method...>_<metric> or attr_rho_<method>
            v = np.nanmean(M[r["fold"] >= 0])
            n_img = int(np.isfinite(M).any(1).sum())
            attr_rows.append(dict(model=arch, condition=tag, key=key[5:], mean=float(v),
                                  images=n_img))

# Holm within each model's secondary family
df = pd.DataFrame(rows)
if len(df):
    df["p_holm"] = np.nan
    for arch, sub in df[df.family == "secondary"].groupby("model"):
        df.loc[sub.index, "p_holm"] = holm(sub.p_boot.values)
    df.to_csv(os.path.join(a.out, "contrasts.csv"), index=False)
pd.DataFrame(cond_rows).to_csv(os.path.join(a.out, "conditions.csv"), index=False)
pd.DataFrame(var_rows).to_csv(os.path.join(a.out, "variance.csv"), index=False)
pd.DataFrame(rec_rows).to_csv(os.path.join(a.out, "reconciliation.csv"), index=False)
pd.DataFrame(attr_rows).to_csv(os.path.join(a.out, "attribution.csv"), index=False)
if PLANE is not None:
    ct = pd.crosstab(pd.Series(LABELS).map({0: "glioma", 1: "meningioma", 2: "pituitary"}),
                     pd.Series(PLANE, name="plane"))
    ct.to_csv(os.path.join(a.out, "class_by_plane.csv"))
json.dump(dict(delta=DELTA, sensitivity=SENS, boot=a.boot, archs=ARCHS,
               n_contrasts=len(df)), open(os.path.join(a.out, "summary.json"), "w"), indent=2)
pd.set_option("display.width", 200)
if len(df):
    print(df[["model", "family", "contrast", "delta_pts", "ci_lo", "ci_hi", "verdict",
              "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print("wrote", a.out)
