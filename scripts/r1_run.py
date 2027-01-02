"""Revision (R1) runner. See ANALYSIS_PLAN_R1.md for what each phase is.

  PYTHONPATH=. python scripts/r1_run.py --phase A            # one phase
  PYTHONPATH=. python scripts/r1_run.py --phase A --archs smallcnn

Phases (brain collection):
  A  C0/C1 intact + occluded, seeds 1-10; C2 tumor only, seeds 1-3; attribution
     on intact and tumor-only seeds 1-3              [smallcnn, resnet18-l4b]
  B  C3 dilation 5/10/20/30, C4 shuffled, C5 union, C6 mask only, C7 inpaint,
     C8 head-cropped intact/occluded, seeds 1-3      [smallcnn, resnet18-l4b]
  C  C9 unmerged identifiers: intact/occluded/tumor only, seeds 1-3
  S  well-tuned model selection (plan 5.3)  -> R1_OUT/wt_config.json
  W  well-tuned model: every condition of A, B and C
  P  C10 within-plane training (needs planes.csv), all three models

Outputs: R1_OUT (default /kaggle/working/r1)/<arch>/<condition>/f<k>_s<seed>.npz
Restart a stopped phase with earlier outputs attached:  R1_RESUME=/kaggle/input/<x>/r1
"""
import argparse, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--phase", required=True, choices=list("ABCSWP"))
ap.add_argument("--archs", default="smallcnn,resnet18-l4b")
ap.add_argument("--planes", default="planes.csv")
a = ap.parse_args()

from core import r1
from core.seeding import env_report

print("R1 runner | phase", a.phase, "|", env_report(), flush=True)
print(f"  {r1.N} slices, {len(set(r1.PIDS))} subjects, {len(set(r1.RAW_PIDS))} sessions",
      flush=True)
S10, S3 = list(range(1, 11)), [1, 2, 3]
B_CONDS = ["occlude+5", "occlude+10", "occlude+20", "occlude+30", "shuffled",
           "union", "maskonly", "inpaint", "crop_intact", "crop_occlude"]
WT_CFG_PATH = os.path.join(r1.OUT, "wt_config.json")


def wt_cfg():
    repo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "r1", "wt_config.json")     # committed after phase S
    for p in [WT_CFG_PATH] + [os.path.join(r, "wt_config.json") for r in r1.RESUME] + [repo]:
        if os.path.exists(p):
            return json.load(open(p))["config"]
    sys.exit("wt_config.json not found: run phase S first (or attach its output)")


def phase_A(arch, cfg=None):
    # attribution (plan section 8 + amendment A1): seeds 1-3 for smallcnn and
    # resnet18-l4b, seed 1 for wt; random-init maps for the intact condition only
    att = [1] if arch == "wt" else S3
    rest = [s for s in S3 if s not in att]
    r1.run(arch, "intact", att, wt_cfg=cfg, attribution="full")
    r1.run(arch, "intact", rest + S10[3:], wt_cfg=cfg)
    r1.run(arch, "occlude", S10, wt_cfg=cfg)
    r1.run(arch, "tumor_only", att, wt_cfg=cfg, attribution="trained")
    r1.run(arch, "tumor_only", rest, wt_cfg=cfg)


def phase_B(arch, cfg=None):
    for c in B_CONDS:
        r1.run(arch, c, S3, wt_cfg=cfg)


def phase_C(arch, cfg=None):
    for c in ("intact", "occlude", "tumor_only"):
        r1.run(arch, c, S3, groups="raw", wt_cfg=cfg)


def phase_P(arch, cfg=None):
    import pandas as pd
    lab = pd.read_csv(a.planes)                       # columns: index, plane
    plane = np.empty(r1.N, dtype=object)
    plane[lab["index"].values] = lab["plane"].values
    assert not pd.isna(plane).any(), "planes.csv must label every slice"
    for p in ("axial", "coronal", "sagittal"):
        sub = np.where(plane == p)[0]
        for c in ("intact", "occlude"):
            r1.run(arch, c, S3, subset=sub, tag=f"plane_{p}_{c}", wt_cfg=cfg)


t0 = time.time()
if a.phase == "S":
    from core.r1_models import select_config
    best, rows = select_config(r1.make_x, r1.LABELS, r1.PIDS, r1.splits())
    os.makedirs(r1.OUT, exist_ok=True)
    json.dump({"config": best, "candidates": [
        {"config": c, "mean_inner_val_f1": m, "per_fold": f} for m, c, f in rows]},
        open(WT_CFG_PATH, "w"), indent=2)
    print("selected:", best, "->", WT_CFG_PATH)
elif a.phase == "W":
    cfg = wt_cfg()
    from core import r1_attr
    r1_attr._random_copy.backbone = cfg["backbone"]
    print("well-tuned config:", cfg, flush=True)
    phase_A("wt", cfg); phase_B("wt", cfg); phase_C("wt", cfg)
else:
    fn = {"A": phase_A, "B": phase_B, "C": phase_C, "P": phase_P}[a.phase]
    archs = a.archs.split(",")
    if a.phase == "P" and "wt" not in archs:
        archs = archs + ["wt"]
    for arch in archs:
        print(f"\n=== {arch}", flush=True)
        fn(arch, wt_cfg() if arch == "wt" else None)
print(f"\nphase {a.phase} finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
