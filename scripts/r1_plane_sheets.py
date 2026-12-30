"""Contact sheets for imaging-plane labelling (ANALYSIS_PLAN_R1.md, section 7).

Slices are pre-grouped by k-means on downsampled images so that each sheet holds
mostly one plane, which makes labelling and spotting exceptions fast. Each tile
shows the slice (no mask overlay, no class) and its index.

  PYTHONPATH=. python scripts/r1_plane_sheets.py      -> /kaggle/working/plane_sheets/
"""
import os
import numpy as np
from PIL import Image, ImageDraw
import torch, torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

CACHE = os.environ.get("R1_CACHE", "/kaggle/working/cache/cheng_mat224.npz")
OUT = os.environ.get("R1_SHEETS", "/kaggle/working/plane_sheets")
TILE, COLS, ROWS = 96, 12, 10
os.makedirs(OUT, exist_ok=True)

imgs = np.load(CACHE)["images"]
x = torch.from_numpy(imgs).float()[:, None] / 255
feat = F.interpolate(x, (32, 32), mode="area").flatten(1).numpy()
z = PCA(40, random_state=0).fit_transform(feat)
cl = KMeans(16, n_init=10, random_state=0).fit_predict(z)
np.savetxt(os.path.join(OUT, "clusters.csv"),
           np.c_[np.arange(len(cl)), cl], fmt="%d", delimiter=",",
           header="index,cluster", comments="")

per = COLS * ROWS
n_sheets = 0
for c in range(16):
    members = np.where(cl == c)[0]
    for start in range(0, len(members), per):
        chunk = members[start:start + per]
        sheet = Image.new("L", (COLS * TILE, ROWS * TILE), 0)
        d = ImageDraw.Draw(sheet)
        for j, i in enumerate(chunk):
            t = Image.fromarray(imgs[i]).resize((TILE, TILE), Image.BILINEAR)
            r, q = divmod(j, COLS)
            sheet.paste(t, (q * TILE, r * TILE))
            d.rectangle([q * TILE, r * TILE, q * TILE + 30, r * TILE + 11], fill=0)
            d.text((q * TILE + 1, r * TILE), str(i), fill=255)
        sheet.save(os.path.join(OUT, f"c{c:02d}_{start // per:02d}.png"))
        n_sheets += 1
print(f"{len(imgs)} slices -> {n_sheets} sheets in {OUT} "
      f"(cluster sizes {np.bincount(cl).tolist()})")
