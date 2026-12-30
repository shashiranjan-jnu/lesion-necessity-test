# Running the revision experiments on Kaggle

Notebook settings: **Accelerator GPU T4 x1** (or P100), **Internet on**,
**Persistence: Files only**. Input dataset: the Cheng `.mat` collection
(`rashashi/cheng-tumor-mat`).

## Cells (same in every session)

```python
# Cell 1 - environment
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
!pip install -q opacus captum h5py scipy opencv-python-headless

# Cell 2 - code
!rm -rf /tmp/code && git clone --depth 1 https://github.com/shashiranjan-jnu/lesion-necessity-test.git /tmp/code
import sys; sys.path.insert(0, "/tmp/code")

# Cell 3 - brain cache (~4 min)
from core import data_mat; data_mat.build_cache()
```

## Order of work

| Step | Cell 4 | GPU time (estimate) | Download afterwards |
|---|---|---|---|
| 1 | `!cd /tmp/code && PYTHONPATH=. python scripts/r1_plane_sheets.py` | none (CPU, ~2 min) | `/kaggle/working/plane_sheets/` (zip) **and** `/kaggle/working/cache/cheng_mat224.npz` |
| 2 | `!cd /tmp/code && PYTHONPATH=. python scripts/r1_run.py --phase A 2>&1 \| tee /kaggle/working/phaseA.log` | 6-9 h | `/kaggle/working/r1/` + log |
| 3 | `... --phase B ...` | 5-7 h | same |
| 4 | `... --phase C ...` | 1-2 h | same |
| 5 | `... --phase S ...` | 2-3 h | `r1/wt_config.json` |
| 6 | `... --phase W ...` | 12-18 h (split over sessions) | same |
| 7 | `... --phase P ...` (after `planes.csv` is in the repo) | 3-5 h | same |

Replace `A` by the phase letter and `phaseA.log` by a matching name.
If a phase stops with `CUDA out of memory` during attribution, add
`os.environ["R1_IG_BATCH"] = "16"` before Cell 4 and run the same phase again.
This changes only how many integrated-gradient steps go through the GPU at once,
not the values.

## If a session stops (12 h limit)

Nothing is lost: every finished run is a file under `/kaggle/working/r1/`.

1. Download `/kaggle/working/r1/` as a zip, or save the notebook version.
2. Create a Kaggle dataset from that folder (e.g. `r1-partial`) and attach it as
   an input to the next session.
3. Before Cell 4 add: `os.environ["R1_RESUME"] = "/kaggle/input/r1-partial/r1"`
   (several folders: separate with `:`).
4. Run the same phase again: finished runs are skipped.

## Sending results back

Zip `/kaggle/working/r1/` and the `*.log` files after each phase and upload them
in the chat. Phase W needs `wt_config.json` from phase S: if S ran in another
session, attach that output with `R1_RESUME` as above.
