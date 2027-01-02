# Revision run, Phase A (Kaggle, Tesla T4, torch 2.11.0+cu130, 9.89 h)

Produced by `scripts/r1_run.py --phase A` at commit e3fafd6, under
`ANALYSIS_PLAN_R1.md` (fa659d8) and its amendment A1. Nothing here was edited.

- `runs/<model>/<condition>/f<fold>_s<seed>.npz`: test indices, class
  probabilities (float16), accuracy, macro-F1, run info and per-image attribution
  scores. No images or masks are stored.
- `phaseA.log`: console log of the run.
- `analysis/`: output of
  `python scripts/r1_analyze.py --runs results/r1/phaseA/runs --boot 5000`
  (contrasts, conditions, variance, reconciliation, attribution).
- `SHA256_phaseA_zip.txt`: hash of the zip downloaded from Kaggle.

These are interim results: the final analysis runs once all phases are in.
