# Imaging-plane labels (`planes.csv`)

The Cheng et al. (figshare) `.mat` files do not record the imaging plane. This file
labels each of the 3,064 slices (row order of `core/data_mat.build_cache`) as axial,
coronal or sagittal, following section 7 of `ANALYSIS_PLAN_R1.md`. It was made
before any plane-dependent analysis was run.

Procedure
1. Consecutive slices of the same session were grouped into runs: a new run starts
   at a change of session or where the correlation between neighbouring 64 x 64
   slices falls below 0.5 (723 runs). One slice per run was labelled by eye; 27
   runs (86 slices) were marked uncertain.
2. A small CNN trained on these labels with subject-grouped five-fold
   cross-validation agreed with 2,938 of 2,978 labelled slices (98.66%).
3. Every slice of the 22 runs with a disagreement and the 27 uncertain runs (190
   slices) was inspected at full size; 12 labels changed and all 86 uncertain
   slices received a label. Five remained hard to call (flag `unresolved`).
4. The author checked, by eye, the 193 re-inspected or disputed slices (set A)
   and a random 10% of all slices (306, numpy default_rng(0); set B): all 499
   labels were confirmed, including the five `unresolved` ones.

Counts: axial 994, coronal 1,045, sagittal 1,025. Published counts for this
collection are about 990-994 axial, 1,045-1,047 coronal and 1,025-1,027 sagittal.

Columns: `index`, `plane`, `label_source` (visual_run / reinspected),
`consecutive_run`, `unresolved`, `author_check` (A / B / none), `author_agreed`.
Images in this dataset are stored transposed relative to radiological display.
