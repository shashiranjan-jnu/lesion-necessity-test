# Analysis plan for the revision (R1)

Manuscript JDIM-D-26-05051, *A Lesion-Necessity Test for Public Imaging
Benchmarks: Brain Tumor MRI Classification Without the Tumor*.

This plan was written and committed **before any experiment of the revision was
run**. The commit time on GitHub is the record of that. Results of the first
submission (Tables 1–8 of the submitted manuscript, `results/brain/`,
`results/ham/`) were known when the plan was written; nothing below was chosen by
looking at new results. Any deviation from this plan will be reported in the
revised manuscript and the response to reviewers, with its reason.

## 1. Quantities

- Pooled accuracy `A(f)` of a condition: per-image correctness averaged over the
  seeds that were run, then averaged over all images (manuscript Eq. 2).
- Necessity contrast `Δ− = A(occluded) − A(intact)`; sufficiency contrast
  `Δ+ = A(tumor only) − A(intact)`. Units: accuracy points (percentage points).
- Macro-F1 is reported beside accuracy for every condition. Decisions use
  accuracy only.

## 2. Equivalence margin and three-way verdict

- **Margin δ = 3.0 accuracy points.** Fixed here. δ = 2.0 and δ = 5.0 are reported
  as sensitivity analyses only; they do not change the primary verdict.
- With `[ℓ, u]` the 95% interval of section 3:
  - **Not necessary**: `ℓ(Δ−) > −δ` and `u(Δ−) < +δ` (the interval lies inside the
    margin). If in addition `u(Δ−) < 0`, it is reported as "not necessary, with a
    detectable loss smaller than δ".
  - **Necessary**: `u(Δ−) < 0` and the interval is not inside the margin. If
    `u(Δ−) < −δ` it is reported as "necessary, loss larger than δ".
  - **Inconclusive**: every other case. An underpowered test therefore yields
    "inconclusive", never "not necessary".
  - Sufficiency mirrors this: **sufficient** if `ℓ(Δ+) > −δ`; **not sufficient** if
    `u(Δ+) < 0` and `ℓ(Δ+) ≤ −δ`; otherwise inconclusive.
- A 95% interval inside ±δ is equivalent to two one-sided tests at α = 0.025 each,
  which is stricter than the conventional 90% interval (α = 0.05). This is
  deliberate.

## 3. Interval that includes retraining variance

Two-stage paired bootstrap, B = 5000 replicates, percentile 95% interval, fixed
seed 0:

1. Resample the subjects (209 brain subjects; 840 lesions for HAM10000) with
   replacement.
2. Independently within each fold, resample the trained seeds with replacement
   (S seeds → S draws). The same resampled seed indices are used for both
   conditions of a contrast, because conditions share folds and seeds.
3. Recompute seed-averaged correctness per image, the subject-weighted mean
   difference, and Δ.

The subject-only interval of the first submission is also reported for
comparison.

## 4. Seeds and folds

- Folds: `StratifiedGroupKFold(5, shuffle=True, random_state=0)` on subjects, as
  in the first submission.
- **Headline contrast (intact vs occluded): seeds 1–10** for all three models.
  Seeds 1–3 reproduce the submitted runs exactly (training is deterministic).
- Every other condition: seeds 1–3.

## 5. Models

1. **SmallCNN** (0.24M, from scratch, 128 px) — unchanged.
2. **ResNet-18-GN** (layer4b trainable, 224 px) — unchanged.
3. **Well-tuned model** (new, reviewer 3 point 1). Batch normalization kept, full
   fine-tuning, 224 px, ImageNet weights, single-channel stem from the channel
   mean of the pretrained filters. Augmentation: random affine (±10°, translate
   5%, scale 0.9–1.1, zero fill), horizontal flip p = 0.5, multiplicative gain
   0.9–1.1 (keeps occluded pixels at exactly zero). Loss: cross-entropy with
   class weights and label smoothing 0.1. AdamW, weight decay 1e-4, cosine
   schedule with 2 warm-up epochs, 40 epochs, batch 32, mixed precision.
   - **Selection, done once before any occlusion run**: candidates ResNet-50 and
     EfficientNet-B0, each at learning rate 1e-4 and 3e-4 (4 configurations).
     Each is trained on the intact images of every fold's training part with
     seed 1, and scored by macro-F1 on an inner validation split (15% of the
     training subjects, subject-grouped, stratified, fixed seed 0). The
     configuration with the best mean inner-validation macro-F1 is fixed for
     every condition. **Test folds are never used for selection.**
   - In every run the checkpoint with the best inner-validation macro-F1 is the
     one evaluated on the test fold.
   - The model is reported whatever accuracy it reaches; there is no target that
     triggers further tuning.

## 6. Conditions (brain collection)

Each is run for all three models unless stated.

| Id | Condition | Seeds |
|---|---|---|
| C0 | intact | 1–10 |
| C1 | occluded (own mask) | 1–10 |
| C2 | tumor only | 1–3 |
| C3 | occluded, dilation 5, 10, 20, 30 px (224 grid) | 1–3 |
| C4 | shuffled-mask occlusion: another subject's mask applied to the intact image (fixed derangement, seed 0, no mask from the same subject) | 1–3 |
| C5 | union occlusion: own mask ∪ another subject's mask (same derangement) | 1–3 |
| C6 | mask only: binary mask as the sole input | 1–3 |
| C7 | inpainted occlusion: tumor filled by OpenCV Telea inpainting, radius 5 px | 1–3 |
| C8 | head-cropped intact and head-cropped occluded: each slice cropped to the bounding box of the head (Otsu foreground of the intact slice, largest component), padded to square with zeros, resized | 1–3 |
| C9 | unmerged identifiers: C0, C1, C2 with the 233 session identifiers as groups (folds rebuilt the same way) | 1–3 |
| C10 | within-plane training: C0 and C1 trained and tested inside each imaging plane, subject-grouped stratified 5-fold within the plane | 1–3 |

Pre-specified comparisons: C1, C2, C3, C7, C8-occluded vs their intact
counterparts (C0 or C8-intact); C4 vs C0; C5 vs C1; C6 vs C1.

## 7. Imaging plane labels (reviewer 3 point 3)

The collection does not record the plane. Procedure:

1. Export every slice as a thumbnail, in contact sheets labelled by index only.
2. Assign axial, coronal or sagittal to every slice from the sheets.
3. Train a small plane classifier on these labels with subject-grouped 5-fold
   cross-validation; re-inspect every slice where its prediction disagrees with
   the label.
4. The authors check all re-inspected slices and a random 10% sample (seed 0);
   agreement is reported.
5. Labels are released in this repository. Totals are compared with published
   counts (about 990–994 axial, 1,045–1,047 coronal, 1,025–1,027 sagittal).

Analyses: class × plane table; necessity contrast stratified by plane from C0/C1
predictions (plane-weighted overall estimate plus per-plane intervals); C10;
geometric surrogate (four head-outline scalars, logistic regression) within each
plane and with plane indicators added.

## 8. Attribution (reviewer 7)

All test images of all 5 folds, seeds 1–3, for the intact, tumor-only and
randomly initialized models of SmallCNN and ResNet-18-GN, and for the intact and
tumor-only well-tuned model. Methods: Grad-CAM, SmoothGrad, integrated gradients
with three baselines (zero; Gaussian-blurred input, σ = 10 px at 224;
mean of 4 uniform-noise baselines). Metrics: pointing game, energy in mask, IoU
at mask area. The zero-baseline integrated-gradients positive control is reported
as an artifact, not as evidence.

## 9. Statistics and multiplicity

- Wilcoxon tests are removed.
- Primary contrast: C1 vs C0, one per model, judged by the verdict of section 2
  with no adjustment (one pre-specified primary hypothesis per model).
- Every other comparison is secondary: two-sided bootstrap p-value against zero
  (`2·min(P(Δ*≤0), P(Δ*≥0))`), Holm-adjusted within each model's family of
  secondary comparisons; intervals unadjusted and labelled as such.
- Variance decomposition (fold vs seed) is repeated with 10 seeds.
- The single-seed baselines of Section 3.1 and the pooled results are reported
  side by side in accuracy and macro-F1 (reviewer 7).

## 10. What will be reported

Every condition and model listed here, whatever its outcome. If the well-tuned
model or a plane stratum gives "necessary" or "inconclusive", the title, abstract
and conclusions are revised to match.

## Amendment A1 (30 December 2026, before any revision experiment was run)

Section 8 is narrowed for compute, before any run: a test on this machine put
attribution for the well-tuned ResNet-50 at roughly 15-17 GPU hours if done in
full. (1) Maps from the randomly initialized copy, and their rank correlation with
the trained maps, are computed for the intact condition only. (2) For the
well-tuned model, attribution uses seed 1 on every test image of every fold.
SmallCNN and ResNet-18-GN keep every test image, every fold and seeds 1-3, for
the intact and tumor-only models.
Also clarified before any run: the inner validation split of section 5.3 is one
fold of a 7-fold subject-grouped stratified split of the training part (about 14%
of the training subjects, not exactly 15%).
Control contrasts that do not ask a necessity or sufficiency question
(shuffled-mask vs intact, union vs occluded, mask only vs occluded, head-cropped
intact vs intact) use the same interval and the same margin, reported in neutral
words: "equivalent within ±δ" if the interval lies inside (−δ, δ); "lower" or
"higher" if it excludes 0 (with "by > δ" if it also excludes ∓δ); otherwise
"inconclusive".
