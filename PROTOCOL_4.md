# Protocol 4 (fundus): seed robustness for DR grading (written and committed before the runs)

## Why
One code fix (the augmentation matrix) changed DINOv2 QWK from 0.793 to 0.782 and ResNet-18 from 0.758 to 0.791, flipping the ranking. A single seed is not enough to compare the two models.

## Design
- Same code, data, settings and selection rule as Protocol C (`dr_grading.py`), with **5 new seeds: 1, 2, 3, 4, 5** (seed 42 runs are not reused, so this is a confirmatory set).
- Both models, every seed, on the same NVIDIA L4 (Modal). The seed controls weight initialisation of the head, batch order and augmentation.

## Outcomes
- Per model: mean, SD, min–max of test QWK and referable-DR AUROC over the 5 seeds.
- Paired difference per seed, DINOv2 − ResNet-18, in QWK.
- Inference throughput (test images per second, batch 128, L4), median of 5 timed passes after 1 warm-up.

## Decision rule (margin fixed now, before any seed run)
Paired equivalence test (TOST) on the 5 per-seed QWK differences, δ = **0.05**, 90% t-interval:
- interval inside (−0.05, +0.05) → **equivalent**;
- interval entirely above 0 → **DINOv2 better**; entirely below 0 → **ResNet-18 better**;
- otherwise → **inconclusive** (report as such).

## Limits
5 seeds give a wide interval; the test set (400 images) is the same for every seed, so this measures training variability, not test-set sampling variability.
