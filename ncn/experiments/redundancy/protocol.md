# Does feature repetition explain the late reversal?

Written after seeing Phase 1, before measuring redundancy or running these interventions. The run records the protocol hash. This is a local decision rule, without external registration.

## Two separate samples

1. Reconstruct the original 20 blocks × three datasets × two nested budgets. Refit NCN and shuffled trajectories with 128 forced features. Require identical class prediction hashes at widths 32, 64 and 128 against Phase 1. Use these data for diagnosis.
2. For a separate check, exclude all P36 and Phase 1 train and evaluation images and their exact duplicates. Deduplicate within each dataset by raw pixels, processing training images before test images. Draw 12 disjoint balanced blocks per dataset with 640 training images (first 80 nested) and 720 official test images each. Shuffle each class with NumPy PCG64 seed 19631 + dataset index in MNIST, Fashion-MNIST, KMNIST order. Interleave classes. Pair methods with model seed 151000 + 100 × dataset index + block. These are fresh relative to the specified studies. Other historical work has used these datasets.

Use CPU with one PyTorch thread. In both samples, keep twelve proposals per step, force exactly 128 births with no pruning, use the standard budget-dependent base and refit the same ridge readout after every birth. Compare widths 16, 32, 64, 96, 128. Never use evaluation data for construction, ranking, fitting or stopping.

## Measurements

For each proposed column, compute its maximum absolute Pearson correlation with any earlier **learned** column, using training activations. Save the mean over candidates and the selected column's value by growth interval. For each selected column measure the same maximum independently on evaluation images. Use zero for a first column or constant activation. Report the fraction reaching 0.95, the nearest absolute direction cosine and the fraction of winners from the ten class columns where applicable.

Measure the centered evaluation feature correlation matrix C at each checkpoint. Report participation ratio tr(C)² / tr(C²) as a measure of how many distinct linear directions dominate the responses. It can be low even without duplicate columns. Track the improvement of the regularized training fit, held-out accuracy and squared score error. Refitting only the final readout at penalties 0.003 and 0.3 alongside 0.03 checks sensitivity without selecting a winner.

## Interventions

Run unchanged NCN and fully shuffled controls on both samples. On the new sample branch from the **same first 32 NCN features**. Check identity at width 32. Each branch changes only the subsequent steps.

| Branch | Change from step 33 |
|---|---|
| Diverse | Select the largest true training gain multiplied by 1 − r², where r is the maximum absolute training correlation. Keep the same proposal generator. |
| Placebo | Permute the twelve correlation penalties among proposals each round using an independent stream. This controls for disturbing the ranking without targeting repeats. |
| Switch | Shuffle error rows for construction as in Phase 1. Keep supervised selection. |
| Contrasts | Use twelve fresh random linear combinations of current residuals, followed by the usual positive part, in place of ten fixed class requests and two contrasts. |
| Covariance | Use unit directions from XᵀG, with normalized centered training inputs X and independent standard Gaussian columns G. This uses the input distribution without errors for construction. Selection remains supervised. |

## Interpretation fixed before fitting

Primary window is births 33–128, equally weighted per birth. Primary outcome is accuracy at width 128. Report pooled results and all six settings. For paired intervals, keep the two budgets together, resample whole blocks within each dataset 20,000 times with NumPy seed 7182, and average datasets equally. Use marginal 95% percentile intervals as descriptive uncertainty, without a family-wide significance claim.

- Call repeated responses a replicated pattern if NCN has higher mean late held-out nearest correlation than shuffled on both samples and the lower paired interval endpoint exceeds zero on the new sample. Look for corroboration from the participation ratio and high-correlation fraction.
- Call repetition a supported contributor to the reversal if that pattern holds, the reversal appears in the new sample, Diverse lowers late held-out nearest correlation by at least 0.05, and Diverse gains at least 0.5 accuracy points over NCN with positive lower interval endpoint and also beats Placebo on average. A failed diversity intervention alone cannot rule out every form of redundancy.
- Treat Switch, Contrasts, Covariance, alternative penalties and intermediate widths as diagnostics. A gain for a different proposal distribution cannot isolate redundancy by itself. Do not adopt a new default from this study.
