# Phase 1 protocol · version 1

Written before running the image comparisons. Starting code is Git revision `09c82fa`. This is an internal plan with a recorded SHA-256 digest, without external preregistration.

## Question and decision

Do **current** prediction errors produce more useful features for unseen images than the initial errors? Does the resulting classifier also improve on simpler alternatives?

The primary endpoint is held-out top-1 accuracy at **32 allowed growth rounds**, the deployed default. For each comparison, compute NCN minus control in percentage points (pp). Average the two label budgets within each block, then weight blocks and datasets equally. No choice of the best checkpoint after evaluation.

A comparison passes when all three conditions hold.

- Mean advantage of at least 1 pp, our minimum useful effect for this screen.
- Positive mean on each dataset, averaging the two budgets.
- Positive lower endpoint of a two-sided 98.75% paired percentile bootstrap interval. Use 20,000 resamples with NumPy seed 89431, sampling 20 whole blocks with replacement separately within each dataset. Keep both budgets and all methods together. Four intervals use a Bonferroni allocation of 5% across the four primary comparisons.

The **feedback claim** requires passing against frozen errors. The **error assignment claim** requires passing against shuffled errors and random directions. The **practical advantage claim** requires passing against direct ridge. Advance the full claim only if all four comparisons pass. Report individual setting losses even if a pooled comparison passes. These are experiment decisions, not universal learning guarantees. Intervals describe block variation conditional on three fixed datasets.

## Data and pairing

Use the official training portions of MNIST, Fashion-MNIST and KMNIST. Exclude every row in the P36 training and evaluation manifest for MNIST and Fashion-MNIST and all exact pixel duplicates of those rows. Deduplicate remaining images by their raw bytes before sampling. Other historical research used these datasets. The partitions are new, with no claim that the images have never been seen in prior research. Reserve the official test sets for other work.

For each dataset in that order, use NumPy PCG64 seeds 73101, 73102, 73103 to shuffle each class. Draw 20 disjoint blocks. Each block has 64 training and 128 evaluation examples per class. Use the first 8 training examples per class for the nested 80-label budget and all 64 for 640. Interleave classes. Use model seed 88000 + 100 × dataset index (zero based) + block index for both budgets. Keep all data transforms, tuning, feature selection and stopping training-only. Save dataset, split and prediction digests. Use CPU float64 solves and one PyTorch thread.

## Methods

All inputs use the same 2 × 2 pooling. All growth methods start with the production base (intercept at 80, intercept and 32 standardized projections at 640). They use the same seed, twelve candidates per round, training RMS scaling, gain calculation, ridge readout, cost threshold and pruning. Only the proposal source changes. Every method scores candidates against **current** residuals and refits after acceptance and pruning.

| Method | Proposal source or classifier |
|---|---|
| NCN | Current training residuals, ten class columns and two fresh contrasts per round |
| Frozen | Initial residuals throughout, with the same contrast draws as NCN. Round one must match NCN exactly. |
| Shuffled | Permute current residual rows each round using a separate random stream seeded by model seed + 1000000. Preserve the contrast stream. |
| Random | Twelve isotropic unit directions in the same centered, normalized 196-dimensional space. Keep supervised candidate selection. |
| Ridge | Direct linear ridge on centered, unit-normalized pooled pixels with intercept. Select the summed-loss penalty from 0.01, 0.1, 0.3, 1, 3, 10, 30, 100 by four balanced training folds. Recompute centering per fold. Maximize total correct, break ties by lower squared score error then lower penalty. Refit on all training examples. |

## Secondary diagnostics

- Evaluate caps 0, 1, 2, 4, 8, 16, 32, 64 and 128 on a single trajectory. After stopping, carry forward the final model. Record actual live features, accepted births, training accuracy, evaluation accuracy, squared score error (mean sum across classes), and training objective. The ridge reference is constant. Report changes from 32 to 128 without using them to select a model.
- Repeat all four growth methods with exactly 32 accepted features, disabling pruning and the cost threshold. This tests whether early stopping or a different number of features explains a gap. Report separately.
- Permute training labels with model seed + 2000000, then fit ordinary NCN to 32 rounds. Compare against 10% chance and the intact-label fit. Flag absolute deviations of more than 2 pp from chance in any dataset-budget mean for investigation.
- Report paired wins, ties and losses. These diagnostics do not change the primary decision. Reproduce the existing CUDA reference after any changes to the shared fitting loop.
