# Error-weighted rotation protocol

The development screen was complete when this plan was written. No comparison on the new blocks had been scored. Record the file digest with the run. This is a local protocol without external registration.

## Development choice

The development data are blocks 0–3 from each of the three original Phase 1 datasets. Test 80 and 640 nested training labels and the existing 1,280 evaluation images per block. These are reused examples. Keep all six variants and original results in pilot.csv. After inspecting both budgets and both round caps, select **local**. It has the highest mean 32-round accuracy, the lowest mean squared score error at 128 and positive average accuracy gains at both label budgets at both caps. Threshold had the highest overall 128-round accuracy. No pilot result is confirmatory.

Let c be the largest absolute cosine of a request direction to any live learned direction. The linear, square, threshold and constant versions rotate toward Gaussian input covariance probes with sine c, c², clip((c−0.45)/0.45, 0, 1) and 0.75 respectively. Weighted and local use sine c and multiply Gaussian example coefficients by 1 + normalized request or by the normalized request alone. Normalization divides by training RMS. All start with the original first feature.

## Locked comparison

- Use the current reference implementation from Git f6639d3. Original means the existing flat budget rule. Keep 12 proposals, greedy ridge gain, 0.03 readout penalty, gain stopping and pruning at 0.0005. Fit with PyTorch CPU float64 solves and one thread. Evaluate the same trajectory at caps 16, 32, 64 and 128. Carry the last model forward on early stopping. Primary accuracy endpoint is **128 allowed rounds with normal stopping and pruning**.
- Also force exactly 128 features with no stopping or pruning for original and rotated to compare repetition at equal width. Use absolute Pearson correlation between feature responses on the evaluation images. For each feature from 33 to 128, take the nearest earlier learned feature. Report mean nearest correlation and fraction at least 0.95. This is a diagnostic only and never used to select features. Measure participation ratio as in the redundancy study. Record training and evaluation accuracy, squared score error, live count, births and stopping. Timing is descriptive, not a decision criterion.
- Training data alone determine the model. The primary sample uses fresh images relative to P36, Phase 1 and the redundancy study. QMNIST uses its extra test50k pool as a source for new internal splits, excluding raw pixel matches to any MNIST image. Fashion-MNIST and KMNIST use remaining official training rows after excluding previously used images and pixel duplicates. These tasks have been studied before. Do not claim writer independence or official benchmark scores.
- Draw 12 QMNIST, 6 Fashion-MNIST and 12 KMNIST disjoint class-balanced blocks. Each has 640 training images (nested first 80) and 400 held-out images. NumPy PCG64 class shuffle seeds 721500–721502. Each block uses seed 732000 + dataset index × 100 + block index for every method. Equal weight per dataset, equal weight per budget and per block within dataset. Bootstrap whole blocks within each dataset using 20,000 paired draws with seed 9151. Report marginal 95% percentile intervals conditional on these tasks. These are screening criteria, not simultaneous tests or claims of novelty.
- Separately, rerun all 20 original Phase 1 blocks per dataset for both methods under normal stopping. Verify original archived predictions. This includes the development pools. Never combine them with the fresh sample.

## Controls on fresh blocks

| Identifier | Proposal construction |
|---|---|
| original | Unmodified flat NCN |
| rotated | Selected local rule with current errors |
| mispaired | Same rotation, permute residual rows each step using an independent seed (model seed + 1000000) |
| frozen | Same rotation with the first residual matrix reused throughout |
| late_mispaired | Same first 32 rounds as rotated, then permute current residual rows |
| shuffled | Original rule with permuted requests, as in Phase 1 |
| covariance | Normalize XᵀG directions from the beginning, ignoring errors in construction |
| switch | Original first 32 rounds, then shuffled requests as in the redundancy experiment |

Use the same supervised ranking and refit even when requests are shuffled or frozen. The extra Gaussian draws for rotated use their own seed (model seed + 4100000). Covariance uses a separate stream too. A stopping decision before the switch remains in effect.

## Decisions

1. **Distinct features.** At equal width 128, require a drop of at least 0.05 in mean late nearest correlation with positive lower interval endpoint for the reduction, fewer close matches and higher participation than original.
2. **Accuracy.** At cap 128 require at least +0.50 percentage points over original, a positive lower paired interval endpoint, no dataset mean worse than −0.50 points and no increase in pooled squared score error. At cap 32 allow at most 0.50 points of pooled accuracy loss.
3. **Error assignment.** Require a positive lower endpoint for rotated minus mispaired at cap 128. For an additional claim that updating the errors is useful, also require positive lower endpoints against frozen and late_mispaired. A working supervised selector alone does not prove this.
4. Retain the original default. Treat rotated as an experimental candidate. Compare with the simple alternatives even if some criteria fail. Disclose individual setting failures. No method choice or hyperparameter changes on these blocks.
