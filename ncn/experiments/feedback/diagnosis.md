# Diagnostic plan

Starting revision `82cf0b9`. The construction study already showed a frozen advantage. The following measurements and swaps were planned before rerunning its 30 blocks. This sample is for diagnosis and development.

Use the same seeded rotation, 12 proposals, image pools, two budgets, ranking by **current** errors, analytical readout and 0.0005 growth cost. Contrast draws and Gaussian coefficients remain paired across methods. Frozen means the residual from the zero-neuron readout. The two random contrasts are still redrawn each round.

## Two-by-two intervention

The request for each class is the positive part of the error column. It enters the average image direction (anchor) and scales individual Gaussian contributions to a random direction (probe). Construct four trajectories by independently taking each input from the initial or current residual. Compare accuracy at 32 and 128 allowed births with normal stopping and pruning. Separately force 128 births without pruning to isolate feature count. Reproduce the previous frozen and current hashes in both tracks.

Estimate each factor's effect as the mean of the two paired changes when freezing that factor with the other held current and held frozen. Report interaction and both conditional effects. Network states can diverge after each choice. These are effects on whole training trajectories.

## Diagnostics and controls

For each fixed-width candidate batch, record training-only measures for the ten class slots. Report interval means for births 1–32, 33–64 and 65–128.

- Share of positive request mass and squared probe weights on examples with the matching class label. Negative scores on an incorrect class can yield a positive request for that class.
- Effective number of examples in a probe, 1 / sum(p²), with p proportional to squared request. This measures concentration of the random contribution. A uniform scale change alone cancels under normalization.
- Cosine of anchor with its initial direction, largest absolute cosine with earlier units (the rotation sine), and residual RMS.
- Mean winning training gain and held-out accuracy increments. Higher training gain need not transfer.

In normal growth, also test shuffling current residual rows **within true classes**, restoring initial row norms to live residuals, building directions from centered one-hot labels alone and using input covariance alone. Within-class permutation keeps the class-specific weight distribution but breaks which examples receive it. Keep the gain calculation unchanged. Report negative results.

Use equal dataset and within-dataset budget weights, resampling entire paired blocks 20,000 times within each dataset for marginal 95% percentile intervals. Choose any improvement on these development data before evaluating it on separate images. Record that decision and holdout design separately.
