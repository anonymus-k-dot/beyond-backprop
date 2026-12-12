# How much should NCN rely on random inputs?

**Recommendation** — Use `ncn.fit_budgeted(images, labels, seed=0)` for the balanced image tasks tested here. It disables the 32 random input columns at exactly 80 labels. At 640 labels it keeps them, preserving the full-strength flat graph. For other counts it falls back to full strength because the crossover is unknown. The original `ncn.fit` default remains unchanged.

## P36 results on separate NCN pools

With 80 labels, the budget rule raised mean accuracy from **68.01% to 70.35%**. It won 14 of 16 pairs and improved squared score error in all 16, from 0.61374 to 0.50030 on average. At 640 labels, mean accuracy stayed at **80.71%** by construction. The [decision criteria](plan.md#p36--can-training-labels-choose-the-strength-of-the-random-input-features) were fixed before evaluation.

| Method | Fashion 80 | MNIST 80 | Fashion 640 | MNIST 640 | Median fit |
|---|---:|---:|---:|---:|---:|
| Full-strength flat graph | 68.64% | 67.38% | 76.45% | 84.97% | 73.4 ms |
| Zero strength | 69.65% | 71.04% | 73.64% | 84.94% | 71.3 ms |
| **Budget rule** | **69.65%** | **71.04%** | **76.45%** | **84.97%** | **72.5 ms** |
| Four-fold selection | 69.67% | 71.04% | 75.85% | 85.02% | 1,139.7 ms |
| Shuffled requests | 68.34% | 66.62% | 76.01% | 82.72% | 70.4 ms |
| Random directions | 63.03% | 55.92% | 75.63% | 79.76% | 60.9 ms |
| Ten class means | 65.71% | 68.75% | 73.43% | 82.81% | 2.3 ms |

The budget row combines the zero-strength runs at 80 with the full-strength runs at 640. Its times come from those same fits. Peak additional GPU tensor memory was 2.57 MiB for the budget rule and 4.70 MiB for selection. The budget rule retained 31.31 units on average out of 32 allowed. Timings use synchronized CUDA on one RTX 5060 Laptop GPU and exclude evaluation.

**Why selection missed the target.** `ncn.fit_adaptive` independently rebuilt each model on four training folds per strength (0, 0.25, 0.5 and 1), then refitted the winner on the entire pool. With 640 labels it lowered squared error in all 16 pairs, yet lost 0.596 accuracy points on Fashion-MNIST. The allowed loss was 0.5. Minimizing score error can improve the scores without improving the winning class. At 80 labels it beat the simple rule by just 0.012 points on average. Each selection fit included 16 inner fits.

**Do matched errors matter?** At the budget rule's strength, matching requests to their images beat shuffling by 2.10 points on average across the four settings, with 29 wins, one tie and two losses. It beat random directions in all 32 pairs. Both controls used the same 12 proposals per round and pruning rule. Class means were much cheaper and used only ten features. These comparisons support matching residuals to images for flat prototypes. The original inverse and competitive backpropagation baselines require separate tests.

### Evidence and reproduction

The [split builder](../benchmarks/adaptive_split.py) checks the [frozen indices](../results/ncn/adaptive/indices.json) against earlier NCN training and evaluation rows. Earlier unrelated MNIST experiments used the larger training set. Per dataset, eight distinct training pools use seeds 30–37. The 80 examples are nested within the 640, and all pools share the same 2,560 evaluation images. Wins describe these comparisons and are correlated. P32, P35 and P36 use different evaluation sets.

The [benchmark](../benchmarks/ncn_adaptive.py) records 192 full-data fits and 512 inner fold scores. The [offline verifier](../benchmarks/verify_adaptive.py) checks the [saved records](../results/ncn/adaptive/results.json), paired indices, selection decisions and thresholds. Run the first command with Python alone. The remaining commands require CUDA and the cached torchvision training datasets.

```powershell
python -m benchmarks.verify_adaptive
python -m benchmarks.ncn_adaptive --out scratch/ncn_adaptive
python -m benchmarks.verify_adaptive --out scratch/ncn_adaptive
python -m benchmarks.ncn_adaptive --out scratch/ncn_adaptive --replay-budget
```

The public budget rule matched the original class prediction hashes in all 32 reruns. All seed-30 checkpoints reproduced their GPU class predictions on CPU. Budget checkpoints are available for [Fashion 80](../results/ncn/adaptive/budget_fashion_80.pt), [Fashion 640](../results/ncn/adaptive/budget_fashion_640.pt), [MNIST 80](../results/ncn/adaptive/budget_mnist_80.pt) and [MNIST 640](../results/ncn/adaptive/budget_mnist_640.pt). Use `torch.load(path, map_location="cpu", weights_only=True)` followed by `ncn.scores(model, images)`.

## What changed in P35

The classifier starts with an intercept and 32 random projections of pooled pixels. It then adds features built from prediction errors. The random projections can affect both the final scores and the errors that guide every new neuron.

We zeroed those 32 columns throughout growth and prediction. The intercept, centered and normalized pixels available to prototypes, random draws, ridge penalty, pruning rule, 12 proposals per round and 32-round limit stayed fixed. We also fitted a simpler classifier using the positive cosine similarities to ten class means, one per class, with the same training-only feature scaling and ridge readout.

| Dataset | Labels | Flat NCN | Flat without random inputs | Wins over flat | Class means with random inputs | Class means alone |
|---|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST | 80 | 65.51% | **67.90%** | 7/8 | 63.59% | 63.46% |
| MNIST | 80 | 69.35% | **73.66%** | 8/8 | 70.96% | 71.24% |
| Fashion-MNIST | 640 | **74.82%** | 72.60% | 0/8 | 71.91% | 66.91% |
| MNIST | 640 | **86.03%** | 85.75% | 2/8 | 83.60% | 80.50% |

| Dataset | Labels | Mean squared score error, flat | Without random inputs |
|---|---:|---:|---:|
| Fashion-MNIST | 80 | 0.64574 | 0.51263 |
| MNIST | 80 | 0.61426 | 0.47312 |
| Fashion-MNIST | 640 | 0.42612 | 0.43395 |
| MNIST | 640 | 0.33641 | 0.33010 |

At 80 labels the mean accuracy rose from **67.43% to 70.78%**. Squared error fell in all 16 pairs. At 640 labels accuracy fell from **80.43% to 79.17%**. Differences computed before rounding were +3.35 and −1.25 percentage points. The ten class means are a useful low-cost comparison, especially on MNIST. They use fewer features and proposals, so the gap alone cannot establish the value of residual weighting.

### Reproduce the diagnostic

Run `python -m benchmarks.ncn_scaffold` with CUDA and both torchvision training datasets cached in `data/`. It writes to `scratch/ncn_scaffold/`. The [runner](../benchmarks/ncn_scaffold.py) checks training and evaluation indices, accuracy, squared error and prediction hashes against [P32](../results/ncn/recursive/results.json). All 32 reference fits matched. The [per-run records](../results/ncn/scaffold/results.json) use `bare` for the flat graph without random inputs. Squared error sums across ten classes and averages over images.

This is an exploratory comparison on the reused P31 replication partition, seeds 10–17. Each dataset shares 10,240 evaluation images across pools, and the 80-label sets are nested in the 640-label sets. Win counts are descriptive. Compare methods within this table. The 74.27% headline uses a different partition.

## Next experiment

Use the P35 development pools at 80, 160, 320 and 640 labels. Grow each graph with random features on or off, then freeze its neurons and refit the final ridge classifier both ways. These four combinations will show whether the features change which neurons survive, the final predictions, or both. Fix any proposed rule before evaluating it on a separate dataset. Keep the current 80-label exception until that evidence exists.

## Goal

Replace the special case at 80 labels with a gradient-free rule that generalizes across label counts. Preserve the P36 target of at least **2 percentage points** mean gain at 80 labels, lower squared error and gains on both datasets. Limit the accuracy loss at 640 labels to **0.5 points per dataset**.
