# How much should NCN rely on random inputs?

**Recommendation** — Keep the flat prototype as the reference. Test whether weakening its 32 random input features when labels are scarce improves accuracy without sacrificing performance at larger budgets. Defer deeper graphs. In [P32](RESULTS.md#did-recursion-improve-the-prototype), recursion cost more and lost accuracy in all four settings.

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

1. Freeze disjoint training and evaluation indices before inspecting any new scores. Keep a record of every index and check overlap with earlier runs. If too few unused examples remain, use a new dataset for confirmation.
2. Scale the 32 columns **after standardization** by 0, 0.25, 0.5 or 1. Scaling before standardization would largely cancel out. Choose the scale using training folds only, refit on the full training pool, and keep the final evaluation sealed until the rule is fixed.
3. Compare the selected rule with full strength, zero strength and the simple rule of zero at 80 labels and full strength at 640. Add shuffled requests and random directions under the same growth budget. Keep class means as a cheaper reference. Record accuracy, squared error, time including selection, peak memory and live units.
4. If the simpler rule performs equally well, prefer it. If neither improves on the reference, keep the reference and separate the effect on neuron construction from the effect on the final readout by refitting only the readout on frozen features.

## Goal

On previously unused evaluation images, gain at least **2 percentage points** over the flat reference at 80 labels, with lower squared error and gains on both datasets. Limit the accuracy loss at 640 labels to **0.5 points per dataset**. These are proposed acceptance thresholds. The learning rule must remain gradient-free.
