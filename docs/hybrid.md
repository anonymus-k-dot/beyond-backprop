# What should an NCN neuron see?

**Keep the P36 budget rule as the reference.** A continuous alternative improved accuracy, but shuffled requests did just as well on two datasets. Local patch features gave NCN much stronger digit and character results. A linear classifier on those same features still beat the learned graph in all six setting means.

## P37 — Separate growth from classification

The [development sweep](../benchmarks/ncn_readout.py) used the P35 replication pools. For each graph we cached its responses, kept all surviving neurons fixed and varied the final readout. Two growth configurations across 64 training pools gave 128 graphs and 1,408 readout evaluations. All 64 overlapping full-strength and zero-strength endpoint metrics matched P35. [Run records](../results/ncn/readout/results.json)

| Random columns during growth | Random columns in final classifier | 80 labels | 160 | 320 | 640 |
|---|---|---:|---:|---:|---:|
| Off | Off | 70.78% | 75.28% | 78.05% | 79.17% |
| Off | On | 69.00% | 75.49% | 79.08% | 80.47% |
| On | Off | 67.43% | 73.33% | 76.83% | 78.04% |
| On | On | 67.43% | 75.13% | 79.03% | 80.43% |

At 80 labels, removing the random columns only at prediction time recovered almost nothing. They had already influenced which neurons grew. At 640 labels, a graph grown without random columns recovered 1.29 points when they were restored for classification. These are averages across Fashion-MNIST and MNIST on development images.

## P38–P39 — Direct pixel readout and transfer

The [hybrid](../ncn/hybrid.py) disables random inputs during growth, freezes up to 32 prototype neurons and solves one ridge regression on their outputs and 196 pooled pixels. It centers pixels on the training mean, normalizes each image to unit length and scales the resulting vector by **√(n/20)** for n labels. The scale was chosen using P37. It makes the pixel penalty 0.6 in summed squared loss units, since 0.03 × n / (n/20) = 0.6. The prototype penalty remains 0.03 × n. Only the comparison CNN uses gradients.

| Dataset | Method | 80 labels | 160 | 320 | 640 |
|---|---|---:|---:|---:|---:|
| Fashion-MNIST | P36 rule | 69.95% | 73.30% | 75.33% | 76.78% |
| | Hybrid | 70.82% | 74.16% | 76.63% | 78.80% |
| | Shuffled hybrid | 70.42% | 74.04% | 77.05% | 78.95% |
| MNIST | P36 rule | 76.01% | 81.14% | 85.23% | 87.27% |
| | Hybrid | 76.21% | 82.71% | 86.02% | 87.91% |
| | Shuffled hybrid | 75.63% | 82.12% | 85.40% | 87.63% |
| KMNIST | P36 rule | 46.75% | 50.82% | 56.36% | 59.64% |
| | Hybrid | 46.63% | 51.94% | 56.67% | 59.90% |
| | Shuffled hybrid | 46.67% | 52.64% | 56.94% | 59.33% |

**Decision.** Relative to the original full-strength graph on the first two datasets, the hybrid gained 2.75 percentage points at 80 labels, won all 16 pairs and lowered mean squared score error by 0.11126. Its smaller 640-label gain was 0.65 points. Against P36, the four-budget gains were 1.26, 0.80 and 0.39 points in table order. It also beat pixel-only ridge on each dataset on average. Against shuffling the margins were −0.012, +0.520 and −0.109 points. Those small deficits failed our [predeclared adoption criterion](plan.md#p38-and-p39-frozen-specification) and give little basis for attributing all the gains to residual assignment.

### Evaluation limits

The [benchmark](../benchmarks/ncn_hybrid.py) completed 576 fits. MNIST and Fashion-MNIST reused the eight P36 training pools per dataset with nested label counts. Evaluation used the 6,300 training rows per dataset outside the P14 pools and admission reserve. These rows were unused in the earlier NCN experiments. Older unrelated experiments used the broader MNIST training set. KMNIST used eight disjoint training pools and its official 10,000-image test set. Pools within each dataset share evaluation images. Accuracies are paired descriptive estimates.

The MNIST complement is imbalanced, with 51 examples of class 5 and 1,372 of class 1. Giving each class equal weight changes the hybrid's 80-label accuracy from 76.21% to 72.24% and P36's from 76.01% to 72.03%. Both other evaluations are balanced. The [offline verifier](../benchmarks/verify_hybrid.py) prints both measures. The P36 and P39 evaluations use different images.

## P40 — Local similarities and control comparisons

This follow-up reused P39 after viewing its results. For each training pool the [patch model](../ncn/local.py) uses the original independent patch sampler and keeps the maximum local similarity for each template. It centers the 1,728 similarities using training statistics, normalizes each vector and grows up to 32 NCN features. The direct ridge control uses the same normalized inputs. The independent patch baseline expands raw similarities at training quantiles. The CNN and independent patch scores come from P39.

| Dataset | Labels | Pixel hybrid | Patch NCN | Shuffled patch NCN | Patch ridge | Independent patches | CNN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST | 80 | 70.82 | 69.99 | 69.17 | 71.92 | 73.43 | 70.40 |
| Fashion-MNIST | 640 | 78.80 | 73.54 | 72.89 | 79.98 | 79.97 | 77.55 |
| MNIST | 80 | 76.21 | 86.64 | 83.38 | 87.86 | 88.43 | 78.11 |
| MNIST | 640 | 87.91 | 92.62 | 89.70 | 95.29 | 96.05 | 89.69 |
| KMNIST | 80 | 46.63 | 52.79 | 50.35 | 54.38 | 60.57 | 49.30 |
| KMNIST | 640 | 59.90 | 62.58 | 56.38 | 72.51 | 78.87 | 62.43 |

All entries are mean accuracy percentages. Patch NCN beat the shuffled model in 42 of 48 pairs, gaining 2.72 points on average. It beat direct ridge in two pairs and trailed it by 3.96 points overall. The comparisons change the readout dimension, regularization and feature map. They do not isolate a width effect. P40 is exploratory and cannot serve as independent confirmation.

## Use and reproduce

```python
import ncn

hybrid, trace = ncn.fit_hybrid(train_images, train_labels, seed=0)
local, trace = ncn.fit_patches(train_images, train_labels, seed=0)
predictions = ncn.scores(local, test_images).argmax(1)
```

Use floating-point 28×28 grayscale images in [0, 1] and integer labels 0–9. Both APIs expect batches shaped `[N, 28, 28]`. The [hybrid archive](../results/ncn/hybrid/) and [patch archive](../results/ncn/local/) contain six checkpoints each, covering both endpoint budgets for all three datasets. All twelve reproduced their evaluation class predictions on CPU after GPU training. Load with `torch.load(path, map_location="cpu", weights_only=True)`.

The first command uses the standard library. The remaining commands need the project dependencies, CUDA and locally cached datasets under `data/`. The KMNIST download command uses torchvision's mirror and checksum validation. The [P40 runner](../benchmarks/ncn_local.py) reads the archived P39 splits and baseline counts. It shares extracted features across the three added classifiers.

```powershell
python -m benchmarks.verify_hybrid --local results/ncn/local
python -c "from torchvision.datasets import KMNIST; KMNIST('data', download=True)"
python -m benchmarks.ncn_readout --out scratch/ncn_readout
python -m benchmarks.ncn_hybrid --out scratch/ncn_hybrid
python -m benchmarks.ncn_local --out scratch/ncn_local
python -m benchmarks.verify_hybrid --out scratch/ncn_hybrid --local scratch/ncn_local
```

## Next experiment

Freeze one local feature matrix per training pool. Compare direct ridge, NCN alone and a joint readout on both. Test 8, 16, 32 and 64 births with matched and shuffled requests, tuning regularization using training folds. Measure accuracy, squared error, prediction time and checkpoint size. Advance the joint model only if it adds value over direct ridge and shuffling on held-out data.
