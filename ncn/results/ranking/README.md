# Does NCN need prediction errors to construct neurons?

**Current-error ranking was enough to stay within half a percentage point of both construction baselines at 640 labels and 128 allowed rounds.** Even a list of candidates defined before seeing the model's first prediction passed. Current errors still helped NCN find useful neurons earlier, especially under a short training budget.

The comparison concerns the [rotated NCN learner](../../theory/rotation.md). It does not establish that prediction errors are dispensable throughout learning. All main methods fit a supervised readout and rank proposals by their effect on the current training loss.

## What changed when we removed errors from construction?

Each method saw the same images, training subsets and model seeds. The primary comparison used ordinary stopping and pruning on three new tasks. These values are mean held-out accuracies, equally weighted across tasks.

| Construction rule | 32 rounds | 64 rounds | 128 rounds | Mean neurons retained | 50 ms |
|---|---:|---:|---:|---:|---:|
| Continuously updated errors | **68.32%** | 69.35% | 69.56% | 76.4 | **68.80%** |
| Frozen initial errors | 68.17% | **69.38%** | **69.59%** | 80.1 | 68.61% |
| Centered labels with live overlap | 67.91% | 69.10% | 69.51% | 76.7 | 68.41% |
| Fixed label bank | 67.38% | 69.03% | 69.47% | 88.6 | 68.18% |
| Fixed image-only bank | 66.54% | 68.51% | 69.50% | 91.5 | 67.95% |

The [plan](../../experiments/ranking/protocol.md) allowed a loss of 0.50 percentage points at cap 128. We required the lower confidence bound to exceed −0.50 against **each** baseline, allocating a one-sided 5% error rate across all six comparisons. The fixed label bank lost 0.091 points to current and 0.120 to frozen. Its lower bounds were −0.474 and −0.447. It cleared both tests despite having no access to the predictions or the selected neurons.

All three alternatives passed. The image-only result was particularly close. Its lower bound against current was −0.493, and an exploratory repeat with one million bootstrap draws gave −0.494. This result leaves little room for a stricter tolerance. The pooled test does not guarantee a half-point margin for individual datasets. Image-only gained 0.93 points on Optical Digits and lost 0.87 on Pen Digits relative to current. Accuracy on grayscale CIFAR-10 ranged only from 26.32% to 26.67%.

![Paired changes from replacing proposals and from changing the ranking on identical proposals](ranking.png)

## Does the ranking itself matter?

We generated identical batches for each selector and forced exactly 128 neurons, with no stopping or pruning. Only selection changed. Initial-error ranking uses the zero-neuron residual in the gain numerator and the current design in the denominator. Random ranking draws uniformly from the same twelve candidates. The true classifier is refitted after every choice. The following comparison uses the first seed of each new block at 640 labels.

| Identical candidate source | Current ranking | Other selector | Gain from current ranking, points [95% interval] |
|---|---:|---:|---:|
| Fixed label bank | 70.378% | Initial errors 67.650% | +2.728 [+1.972, +3.517] |
| Fixed label bank | 70.378% | Random 69.194% | +1.183 [+0.739, +1.628] |
| Fixed image-only bank | 70.039% | Random 68.972% | +1.067 [+0.506, +1.639] |

Freezing the **selector** was especially costly. In the label bank the participation ratio of the selected responses fell from 12.01 with current ranking to 5.33 with initial ranking. This is consistent with repeatedly choosing features for errors that have already been addressed. It does not prove that repetition caused the accuracy loss.

The fixed-width comparison also checks whether the fixed label bank only caught up because it kept more neurons under normal growth. At 128 neurons its difference from current construction was +0.106 points [−0.444, +0.622] and from frozen construction +0.050 [−0.383, +0.483]. At exactly 32 it still trailed current by 0.922 points.

## Where the conclusion changes

- **Short runs.** At the 50 ms checkpoint, the fixed label bank trailed current by 0.613 points [−0.861, −0.363]. Image-only trailed by 0.848 [−1.220, −0.478]. Removing residuals from construction did not guarantee less total work. The fixed label bank averaged 158.5 ms for normal training versus 130.5 ms for current.
- **Fewer labels.** At 80 labels the fixed label bank reached 59.85% versus 60.00% for current and 59.98% for frozen. Image-only reached 59.32%. Centered labels with live overlap reproduced all 405 frozen prediction hashes across the new and earlier 80-label checkpoints.
- **Earlier datasets.** All 360 current and frozen baseline hashes matched the previous study. On those reused blocks at 640 labels and cap 128, current reached 81.56%, frozen 81.30%, centered labels 81.69%, the fixed label bank 81.36% and image-only 81.33%. Intervals were wider. The fixed label bank's difference against current was −0.193 [−1.198, +0.703]. These data alone cannot rule out a larger loss.

## Decision

Keep **current-error ranking**. Use the fixed label bank as the cleanest test of what ranking alone can accomplish, and centered labels with live overlap as a simple alternative when conditioning on past winners is acceptable. Prefer current-error proposals for short runs on the new tasks. Keep the default unchanged. A useful next test would hold the number of evaluated candidates and training time fixed while asking how to recover the early advantage without computing error-weighted proposals.

The [public API](../../README.md) exposes both banks and label rotation. The [full tables](tables.md) include early results, per-task accuracy, seed sensitivity, paired differences, uncertainty bounds and controls.

## What counts as construction without errors?

[NCN rotation](../../theory/rotation.md) uses a request matrix to form a prototype and a weighted random direction around it. The rotation angle normally depends on overlap with previously selected neurons. We changed the inputs in five ways.

| Name | How the twelve candidates are formed | Can the whole sequence be generated before fitting? |
|---|---|---|
| current | Use the latest prediction errors | No |
| frozen | Reuse the residual from the zero-neuron model | No, overlap still depends on winners |
| labels | Use one-hot targets minus training class frequencies, retaining live overlap | No, overlap still depends on winners |
| bank | Use centered labels with a fixed rotation schedule | Yes, given training images, labels and a seed |
| images | Use random linear combinations of the training images | Yes, given images and a seed |

The first four methods form ten nonnegative class requests and two fresh random contrasts. For the fixed label bank, the first batch uses the prototype directions. Subsequent batches rotate toward the weighted random direction with sine 0.90. This approximates the 0.896 average late rotation measured in the [previous study](../feedback/README.md). The image-only bank draws twelve independent Gaussian vectors g each round and normalizes Xᵀg, where X contains centered unit-length pooled images. Each bank generates batches on demand to avoid storing unused features. Neither generator reads the residuals or the winners.

In normal training **all five** methods rank candidates by the exact drop in the regularized training loss. They refit the readout using labels, stop if the best gain fails the cost threshold and prune using the fitted weights. “Ranking only” concerns where residuals enter the proposal and selection steps. The overall classifier is still supervised.

At 80 labels NCN disables the input sketch. Its zero-neuron readout is the mean label vector, so frozen errors and centered labels coincide. At 640 the readout already includes 32 random input projections. Subtracting its scores differs from subtracting class frequencies. That makes 640 the primary test.

## Data and interpretation

The [protocol](../../experiments/ranking/protocol.md) was written before these fits. Each new block pairs 640 training images with 300 evaluation images. The 80-image subset is nested. The official train and test partitions stay separate. The split generator excludes exact processed-image duplicates. The 35 blocks contain 32,900 distinct images. Random seeds repeat training within a block, without creating extra independent blocks.

| Source | Blocks | Representation used by NCN |
|---|---:|---|
| [Optical Digits, Alpaydin and Kaynak](https://doi.org/10.24432/C50P49) | 5 | Rescale 8 × 8 counts by 255/16, resize to 28 × 28 |
| [Pen Digits, Alpaydin and Alimoglu](https://doi.org/10.24432/C5MG6K) | 10 | Join the eight coordinate pairs with a continuous line, then downsample from 112 × 112 |
| [CIFAR-10, Krizhevsky, Nair and Hinton](https://www.cs.toronto.edu/~kriz/cifar.html) | 20 | Convert to grayscale and resize from 32 × 32 |

These transformations lose information, especially color and pen lifts. This study measures differences between NCN variants under the same preprocessing. It does not estimate full-dataset benchmark performance or writer-independent uncertainty. The retrospective panel uses the 30 [previous validation blocks](../../experiments/feedback/validation.md) on QMNIST, Fashion-MNIST, KMNIST and USPS, kept separate from the new tasks.

We average three seeds per new block for normal growth, then average blocks within datasets and weight datasets equally. The first seed alone is used for fixed width and the earlier seed for replay. Uncertainty uses 20,000 paired bootstrap draws of whole blocks within datasets. The small number of Optical Digits blocks limits precision. Intervals describe these samples and tasks.

The secondary timing check uses the last accepted prefix reached within 50 ms, capped at 128, with the zero-neuron readout as fallback. It includes fitting and checkpoint bookkeeping on one CPU thread, excluding data loading and evaluation. It does not enforce a hard real-time deadline. Machine load affects both timing and these prefix scores.

## Reproduce

From the repository root with [dependencies](../../../requirements.txt) installed on Python 3.11, check saved records and reproduce the comparisons without downloading images.

```powershell
python -m ncn.experiments.ranking.analyze
python -m unittest discover -q
```

To train again into the ignored scratch directory, run both panels. The download flag retrieves missing data into the ignored cache. The second command validates all records and writes the tables. Matplotlib is optional for the figure.

```powershell
$run = "ncn/results/runs/ranking"
python -m ncn.experiments.ranking.run --download --folder $run
python -m ncn.experiments.ranking.analyze --folder $run --write
python -m ncn.experiments.ranking.plot --folder $run
```

Use `--panel new` or `--panel replay` to rerun one panel at a time. The analyzer expects both. For manual downloads, the [data loader](../../experiments/ranking/data.py) lists archive URLs, filenames and SHA-256 checksums. The earlier datasets follow the [feedback guide](../feedback/README.md). Exact timing and file checksums will vary across runs.

| Files | Contents |
|---|---|
| [New data](new.csv) · [Manifest](new.json) | 1,050 normal runs and 280 fixed-width runs with 32, 64 and 128 checkpoints |
| [Replay](replay.csv) · [Manifest](replay.json) | 300 normal runs with the same checkpoints |
| [Detailed tables](tables.md) | Per-task scores, seed sensitivity, timing, retained neurons, score error, diversity, intervals and decisions |
| [Runner](../../experiments/ranking/run.py) · [Analysis](../../experiments/ranking/analyze.py) · [Tests](../../tests/test_ranking.py) | Methods, checks and reproduction logic |

Each CSV row identifies dataset, block, label budget, seed, method, growth mode and cap. Hits and total give held-out accuracy. Births count accepted additions before pruning, live counts remaining neurons, and error is the mean sum of squared differences from the one-hot target. Participation is tr(C)² / tr(C²) for the held-out feature correlation matrix. The timing fields are stored at cap 128. Control fits with a different ranking loop omit timing. Hashes cover predicted class IDs. Manifests record the environment, input fingerprints, source hashes and CSV checksums. No training images or fitted models are committed.
