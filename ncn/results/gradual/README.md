# Does gradual rotation keep helping as NCN grows?

**The earlier late improvement did not replicate.** With 80 training examples, gradual rotation led immediate rotation by 1.010 percentage points at 32 allowed rounds. By round 128 that lead was 0.096 points, with a 95% paired interval from −0.124 to +0.313. The early lead came from letters. Satellite images and street numbers both favored immediate rotation at 32.

Keep the existing default. Gradual rotation remains available as [`ncn.fit_gradual`](../../src/gradual.py) for studying early learning. For larger models, investigate stopping and pruning before changing the rotation schedule again.

![Accuracy difference between gradual and immediate rotation by growth and label budget](growth.png)

## What we tested

The [earlier exploratory study](../prototypes/followup.md) found a 0.503-point gain over the fixed label bank at 80 labels and cap 128. We preserved the schedule and tested it on three datasets absent from that study and the other NCN experiments in this repo.

Both methods start with ten class directions and two random contrasts, without a within-class scatter correction. On each subsequent round they rotate toward random variation within the requested groups. The [gradual rule](../../src/gradual.py) sets the rotation sine to `0.90 × min(1, (round − 1) / 20)`. The immediate control sets it to 0.90 from round two. Both use the same training images, labels and random draws. **Only candidate batches 2 through 20 differ.** From round 21 onward, the proposed directions match exactly for paired inputs. The selected neurons can still differ because the classifiers have different histories.

Neither proposal generator reads prediction errors or earlier winners. Both rank twelve candidates per round using the exact current-error ridge gain, then refit the classifier. Ordinary runs use the same cost threshold and pruning. The [rotation equations](../../theory/rotation.md) and [prototype derivation](../../theory/prototypes.md) describe the shared geometry. Gradual rotation here uses raw class sums in place of the adjusted sums.

## Growth with 80 labels

Accuracy is a percentage. Differences are gradual minus immediate in percentage points. Results average three paired seeds within each block, then blocks within each dataset, then the three datasets equally.

| Allowed rounds | Gradual | Immediate | Difference [95% interval] | notMNIST | EuroSAT | SVHN |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 35.446 | 33.059 | +2.387 [+1.844, +2.926] | +8.840 | −0.058 | −1.622 |
| 32 | 36.874 | 35.864 | +1.010 [+0.561, +1.447] | +3.787 | −0.142 | −0.613 |
| 64 | 37.587 | 37.271 | +0.316 [−0.013, +0.647] | +1.276 | +0.133 | −0.462 |
| **128** | **37.853** | **37.757** | **+0.096 [−0.124, +0.313]** | **+0.356** | **+0.173** | **−0.240** |
| 256 | 37.877 | 37.750 | +0.127 [−0.126, +0.372] | +0.431 | −0.004 | −0.044 |

The [protocol](../../experiments/gradual/protocol.md) required a mean gain of at least 0.50 points at 128 rounds, a positive lower interval endpoint and positive means on all three tasks. **All three criteria failed.** Gradual won 25 of 45 paired blocks, tied one and lost 19. Its gains by seed offset were +0.044, +0.102 and +0.142. The interval excludes a repeat of the targeted half-point gain on this panel.

**Both models improved as they grew.** From 32 to 128 rounds, gradual gained 0.979 points and immediate gained 1.893. The lead shrank by 0.914 points [0.406, 1.412]. At round 32, class membership explained more of the average gradual neuron's activation variance (23.26% versus 19.75%). The participation ratio was lower (4.92 versus 5.69). The early proposals produced stronger individual class signals on average, with less diversity across neurons. These measurements do not establish why the effect differed by task.

## Comparison with prior methods

| Construction at cap 128 | 80 labels | 640 labels |
|---|---:|---:|
| Gradual rotation alone | 37.853% | 48.489% |
| Immediate rotation, matching the old fixed label bank | 37.757% | 48.634% |
| Adjusted prototypes with gradual rotation | 37.744% | 48.556% |
| Continuously updated errors | 37.496% | 46.496% |
| Frozen initial errors | 37.501% | 46.969% |

At 640 labels gradual trailed immediate at every measured cap. The 128-round difference was −0.145 [−0.424, +0.130]. Gradual beat continuous and frozen error construction by 1.993 and 1.520 points respectively. Immediate rotation did at least as well on average, so the comparisons with error-driven methods cannot establish a benefit from the gradual schedule. Most of that advantage came from SVHN, where gradual scored 29.56%, immediate 29.79% and current errors 23.20%.

The [full tables](tables.md) also compare the original flat NCN, the original bank implementation, live-overlap labels, image-only candidates, stable anchors and delayed anchors on the same first seed. With 640 labels, gradual beat the original flat model by 6.676 points at cap 128. That comparison changes several parts of construction. Only the matched immediate control isolates the schedule.

## Did stopping hide an advantage?

No ordinary run of either schedule reached 256 accepted additions. With 80 labels, only 50.37% of gradual and 49.63% of immediate runs reached 128. The two methods retained 95.7 and 98.5 neurons on average at that cap. With 640 labels, 22.96% and 17.78% reached 128. Carrying stopped models forward measures the actual training rule, so a cap of 256 does not imply 256 features.

We also forced both methods to reach each width without pruning on the first seed. At exactly 256 features the difference was −0.102 points [−0.400, +0.187] with 80 labels and −0.076 [−0.391, +0.253] with 640. The late advantage was absent even at equal width.

An exploratory comparison with ordinary growth on the **same first seed** found a larger effect. At 640 labels, forcing width 256 improved gradual by 1.738 points [+1.284, +2.200] and immediate by 1.836 [+1.489, +2.196]. The corresponding differences at 80 labels were −0.089 and +0.178. Forced growth does extra work and changes both stopping and pruning. A useful next experiment would vary those two decisions separately across label budgets and compare training cost.

## Data, uncertainty and checks

Each task has 15 disjoint blocks, each with 640 training and 500 held-out images. The first 80 training images form a balanced nested subset. We reduced the original evaluation allocation from 560 before fitting because the smallest notMNIST class had 817 unique test examples after exclusions and 840 were needed. The [data loader](../../experiments/gradual/data.py) checks archive digests, balance and pixel uniqueness. The replay verified 51,300 distinct processed images, including 22,500 evaluation images.

| Source | Processing and split | Records |
|---|---|---|
| [notMNIST IDX sample](https://github.com/davidflanagan/notMNIST-to-MNIST) | Letters A–J at 28 × 28. Preserve the mirror's train and test pools. | [CSV](notmnist.csv) · [Manifest](notmnist.json) |
| [EuroSAT RGB](https://zenodo.org/records/7711810) | Convert satellite patches to grayscale and resize to 28 × 28. Sample disjoint training and evaluation rows from the archive. | [CSV](eurosat.csv) · [Manifest](eurosat.json) |
| [SVHN](https://ufldl.stanford.edu/housenumbers/) | Preserve the cropped-digit training and test pools. Map digit 10 to 0, compute grayscale luminance and resize to 28 × 28. | [CSV](svhn.csv) · [Manifest](svhn.json) |

No image appears twice in the study after conversion. Related fonts, neighboring geographic areas or house numbers can still be correlated. These balanced low-label experiments do not measure full-dataset benchmark performance. Absolute accuracy is low on the two grayscale conversions. The intervals use 20,000 paired resamples of whole blocks within datasets, retaining all budgets, seeds, methods and checkpoints together. They quantify sampling variation within these tasks. Comparisons beyond the primary endpoint are descriptive.

Each CSV contains 690 training trajectories with five checkpoints each. In total there are **2,070 distinct fits and 10,350 observations**. The three-seed ordinary comparison contributes 1,350 fits, additional first-seed methods 540 and forced widths 180. Predictions matched the previous bank in all 450 paired first-seed checkpoints. The public implementation reproduced 336 historical gradual checkpoint hashes and 90 first-seed validation hashes. These checks are excluded from the fit count.

The CSV fields identify the task, block, label budget, seed, method, growth mode and cap. Hits divided by total gives held-out accuracy. Births count accepted additions and live counts surviving neurons. At 32, 128 and 256, separation records the mean fraction of held-out activation variance explained by class means. Participation is tr(C)² / tr(C²) for the feature correlation matrix C. Each manifest records training source hashes, row and pixel fingerprints, software versions and CSV integrity.

## Reproduce

From the repository root use Python 3.11 and [requirements](../../../requirements.txt). SciPy reads SVHN MATLAB files. The [analysis](../../experiments/gradual/analyze.py) and [tests](../../tests/test_gradual.py) run without image downloads.

```powershell
python -m ncn.experiments.gradual.analyze
python -m unittest discover -q
```

To retrain in the ignored scratch directory, run the following. The chart command also requires Matplotlib. Omit `--download` with a populated cache.

```powershell
$run = "ncn/results/runs/gradual"
python -m ncn.experiments.gradual.run --download --folder $run
python -m ncn.experiments.gradual.analyze --write --folder $run
python -m ncn.experiments.gradual.verify --folder $run
python -m ncn.experiments.gradual.plot --folder $run
```

The [runner](../../experiments/gradual/run.py) accepts `--dataset notmnist`, `--dataset eurosat` or `--dataset svhn` for individual reruns. Analysis requires all three. To check the committed evidence against cached images, use `python -m ncn.experiments.gradual.verify`. Add `--historical` to also rebuild the previous ramp checkpoints with the [prototype study cache](../prototypes/README.md). The [verifier](../../experiments/gradual/verify.py) reads images locally. No models or downloaded images are tracked.
