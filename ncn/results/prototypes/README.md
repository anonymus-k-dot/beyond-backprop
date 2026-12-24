# Can NCN build useful neurons earlier without reading prediction errors?

**Yes on average at 32 rounds, with a trade-off later.** A new fixed sequence of class prototypes improved accuracy by 0.645 percentage points over the previous fixed label bank at 640 labels. At 128 allowed rounds it trailed by 0.438 points. The method passed the two early tests and failed the retention test. Keep it experimental.

## What changed

The [earlier ranking study](../ranking/README.md) showed that current prediction errors could choose useful features from a predetermined list. The old list immediately rotated far away from each class average after the first round. At that point NCN had chosen at most one neuron.

The [new generator](../../src/prototypes.py) makes two changes.

1. **Adjust the prototypes.** Measure how images vary around their own class means. Downweight directions with high within-class variation when forming a prototype. The adjustment uses a regularized linear solve on training images and labels.
2. **Increase rotation gradually.** Start with the adjusted prototypes. Increase the rotation sine by 0.045 per round until it reaches 0.90 in round 21. This gives more classes an opportunity to contribute a representative neuron before exploring wider variations.

All twelve proposals at every round are determined by the training images, labels, seed and round number. The generator never reads scores, prediction errors, classifier weights or previous winners. It generates batches as needed. **Current errors still rank the proposals** by the exact reduction in ridge loss. Training retains the same analytical readout, threshold, pruning and prediction interface. See the [equations and implementation notes](../../theory/prototypes.md).

## Separate evaluation at 640 labels

These are held-out accuracy percentages with ordinary stopping and pruning, averaged across three seeds per block and then equally across CIFAR-10, QMNIST and USPS. The 50 ms checkpoint is a secondary comparison at a common time budget.

| Construction | 32 rounds | 128 rounds | 50 ms | Mean neurons retained at 128 |
|---|---:|---:|---:|---:|
| **Adjusted prototypes** | **66.343** | 67.395 | **66.775** | 80.5 |
| Previous fixed label bank | 65.698 | 67.833 | 66.491 | 91.1 |
| Labels with live overlap | 66.148 | **67.870** | 66.494 | 83.3 |
| Images only | 65.309 | 67.765 | 66.568 | 93.6 |
| Continuously updated errors | 65.830 | 67.596 | 66.509 | 81.9 |
| Frozen errors | 66.096 | 67.796 | 66.688 | 84.4 |

![Paired accuracy changes at 32 and 128 rounds and gains by dataset](comparison.png)

The planned decisions use one-sided lower bounds with 5% split across three comparisons. A margin of half a percentage point was chosen before validation.

| Question | Observed difference | Lower bound | Decision |
|---|---:|---:|---|
| At 32, gain at least 0.50 over the fixed bank with a positive bound? | +0.645 | +0.093 | Pass |
| At 32, rule out a loss greater than 0.50 against current errors? | +0.512 | −0.034 | Pass |
| At 128, rule out a loss greater than 0.50 against the fixed bank? | −0.438 | −0.941 | Fail |

The second comparison supports competitiveness. Its adjusted bound includes a small loss, so it cannot establish superiority to current errors. The third leaves open a meaningful late loss. At 50 ms the gain over the fixed bank was +0.284 [−0.173, +0.735]. No clear advantage at matched time emerged.

### Which neurons improved?

- **Class separation improved early.** At cap 32, the mean share of activation variance explained by held-out class labels rose from 32.94% to 39.04% versus the fixed bank. Participation decreased slightly from 9.04 to 8.72. The earlier gain coincided with stronger individual class signals, without a corresponding rise in diversity.
- **The effect depended on the task.** At 32 rounds the gain over the fixed bank was +1.04 points on QMNIST and +1.58 on USPS, with a loss of 0.69 on grayscale CIFAR-10. At 128 the adjusted method trailed the bank on all three. Absolute CIFAR-10 accuracy remained low across methods.
- **The stopping rule may contribute.** The adjusted model kept about 11 fewer neurons at the 128 cap. On the first seed its late gap against the bank was −0.407 points with normal growth and −0.083 [−0.611, +0.454] at exactly 128 features. Forcing growth also disables pruning, so this comparison cannot assign the difference to stopping alone.
- **The smaller label budget showed a similar reversal.** With 80 labels the adjusted method beat the bank by +1.901 points at 32 and trailed by 0.682 at 128.

### Which change helped?

We screened six variants on earlier blocks. Gradual rotation alone reached 68.267% at 32 versus 67.289% for the previous bank. Adding the class adjustment reached 68.856%. A stronger correction reached 68.467%. We also tried drawing directions from subgroups of similar images. With the class adjustment this reached 68.867% early but lost 0.567 points to the bank at 128, exceeding the screen's limit. The selected rule had the highest early score among qualifying variants.

The first-seed validation comparisons isolate the two changes. With class adjustment held constant, gradual rotation gained 0.880 points at 32 [0.009, 1.908] over jumping immediately to 0.90. With gradual rotation held constant, adding class adjustment gained only 0.231 [−0.602, +1.028] at 32 and lost 0.602 [−1.157, −0.019] at 128. The evidence for gradual rotation is stronger than the evidence for the adjustment.

The same first-seed comparison included the original flat NCN, stable anchors and delayed anchors. The adjusted method beat flat NCN by 0.972 points at 32 and 1.731 at 128. Delayed anchoring led the first-seed comparison at 128 with 68.380%. See the [full tables](tables.md) for comparable first-seed figures, all six screen variants and the three-seed comparisons.

### Exploratory follow-up on the same blocks

After seeing the late deficit we tested two options. **Release** returns to unadjusted class directions from round 33, continuing the same random draws. **Ramp** uses gradual rotation without any scatter adjustment. We expanded the existing first-seed ramp test to all seeds and both training budgets. These comparisons reuse the validation data and should be tested again before selecting a new rule.

| Rule | 640 labels at 32 | 640 labels at 128 | 80 labels at 32 | 80 labels at 128 |
|---|---:|---:|---:|---:|
| Previous fixed bank | 65.698 | 67.833 | 55.549 | 57.809 |
| Adjusted | 66.343 | 67.395 | 57.451 | 57.127 |
| Release | 66.343 | 67.534 | 57.451 | 57.608 |
| Ramp alone | 66.052 | 67.639 | 57.062 | 58.312 |

All 168 release prefixes matched the adjusted predictions at 32. Switching raised late accuracy by 0.139 points at 640 labels [−0.198, +0.460], which leaves its benefit unclear. At 80 labels, ramp alone gained 0.503 points over the fixed bank at 128 [+0.046, +0.935]. See the [follow-up tables](followup.md).

## Decision

Use `ncn.fit_prototypes(x, y, seed=3, max_births=32)` as a short-run experimental option, particularly for digit images. Keep the existing default. At 128 rounds, the fixed label bank remains a strong baseline when proposals must be independent of all past selections. If earlier winners may influence construction, label rotation also performed well. The next useful comparison is gradual rotation alone against the fixed label bank on fresh low-label tasks, with early and late accuracy tested separately.

## Design and reproduction

The [development screen](../../experiments/prototypes/screen.md) used 35 earlier Optical Digits, Pen Digits and CIFAR-10 blocks, 640 labels and one seed. Six new variants ran on every block. The comparison uses the matching seed from the [previous ranking study](../ranking/README.md). After moving the selected rule into the public API, a second run reproduced all 420 development rows byte for byte.

The [validation plan](../../experiments/prototypes/protocol.md) froze the choice and criteria before the next fits. We evaluated on 6,600 separate images. The 28 blocks contain 24,520 distinct processed images including training data.

| Task | Blocks | Training images per block | Evaluation images per block |
|---|---:|---|---|
| CIFAR-10 | 12 | 640 new, excluding the earlier ranking study | 300 new official test images, grayscale |
| QMNIST | 10 | 640 reused from feedback validation | 180 unused after excluding MNIST and prior NCN blocks |
| USPS | 6 | 640 reused from feedback validation | 200 from the official test set, excluding matches to training pixels |

Each training group contains a nested balanced subset of 80 examples. The main comparisons average three paired seeds inside each block. The extra comparisons, including the original flat NCN and two isolated changes, use the first seed for both methods. We give each dataset equal weight and resample whole paired blocks within datasets 20,000 times. All intervals outside the three planned decisions are descriptive two-sided 95%. These estimates cover the observed tasks and training groups. They do not establish writer independence or accuracy on full benchmark training sets.

The timing comparison uses the last completed prefix within 50 ms, capped at 128 rounds, or the initial readout if necessary. Setup, the class scatter solve and training bookkeeping count against the budget. Data loading and evaluation are excluded. This measures one CPU thread on this machine. Timings and their corresponding prefixes can vary across runs.

### Inspect the evidence

From the repository root with [dependencies](../../../requirements.txt) installed on Python 3.11, check the saved results without downloading images.

```powershell
python -m ncn.experiments.prototypes.screen
python -m ncn.experiments.prototypes.analyze
python -m ncn.experiments.prototypes.followup
python -m unittest discover -q
```

To retrain, use the ignored scratch directory below. Omit `--download` if the datasets are already cached. The last command uses optional Matplotlib.

```powershell
$run = "ncn/results/runs/prototypes"
python -m ncn.experiments.prototypes.screen --run --download --folder $run
python -m ncn.experiments.prototypes.run --download --folder $run
python -m ncn.experiments.prototypes.analyze --write --folder $run
python -m ncn.experiments.prototypes.followup --folder $run --run --write
python -m ncn.experiments.prototypes.plot --folder $run
```

The [ranking data loader](../../experiments/ranking/data.py) supplies the development tasks. Follow-up data use the [feedback splits](../../experiments/feedback/blocks.py) and the [new exclusions](../../experiments/prototypes/data.py). For this run the [USPS test archive](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2) was cached as `shared/datasets/cache/usps.t.bz2` with MD5 `8ea070ee2aca1ac39742fdd1ef5ed118`. No downloaded images or model weights belong in version control.

| Evidence | Contents |
|---|---|
| [Screen](screen.csv) | 210 development trajectories at two checkpoints |
| [Validation](validation.csv) | 1,288 trajectories at two checkpoints, including 140 forced-width runs |
| [Exploratory data](followup.csv) · [Code](../../experiments/prototypes/followup.py) | 308 additional trajectories, reusing 28 earlier ramp fits for analysis |
| [Manifest](manifest.json) | Software versions, block and training source fingerprints, CSV checksums |
| [All tables](tables.md) | Paired comparisons, seed sensitivity, dataset differences and decisions |
| [Runner](../../experiments/prototypes/run.py) · [Analysis](../../experiments/prototypes/analyze.py) · [Tests](../../tests/test_prototypes.py) | Training, aggregation, decision checks and regression tests |

These files represent 1,806 distinct training trajectories. The development replay and reused baseline rows are excluded from that count. Each record identifies dataset, block, method, model seed and allowed rounds. Validation also records budget and growth mode. Hits divided by total gives held-out accuracy. Births count accepted additions before pruning. Live counts survivors. Error is mean summed squared deviation from one-hot targets. Participation is tr(C)² / tr(C²) for the correlation matrix C of held-out activations. Separation averages the fraction of each neuron's variance explained by held-out class means, assigning zero to constant responses. Timing appears at the last checkpoint. Prediction hashes cover the predicted class IDs.
