# Which errors should NCN use to build neurons?

**Frozen errors helped in the earlier study, but the accuracy advantage did not carry over reliably.** With ordinary stopping at 128 rounds the frozen advantage fell from 0.535 percentage points on the earlier blocks to 0.010 on new evaluation images. On a further two-dataset test, frozen construction led by 1.212 points. The more reproducible finding was that keeping a stable prototype direction produced more varied responses at equal width.

This investigation concerns [error-weighted rotation](../../theory/rotation.md). In every experiment the classifier still learned from current errors when choosing a neuron, refitting its output weights and deciding which features to keep. Freezing affects only the twelve proposals.

![Paired accuracy changes and diversity at matched width](effects.png)

## Why a moving prototype can hurt

Each proposal starts with a weighted average of training images, the **anchor**. A random weighted combination of images, the **probe**, supplies a direction to explore. The closer the anchor is to a live neuron, the more NCN rotates toward that probe. The same error signal originally controlled both.

For example, an image of a 3 can give a positive request for 8 if its score for 8 is negative. The target for 8 is zero, so subtracting a negative score yields a positive error. As the readout improves, many such small contributions change the average image. The new anchor can look less familiar even though a similar response is already represented. NCN then rotates less and the chosen neurons can repeat earlier responses.

We [replayed the earlier study](../../experiments/feedback/diagnosis.md) and matched all 600 available prediction hashes for the two baselines. The 30 blocks cover QMNIST, Fashion-MNIST and KMNIST at 80 and 640 labels. We forced growth to 128 neurons without pruning to compare the same number of proposals and accepted features.

| Development measurement | Current | Initial anchor, current probe | Both frozen |
|---|---:|---:|---:|
| Anchor weight on matching labels, rounds 65–128 | 48.13% | 85.17% | 85.17% |
| Cosine with initial anchor | 0.814 | 1.000 | 1.000 |
| Rotation strength | 0.770 | 0.893 | 0.896 |
| Effective examples per probe | 24.16 | 23.90 | 32.76 |
| Mean winning training gain | 0.000711 | 0.000820 | 0.000838 |
| Closest earlier response, features 33–128 | 0.770 | 0.707 | 0.716 |
| Participation at 128 | 7.95 | 10.45 | 10.70 |

The first four rows average the ten class proposals over rounds 65–128. Effective examples is the reciprocal of the sum of squared shares of probe energy, where energy is squared request weight. Winning gain covers all twelve proposals in those rounds. Response similarity is the mean largest absolute correlation with an earlier feature on held-out images. Participation is tr(C)² / tr(C²) for their correlation matrix C. Larger values mean variation is spread across more independent directions.

### Which part matters?

For each round draw two fresh random class contrasts. Compute the twelve positive requests twice using those same contrasts, once with the zero-neuron residual and once with the current residual. Change which request supplies each input independently. Even frozen proposals can change with the random draws and the live neurons. At 80 balanced labels the initial readout is just the class prior and each matching class request is 0.9. At 640 labels the initial readout also uses a random input projection.

| CSV method | Anchor and overlap | Probe weights | Development accuracy at cap 128 | Validation accuracy at cap 128 |
|---|---|---|---:|---:|
| current | current | current | 73.580% | 75.341% |
| anchor | initial | current | 74.486% | 75.596% |
| probe | current | initial | 73.906% | 75.055% |
| frozen | initial | initial | 74.115% | 75.352% |

Under normal growth on development data, freezing the anchor gained **0.557 points** on average across probe choices (95% interval +0.233 to +0.880). Freezing the probe averaged −0.023 (−0.250 to +0.200). The interaction was −0.698, so the effect of changing one depended on the other. At fixed width the mean anchor effect was +0.378. Fully frozen led the stable anchor by 0.073 at exactly 128.

- **Error size alone explains little.** Normalization cancels a uniform scale change. Restoring each current error vector's initial length gave 73.646%. Shuffling current errors within the true class gave 74.108%. Centered labels alone gave 74.038%, and unweighted random combinations of images gave 73.201%.
- **Both direction and rotation matter.** In [exploratory variants](../../experiments/feedback/angles.py), using the initial direction only to set rotation reached 74.229%. Keeping the initial axis with current overlap reached 74.080%. Suppressing incorrect-class votes in class anchors reached 74.149%. Increasing the rotation sine from c to √c reached 73.899%, and compensating for drift using the initial cosine reached 74.295%.

These interventions change later choices and therefore change later errors too. They support the proposed mechanism on these blocks. They cannot isolate a single cause for every accuracy change.

## Validation on separate evaluation images

The [validation plan](../../experiments/feedback/validation.md) selected initial anchors and current probes before this run. We used 12 QMNIST blocks and six each of Fashion-MNIST, KMNIST and USPS. All 27,600 images were pixel-distinct within this study. The smaller training sample of 80 is nested within 640. Fashion-MNIST and KMNIST reused Phase 1 training pools 4–9 with new evaluation images. USPS used internal splits of its resized training set. These are controlled experiments, with no claim of official benchmark scores or writer independence.

| Normal growth | Cap 32 | Cap 64 | Cap 128 | Mean live at 128 | Median CPU ms |
|---|---:|---:|---:|---:|---:|
| Original flat NCN | 74.047% | 74.083% | 74.013% | 56.61 | 35.3 |
| Current | 74.482% | 75.042% | 75.341% | 76.86 | 82.6 |
| Initial anchor | 73.987% | 75.130% | 75.596% | 80.82 | 98.7 |
| Frozen | 73.979% | 75.214% | 75.352% | 82.50 | 102.9 |

**Neither primary comparison passed.** Initial anchors gained +0.255 points over current (97.5% interval −0.185 to +0.745) and +0.245 over frozen (−0.326 to +0.862). Each required at least +0.25 with a positive lower endpoint. Against the original flat rule, the difference was +1.583 points, at considerably higher cost. Frozen had the lowest squared score error of the four, 0.4472 per image.

- Frozen minus current was +0.010 points (95% interval −0.497 to +0.490). With 80 labels, it lost 2.25 points on Fashion-MNIST and gained 2.50 on KMNIST.
- With initial anchors, assigning current probe errors to the correct images gained only +0.057 points over permuting them (−0.438 to +0.628). This leaves the value of targeted probe feedback unresolved.
- At exactly 128 features, initial anchors raised participation from 8.14 to 10.38 and lowered late response similarity from 0.766 to 0.709. Accuracy rose by 0.497 points over current (+0.057 to +0.945) but only 0.018 over frozen (−0.435 to +0.484). Forcing growth also changes stopping and pruning, so these are secondary results.

## Can we keep the early advantage?

Current errors led at cap 32 on validation. After seeing this, we tried **delayed anchoring** on the same blocks. Run ordinary rotation through round 32. Starting at round 33, return to the residual saved **before the first neuron** for the anchor and overlap. Keep current probe weights and current ranking throughout. Do not restart a stopped run.

| Exploratory three-seed mean | Cap 32 | Cap 128 |
|---|---:|---:|
| Current | 74.202% | 75.489% |
| Initial anchor | 73.892% | 75.593% |
| Frozen | 73.872% | 75.464% |
| Delayed | 74.202% | 75.975% |

Delayed gained +0.486 points over current (+0.214 to +0.746), +0.511 over frozen (+0.296 to +0.732) and +0.382 over initial anchors (+0.135 to +0.636). It led in all three seed averages. This was an exploratory reuse of the validation blocks. Extra seeds do not create new independent datasets.

### Separate follow-up on the 32-round switch

We wrote a [follow-up plan](../../experiments/feedback/delay.md) before fitting 18 additional QMNIST blocks and six KMNIST blocks. Evaluation images were new. KMNIST used Phase 1 training pools 10–15 and previously unused images from the official training set for evaluation. All 23,760 images were distinct and disjoint from the validation sample. This narrower two-dataset check changes the dataset mix and KMNIST evaluation source. The accuracy levels cannot be compared directly across studies.

| Cap 128, three seeds | QMNIST 80 | QMNIST 640 | KMNIST 80 | KMNIST 640 | Mean | Live | Participation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 74.15 | 88.65 | 61.61 | 79.25 | 75.916% | 84.50 | 9.31 |
| Delayed | 74.36 | 88.92 | 61.69 | 81.00 | 76.494% | 89.62 | 12.03 |
| Freeze both after 32 | 74.72 | 89.01 | 62.56 | 80.72 | 76.752% | 86.92 | 12.10 |
| Frozen from the start | 75.00 | 89.29 | 63.11 | 81.11 | 77.127% | 89.51 | 12.87 |

**Delayed passed against current and failed against frozen.** The paired differences were +0.579 points (97.5% interval +0.164 to +1.009) and −0.633 (−1.167 to −0.214). Frozen beat current by 1.212 points (+0.802 to +1.648). This time frozen was already ahead at 32 rounds, 74.824% versus 74.668%. Switching both inputs after 32 instead of only the anchor gained 0.258 points (−0.084 to +0.635). Correct targeting of late probe weights still lacks clear support.

## Decision

Keep the existing default. For a strong baseline at cap 128 use `ncn.fit_anchored(x, y, seed=3, max_births=128, freeze_probes=True)`. Try `ncn.fit_delayed(x, y, seed=3, max_births=128)` to preserve the first 32 rounds of current-error rotation. Both use the ordinary [prediction interface](../../README.md). Only the fit retains a copy of the initial residual. No backpropagation or validation labels enter training.

The strongest evidence concerns feature diversity. Freezing the prototype can help NCN recognize familiar directions and explore alternatives. The accuracy benefit depends on the data, stopping and width. A useful next test is whether current errors add value beyond **ranking** when construction uses only labels and image variation. Compare against frozen construction at matched training time on new tasks before replacing the reference.

## How to reproduce

All accuracy means weight datasets equally, then blocks and label budgets equally. Repeated seeds are averaged inside each block. Each interval uses 20,000 paired bootstrap draws of whole blocks within datasets with NumPy seed 9151. The two planned baseline comparisons in each validation stage use two-sided 97.5% intervals. Other intervals are descriptive 95%. These intervals describe the observed tasks. They do not capture uncertainty about new datasets or all the exploratory choices. Timings cover fitting on one CPU thread, excluding evaluation. Equal caps do not imply equal time or equal numbers of live neurons.

From the repository root with [dependencies](../../../requirements.txt) installed, check the saved results without downloading data or training.

```powershell
python -m ncn.experiments.feedback.analyze
python -m ncn.experiments.feedback.robustness
python -m ncn.experiments.feedback.delay
python -m unittest discover -q
```

To rerun into the ignored scratch directory, use the following commands. Validation runs first here to populate the image cache. The study itself ran diagnosis and angle comparisons before validation.

```powershell
$run = "ncn/results/runs/feedback"
python -m ncn.experiments.feedback.validate --download --folder $run
python -m ncn.experiments.feedback.diagnose --folder $run
python -m ncn.experiments.feedback.angles --folder $run
python -m ncn.experiments.feedback.analyze --folder $run --write
python -m ncn.experiments.feedback.robustness --folder $run --run
python -m ncn.experiments.feedback.delay --folder $run --run
```

The optional figure uses Matplotlib via `python -m ncn.experiments.feedback.plot --folder $run`. The full replay requires cached pixels matching the earlier manifests. On this machine Python could not validate the USPS download certificate. We fetched the [USPS training archive](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2) with PowerShell into `shared/datasets/cache/usps.bz2` and verified torchvision's MD5 `ec16c51db3855ca6c91edd34d0e9b197`. Software versions are in the manifest. Runtime varies and different numerical environments may change predictions.

| Evidence | Contents |
|---|---|
| [Measurements](tables.md) | All development and validation comparisons with intervals and decision checks |
| [Development](development.csv) · [Diagnostics](diagnostics.csv) · [Angles](angles.csv) | 720 original diagnostic fits plus 300 exploratory fits, each recorded at 32, 64 and 128 |
| [Validation](validation.csv) · [Manifest](manifest.json) | 600 fits, split and source fingerprints, software versions and CSV checksum |
| [Seed comparison](seeds.csv) | 540 additional fits with two checkpoints each plus 360 records reused from validation |
| [Delayed follow-up](delay.csv) | 576 additional fits, 32 and 128 checkpoints, block and prediction hashes |
| [Experiment code](../../experiments/feedback/) · [Model tests](../../tests/test_anchored.py) | Split construction, controls, paired analysis and checks against an independent proposal calculation |

In total 2,736 training trajectories were run across these stages. Checkpoints and reused records are never counted as independent fits.
