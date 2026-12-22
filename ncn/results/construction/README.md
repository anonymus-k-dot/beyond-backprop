# Error-weighted rotation compared with original NCN

**The redesigned learner produced more distinct features and improved held-out accuracy. Current errors helped most when choosing a winner.** For building the proposals, keeping the first errors fixed worked better than updating them at the 128-round cap. The original remains the default. Use [`ncn.fit_rotated`](../../src/rotation.py) for the experimental rule.

[Mathematics](../../theory/rotation.md) · [Protocol](../../experiments/construction/protocol.md) · [Complete tables](tables.md) · [Run records](runs.csv) · [Manifest](manifest.json)

## What changed?

Original NCN forms a prototype by averaging images in proportion to how much they need a correction. The [prior investigation](../redundancy/README.md) found that ten of twelve proposals barely changed between late rounds. The new rule uses the same images to construct a second direction, giving larger errors more influence over how it varies. When a prototype closely resembles a live feature, the new rule rotates it further toward that variation. It recomputes overlap against surviving features at every step.

The first proposal batch is unchanged. The model still scores twelve candidates by exact training loss reduction, fits a ridge classifier and removes features that stop paying for their cost. No gradients, external embeddings or additional labels are used.

![Accuracy with normal growth and fraction of repeated features at matched width](comparison.png)

## Primary results on fresh blocks

These means give equal weight to each dataset and both label budgets. The intervals come from 20,000 paired bootstrap resamples of whole blocks within datasets. They are marginal 95% intervals for these tasks. Differences use unrounded values.

| Measurement | Original | Rotated | Difference |
|---|---:|---:|---:|
| Accuracy at the default 32-round cap | 71.75% | 72.38% | +0.62 pp [0.29, 0.97] |
| Accuracy at the 128-round cap | 71.87% | 73.58% | +1.71 pp [1.38, 2.07] |
| Squared score error at cap 128 | 0.4947 | 0.4717 | −0.0230 |
| Mean live features at cap 128 | 60.50 | 77.61 | +17.11 |
| Median CPU fit time at cap 128 | 41.2 ms | 74.1 ms | +32.9 ms |
| Accuracy at exactly 128 features | 72.56% | 74.20% | +1.65 pp [1.26, 2.05] |
| Late nearest correlation at equal width | 0.878 | 0.770 | −0.108 |
| Late features with a close match | 33.13% | 3.13% | −30.00 pp |
| Participation ratio at equal width | 4.82 | 7.95 | +3.13 |

**Accuracy passed.** At cap 128 the new rule won 50 of 60 paired settings with one tie and nine losses. All six dataset-by-budget means improved. Gains were smallest for Fashion-MNIST at 80 labels (+0.25 points) and largest for KMNIST at 640 labels (+3.25). The new rule retained more features and took about 1.8 times as long to fit in this CPU run. Timing includes training and checkpoint capture, excludes evaluation and depends on hardware.

**Distinctness passed.** Forcing the same width by disabling stopping and pruning preserved most of the accuracy improvement. For each feature added after the first 32, we computed the strongest absolute Pearson correlation with an earlier learned feature on unseen images. A close match reached 0.95. The reduction in mean nearest correlation was 0.108 [0.104, 0.112]. The participation ratio, tr(C)² / tr(C²) for the feature correlation matrix C, also increased. These measure response diversity. They do not prove statistical independence or establish that diversity alone caused the accuracy gain.

## Where do current errors help?

### Constructing proposals

The following controls change the errors used to build directions while preserving the true current errors for ranking and fitting.

| Construction rule | Cap 32 | Cap 128 |
|---|---:|---:|
| Rotated, current errors | 72.38% | 73.58% |
| Rotated, errors permuted across images | 70.52% | 74.26% |
| Rotated, initial errors reused | 72.66% | 74.11% |
| Rotated, permutation begins after round 32 | 72.38% | 73.99% |
| Original, errors permuted across images | 70.19% | 73.51% |
| Covariance directions from the start | 69.48% | 73.20% |
| Original through round 32, then shuffled | 71.75% | 73.53% |

**Error assignment and continual updating failed the planned tests at cap 128.** Pairing errors correctly gave rotation a 1.85-point advantage over mispairing at cap 32. At cap 128 the effect reversed to −0.68 [−1.08, −0.29]. Rotation also trailed frozen requests by 0.53 points [−0.93, −0.15]. Freezing still allows new random contrasts, rotations, live directions and supervised selection at each step. It freezes only the residual matrix used to propose features.

The difference from the simpler switch was +0.045 points [−0.42, +0.50]. The data do not establish a clear advantage over that alternative. The rotated learner also had fewer live features than its mispaired control. The next comparison removes that width difference.

### Ranking proposals

This **exploratory follow-up** used the same 30 blocks after inspecting the primary comparison. It forced identical widths, retained all twelve candidates per round and changed the residual matrix in the gain numerator separately from the residuals used to construct directions. The ridge classifier always refit to the real training labels. Permutations for ranking and construction used independent random streams.

| Construction errors | Ranking errors | 32 features | 128 features |
|---|---|---:|---:|
| Current | Current | 72.38% | 74.20% |
| Permuted | Current | 70.52% | 74.70% |
| Initial | Current | 72.62% | 74.75% |
| Permuted after 32 | Current | 72.38% | 74.70% |
| Current | Initial | 65.77% | 69.80% |
| Current | Permuted | 66.15% | 71.78% |
| Current | Permuted after 32 | 72.38% | 73.66% |
| Permuted | Independently permuted | 65.57% | 71.25% |

The clearest signal came from **ranking with current errors**. At width 128, updating the ranking residual instead of reusing the initial one gained 4.40 points [3.45, 5.40]. Compared with permuting only the ranking errors after width 32, the gain was 0.54 [0.14, 0.96]. With the ranking intact, updating the construction errors instead of freezing them lost 0.55 points [−0.97, −0.14]. Correct error assignment matters differently in these two operations. The controls diverge after their first different choice, so these are whole-trajectory effects.

[Selection experiment](../../experiments/construction/selection.py) · [Selection records](selection.csv)

## Development and independent checks

The [development screen](pilot.csv) used only the first four old Phase 1 blocks per dataset. Each row below averages 24 settings. We selected local after comparing multiple criteria on those reused images. The threshold version had the highest mean at cap 128. Local had the highest mean at 32, lowest score error at 128, and gains at both caps in both budget averages. The [protocol](../../experiments/construction/protocol.md) records all variants and the selection rationale before the fresh comparison.

| Development variant | Cap 32 | Cap 128 | Score error at 128 |
|---|---:|---:|---:|
| Original | 73.63% | 74.03% | 0.4754 |
| Linear | 73.68% | 75.00% | 0.4617 |
| Square | 73.84% | 75.06% | 0.4577 |
| Threshold | 73.60% | 75.33% | 0.4612 |
| Weighted | 73.66% | 75.18% | 0.4573 |
| Local, selected | 73.99% | 75.26% | 0.4533 |
| Constant | 73.04% | 74.55% | 0.4864 |

**New blocks.** The [split builder](../../experiments/construction/splits.py) drew 12 QMNIST, 6 Fashion-MNIST and 12 KMNIST blocks, each with 640 training images and 400 evaluation images. Training sets of 80 are nested in those of 640. Each block is balanced and shares its evaluation images across budgets and variants. Exact pixel duplicates of previous study images were excluded. QMNIST uses its extra test50k pool for internal splits after excluding pixel matches to MNIST. The other datasets use remaining official training rows. These are internal comparisons on 12,000 evaluation images. They are not official leaderboard scores. Earlier experiments may have used other splits of these datasets. Writer independence is untested.

**Old blocks.** The separate replay of all 60 original Phase 1 blocks reproduced 480 original prediction hashes. At cap 128 rotation improved the old mean from 73.34% to 74.77%. Fashion-MNIST with 80 labels declined from 69.15% to 68.80%. These data include the development subset and are excluded from the primary estimates.

## Decision

Keep `ncn.fit` unchanged and offer `ncn.fit_rotated` as an experimental option. The evidence supports broader proposals plus current-error ranking. It leaves open whether a simpler proposal source would work as well. The next test should compare frozen and updated construction under matched time and feature budgets, while keeping current-error ranking in both. Reserve new data before selecting a default.

## Reproduce

Run from the repository root with the existing requirements. These commands use saved records only.

```powershell
python -m ncn.experiments.construction.pilot --folder ncn/results/construction
python -m ncn.experiments.construction.analyze
python -m ncn.experiments.construction.selection
```

To retrain, the first command downloads any missing datasets through torchvision and rebuilds the fresh comparison and old-block replay. The next commands repeat the pilot, write the tables and rerun the selection study. Outputs go to the ignored run directory. The optional plot requires Matplotlib (tested with 3.10.8).

```powershell
python -m ncn.experiments.construction.run --download
python -m ncn.experiments.construction.pilot --run
python -m ncn.experiments.construction.analyze --folder ncn/results/runs/construction --write
python -m ncn.experiments.construction.selection --folder ncn/results/runs/construction --run
python -m ncn.experiments.construction.plot --folder ncn/results/runs/construction
```

### Record guide

- [Pilot](../../experiments/construction/pilot.py) writes 336 rows from 168 trajectories. The development CSV reproduced exactly. [Main run](../../experiments/construction/run.py) writes 3,000 rows from 840 trajectories. The follow-up adds 960 rows from 480 trajectories. Measurements at different widths of a trajectory are correlated.
- `normal` means the public admission and pruning rules with snapshots at the stated cap. A stopped model is carried forward. `fixed` forces exactly 128 features. Births count admissions, live counts surviving features. `fit_ms` covers a full trajectory and appears only at 128. Expect timing and CSV digests to change on reruns.
- Training accuracy divides train hits by label count. Evaluation accuracy divides hits by total. Error sums squared differences from one-hot targets across classes and averages images. The training objective adds readout regularization and feature cost. Nearest correlation uses surviving features. Late correlation and high-match fraction use live positions 33 onward, blank when unavailable. The primary diversity comparison uses the fixed track only.
- The [analyzer](../../experiments/construction/analyze.py) verifies primary file digests, pairing and branch starts. The [manifest](manifest.json) includes source hashes, versions, image and label hashes, seeds and SHA-256 of ordered little-endian int64 split indices. Prediction hashes use ordered uint8 classes. The optional exploratory study rechecks all 60 rotated fixed-width prediction hashes. No weights or raw images are tracked.
