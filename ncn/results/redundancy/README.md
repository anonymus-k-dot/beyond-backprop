# Why shuffled errors overtake NCN

**NCN repeatedly constructs features that respond to the same images. The strongest evidence points to the way it proposes candidates.** At 128 features the shuffled control won again on new blocks. Providing different candidates after feature 32 improved accuracy. Penalizing repeats among the existing candidates barely helped. The study confirms repetition and leaves its precise causal contribution unresolved.

[Protocol](../../experiments/redundancy/protocol.md) · [Full tables](tables.md) · [Primary records](runs.csv) · [Exploratory records](proposals.csv) · [Run manifest](manifest.json)

## What changed as the network grew?

On the 36 fresh blocks, NCN led at 32 features by 1.82 percentage points. NCN continued improving, gaining 1.00 point by width 128. Shuffled errors gained 4.11 points over the same interval. At 128, NCN trailed by **1.29 points** (paired 95% interval for NCN minus shuffled, −1.67 to −0.90). The original Phase 1 gap at 128 was −1.25 points.

![Held-out accuracy at each width and frequency of highly correlated features](redundancy.png)

All methods used 12 proposals per round and exactly the stated number of learned features. No pruning or early stopping was allowed. The same supervised gain calculation and ridge refit applied to both NCN and shuffled. Shuffling breaks the link between a training example and its error **only during proposal construction**. A candidate still has to help predict the correct labels to win against its alternatives.

## How much repetition was there?

For each new feature we measured its response on every evaluation image. We correlated that vector with each earlier learned feature's responses and took the largest absolute Pearson correlation. A value near one means that an existing feature already has a very similar or opposite response pattern. It does not imply the features are identical or equally useful.

| Late features 33–128, fresh blocks | NCN | Shuffled |
|---|---:|---:|
| Mean nearest correlation of all candidates on training images | 0.949 | 0.768 |
| Mean nearest correlation of selected features on training images | 0.874 | 0.692 |
| Mean nearest correlation of selected features on held-out images | 0.877 | 0.706 |
| Held-out nearest correlation at least 0.95 | 32.87% | 1.20% |
| Mean nearest absolute direction cosine | 0.788 | 0.515 |
| Participation ratio at width 128 | 4.80 | 9.19 |

The mean held-out correlation gap was +0.171 (95% interval +0.166 to +0.177). It was positive in all six dataset and budget combinations and closely matched the original blocks (+0.172). Both methods get more opportunities for a close match as they grow. Comparing equal widths controls for that opportunity.

The participation ratio summarizes how concentrated the feature responses are across linear directions. For the correlation matrix C it is tr(C)² / tr(C²). Higher values mean that variation is spread over more directions. A value of 4.80 does not mean that only five neurons are useful. Even exact duplicates can change ridge regularization because two weights can share a coefficient at lower squared cost.

## What happens if we intervene?

The five branches below started from the exact same first 32 NCN features. The unchanged reference reached 68.89% at 128. Intervals are paired 95% block bootstrap intervals, in percentage points against NCN. Each method was evaluated on the same images.

| Rule from feature 33 | Nearest held-out correlation | Accuracy | Gain over NCN |
|---|---:|---:|---:|
| Keep NCN | 0.877 | 68.89% | — |
| Penalize correlated candidates | 0.857 | 68.86% | −0.03 [−0.22, +0.13] |
| Randomly assign the penalties | 0.939 | 68.21% | −0.69 [−0.93, −0.46] |
| Use 12 fresh error contrasts | 0.814 | 69.32% | +0.43 [+0.19, +0.68] |
| Sample directions from input covariance | 0.670 | 70.19% | +1.30 [+1.00, +1.62] |
| Switch to shuffled error proposals | 0.712 | 70.29% | +1.39 [+1.06, +1.72] |

**The predeclared causal test failed.** Ranking by training gain times (1 − r²) reduced mean nearest correlation by 0.020, below the 0.05 target. It reduced the high-correlation fraction from 32.87% to 23.31% but missed the required 0.5-point accuracy gain. It beat the randomly assigned penalty by 0.66 points. That comparison partly reflects the random penalty hurting accuracy. We cannot conclude that reducing correlation alone fixes the reversal.

**Changing the source of proposals helped more.** In the switch branch, accuracy improved over NCN in five of six settings. Fashion-MNIST with 80 labels was the exception. Switching beat fully shuffled by only 0.10 points [−0.26, +0.46]. Its advantage over covariance proposals was 0.09 [−0.16, +0.34]. Neither establishes a clear winner. Refitting the last readout with ten times less or more regularization also left shuffled ahead of NCN.

## Where do the repeated proposals come from?

This section is an **exploratory follow-up**. We inspected the previous results before deciding to compare the twelve candidate slots on the same fresh blocks.

Ten slots use the positive residual for a particular class. Two use fresh random combinations of the residual columns. For late rounds we measured how similar a slot's training responses were to its own responses one round earlier, and separately how often the slot beat the other candidates.

| NCN proposal group | Share of slots | Mean absolute correlation with previous round | Mean nearest correlation with accepted features | Share of wins |
|---|---:|---:|---:|---:|
| Ten class requests | 83.3% | 0.9965 | 0.9614 | 24.74% |
| Two fresh contrasts | 16.7% | 0.4878 | 0.8842 | 75.26% |

NCN spent ten of twelve slots proposing nearly the same activation patterns from one round to the next. In the shuffled control, the equivalent ten slots had a round-to-round correlation of 0.3593. This identifies a limit on the candidates available for selection. A different ranking rule can only choose from that set.

### Replace some candidates and keep the selection rule

We replaced slots with normalized XᵀG directions, where X contains the centered unit input vectors and G has independent Gaussian entries. Before normalization these directions have covariance XᵀX. They reflect which directions vary in the data and can be generated without labels. Selection still uses the actual supervised gain.

| Replacement after 32 | Late nearest correlation | Accuracy at 128 | Gain over NCN in pp [95%] |
|---|---:|---:|---:|
| Two rotating class slots | 0.788 | 69.41% | +0.52 [+0.28, +0.76] |
| Both contrast slots | 0.775 | 69.54% | +0.64 [+0.34, +0.94] |
| All ten class slots | 0.714 | 70.04% | +1.15 [+0.87, +1.43] |

Both two-slot experiments used the same two replacement draws per step. The rotating class pair cycled through all ten positions every five steps. Their difference was −0.12 points [−0.39, +0.15]. We cannot pin the problem exclusively on the ten class slots. New input-dependent directions can help even when both existing contrast slots are removed. Changing the proposal distribution alters more than redundancy, including alignment with the input distribution and the supervised gains available for selection.

## What follows for NCN?

Keep the production rule unchanged. The next experiment should test whether a training-only indicator of repeated proposals can trigger a switch to a broader candidate pool. Compare against unchanged NCN, an always-shuffled control, covariance proposals from the start and a fixed switch at 32. Use new data, equal candidate budgets and the normal stopping and pruning rules. The present fixed-width study does not establish how a switch behaves under production stopping.

## Scope and verification

- **Original data.** Rebuilt 60 disjoint Phase 1 blocks, with two nested budgets and two methods. All 720 prediction hashes at widths 32, 64 and 128 matched the archived records.
- **Fresh data.** Twelve new blocks per dataset, each with 640 training images and 720 official test images. The 80-label subset is nested inside the 640. The 25,920 evaluation images are distinct within each dataset and separate from Phase 1 and P36 by raw pixel content. Older work used these datasets. This is not a claim of writer independence or new-domain generalization.
- **Uncertainty.** Resampled entire blocks within datasets 20,000 times, keeping both budgets together. Intervals are marginal and conditional on these datasets. The exploratory comparisons reuse the fresh blocks and were not corrected for multiple testing.
- **Verification.** The primary run recorded 744 trajectories at five widths (3,720 rows). A repeat produced a byte-identical CSV. The exploratory study recorded three late intervals from 360 trajectories (1,080 rows), including replays of the two controls. The primary protocol was recorded locally before fitting. No images or weights were added to Git.
- **Limitations.** Absolute Pearson correlation measures linear similarity. The threshold of 0.95 is diagnostic. Small differences in highly correlated responses may carry useful class information. These interventions do not identify one exclusive cause.

## Reproduce

From the repository root, use the existing requirements. Inspect the archived results without training or downloads.

```powershell
python -m ncn.experiments.redundancy.analyze
python -m ncn.experiments.redundancy.proposals
python -m unittest discover -q
```

Rebuild the records under the ignored run directory. The first command downloads missing image sets and checks the original Phase 1 hashes. The second recomputes the tables. The third fits the exploratory replacements. The last generates the figure and needs Matplotlib (tested with 3.10.8).

```powershell
python -m ncn.experiments.redundancy.run --download
python -m ncn.experiments.redundancy.analyze --folder ncn/results/runs/redundancy --write
python -m ncn.experiments.redundancy.proposals --folder ncn/results/runs/redundancy --run
python -m ncn.experiments.redundancy.plot --folder ncn/results/runs/redundancy
```

### Reading the CSV files

- [Primary runner](../../experiments/redundancy/run.py) records the sample, dataset, block, model seed, budget, method and cumulative width. Accuracy uses hits divided by total. Training hits use the label count. Error is mean squared vector error. Weak and strong hits use final ridge penalties 0.003 and 0.3. Prediction hashes cover ordered uint8 classes. Prefix hashes cover the learned direction matrix.
- In each row, correlation, cosine, high-correlation count, class fraction and mean training gain cover only features added since the previous checkpoint. The gain is the regularized loss drop per accepted feature. The class fraction is blank where there are no class slots. Participation and prediction metrics use the entire prefix. The late averages weight the three 32-feature intervals equally.
- [Exploratory runner](../../experiments/redundancy/proposals.py) records the first ten and last two slots separately. Stability compares a slot with the same slot one step earlier. The r columns compare proposals with earlier selected features. Alternative wins count the fraction selected from replacement slots. Seeds and splits match the primary fresh blocks.
- [Analysis](../../experiments/redundancy/analyze.py) checks input hashes, pairing, counts and identical branch starts. Use the matching repository revision for archived results if these source files later change.
