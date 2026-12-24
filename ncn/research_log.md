# NCN research log

## Reference rule · P36

**Question.** Can the number of labeled examples guide the use of random input features?

**Decision.** Use flat residual-weighted prototypes with random projections disabled at exactly 80 labels. At other sizes the default keeps the projections. The 640-label comparison is unchanged by construction.

| Dataset | 80 labels | 640 labels |
|---|---:|---:|
| Fashion-MNIST | 69.65% | 76.45% |
| MNIST | 71.04% | 84.97% |

These are mean accuracies for eight training pools per dataset. Each 80-example set is nested in a 640-example set. The pools share 2,560 evaluation images per dataset. These runs are correlated. The two budgets do not establish a general crossover point.

**Reproduction.** The [32 reference rows](results/reference.csv) and [indices](experiments/indices.json) preserve the selected rule from commit `013c5f1`. The cleaned implementation reproduced all 32 class prediction hashes on CUDA. Replaying these known splits checks implementation consistency.

## Phase 1 · Error feedback

**Question.** Does updating the errors used to construct features improve held-out accuracy? The [protocol](experiments/phase1/protocol.md) fixed the primary endpoint at 32 rounds. Each control comparison required at least a one-point gain overall, positive means on all three datasets and a positive lower interval endpoint.

**Finding.** Across 60 disjoint blocks with two nested budgets, NCN beat shuffled errors by 1.99 percentage points and random directions by 9.59. The gain over frozen errors was 0.52 points. The 1.58-point average gain over tuned ridge included a loss on Fashion-MNIST. The shuffled control overtook NCN at 128 rounds. A separate exploratory check with exactly 128 features reproduced that reversal.

**Decision.** Two of four comparisons passed. Keep the reference learner unchanged. Test whether later proposals repeat existing features before changing the growth rule. See the [full report](results/phase1/README.md), [measurements](results/phase1/tables.md) and [code](experiments/phase1/run.py).

## Phase 1 follow-up · Repeated features

**Question.** Why does shuffled construction overtake NCN at large widths? The [protocol](experiments/redundancy/protocol.md) separated evidence of repetition from a test of whether penalizing it improves accuracy.

**Finding.** All 720 earlier prediction hashes matched. On 36 fresh blocks, NCN moved from a 1.82-point lead at 32 features to a 1.29-point deficit at 128. Of features 33–128, 32.87% closely matched an earlier response on evaluation images, compared with 1.20% for shuffled construction. The penalty reduced repetition without improving accuracy. Switching to shuffled or covariance proposals after feature 32 gained 1.39 and 1.30 points respectively. In an exploratory follow-up the ten class-based slots had 0.9965 mean absolute correlation with their own previous-round responses.

**Decision.** Repetition replicated. The predeclared causal test failed. Keep the default unchanged and test a broader candidate generator with normal stopping on separate data. [Report](results/redundancy/README.md) · [Detailed tables](results/redundancy/tables.md) · [Experiment code](experiments/redundancy/run.py)

## Construction redesign · Error-weighted rotation

**Question.** Can variation within an error request create distinct features and improve accuracy while preserving useful feedback? The [protocol](experiments/construction/protocol.md) follows a six-variant development screen. It separates ordinary growth, matched-width comparisons and historical replay.

**Finding.** On 30 new blocks, rotating familiar directions increased accuracy by 0.62 points at cap 32 and 1.71 points at cap 128. At exactly 128 features the proportion of late features matching an earlier one at absolute correlation ≥0.95 fell from 33.13% to 3.13%. The accuracy and feature diversity criteria passed. The proposal error assignment and update criteria failed. In a separate exploratory experiment, using current errors for ranking beat using initial errors for ranking by 4.40 points at width 128.

**Decision.** Expose the experimental method through `ncn.fit_rotated`. Keep the default unchanged. Prioritize evaluating simpler proposal sources with current-error ranking at matched training cost. [Report](results/construction/README.md) · [Tables](results/construction/tables.md) · [Rule](theory/rotation.md)

## Feedback in neuron construction

**Question.** Why could initial errors beat current errors? The [diagnostic plan](experiments/feedback/diagnosis.md) varies the prototype and probe separately. All variants rank with current errors.

**Finding.** As the prototype drifted, NCN rotated less and later neurons responded more like earlier ones. Stable anchors raised participation from 8.14 to 10.38 at exactly 128 features on separate images. The earlier 0.535-point frozen advantage fell to 0.010 with ordinary stopping. The [stable anchor test](experiments/feedback/validation.md) passed neither accuracy comparison.

**Follow-up.** A switch to initial anchors after 32 rounds led on the reused validation blocks over three seeds. On [24 additional blocks](experiments/feedback/delay.md) it beat continuous updates by 0.579 points but lost to frozen construction by 0.633. The gain over current passed the test. The comparison against frozen failed.

**Decision.** Keep the default. Provide `fit_anchored` and `fit_delayed` for experiments. Treat frozen construction with current ranking as a required baseline for the next comparison. [Report and replay](results/feedback/README.md) · [Tables](results/feedback/tables.md)

## Construction without prediction errors

**Question.** Can proposals be generated before learning begins if current errors choose the winner? The [plan](experiments/ranking/protocol.md) allowed a loss of half a percentage point against each rotated baseline at 640 labels and 128 rounds. It tested centered labels with live overlap, a fixed label bank and an image-only bank.

**Finding.** All six comparisons passed on 35 new blocks across Optical Digits, Pen Digits and CIFAR-10. The fixed label bank reached 69.47% versus 69.56% for current and 69.59% for frozen. The image-only lower bound against current was close to the threshold at −0.493. With identical label-based proposals and exactly 128 features, current ranking beat initial ranking by 2.73 points and random choice by 1.18. At 50 ms the fixed label bank still trailed current construction by 0.61 points. All 360 earlier baseline hashes matched.

**Decision.** Keep current ranking and retain the original default. Use `fit_bank` as an experimental control with no feedback into construction and `fit_labels` for label prototypes with adaptive rotation. Test early learning efficiency separately. [Report and reproduction](results/ranking/README.md) · [Measurements](results/ranking/tables.md) · [Code](src/ranking.py)

## Building stronger early neurons without prediction errors

**Question.** Can a fixed candidate sequence learn faster while preserving later accuracy? A [six-variant screen](experiments/prototypes/screen.md) selected class prototypes adjusted for within-class variation with gradual rotation. The [validation plan](experiments/prototypes/protocol.md) specified two early tests and one late test on 28 blocks with new evaluation images.

**Finding.** With 640 labels the new rule reached 66.343% at 32 rounds. It gained 0.645 points over the old fixed bank and met the competitiveness criterion against current-error construction. Mean class separation rose from 32.94% to 39.04% relative to the bank. At 128 rounds the rule trailed by 0.438 points and failed the retention test. Gains at the 50 ms checkpoint were uncertain. An exploratory follow-up found that gradual rotation alone gained 0.503 points over the bank at 128 rounds with 80 labels.

**Decision.** Offer `fit_prototypes` as an experimental short-run method. Keep current-error ranking and the original default. Check the gradual schedule on independent low-label tasks. [Report](results/prototypes/README.md) · [Tables](results/prototypes/tables.md) · [Follow-up](results/prototypes/followup.md) · [Rule](theory/prototypes.md)

## Independent replication of gradual rotation

**Question.** Does the earlier 0.503-point gain at 80 labels and 128 rounds persist outside the development tasks? The [protocol](experiments/gradual/protocol.md) required at least 0.50 points, a positive lower paired interval endpoint and positive means on all three new tasks.

**Finding.** Across 45 blocks of notMNIST, EuroSAT and SVHN, the 80-label lead over immediate rotation shrank from 1.010 points at 32 rounds to 0.096 at 128 [−0.124, +0.313]. The late gain failed all three criteria. The test at exactly 256 neurons gave −0.102 points. At 640 labels and cap 128 the difference was −0.145. Both schedules outperformed current-error construction there, largely on SVHN.

**Decision.** Keep `fit_gradual` experimental and retain the default. In the exploratory comparison at 640 labels, forcing 256 neurons without pruning improved both schedules by about 1.8 points over ordinary growth on the same first seed. Investigate stopping and pruning separately at matched cost. [Report](results/gradual/README.md) · [Tables](results/gradual/tables.md) · [Rule](src/gradual.py)
