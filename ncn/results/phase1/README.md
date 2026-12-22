# Phase 1 · Does NCN learn from its current mistakes?

**Decision.** Keep the existing rule as the reference. Correctly pairing errors with images helped at the default 32 rounds. Recomputing the errors added a small accuracy gain over keeping the initial errors fixed. It missed our minimum useful effect, and the advantage disappeared at larger widths. The full Phase 1 claim did not pass.

[Protocol](../../experiments/phase1/protocol.md) · [Detailed tables](tables.md) · [Run records](runs.csv) · [Data and code hashes](manifest.json) · [Exploratory width measurements](width.csv)

## What passed at 32 rounds

Each row compares the same training and evaluation examples. The advantage is NCN accuracy minus control accuracy, calculated before rounding. A pass required a mean gain of at least one percentage point, a positive mean on each dataset and a positive lower interval endpoint.

| Method | Held-out accuracy | NCN advantage | 98.75% paired interval | Outcome |
|---|---:|---:|---:|---|
| NCN | 72.99% | — | — | Reference |
| Frozen initial errors | 72.47% | +0.52 pp | +0.25 to +0.80 | Missed minimum effect |
| Shuffled errors | 70.99% | +1.99 pp | +1.64 to +2.35 | Passed |
| Random directions | 63.40% | +9.59 pp | +9.18 to +10.00 | Passed |
| Tuned direct ridge | 71.41% | +1.58 pp | +1.21 to +1.97 | Lost on Fashion-MNIST |

**Does NCN learn from labels?** When training labels were randomly reassigned, mean held-out accuracy fell to 9.83%. All six dataset and budget means were within two percentage points of the ten-class chance level. This supports a real dependence on the labels.

**Does updating the errors help?** NCN beat the frozen control in 79 of 120 pairs, tied in one and lost in 40. The average benefit was positive but small. At 80 labels it reached +1.73 points on Fashion-MNIST and only +0.008 on KMNIST. At 640 labels it lost 0.21 points on Fashion-MNIST. Mean squared score error was worse for NCN (0.4754 versus 0.4674, lower is better). This limits the case for repeated updates.

**Does it beat a simpler model?** Direct ridge won on Fashion-MNIST by 0.31 points averaged over the two budgets. At 640 labels there, ridge scored 77.05% and NCN scored 75.82%. NCN's gains on MNIST and KMNIST lifted the overall average. Ridge sees the full normalized input, while the NCN readout uses prototypes and a budget-dependent base. This comparison measures practical performance of two pipelines. The frozen and shuffled controls isolate the proposal mechanism more directly.

![Mean held-out accuracy and NCN advantage over frozen and shuffled errors by growth cap](growth.png)

The dotted line marks the primary endpoint. The initial state differs by budget. At 80 labels only an intercept contributes. At 640 labels the initial classifier already has 32 random projections. The ridge line shows an independent classifier that does not grow.

## Why frozen errors are competitive

At 80 balanced labels the initial classifier predicts 0.1 in every class. For a class column, the positive part of the residual is 0.9 on members of that class and zero elsewhere. Normalization cancels the factor 0.9. The first ten proposal directions are exactly the normalized class means in the centered unit-vector space. The [test](../../tests/test_phase1.py) checks this identity.

Freezing those errors preserves a useful supervised representation. Two newly sampled contrasts still vary each round. Selection, refitting and pruning continue using the current errors in both methods. The small gap estimates the extra value of updating **proposal construction**. A shuffled control also gets supervised selection. It can learn even with incorrect error assignments.

## Growth and the 128-round reversal

Mean NCN training accuracy rose from 92.44% to 94.04% between 32 and 128 allowed rounds. Held-out accuracy gained only 0.36 points, from 72.99% to 73.34%. On KMNIST at 80 labels it fell by 1.02 points. All 120 NCN fits stopped before 128 births. The 128-round cap left 59.76 live features on average for NCN and 91.77 for shuffled errors. Shuffled errors reached 74.43%, beating NCN by 1.08 points.

### Equal feature counts

The protocol included 32 forced features. **After seeing the reversal**, we extended that diagnostic to 64 and 128 on the same blocks. We disabled pruning and early stopping for all methods. All 480 fixed-width results at 32 were reproduced during the extension.

| Exact features | NCN | Frozen | Shuffled | Random |
|---:|---:|---:|---:|---:|
| 32 | 72.99% | 72.46% | 70.98% | 63.40% |
| 64 | 73.52% | 73.34% | 73.31% | 65.55% |
| 128 | 73.84% | 73.91% | 75.09% | 69.27% |

Shuffled errors led by 1.25 points at equal width and won five of six setting means at 128. A difference in the number of live features alone cannot explain the reversal. The extra runs are exploratory. They change two parts of the growth rule and reuse the original evaluation data.

## What to investigate next

One hypothesis is that current errors keep producing similar directions after the easy class structure is captured. To test this, measure candidate similarity to the existing features and incremental validation improvement by round. Compare the unchanged rule with proposals that encourage diversity. Keep proposal count, readout and live width matched. Define the decision rule first and use a separate evaluation set. The present study did not measure redundancy directly.

## Evidence and limits

- **Sampling.** Twenty disjoint balanced blocks per dataset, with 640 training and 1,280 evaluation images per block. The 80-label set is nested inside the 640-label set. The study used 76,800 evaluation images across the three datasets. Identical images were excluded within each dataset, as were all images from the saved NCN reference splits. Earlier work used these datasets. Writer independence and generalization to new domains remain untested.
- **Pairing.** All methods shared each block. The 120 paired settings contain 60 blocks. The bootstrap resampled blocks within each dataset and kept the budgets together. The intervals describe these datasets and sampling rules. They do not quantify uncertainty across a population of tasks.
- **Scope.** This tests the flat prototype learner on balanced grayscale images. It does not establish novelty, superiority over backpropagation, transfer learning or reliability under distribution shift.
- **Checks.** Two CPU runs produced byte-identical primary CSV files and manifests. The unchanged public learner also matched all 32 previous CUDA reference fits. The implementation checks the common starting state, first-round equality with frozen errors, objective monotonicity and stable predictions after stopping. See [tests](../../tests/test_phase1.py).
- **Counts.** Each setting has four growth trajectories with nine checkpoints, four fixed-width fits, one permuted-label fit and one tuned direct ridge result. These produce 5,040 primary and diagnostic measurements. The follow-up adds 960 measurements at widths 64 and 128. Checkpoints from one trajectory are correlated.

## Reproduce from the repository root

Install the root requirements. Read the archived results without fitting or downloading data.

```powershell
python -m ncn.experiments.phase1.analyze
python -m ncn.experiments.phase1.width
```

Rebuild all measurements into an ignored directory, leaving the tracked records unchanged. The first command fetches missing datasets. The original CPU run took about 72 seconds with cached data. The last command reruns the exploratory extension.

```powershell
python -m ncn.experiments.phase1.run --download
python -m ncn.experiments.phase1.analyze --folder ncn/results/runs/phase1 --write
python -m ncn.experiments.phase1.width --folder ncn/results/runs/phase1 --run
```

To regenerate the figure, install Matplotlib (tested with 3.10.8) and run the plot module.

```powershell
python -m pip install matplotlib
python -m ncn.experiments.phase1.plot --folder ncn/results/runs/phase1
```

### Record format

- `runs.csv` identifies a fit by dataset, block, model seed, label count, track, method and round cap. The direct ridge row is recorded once per setting with cap zero. The null track permutes training labels. The fixed track forces 32 features. The growth track records a single trajectory at each cap.
- `births` counts accepted features before pruning. `live` is the remaining learned feature count. `ridge_sum` is the regularization coefficient in summed-loss units. `train_hits` and `hits` are correct counts out of `labels` and `total` respectively. `error` is held-out mean squared vector error, summed over classes. `objective` includes mean training error, the ridge penalty and the live feature cost. The cost is recorded even when the fixed-width rule ignores it.
- `prediction_hash` is SHA-256 of the ordered predicted class bytes. The manifest contains the environment, normalized source hashes, raw dataset hashes, and SHA-256 of ordered little-endian int64 split indices. The deterministic split generator reconstructs the indices. `width.csv` uses the same block IDs, seeds and counts. No images or model weights are tracked.
- The analysis checks the code and protocol against the manifest. Reproduce from the corresponding Git revision if later changes invalidate those hashes. The protocol was recorded locally before fitting. It has no independent timestamp.
