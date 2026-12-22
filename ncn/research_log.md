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

## Open question

Do updated errors improve generalization over fixed initial errors and simpler classifiers? Use a fresh evaluation partition for that study. Define the comparison and success criteria before looking at its results.
