# Born at the Crossing

## Growing Neural Crystallization Networks from Prediction Errors

**Research report · Beyond Backprop · Revised 11 December 2026**

### Abstract

Can a network's prediction errors tell us how to build its next neuron? We study the Neural Crystallization Network (NCN), a constructive learner that writes the incoming weights of a new nonlinear unit without backpropagation. We invert a crossing activation, select a nearby solution using Gaussian noise, and fit a shared weight vector by regularized least squares. Across 12 image-classification conditions, this reduced first-round hidden-target mean squared error from 0.6103 to 0.4092. Shuffling the residual assignments raised it to 0.5189. A follow-up isolates the effect of the first selected neuron. With 80 labeled images, it increased test error in all six runs. With 640 labels, it reduced test error in all six. Replacing the inverse fit with a residual-weighted image prototype improved first-neuron accuracy in 15 of 16 additional low-label runs, averaging a 1.13 percentage point gain over the starting predictor. Across seven Fashion-MNIST label budgets, the full NCN reached 54.68% mean accuracy, compared with 65.24% for a small convolutional network and 68.84% for raw joint patches. Spatial NCN and an eight-byte language model both performed better on average when incoming displacements remained random. The results establish a reproducible way to construct neurons from error and expose an early failure of generalization under label scarcity.

## 1. The research question

A network that gets a shoe wrong already has more information than a scalar loss. Its residual says which class it underscored, which classes it overscored, and by how much. Conventional backpropagation can use this information to update the parameters of a differentiable network. NCN asks a different design question. **Can those errors specify a feature that the network is currently missing, including the incoming weights and connections needed to compute it?**

The project began with gradient-free parameter search, closed-form moment estimators and patch classifiers. The patch models supplied a particularly important comparison because they could exploit local image structure with an analytical readout. NCN introduced a growing graph whose new hidden features depend on the current model's mistakes. Three empirical questions follow. Does changing the errors change the manufactured weights? Does the resulting feature lower the fitting objective? Does the change improve prediction on fresh examples? Each question needs its own measurement. [Project history and baseline implementations](../README.md) · [Experiment decision log](plan.md)

## 2. Constructing a neuron

### 2.1 Turn a residual into a hidden target

Let $Y\in\mathbb R^{n\times C}$ be one-hot labels, $F$ the current feature matrix including an intercept, and $W$ its ridge-regression readout. Let $R=Y-FW$. For the image model, the starting features are 32 standardized Gaussian projections of the 196 values obtained by averaging nonoverlapping $2\times2$ pixel blocks. To supply inputs for a new unit, append up to four older unit outputs to the intercept and sketch, giving a matrix $B$. Older units are ranked by the magnitude of their centered covariance with per-example residual energy, scaled by the centered RMS of their activations. Parents always precede their children.

Draw Gaussian vectors $a,b_0$ in input space and $q$ in output space, scaled by inverse square root of their respective input dimensions. Define

$$z=Ba,\qquad d_0=Bb_0,\qquad t=\left[\frac{Rq}{\max(\mathrm{rms}(Rq),10^{-8})}\right]_+.$$

Here $[x]_+=\max(x,0)$. The gate $z$ and initial displacement $d_0$ describe one noise proposal. The vector $t$ asks how much this unit should activate on each example. A different assignment of labels or residuals can change $t$ even when the inputs, graph and random draws stay fixed.

### 2.2 Invert the crossing

The activation is a symmetric second difference of ReLUs,

$$h(z,d)=[z+d]_+ + [z-d]_+ - 2[z]_+ = [\,|d|-|z|\,]_+.$$

For example, take $z=2$ and $d_0=-0.3$. The neuron is silent, and small changes to $d$ leave it silent. If the residual requests an activation of $0.7$, either $d=-2.7$ or $d=2.7$ achieves it. The nearer choice is $-2.7$. With a request of zero, every displacement from $-2$ to $2$ is already acceptable. This simple ambiguity is what the construction rule resolves.

For example $i$, the full inverse set $S_i$ is $[-|z_i|,|z_i|]$ when $t_i=0$, and $\{-(|z_i|+t_i),+(|z_i|+t_i)\}$ when $t_i>0$. Project $d_{0i}$ to its nearest point $u_i$ in that set, breaking a sign tie toward positive. A single vector of incoming coefficients must serve every example. NCN therefore solves

$$b_*=\arg\min_b \frac{1}{n}\|Bb-u\|_2^2+\mu\|b-b_0\|_2^2,$$

$$(B^\top B/n+\mu I)b_*=B^\top u/n+\mu b_0,\qquad \mu=0.03.$$

**What the solve guarantees.** Write $D(b)=n^{-1}\sum_i\mathrm{dist}((Bb)_i,S_i)^2$. Squared distance to the chosen $u_i$ upper-bounds squared distance to $S_i$ for every $b$ and equals it at $b_0$. Minimizing the regularized upper bound gives $D(b_*)+\mu\|b_*-b_0\|^2\le D(b_0)$. Since $h$ is 1-Lipschitz in $d$, the mean squared activation error is at most $D(b_*)$. The guarantee concerns the current examples and their requested hidden response. A shared linear map may be unable to realize all requests, and the request itself can encode accidental features of the training sample. [Implementation](../ncn/core.py) · [Derivation and algebraic tests](../tests/test_ncn.py)

### 2.3 Decide which changes survive

Normalize each candidate feature $v$ by its training RMS, floored at $10^{-8}$. Define $P=\mathrm{diag}(0,1,\ldots,1)$ and $G=F^\top F/n+\lambda P$. The graph objective is mean squared output error plus $\lambda\|PW\|_F^2$ and a cost $\kappa$ for each live unit. The intercept is unpenalized. For $k=F^\top v/n$, the exact reduction in the ridge part after adding $v$ and refitting the readout is

$$\Delta_{\mathrm{add}}=\frac{\|v^\top R/n\|_2^2}{v^\top v/n+\lambda-k^\top G^{-1}k}.$$

The denominator discounts the component already explained by existing features in the regularized fit. Twelve proposals compete against the same graph. The best must pay $\kappa$ to enter. Its incoming coefficients, normalization and parent IDs then freeze. Output weights can change on every refit. For a leaf at column $j$, the exact cost of deleting it and refitting is $\|W_{j,:}\|_2^2/(G^{-1})_{jj}$. A cheaper leaf can be removed. Deleting a parent would alter its children's inputs and invalidate this cost. In exact arithmetic each accepted edit strictly reduces the penalized objective.

~~~text
Fit ridge outputs on the input sketch.
For at most 32 birth rounds:
    Compute residuals and select up to four older features as parents.
    Draw 12 gates, displacements and output directions.
    For each proposal, project onto the requested inverse sets and solve for weights.
    Normalize each feature and compute its exact gain against the current graph.
    Stop if the best gain cannot pay the cost of one new unit.
    Freeze the winning unit, connect its parents and refit the readout.
    Delete and refit while a leaf costs less to remove than to retain.
Save the sketch, normalization, graph in parent order and output coefficients.
~~~

The image runs use $\lambda=0.03$ and $\kappa=0.0005$. The byte model uses $\kappa=0.00001$. Both use the same projection, solve and admission logic for hidden units. During inference, each accepted unit is evaluated once in graph order. [Full algorithm and complexity derivation](NCN.md) · [Byte implementation](../demos/text_ncn.py)

## 3. Closest prior work

Growing a network one unit at a time, freezing successful units, randomizing proposals and fitting linear outputs all have precedents. Cascade-Correlation grows a network around predictive hidden units. Stochastic Configuration Networks supervise the choice of random candidates and estimate output weights analytically. Bidirectional ELM is especially close because it uses network error to determine some hidden parameters. The cramming module in the Pupil Learning Mechanism also has a three-ReLU correction with a fixed-width tent. This precedent motivated the fixed-width ablation below. [Fahlman and Lebiere, 1989](https://papers.nips.cc/paper_files/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html) · [Wang and Li, 2017](https://arxiv.org/abs/1702.03180) · [Yang, Wang and Yuan, 2012](https://pubmed.ncbi.nlm.nih.gov/24807932/) · [Tsaih, Chien and Chien, 2023](https://arxiv.org/abs/2307.16141)

NEAT evolves a population of topologies using mutation, crossover and selection. Diffusion Evolution uses iterative denoising to refine a population of parameter vectors. NCN maintains one graph and uses a batch of short-lived alternatives for its next edit. Each alternative receives an example-specific system of equations before it is evaluated. The narrow contribution under study is the **nearest-branch inverse of a residual-requested, variable-width crossing followed by a shared displacement fit**. Priority for that exact rule remains open. A direct published B-ELM comparison is also outstanding. [Stanley and Miikkulainen, 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf) · [Zhang et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ba5f1233efa77787ff9ec015877dbd1f-Abstract-Conference.html) · [Extended prior-art review](NCN.md#2-what-might-be-new)

## 4. Experiments

### 4.1 Do prediction errors actually write the weights?

At the very first birth, every arm sees identical inputs, existing predictions, gate, output direction and initial displacement. One arm keeps the incoming weights at their Gaussian draw. A second solves using the correctly paired residual requests. A third permutes those requests across examples before solving. All three are scored against the original requests. The audit covers Fashion-MNIST and MNIST, 80 and 640 total labels, and three seeds. The first metric averages the 12 candidates in each condition before averaging conditions. The second takes the best candidate in each condition.

| First-birth measurement | Initial noise | Paired synthesis | Shuffled synthesis |
|---|---:|---:|---:|
| Mean squared error to requested hidden activity, before normalization ↓ | 0.6103 | **0.4092** | 0.5189 |
| Best exact reduction in the ridge objective, after normalization ↑ | 0.01064 | **0.01532** | 0.00942 |

Shuffling changed the synthesized incoming weight matrix by **64.7%** of its unshuffled Frobenius norm on average. This experiment isolates weight construction before graph trajectories diverge. It shows both that the assignment matters and that the correct assignment fits the requested feature better. For this manuscript we reran all 12 conditions on the RTX 5060 Laptop GPU. All 84 scalar diagnostics matched their archived values. [Audit implementation](../benchmarks/ncn_audit.py) · [Records](../results/ncn/audit.json)

### 4.2 Does the first neuron help on unseen images?

We revisited the same 12 conditions after inspecting the full-network results. Within each arm we selected the best of 12 candidates using training ridge gain alone. All 36 winners exceeded the admission cost. We froze each winner, retained the training normalization, refitted the readout on the same training rows, and stopped after **one addition**. We then compared the updated predictor with its own starting sketch on the 10,000 official test images for that dataset. This is a post-hoc diagnostic on previously examined test sets. [Reproduction code](../benchmarks/ncn_first_transfer.py) · [Per-run results](../results/ncn/first_transfer/results.json)

![First-neuron results by dataset and label budget. Training gain is positive throughout. Test error usually increases at 80 labels and falls at 640.](../results/ncn/first_transfer/first_transfer.png)

**Figure 1.** Each dot is a seed and each diamond is the mean of three seeds. Rows identify the dataset and total label count. A positive value indicates improvement in every panel. Training gain includes the readout penalty. Test error reduction uses the decrease in the sum of squared class-score errors per image, averaged over test images, with no penalty. Accuracy change uses the predicted class with the largest score.

| First feature relative to the starting sketch | Test error reduction at 80 labels | Accuracy change at 80 labels | Test error reduction at 640 labels | Accuracy change at 640 labels |
|---|---:|---:|---:|---:|
| Random displacement | −0.01612 | −0.46 pp | +0.00477 | +0.02 pp |
| Residual synthesis | −0.05813 | −1.33 pp | +0.00387 | +0.08 pp |
| Shuffled requests | −0.02361 | −0.84 pp | +0.00293 | −0.03 pp |

Each cell averages two datasets and three seeds. At 80 labels, the error-guided feature hurt both squared error and accuracy in **all six runs**. This happened before hidden-to-hidden connections or graph depth could play a role. The random-displacement control also increased squared error in all six, so the problem extends to selection on scarce training examples. At 640 labels, the synthesized feature reduced squared error in every run, while accuracy rose in four. The result narrows the next research question to how well the candidate ranking predicts gains on other examples.

### 4.3 Does growing the full graph improve image classification?

Five disjoint, class-balanced training pools supplied nested Fashion-MNIST budgets of 1, 2, 4, 8, 16, 32 and 64 labels per class. Each method started fresh at each budget and saw the same budgeted images. The official 10,000-image test partition was shared. The primary statistic weights the seven budgets equally. The small CNN used two convolution layers and 200 AdamW steps. Compute and architecture differed across families. The matched ablations below give a closer comparison of the birth mechanism. [Fashion records](../results/ncn/fashion.json) · [MNIST records](../results/ncn/mnist.json)

| Total Fashion labels | NCN | Raw joint patches | Independent patches | Small CNN |
|---:|---:|---:|---:|---:|
| 10 | 40.99% | 50.13% | 49.34% | 45.85% |
| 20 | 44.67% | 60.73% | 59.44% | 55.20% |
| 40 | 43.23% | 67.63% | 67.04% | 64.50% |
| 80 | 51.25% | 71.50% | 71.43% | 68.26% |
| 160 | 61.54% | 74.71% | 74.40% | 72.09% |
| 320 | 68.86% | 77.84% | 76.96% | 74.91% |
| 640 | 72.21% | 79.32% | 78.68% | 75.89% |
| **Equal-budget mean** | **54.68%** | **68.84%** | **68.19%** | **65.24%** |

![Fashion-MNIST test accuracy by labeled examples per class for NCN, two patch classifiers and a small CNN](../results/ncn/fashion_accuracy.png)

**Figure 2.** Mean accuracy over five disjoint training pools at each budget. The horizontal axis gives labels per class across ten classes. The table reports total labels.

The mean deficit to the CNN was 10.56 percentage points, with a standard deviation of 1.25 points across the five paired pool differences. On the three-pool 80-label Fashion ablation, NCN fitted every training label yet scored 50.88% on test images. The starting sketch with ridge alone scored 60.89%. On the same pools, leaving incoming displacements random gave 54.54%, and restricting the displacement to one fitted scalar gave 57.39%. The fixed-width comparison was added after the primary study. Direct inverse-ReLU and zero-boundary controls also beat the full rule in all four paired dataset/budget means. Removing parent links improved all four means. Across 43 full NCN image fits the graph admitted **1,173 units and dissolved zero**. Leaf deletion worked on a controlled example, but these benchmarks provide no observed benefit from it. [Matched ablation tables](NCN.md#mechanism-audit-and-ablations) · [Post-hoc audit](../results/ncn/audit.json)

### 4.4 Can a separate admission sample prevent overfitting?

Each round of the next study constructed and ranked proposals using three of four stratified folds. The fourth fold decided whether the winning edit reduced squared prediction error. Rotating the fold reused examples across rounds. A matched control used the same construction budget but judged the winner on its construction rows. Five disjoint training pools per setting were evaluated on 2,500 separate images per dataset, with official test results recorded secondarily. The following means weight Fashion-MNIST and MNIST at 80 and 640 labels equally. [Admission protocol and 140 fit records](../results/ncn/admission/results.json)

| Model or admission rule | Mean evaluation accuracy |
|---|---:|
| Original NCN | 60.47% |
| Rotating folds, judge on construction rows | 60.40% |
| Rotating folds, judge on held fold | 63.19% |
| Fixed-width crossing, judge on held fold | 64.29% |
| Starting sketch with ridge alone | 65.39% |

Held-fold admission reduced mean graph size from 32 to 10.15 units. Its largest gains occurred at 80 labels. At 640 labels it trailed the matched construction-row gate on both datasets. The prespecified criterion required variable width to beat ordinary NCN, ridge and the strongest fixed-width control in every setting. It failed in all four. The experiment supports selective admission under label scarcity and leaves graph size as a possible explanation for the gain. [Decision and per-setting results](NCN.md#5-held-fold-admission-and-the-decision-on-variable-width)

### 4.5 Can an image-level error specify a useful local filter?

Spatial NCN feeds shared filters local $6\times6$ patches and up to two earlier response maps. Each classifier feature is the maximum crossing response over nine sites in a quadrant. For a request $t=0$, admissible displacements form a box with bounds $\pm|z_s|$ at site $s$. For $t>0$, the preimage is the boundary of the box with bounds $\pm(|z_s|+t)$. Clip each initial displacement to its interval and move the cheapest site to a face. Stack these local requests across images and solve for one shared filter. This extends the scalar inverse to the case where the label gives no location. [Spatial implementation](../ncn/spatial.py) · [Projection derivation](NCN.md#6-spatial-ncn)

| Construction on the same development images | Mean accuracy across four settings |
|---|---:|
| Original NCN | 60.47% |
| Spatial NCN, nearest pooled inverse | 66.91% |
| Spatial NCN, broadcast the target to every site | 67.91% |
| Spatial NCN, shuffle requests across images | 66.88% |
| Spatial NCN, keep incoming filters random | **68.62%** |
| Small CNN | 77.66% |
| Independent patch classifier | 84.03% |

Spatial NCN beat original NCN on all 20 paired runs. Random incoming filters still used residuals for admission and parent selection. Their advantage shows why the gain from adding locality cannot be attributed to the pooled inverse alone. [Spatial records, including reused baselines](../results/ncn/spatial/results.json)

Two follow-ups tested why a shared filter might receive incompatible requests. Grouping images by true class and strongest rival forced a common site within each group. This changed 43.84% of positive site assignments and yielded 66.93% accuracy. A second rule allowed different sites but matched local appearance to peers. It raised mean cosine similarity to the peer direction from 0.511 to 0.736, yet pooled-response MSE rose from 0.48003 to 0.48636 and accuracy fell to 66.63%. The intermediate quantity improved exactly as intended while the shared filter became less able to satisfy the requested responses. Neither follow-up met its prespecified advancement threshold. These studies reused the development images. [Class-confusion experiment](../results/ncn/spatial_confusion/results.json) · [Visual-matching experiment](../results/ncn/spatial_visual/results.json)

### 4.6 Does the neuron-writing rule transfer to text?

The byte experiment uses the preceding eight bytes of Tiny Shakespeare to predict the next one. A fixed 32-dimensional sketch combines random byte embeddings with position-specific vectors. The corpus was split in file order 80/10/10 before windowing. Every model saw the same 32,768 sampled training targets. The NCN mixture with unigram probabilities was calibrated on 8,192 validation targets. Evaluation covered 111,532 test targets. Results are means across three initializations, with one deterministic trigram fit. Bits per byte is the mean negative base-two log probability of the actual next byte. [Experiment protocol and corpus source](TEXT_NCN.md#byte-model-trained-on-text) · [Run records](../results/text_ncn/results.json)

| Model | Test bits/byte ↓ | Top-1 accuracy | Median fit time |
|---|---:|---:|---:|
| Sketch and ridge | 4.379 | 19.91% | 0.014 s |
| NCN with residual synthesis | 4.319 | 22.01% | 1.09 s |
| NCN with random incoming displacements | 4.306 | 22.36% | 0.99 s |
| Interpolated trigram | **3.214** | **36.39%** | 0.065 s |
| Small GRU | 3.221 | 36.14% | 1.84 s |
| One-block causal Transformer | 3.217 | 35.80% | 3.22 s |

Growing the graph improved over its starting sketch in every seed. Keeping the incoming weights random also beat residual synthesis in every seed. The trigram achieved both lower loss and a shorter fit. The byte study tests a direct port of the hidden-unit construction rule. It used one corpus, one short context length and a restricted training budget.

### 4.7 Can we prevent the first-neuron loss?

The six losses at 80 labels motivated a new comparison. We tested two changes independently and together. Every arm starts with the same ridge predictor on the 32-dimensional random sketch. Each construction round offers 12 candidates. All selection decisions use the budgeted training rows. [Protocol](plan.md#p31--reduce-overfitting-at-the-first-ncn-addition) · [Implementation](../ncn/guarded.py)

**Cross-fitted updates.** Split the training budget into four stratified folds. For each proposal and each fold, construct the feature and both provisional readouts using the other three folds. On the omitted rows, let $e$ be the old output error and $u$ the change in scores from adding this feature. Sum $A=\langle e,u\rangle$ and $B=\|u\|^2$ over folds. The best fractional step is $\alpha=\mathrm{clip}(A/B,0,1)$ with zero for a null update. Rank candidates by $(2\alpha A-\alpha^2 B)/n$. Require positive alignment on at least three folds, and require both this score and the scaled training gain to exceed the node cost. Recompute the feature on all training examples. If $s$ is its Schur denominator from §2.3, scaling the feature by $\sqrt{\lambda\alpha/(\lambda\alpha+s(1-\alpha))}$ gives exactly the desired fraction of the full ridge update. Earlier admissions and input normalization use the shared budget, so the folds serve as an internal selection device.

**Residual-weighted prototypes.** Give a crossing unit access to the 196 pooled pixels before the random sketch compresses them. Center on the training mean and normalize each image vector $x_i$ to unit length. For a residual direction $q$ form $p=\mathrm{normalize}(\sum_i [R_iq]_+ x_i)$. We use ten class axes and two Gaussian directions. Set $z=1-x^\top p$ and $d=1$. The crossing then emits $[x^\top p]_+$, a positive cosine similarity. The readout still uses the original sketch plus accepted features. Prototype features are flat and use a fixed displacement. This changes the input representation, direction selection and neuron construction together. They bypass the variable-width inverse solve. We tested ordinary training-gain selection and the fold check on these features. [Benchmark and split construction](../benchmarks/ncn_guarded_benchmark.py)

**Evaluation.** We replayed the original 12 dataset/budget/seed conditions, then added eight disjoint training pools per dataset, seeds 10–17. The replication evaluation set contains 10,240 other images per dataset from the official training partitions. It excludes the original first-neuron pools, the earlier admission evaluation set and the larger seed-0 runs. Each training pool has 80 labels nested within 640. A row below gives the paired mean change from the initial sketch, with equal weight for the two datasets. The 80-label replay comprises six fits per method and the replication comprises 16. Positive values favor the added feature. Every listed method admitted a feature in its first round on the low-label replication.

| Method, 80 labels | First accuracy change, replay | First accuracy change, replication | First squared error reduction, replication | Final accuracy change, replication |
|---|---:|---:|---:|---:|
| Original NCN | −1.33 pp | −0.93 pp | −0.03230 | −12.62 pp |
| Original + fold check | −0.24 pp | −0.04 pp | −0.00173 | +0.78 pp |
| Shuffled prototype + fold check | +0.04 pp | +0.20 pp | +0.00245 | +5.22 pp |
| Prototype + fold check | +0.47 pp | +0.84 pp | +0.01664 | +7.15 pp |
| Shuffled prototype alone | +0.48 pp | +0.46 pp | +0.00522 | +7.08 pp |
| Prototype alone | +1.44 pp | +1.13 pp | +0.01804 | +8.24 pp |

![First and final accuracy changes across the 80-label replication pools](../results/ncn/guarded/low_labels.png)

**Figure 3.** Dots show individual replication pools and diamonds show each dataset mean. Each panel has its own horizontal scale. The final panel uses the model after up to 32 proposal rounds. The shuffled prototype control uses ordinary training-gain selection.

The prespecified combination of prototypes and fold checks met the low-label criterion on both datasets. Its first feature improved accuracy in 14 of 16 replications. The simpler prototype ablation improved accuracy in **15 of 16** and reduced squared error in **14 of 16**. Its average first-feature gains were 0.58 points on Fashion-MNIST and 1.68 on MNIST. After 32 rounds, Fashion accuracy rose from 60.51% for the starting sketch to 65.50%, and MNIST rose from 57.87% to 69.35%. At 640 labels the prototype improved first-feature accuracy in all 16 replications by an average of 1.10 points. Its final accuracies were 74.89% and 86.02%, respectively. [Per-run metrics and admission traces](../results/ncn/guarded/results.json)

**What accounts for the improvement?** In a post-hoc control, we permuted the link between each image and its requested activity using a separate random stream. The shuffled prototype still gained 0.46 points on its first addition and 7.08 points after 32 rounds. Pairing each image with its own request increased those gains to 1.13 and 8.24 points. This suggests both the representation and the assignment contribute. The final benchmark contains 308 fits. All 220 fits unaffected by the shuffle change matched their earlier first and final prediction metrics exactly. Median synchronized fit times across both budgets and datasets were 71 ms for the prototype, 98 ms for original NCN and 379 ms for the prototype with fold checks.

The fold check by itself sharply reduced the original damage but left mean first-feature accuracy slightly below the starting predictor. The prototype ablation had the highest average gains in this study. The comparison is exploratory because we identified that variant after inspecting the initial results. Its success is specific to these image representations and splits. In particular, it gives no evidence that the original inverse rule by itself generalizes better. [Prototype checkpoint](../results/ncn/guarded/fashion_prototype_80.pt) · [Prototype with fold checks](../results/ncn/guarded/fashion_80.pt)

### 4.8 Do recursive connections help prototypes?

We put the residual-weighted prototype inside the original NCN graph construction loop. At the first birth, the prototype sees the same centered, normalized image as in §4.7. Later births select up to four earlier neurons using the original residual-energy criterion. Let $x$ be the normalized image, $v$ the vector of RMS-scaled parent responses, $m$ its training mean and $k$ the parent count. For $k>0$ the new prototype operates on

$$u=\mathrm{normalize}\left([x,\tanh(v-m)/\sqrt{k}]\right).$$

The parent block has norm at most one before joint normalization. Each candidate uses $u$ in the residual-weighted direction and the cosine crossing from §4.7. An admitted node keeps its parent IDs, training means, incoming coefficients and scale. Its children can use its response at the next round. The original ridge gain, leaf dissolution and parent protection rules apply. The graph is acyclic, so inference evaluates each surviving node once. [Implementation](../ncn/core.py) · [Protocol fixed before evaluation](plan.md#p32--do-residual-weighted-prototypes-benefit-from-recursive-connections)

**Controls and evaluation.** We compared seven methods across the original three pools, the eight P31 replication pools and eight additional pools per dataset. Each additional pool supplied nested budgets of 80 and 640 labels. The new evaluation partition held 10,240 separate images per dataset. These training and evaluation rows were disjoint from the earlier comparisons. The matched flat graph runs the same growth and pruning code with parent links disabled. Two other controls choose parents randomly or shuffle the requests between training images using separate random streams. Each arm has 12 candidates per round and at most 32 rounds. The graph can delete an early leaf, so we measured the first feature by rerunning each seed for one round. First and final metrics matched the archived P31 values for all 132 overlapping baseline fits.

| Mean final accuracy on the additional pools | Fashion 80 | Fashion 640 | MNIST 80 | MNIST 640 | Mean |
|---|---:|---:|---:|---:|---:|
| Starting ridge predictor | 61.49% | 71.27% | 57.39% | 72.36% | 65.63% |
| Original NCN | 51.79% | 73.92% | 45.53% | 74.35% | 61.40% |
| P31 flat prototype | 67.08% | 75.71% | 69.08% | 85.18% | 74.26% |
| Matched flat graph with leaf removal | **67.08%** | **75.73%** | **69.08%** | **85.19%** | **74.27%** |
| Recursive prototype | 66.23% | 75.41% | 68.32% | 83.47% | 73.36% |
| Recursive prototype, random parents | 66.73% | 75.40% | 68.77% | 83.76% | 73.67% |
| Recursive prototype, shuffled requests | 65.31% | 75.05% | 65.69% | 80.94% | 71.75% |

![Individual paired differences in final accuracy for three recursive models against the graph with parent links disabled](../results/ncn/recursive/parents.png)

**Figure 4.** Each dot represents one of eight paired pools. Diamonds show the mean. A positive value favors the recursive model. Both budgets within a pool share examples, and all pools within a dataset share the evaluation partition.

**First feature and final graph.** The recursive and flat prototypes matched at the first birth. Against the starting predictor, the first prototype gained 1.39 percentage points at 80 labels (16 wins in 16 runs) and 0.99 at 640 (15 wins in 16). After growth the recursive model trailed the matched flat graph by 1.28 points on the original replay, 1.15 on the P31 replication and 0.91 on the additional pools. On the additional pools the recursive model won five of 32 pairs and zero of four setting means. Its mean squared score error rose by 0.01264. The largest loss was 1.73 points on MNIST with 640 labels. The experiment missed each prespecified criterion for preferring recursion.

On those additional pools, the recursive graphs averaged 31.41 live units, 115.6 parent edges and a longest path of 13.5 units. Fourteen leaves were removed across 32 fits. Mean training accuracy also fell, from 93.09% to 92.42%, so the comparison gives little support for explaining the entire gap through overfitting. The matched flat and recursive graphs took median fit times of 61.5 and 76.5 ms, respectively, with at most 2.6 and 4.2 MiB of additional PyTorch tensor allocation on the RTX 5060 Laptop GPU. The benchmark recorded 532 complete fits plus one-round replays. Both seed-20, 640-label checkpoints reproduced all 10,240 GPU class predictions on CPU for their respective datasets. [Benchmark](../benchmarks/ncn_recursive_benchmark.py) · [Run records](../results/ncn/recursive/results.json) · [Fashion model](../results/ncn/recursive/fashion_recursive.pt) · [MNIST model](../results/ncn/recursive/mnist_recursive.pt)

## 5. What happens when the source of the target changes?

A crossing unit can also be assigned an exact response at an address. At integer input $a$, $h(a-j,1)$ equals one at $a=j$ and zero at every other integer. This gives a way to compile a known function or response transition directly into weights. The following experiments use this property or related crossings. Their results depend on what information the builder receives.

| Study | Information available to the builder | Observation |
|---|---|---|
| Compiled grammar | Authored lexicon, state transitions and agreement rules | Thirteen crossing units reproduced all 19 reachable next-word distributions. Removing two correction units removed the correct plural verb in all 20 plural probes. [Grammar experiments](TEXT_NCN.md#word-model-with-zero-training-text) |
| Dialogue and agreement | Authored cues, response productions and copy operations | The first dialogue program used 323 units. The subsequent 500k word-level and character-level Transformers execute authored paths. The character-level chat uses 496 occupied cells. A separate 41-cell program supplied *am/is/are* correctly on 42 pronoun–complement combinations at each of two seeds. Session text supplies the copied values. [Dialogue](TEXT_NCN.md#conversational-ncn) · [Word-level compiler](../demos/transformer_chat_ncn.py) · [Character-level tests](../tests/test_noise_chat_ncn.py) |
| Dictionary and fault repair | WordNet sense assignments, reference glosses and expected addresses | The compiled model reproduced all 147,306 canonical headword lookups. Injecting 2,312 faults broke 3,387 of 154,136 tested queries. Two repair passes reduced the errors to 531 and then zero using the reference targets. [Dictionary and provenance](chat.md#dictionary-ncn-with-500000-fixed-weights) · [Repair records](../results/dictionary_ncn/repair_results.json) |
| Temperature regression | An assumed linear extrapolation law | Two crossing units represent the positive and negative parts of the last temperature change. Their readout yields $T_{\rm next}=1.5T_{\rm now}-0.5T_{\rm prev}$. Forecast accuracy on observed weather remains unmeasured. [Construction](../demos/weather_ncn.py) |
| Example-trained word dialogue | Counts and topic estimates from 36,629 EmpatheticDialogues listener turns | On 78,835 test tokens the model scored 5.875 bits/token with the correct prompt, 5.939 with prompt information disabled, and 5.955 after shifting prompts. Seven of 64 generated replies matched complete training replies. This tests a count-based crossing readout with attention. Open-domain conversation quality remains unestablished. [Model](../demos/learned_chat_ncn.py) · [Results and probes](../results/learned_chat_ncn/results.json) |
| Meaning from noise alone | Random identities and prototypes, with the English key visible only to the evaluator | The model recognized its own prototypes in 100% of trials. It identified the designated English sense in 1,024 of 16,384 guesses, exactly 6.25% on a 16-way task. A separate random 500k Transformer preferred the correct prompt–reply assignment in 124 of 256 comparisons, against 50% chance. [Meaning experiment](../noise_only_meanings/README.md) · [Prompt-pair records](../results/noise_chat_ncn/results.json) |

The meaning experiment has a simple identifiability limit. Permuting a hidden English key leaves every observation available to the builder unchanged. Averaged over uniformly permuted keys, any algorithm using only those observations has expected accuracy $1/16$. In the dictionary experiment the supplied reference breaks that symmetry. In the supervised NCN experiments, labeled examples break it. This distinction determines what a successful demonstration can establish.

## 6. Computational cost and limits of inference

On an RTX 5060 Laptop GPU with approximately 8 GB VRAM, a Ryzen 7 8840HX and 16 GB host RAM, the 640-label Fashion NCN fit took a median **147 ms** across five pools, peaking at **67.8 MiB** of PyTorch tensor allocation. Raw joint patches took 57 ms and 109.8 MiB. The small CNN took 278 ms and 77.5 MiB. Timings start with selected training tensors on the GPU and exclude prediction and serialization. The highest recorded benchmark host working set was 2.30 GiB. Spatial and byte reports use *additional* allocations above loaded data, so their memory figures have a different baseline. [Image timings and definitions](NCN.md#efficiency-and-feasibility) · [Byte timing protocol](TEXT_NCN.md#comparison)

With input width $b$, current readout width $f$, $K$ proposals and $n$ training examples, a proposal batch shares a $b\times b$ Gram matrix. Its construction and solve cost $O(nb^2+b^3+nbK+b^2K)$. Refitting the readout for $C$ outputs costs $O(nf^2+f^3+nfC)$. Caching features takes $O(nf)$ space before proposal workspace. At fixed width, adding examples chiefly lengthens matrix products. Growing width increases the cost of repeated factorizations. With the 32-unit cap held fixed, single-seed runs at 2,560 and 10,240 Fashion images scored 75.54% and 75.52%, respectively. The larger fit took 302 ms and 123.5 MiB. Those points support laptop feasibility at the measured sizes. Extrapolation to large language models would require additional scaling evidence. [Full scaling analysis](NCN.md#scaling-with-model-size)

The five pools vary training samples and initializations while sharing evaluation images. The later spatial studies also reused evaluation sets during development. The benchmark comparisons use different representations and compute budgets, and the CNN uses one fixed training schedule. Candidate-level ablations isolate the first birth most cleanly. At later births a change in the winner also changes the graph, the surviving parents and subsequent errors. These dependencies limit causal interpretations of differences between final models.

## 7. Discussion and conclusion

The clearest result is that a prediction error can **write** a hidden unit. Holding the graph and noise fixed while permuting the targets changed the incoming coefficients and weakened the first candidate batch. The strongest objection is equally concrete. Simpler inverse activations, fixed-width tents and selected random features repeatedly matched or exceeded the full mechanism on held-out examples. Perfect training classification at 80 Fashion labels offers a particularly clear example of the gap between solving a construction problem and learning a useful representation.

A decisive next experiment would freeze an evaluation set before development and compare the specified inverse against direct inverse-ReLU, B-ELM and random incoming weights under a common input representation, proposal count and final graph size. For each surviving unit, record its target fit on the construction sample and its marginal predictive gain on fresh examples. This would test where the advantage disappears and whether the hidden target itself needs to change. It is a proposed experiment.

NCN's defensible research contribution is the explicit inverse-set construction, its local descent bound, and a series of interventions that reveal where the bound stops predicting performance. The paper's central empirical result is that a better first neuron by the training criterion can still produce a worse predictor.

## Reproducibility and artifacts

For the project-wide findings and an offline check of Section 4.8, see the [results guide](RESULTS.md#verify-the-results). The recursive benchmark reads the archived [prototype records](../results/ncn/guarded/results.json) to check 132 overlapping fits, even when writing to a scratch directory.

Run from the repository root with the supplied dependencies. The image benchmark uses CUDA-enabled PyTorch and loads MNIST and Fashion-MNIST through torchvision. The byte benchmark requires the pinned Tiny Shakespeare source documented in the text report. The original logs contain seeds, split identifiers and prediction hashes. Each command below writes benchmark outputs under a separate scratch directory or runs tests. The image audit consumes the Fashion record from the preceding benchmark. [Dependencies](../requirements.txt) · [Training and audit code](../benchmarks/ncn_benchmark.py) · [Dataset and text reproduction instructions](TEXT_NCN.md#run-it)

~~~powershell
python -m unittest -v tests.test_ncn tests.test_ncn_admission tests.test_spatial_ncn tests.test_text_ncn
python -m benchmarks.ncn_benchmark --out scratch/ncn_paper/base
python -m benchmarks.ncn_audit --out scratch/ncn_paper/base
python -m benchmarks.ncn_first_transfer --out scratch/ncn_paper/first_transfer
python -m benchmarks.ncn_guarded_benchmark --out scratch/ncn_paper/guarded
python -m benchmarks.ncn_recursive_benchmark --out scratch/ncn_paper/recursive
python -m benchmarks.ncn_admission --out scratch/ncn_paper/admission
python -m benchmarks.spatial_ncn_benchmark --out scratch/ncn_paper/spatial
python -m benchmarks.spatial_ncn_benchmark --grouped --out scratch/ncn_paper/confusion
python -m benchmarks.spatial_ncn_benchmark --visual --out scratch/ncn_paper/visual
python -m benchmarks.text_benchmark --out scratch/ncn_paper/bytes
~~~

The first-neuron transfer script checks that the reconstructed candidates reproduce the archived audit within an absolute tolerance of 1e-9. The prototype experiment also checks the original first predictions against the [transfer records](../results/ncn/first_transfer/results.json). The spatial scripts read the repository's archived admission split manifests and earlier spatial control records even when a scratch output path is given. Keep the original [audit](../results/ncn/audit.json), [admission](../results/ncn/admission/results.json), [spatial](../results/ncn/spatial/results.json) and [grouped](../results/ncn/spatial_confusion/results.json) files available when replaying those comparisons.

The saved global Fashion checkpoint replays class scores on CPU with the stored sketch, node list and readout. The spatial checkpoint includes the local filters and parent maps' connectivity. The byte checkpoint records the frozen input encoding, graph and calibrated probabilities. The extended architecture report contains per-setting ablations, implementation details and inference examples. [Global checkpoint](../results/ncn/fashion_ncn.pt) · [Spatial checkpoint](../results/ncn/spatial/fashion_spatial_ncn.pt) · [Byte checkpoint](../results/text_ncn/text_ncn.pt) · [Extended architecture report](NCN.md)
