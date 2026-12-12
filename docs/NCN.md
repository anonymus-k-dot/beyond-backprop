# Neural Crystallization Network

This technical supplement develops the image models and reports their full ablations. The research paper connects these results to the text and rule-compilation experiments. [Born at the Crossing](NCN_PAPER.md)

**Feasibility study, 29 November 2026.** NCN constructs a directed acyclic network from Gaussian parameter noise and labeled examples. Its proposed contribution is a rule for turning a vector of prediction errors into the incoming weights of a *new* nonlinear unit. The rule measurably improved first-round residual fitting. Random features, simpler analytical controls and a small backprop-trained CNN frequently generalized better. The study supports a construction algorithm and a falsifiable mechanism, with limited evidence for a practical advantage.

[Implementation](../ncn/core.py) · [Benchmark](../benchmarks/ncn_benchmark.py) · [Mechanism audit](../benchmarks/ncn_audit.py) · [Algebraic tests](../tests/test_ncn.py) · [Trained NCN](../results/ncn/fashion_ncn.pt)

## 1. From a prediction error to a neuron

Let $n$ be the number of labeled examples, $Y\in\mathbb R^{n\times C}$ their one-hot labels and $F$ the current network's feature matrix. Its first column is one. Fit the output matrix $W$ by multi-output ridge regression with an unpenalized intercept. Write $R=Y-FW$. A new unit reads an input matrix $B$ consisting of the intercept, the input sketch and up to four selected older unit outputs. For one proposal, draw ordinary Gaussian coefficient vectors $a,b_0,q$ scaled by the inverse square root of their input dimensions. Form

$$z=Ba,\qquad d_0=Bb_0,\qquad t=\left[\frac{Rq}{\max(\operatorname{rms}(Rq),10^{-8})}\right]_+.$$

Here $q$ chooses a direction in *output* error space. Two examples with different residuals can request different hidden responses even if both currently receive the same predicted class. The model receives no external features or pretrained weights.

### A unit whose activation can be inverted

For scalars $z,d$, define

$$h(z,d)=[z+d]_+ + [z-d]_+ -2[z]_+ = [\,|d|-|z|\,]_+.$$

The identity follows by separating $|d|\le |z|$ from the two possible crossing directions. With $d=0$, the added unit is identically zero. At a point with $z\ne0$, sufficiently small changes in $d$ also produce zero. An explicit inverse can request a *finite* crossing even in this flat region. The implementation evaluates the equivalent absolute-value expression. Each accepted feature could alternatively be implemented by three tied ReLUs.

The complete set of displacement values giving the requested response $t_i$ is

$$S_i=\begin{cases}
[-|z_i|,|z_i|],&t_i=0,\\
\{-(|z_i|+t_i),+(|z_i|+t_i)\},&t_i>0 .
\end{cases}$$

Choose $u_i$ as a nearest point of $S_i$ to $d_{0i}$. This clips the initial displacement for an inactive target and chooses its sign for a positive one, with a positive tie-break at zero. A single linear solve synthesizes the proposal:

$$b_*=(B^\top B/n+\mu I)^{-1}(B^\top u/n+\mu b_0),\qquad \mu=0.03.$$

Thus noise supplies a choice of branch and a prior weight vector. Changing the assignment of residuals to examples changes the right-hand side, hence the incoming weights, before candidate evaluation. The new hidden response is $h(z,Bb_*)$. Its training RMS, floored at $10^{-8}$, is stored and used to scale this column on all subsequent data.

**Guarantee.** Set $D(b)=n^{-1}\sum_i\operatorname{dist}((Bb)_i,S_i)^2$. The squared distance to the chosen $u_i$ upper-bounds the squared distance to the whole set and equals it at $b_0$. The solve exactly minimizes that upper bound plus $\mu\|b-b_0\|^2$. Consequently

$$D(b_*)+\mu\|b_*-b_0\|^2\le D(b_0).$$

Also, $d\mapsto h(z_i,d)$ is 1-Lipschitz, so $n^{-1}\|h(z,Bb_*)-t\|^2\le D(b_*)$. If a vector $\bar b$ realizes the selected branch exactly, this activation error is at most $\mu\|\bar b-b_0\|^2$. These bounds concern a hidden target proposed from the current training residual. A wrong sign choice can make the selected inverse targets incompatible with the column space of $B$. The bounds do not imply an accuracy increase, escape from every flat region, or a globally optimal topology.

### Composition, admission and dissolution

The scaffold averages nonoverlapping $2\times2$ pixels, projects the 196 resulting values onto 32 Gaussian directions, and standardizes each projected coordinate using the labeled training subset, with a standard-deviation floor of 0.01. The initial classifier is ridge on this sketch. For each older feature $v$, the routing score is proportional to the magnitude of its centered covariance with $e_i=\|R_i\|^2$, divided by its centered RMS. The top four live units supply the extra input columns for this round. This heuristic allows residuals to determine *connections* as well as new weights. Dense connections to the sketch and the fan-in limit are design priors.

Let $P=\operatorname{diag}(0,1,\ldots,1)$, $G=F^\top F/n+\lambda P$, and $W=G^{-1}F^\top Y/n$ with $\lambda=0.03$. The construction criterion for $m$ live hidden units is

$$J(F)=\min_W \big[\|Y-FW\|_F^2/n+\lambda\|P W\|_F^2\big]+\kappa m,\qquad \kappa=0.0005.$$

For a normalized candidate column $v$, set $k=F^\top v/n$ and $s=v^\top v/n+\lambda-k^\top G^{-1}k$. Minimizing the block quadratic over the old output weights and then the new output row gives the exact decrease in the ridge part:

$$\Delta_{\rm add}=\|v^\top R/n\|_2^2/s.$$

The positive penalty makes $s>0$. Score 12 proposals against the same current network. Add the best only when $\Delta_{\rm add}>\kappa$, freeze its incoming weights and parent IDs, and analytically refit all output weights. Refitting the readout keeps useful earlier units while allowing their votes to shrink or change sign.

For a live **leaf** at column $j$, the exact increase in the ridge part after deletion and refitting is

$$\Delta_{\rm drop}=\|W_{j,:}\|_2^2/(G^{-1})_{jj}.$$

To see this, center the quadratic at its current optimum and constrain the $j$th output row to zero. The minimum constrained quadratic displacement gives the expression above. Delete the cheapest leaf while $\Delta_{\rm drop}<\kappa$. Removing an ancestor would change its descendants' features and invalidate that calculation, so parents of live nodes are protected. Each accepted addition and deletion strictly decreases $J$ in exact arithmetic. Construction stops at the first unsuccessful proposal batch or 32 accepted birth rounds. This is a finite greedy procedure. It has no claim to global search or universal approximation at this budget.

### Pseudocode

~~~text
Draw input sketch from noise; estimate scaling from the training examples
F ← [intercept, sketch]; graph ← empty
Refit linear outputs; R ← Y − F W
Repeat for at most 32 birth rounds:
    Choose parent IDs from the association of live features with row-wise residual energy
    B ← [intercept, sketch, selected parent outputs]
    For 12 noise draws, in parallel:
        Compute gate z, initial displacement d0 and requested response t from R
        Project each d0 onto the inverse set for (z, t)
        Solve for incoming weights; evaluate and normalize the new column
        Score its exact ridge improvement against the same current F
    Stop if no proposal pays the per-node cost
    Append the winning frozen unit and refit W, R
    While a leaf costs less to remove than to retain:
        Remove it and refit W, R
Return the sketch, affine maps, normalizers, ordered parent IDs and output weights
~~~

## 2. What might be new

The narrow hypothesis is **one-step selection of the nearest branch of a residual-conditioned inverse for a variable-width ReLU tent, followed by an analytical fit of the displacement along a growing feature graph**. Several stronger novelty claims fail the prior-art check.

| Prior work | Overlap and consequence |
|---|---|
| Cascade-Correlation; constructive-unit objective functions | Growing features from residuals, connecting them to earlier units, freezing inputs and refitting outputs all have precedents. NCN specifies a particular input synthesis rule inside that framework. [Fahlman & Lebiere](https://papers.nips.cc/paper_files/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html) · [Constructive-unit objectives](https://www.cse.ust.hk/faculty/jamesk/papers/tnn97b.pdf) |
| Incremental ELM; Stochastic Configuration Networks | Randomized candidate generation, residual-dependent supervision and analytical outputs predate NCN. The random-proposal control keeps the router, competition and readout while omitting inverse synthesis. [Incremental ELM](https://main.extreme-learning-machines.org/pdf/I-ELM.pdf) · [Wang & Li](https://arxiv.org/abs/1702.03180) |
| **Bidirectional ELM** | A particularly close antecedent. Incoming weights can already be computed by pulling errors back into hidden parameters. The narrower distinction is NCN's choice between an interval and two inverse branches, and its conditional displacement fit. The inverse-ReLU control is an internal comparison; reproducing published B-ELM remains open. [Yang et al.](https://doi.org/10.1109/TNNLS.2012.2202289) |
| **Pupil Learning Mechanism**, cramming module | This work analytically inserts a localized three-ReLU correction with coefficients proportional to $(1,-2,1)$. Its fixed-width tent is a special case of the displayed identity. NCN fits an input-dependent displacement to targets across a batch. The three-ReLU atom itself has prior art. [Tsaih et al., Table IV](https://arxiv.org/pdf/2307.16141) |
| MARS; orthogonal least squares | Paired hinge construction, forward basis selection, backward elimination and residual-reduction scoring are established. Charging a structural cost and using block linear algebra are engineering choices here. [Friedman](https://doi.org/10.1214/aos/1176347963) · [Chen, Cowan & Grant](https://eprints.soton.ac.uk/251131/) |
| Splitting steepest descent; target propagation | Earlier methods split neurons and assign hidden targets. Splitting steepest descent uses derivative information; target propagation can learn interlayer inverses. NCN uses an explicit scalar inverse and a matrix solve when creating a feature. [Wu et al.](https://proceedings.neurips.cc/paper/2019/hash/3a01fc0853ebeba94fde4d1cc6fb842a-Abstract.html) · [Lee et al.](https://arxiv.org/abs/1412.7525) |
| Phase retrieval | Guessing missing signs and solving a linear system is established. The proposed update can itself be understood as a proximal step for squared distance to a union of preimages. Phase-recovery convergence results do not transfer to residuals, dependent features and selected branches. [Netrapalli et al.](https://arxiv.org/abs/1306.0160) |
| NEAT; Diffusion Evolution | NEAT evolves populations of weighted graphs. Diffusion Evolution refines parameter populations through denoising. NCN maintains one growing graph, manufactures weights from per-example errors and briefly compares a batch of proposals. Noise initialization alone is insufficient to call it diffusion. [Stanley & Miikkulainen](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf) · [Zhang et al.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ba5f1233efa77787ff9ec015877dbd1f-Abstract-Conference.html) |

The search covered constructive learning, residual-to-input inversion, three-ReLU corrections, growing/pruning classifiers, neuron splitting, sign retrieval and parameter-space diffusion. I found no exact implementation of the stated inverse-set birth rule in the reviewed sources. This was a targeted search, not an exhaustive priority determination. Even the crystallization terminology has an unrelated precedent in rounding neural weights. [Earlier use of “neural network crystallization”](https://www.scitepress.org/Papers/2009/22839/22839.pdf)

## 3. Experimental protocol

The primary task was strict-label clothing classification on Fashion-MNIST. Each training pool used a different random set of images per class. The seven budgets were nested within a pool; the five pools were disjoint. A separate sampler used labels to balance classes. A fitted model could access only the images and labels in its budget. No extra labels were used for validation, stopping, scaling, template selection or checkpoint choice. Every final model was evaluated on the same official 10,000-image test partition. No augmentation, external features or pretraining were used. The official MNIST test partition provided a second task at two budgets. [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist) · [Experiment plan](plan.md)

The primary comparison was mean test accuracy over seven label budgets, weighted equally. The small backprop baseline used two 3×3 convolution layers (16 and 32 channels), ReLU and 2×2 max pooling after each, and a linear ten-class output. It ran 200 AdamW updates with batches up to 64 and cosine decay from 0.001, independently of test scores. Raw and independent patch baselines reused the 432 paired templates and ridge protocol from this repository. Input samples and labels were matched. Architecture, parameter count and compute were allowed to differ. The more diagnostic controls below share NCN's input sketch and analytical readout. All methods began afresh at each budget.

### Fashion-MNIST test accuracy

| Labels per class | Total labels | NCN | Raw joint patches | Independent patches | Small CNN |
|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 40.99% | 50.13% | 49.34% | 45.85% |
| 2 | 20 | 44.67% | 60.73% | 59.44% | 55.20% |
| 4 | 40 | 43.23% | 67.63% | 67.04% | 64.50% |
| 8 | 80 | 51.25% | 71.50% | 71.43% | 68.26% |
| 16 | 160 | 61.54% | 74.71% | 74.40% | 72.09% |
| 32 | 320 | 68.86% | 77.84% | 76.96% | 74.91% |
| 64 | 640 | 72.21% | 79.32% | 78.68% | 75.89% |
| **Prespecified mean** | | **54.68%** | **68.84%** | **68.19%** | **65.24%** |

Raw patches exceeded the CNN by 3.60 percentage points on this measure, and led in each of the five pools. NCN trailed the CNN by 10.56 points; the standard deviation of the five paired pool differences was 1.25 points. All pools share a test set. They measure variability from changing training examples and initialization, not five independent replications on new test populations. Also, these comparisons cannot isolate an effect of backpropagation from an effect of the feature representation.

![Mean accuracy by label budget for four models](../results/ncn/fashion_accuracy.png)

### Mechanism audit and ablations

At the initial scaffold, hold the input, gate, output direction, noise and readout fixed. Compare the same 12 displacements before synthesis, after synthesis and after fitting with residual targets shuffled across examples. Average first within a batch and then over the 12 dataset × budget × seed settings. This is a post-benchmark diagnostic of training behavior.

| At the first birth | Initial noise | Correctly paired inverse targets | Shuffled inverse targets |
|---|---:|---:|---:|
| Mean squared error to the correctly paired hidden targets, before column normalization | 0.6103 | **0.4092** | 0.5189 |
| Best candidate's exact decrease in the ridge objective, after normalization | 0.01064 | **0.01532** | 0.00942 |

Shuffling changed the proposed incoming weight matrix by 64.7% of its unshuffled Frobenius norm on average. This intervention measures generation separately from subsequent selection. It demonstrates that example-specific residuals affect the weights and improve first-round fitting. [Audit records](../results/ncn/audit.json)

The following paired accuracy comparison uses seeds 0–2 for *every* row and 80 or 640 labels in total. The five-pool primary means above therefore differ slightly.

| Construction rule | Fashion, 80 | Fashion, 640 | MNIST, 80 | MNIST, 640 |
|---|---:|---:|---:|---:|
| NCN | 50.88% | 72.43% | 44.64% | 74.36% |
| Random displacement, same selection budget per round | 54.54% | 72.36% | 48.83% | 75.37% |
| Shuffle inverse targets; retain true residuals for routing and scoring | 49.27% | 72.01% | 42.24% | 73.82% |
| Flat graph, remove hidden-to-hidden inputs | 51.69% | 72.48% | 46.90% | 75.46% |
| Disable dissolution | 50.88% | 72.43% | 44.64% | 74.36% |
| Set boundary to zero, synthesize an absolute-value unit | 55.14% | 73.10% | 51.53% | 78.19% |
| Direct inverse-ReLU control on the same chart | 54.92% | 73.23% | 51.88% | 77.66% |
| Fixed-width three-ReLU tent (post-hoc control) | 57.39% | 72.66% | 49.94% | 74.71% |
| ELM-style fixed 32 random ReLUs plus scaffold | 61.60% | 72.65% | 52.71% | 76.06% |
| Scaffold alone, ridge | 60.89% | 69.94% | 57.12% | 74.08% |
| Small backprop CNN | 67.61% | 75.74% | 78.67% | 88.93% |

For direct inverse ReLU, positive targets prescribe the preactivation exactly and zero targets project the initial preactivation onto the nonpositive half-line. Both inverse controls retain proposal competition, sample count and readout penalty. After the first birth, alternatives can follow different trajectories, so their total candidate counts can differ after early stopping.

After reviewing the published cramming rule, I ran 12 additional fits with NCN's displacement restricted to one scalar per proposal. The width prior is the RMS of the initial noisy displacement, and the scalar is fitted on the intercept alone. This keeps routing, sampled gates, admission and readout matched. Fixed width beat variable width in all four paired means, most clearly at 80 labels. This is an internal ablation inspired by the published tent, not a reproduction of the full Pupil Learning Mechanism. [Post-hoc records](../results/ncn/audit.json)

**Generalization and topology.** At 80 Fashion labels, NCN classified all 80 training examples correctly in each paired pool, yet its 50.88% test accuracy fell below scaffold-only ridge at 60.89%. At 640 labels the five-pool training and test accuracies were 83.03% and 72.21%. The results support overfitting at very small budgets and a representation limitation at larger budgets. They do not identify a unique cause. At ten labels the graph retained 6–7 units. At 640 labels each Fashion run hit the 32-unit cap; the longest hidden-to-hidden paths ranged from 8 to 14 units. Across the 43 full NCN fits, 1,173 units were admitted and **zero were dissolved**. A controlled two-leaf test shows the deletion rule can remove a previously useful feature after a better one arrives. The benchmark supplies no empirical benefit from pruning. Protecting ancestors also limits opportunities to delete.

### Efficiency and feasibility

Hardware was the NVIDIA RTX 5060 Laptop GPU (approximately 8 GB), AMD Ryzen 7 8840HX and approximately 16 GB installed RAM. Images use float32 storage. NCN performs its small linear solves and network construction in float64 on CUDA. Fit times below are synchronized wall-clock times after warm-up, starting with the selected training tensors on the device and ending before prediction and serialization. Memory is peak PyTorch-allocated tensor memory during fitting; driver allocations and reserved allocator cache are outside this counter.

| Fashion, 640 labels | Median fit time | Maximum fit allocation | Mean test accuracy |
|---|---:|---:|---:|
| NCN, five pools | 147 ms | 67.8 MiB | 72.21% |
| Raw joint patches, five pools | 57 ms | 109.8 MiB | 79.32% |
| Independent patches, five pools | 59 ms | 114.0 MiB | 78.68% |
| Small CNN, five pools | 278 ms | 77.5 MiB | 75.89% |
| Fixed random ReLUs, three pools | 1.7 ms | 67.6 MiB | 72.65% |

Two larger single-seed NCN runs used the same cap and unchanged hyperparameters:

| Fashion training images | Test accuracy | Fit time | Peak fit allocation | Live units |
|---:|---:|---:|---:|---:|
| 2,560 | 75.54% | 169 ms | 79.0 MiB | 32 |
| 10,240 | 75.52% | 302 ms | 123.5 MiB | 32 |

The benchmark process's highest recorded peak host working set was 2.30 GiB. These observations establish feasibility at the tested sizes on this machine. The two larger runs give no evidence that increasing the label count alone lifts this particular model's ceiling. GPU elapsed times depend on warm-up, runtime and system load. The saved seed-0 Fashion checkpoint occupies about 99 KiB.

### Scaling with model size

Let $r$ be sketch width, $p$ maximum parent count, $b=1+r+p$, $f=1+r+m$ active readout width, $K$ proposals, and $C$ outputs. The sketch projection costs $O(nDr)$ once for $D$ pooled input coordinates. One batch of births builds a $b\times b$ Gram matrix and solves for $K$ right-hand sides, costing $O(nb^2+b^3+nbK+b^2K)$. Scoring against the existing features adds $O(nfK+f^2K+nCK)$. Rebuilding the readout after an accepted edit costs $O(nf^2+f^3+nfC)$. Parent selection scans the live features once. Each actual deletion entails another readout rebuild. Persistent training matrices and proposal workspace require $O(n(D+f+b+K+C)+f^2+b^2)$ elements. Saved graph size is $O(Dr+mb+fC)$; replay costs $O(Dr+mb+fC)$ per example plus pooling. The prototype also keeps the raw dataset in host memory.

With fixed width, time and feature-cache memory grow roughly linearly with examples. With growing width, Gram rebuilding eventually dominates. Chunked sufficient statistics, Cholesky updates/downdates and a construction subset are plausible extensions. A construction subset changes the meaning of the exact gain on the full training set. Input pooling and the random 32-dimensional sketch discard spatial detail; the stronger patch baselines explicitly exploit it. These experiments establish neither large-image nor language-model scalability.

## 4. Reproduction and research decision

Run from the repository root with the supplied dependencies and a CUDA-enabled PyTorch build. The first benchmark run downloads missing datasets using torchvision's integrity checks. A new output directory preserves the recorded runs.

~~~sh
python -m unittest -v tests.test_ncn
python -m benchmarks.ncn_benchmark --out scratch/ncn_rebuild
python -m benchmarks.ncn_audit --out scratch/ncn_rebuild
~~~

The audit reads the Fashion records in the selected directory and recomputes the first-birth intervention. [Fashion records, 190 fits](../results/ncn/fashion.json) · [MNIST records, 60 fits](../results/ncn/mnist.json)

To classify a batch of 28×28 grayscale Fashion images on CPU:

~~~python
import torch
from ncn import scores

checkpoint = torch.load("results/ncn/fashion_ncn.pt", map_location="cpu", weights_only=True)
# images is a float tensor [batch, 28, 28] with pixel intensities in [0, 1].
predicted_class = scores(checkpoint["model"], images).argmax(1)
~~~

All four largest-budget seed-0 Fashion checkpoints reproduced the complete GPU test prediction vectors on CPU. The six NCN tests cover the ReLU identity, inverse sets, descent bound, residual intervention, exact edit costs, a removable superseded leaf, protected parents, replay and monotone construction. The benchmark records include seeds, training-index hashes, prediction hashes and edit histories.

**Publication assessment.** The defensible result is a precisely specified birth operator, an inverse-set descent bound, and evidence that better first-round residual fitting can coexist with poorer generalization. This study does not establish priority, a superior image learner, or a benefit from the full growth-and-pruning cycle. The strongest architectural objection is that the simpler inverse-ReLU and zero-boundary controls beat NCN in every paired setting. The strongest experimental limitation is that the small CNN has one fixed training schedule; none of these results determines the best attainable performance of a model family.

## 5. Held-fold admission and the decision on variable width

**Question.** Does scoring a new neuron on different labeled examples from those used to construct it rescue NCN's generalization? Before evaluation, we fixed the continuation criterion: at both 80 and 640 labels, on both Fashion-MNIST and MNIST, held-fold variable-width NCN had to beat ordinary NCN, scaffold ridge and the strongest fixed-width control in mean primary accuracy.

Each round holds out one of four stratified folds. The other three supply the residuals, parent choices, 12 candidate neurons, feature scales, candidate ranking and output weights for the old and proposed network. The construction winner must pay the usual ridge cost on its construction rows. Its predictor is then frozen. We admit it if the reduction in mean squared prediction error on the held fold exceeds 0.0005. The fold changes each round and a veto leaves the graph available for later proposals. After 32 rounds we fit the final readout on all budgeted examples. The rotated arms keep admitted nodes frozen. A matched control uses the identical fold sizes, candidate generator and procedure but measures the final admission error reduction on the construction rows. Ordinary NCN, fixed width and scaffold ridge use their original full-budget fit.

The fixed input sketch is standardized with the budgeted input pixels. No held-fold labels enter the current candidate solve or either provisional readout. Because earlier admissions influence later graph structure, the rotating folds provide **per-round separation**, not a never-reused validation set. The primary evaluation uses a separate 2,500 images per dataset, 250 per class, drawn from rows outside all of the earlier NCN training pools. A secondary evaluation uses the official test partitions already examined in prior studies. Five disjoint training pools were used for each dataset/budget condition. Across the 140 GPU fits, all 40 overlapping original baseline results reproduced the earlier official-test counts and training index hashes.

| Primary accuracy, mean over five pools | Fashion, 80 labels | Fashion, 640 | MNIST, 80 | MNIST, 640 | Equal-weight mean |
|---|---:|---:|---:|---:|---:|
| Original NCN | 52.38% | 72.85% | 43.10% | 73.56% | 60.47% |
| Rotating folds, construction-row gate, NCN | 51.14% | 73.34% | 43.16% | 73.95% | 60.40% |
| **Rotating folds, held-fold gate, NCN** | **56.70%** | **72.96%** | **49.91%** | **73.18%** | **63.19%** |
| Original fixed width | 59.86% | 73.54% | 48.22% | 73.66% | 63.82% |
| Rotating folds, construction-row gate, fixed width | 58.18% | 73.32% | 49.10% | 73.22% | 63.46% |
| Rotating folds, held-fold gate, fixed width | 59.46% | 72.65% | 52.40% | 72.66% | 64.29% |
| Scaffold ridge | 62.02% | 71.03% | 55.95% | 72.55% | 65.39% |

At 80 labels, the held-fold gate improved variable-width NCN over its matched construction-row gate by 5.57 points on Fashion and 6.75 on MNIST. Average network size fell from 32 units to 4.8 and 3.8, respectively. At 640 labels, the matched differences reversed to −0.38 and −0.77 points. Across all conditions, the held-fold rule raised primary accuracy by 2.72 points over original NCN and reduced mean size from 32 to 10.15 units. On the official test sets the corresponding mean accuracies were 63.47% and 60.89%. These results support a benefit from selective admission with scarce labels; they do not isolate a benefit from variable width or from admission independent of model size.

**Decision.** Variable-width NCN failed the continuation criterion in all four settings. The fixed-width held-fold model led it at 80 labels, and the original fixed-width model led it at 640. Ridge had the highest accuracy at both 80-label settings. Retire variable width as the main image-classification research direction under this protocol. Retain the analytical mechanism and the controlled negative result. The project's better-supported low-label candidate remains raw joint patch matching from the earlier Fashion comparison.

Reproduce with `python -m benchmarks.ncn_admission --out scratch/admission_rebuild` and `python -m unittest -v tests.test_ncn_admission`. The saved Fashion model reproduced all 2,500 primary predictions on CPU. [Implementation](../benchmarks/ncn_admission.py) · [Per-fit results, fold hashes, evaluation indices and admission traces](../results/ncn/admission/results.json) · [Checkpoint](../results/ncn/admission/fashion_ncn.pt)

## 6. Spatial NCN

Spatial NCN grows a graph of shared local crossing filters. One neuron can detect the same local pattern at several nearby positions. Its outgoing classifier feature is the maximum response in its assigned quadrant. A later neuron can connect to the entire response map of that earlier neuron. Noise initializes the input sketch, gates and displacements. Training uses the labeled subset, analytical solves and graph edits. Prediction uses the frozen graph and its linear readout.

### How an image-level error specifies a local filter

The input is a 28×28 grayscale image. After averaging 2×2 pixels, slide a 6×6 window at stride two with one pixel of zero padding. This gives a 6×6 grid of locations. Divide the grid into four quadrants of nine locations. At each location, the filter reads an intercept, the 36 standardized local pixel values and up to two parent responses at that location. Denote these inputs by the row vector $B_s$. The raw regional activation is

$$H(d)=\max_{s=1}^9 [|d_s|-|z_s|]_+,\qquad z_s=B_sa,\qquad d_s=B_sb.$$

Each training image requests a scalar response $t\ge0$ from its current residual using the original NCN projection and rectification. The new problem is that the label gives no location. To construct a filter, find the **nearest vector of local displacements** that produces exactly $t$. For initial displacements $v_s=B_sb_0$, let $L_s=|z_s|+t$.

- If $t=0$, the preimage is the box $\prod_s[-L_s,L_s]$. Clip each $v_s$ into its interval.
- If $t>0$, the preimage is the boundary of that box. Clip every coordinate. Choose the site minimizing $(L_s-|v_s|)_+$ and put that coordinate on its nearest signed face. Use the positive sign at zero and the first site to resolve ties. To see why this is a nearest point, consider each face separately. After clipping, the extra squared cost to force site $s$ to its face is exactly $(L_s-|v_s|)_+^2$. Minimizing over sites gives the projection.

Stack projected displacements into $u$ and local input rows into $B$ across the $n$ images and nine sites of the proposal's quadrant. Compute $b=(B^\top B/(9n)+\mu I)^{-1}(B^\top u/(9n)+\mu b_0)$ with $\mu=0.03$. This ridge solve fits one shared filter. Its coefficients need not realize all the projected requests exactly. The surrogate obtained by holding $u$ fixed upper-bounds squared distance to the pooled preimage and touches it at $b_0$. Minimizing it therefore cannot increase the mean squared preimage distance plus the displacement penalty relative to initialization.

In each round, select up to two parents by NCN's residual-energy rule, sample three candidates per quadrant, synthesize their filters in parallel and score all twelve by exact ridge gain. Admit the winner if the gain pays the original node cost, freeze its map, refit outputs and check leaf deletion costs. Stop at the first failed batch or 32 births. Region selection and parent links are learned; the patch sizes and candidate quadrants are fixed. For a quadrant, $n$ images, $s=9$ locations, $d\le39$ local inputs and $p=3$ proposals, the shared solve costs $O(nsd^2+d^3+nsdp)$ per round. The implementation caches live parent maps, using $O(36nm)$ response values for $m$ live nodes. Inference can batch images independently.

Analytically classified local random filters and pooling have precedents. Pooling switches have also been used to reconstruct activity in trained convnets. The research hypothesis here concerns projecting an **error-requested** pooled crossing response onto its nearest preimage to manufacture a shared filter for a growing graph. Establishing priority would require a broader literature search. [Local Receptive Fields Based Extreme Learning Machine](https://elm2014.extreme-learning-machines.org/pdf/ELM-LRF.pdf) · [Zeiler and Fergus](https://arxiv.org/abs/1311.2901)

### Results

We froze the design and decision rule before fitting. The two datasets, two label budgets, five disjoint pools per dataset and the 2,500-image evaluation sets match P16. These evaluation sets were previously examined. We ran 120 new GPU fits and reused 40 original and held-fold NCN results after matching training and evaluation indices. Every row below uses the same images in each comparison. Entries are percentages averaged over five pools. [Protocol](plan.md#p18--spatial-ncn-with-an-analytical-inverse-for-pooled-crossing-neurons) · [Per-run records](../results/ncn/spatial/results.json)

| Model | Fashion, 80 labels | Fashion, 640 | MNIST, 80 | MNIST, 640 | Mean |
|---|---:|---:|---:|---:|---:|
| Original NCN | 52.38 | 72.85 | 43.10 | 73.56 | 60.47 |
| Held-fold NCN | 56.70 | 72.96 | 49.91 | 73.18 | 63.19 |
| Spatial NCN, pooled inverse | 60.07 | 75.98 | 52.53 | 79.04 | 66.91 |
| Spatial NCN, broadcast target to each site | 61.52 | 75.35 | 54.64 | 80.13 | 67.91 |
| Spatial NCN, shuffled targets for synthesis | 59.98 | 75.14 | 53.19 | 79.18 | 66.88 |
| Spatial NCN, noise-only incoming filters | 60.98 | 75.80 | 55.98 | 81.72 | 68.62 |
| Independent patch classifier | 72.01 | 79.14 | 89.15 | 95.82 | 84.03 |
| Small backprop CNN | 68.79 | 76.42 | 77.43 | 87.98 | 77.66 |

Spatial NCN improved on original NCN in 20/20 paired runs and on held-fold NCN in 18/20. The pooled inverse beat broadcast in one of four setting means, shuffled targets in two, and noise-only filters in one. It missed the prespecified three-of-four threshold for each control. All three controls use residuals for admission, parent selection and output fitting. Shuffling specifically breaks the association between an image and the target used to synthesize incoming weights. The small mean gap after shuffling leaves the value of that association unresolved. The clearest improvement is from changing the architecture as a whole.

All 20 pooled-inverse networks reached the 32-node cap and retained every birth. On the RTX 5060 Laptop GPU, median synchronized fit time across the 20 runs was 188 ms and peak additional fit tensor allocation was 36.3 MiB above the loaded training inputs. The saved 640-label Fashion model reproduced all 2,500 GPU predictions on CPU. Its development accuracy and small-scale resource measurements do not establish performance at larger budgets.

### Use the trained network

~~~python
import torch
from ncn import spatial as spatial_ncn

model = torch.load("results/ncn/spatial/fashion_spatial_ncn.pt", map_location="cpu", weights_only=True)
# images is a float tensor shaped [batch, 28, 28] with grayscale values in [0, 1].
predicted_classes = spatial_ncn.scores(model, images).argmax(1)
# Construct a new graph from your own ten-class labeled training tensors:
new_model, construction_trace = spatial_ncn.fit(train_images, train_labels, seed=0)
~~~

Run the benchmark with `python -m benchmarks.spatial_ncn_benchmark --out scratch/spatial_rebuild` and the mechanism tests with `python -m unittest -v tests.test_spatial_ncn`. [Implementation](../ncn/spatial.py) · [Trained checkpoint](../results/ncn/spatial/fashion_spatial_ncn.pt)

## 7. Can images with the same class confusion choose a filter location together?

We tested whether independent location choices made conflicting demands on the shared filter. At each construction round, we grouped training images by their true label and the highest-scoring competing class. For example, trousers whose strongest rival was a dress shared a group, including trousers the network classified correctly. Each group chose one relative location per quadrant and candidate filter for its positive residual requests. Each image retained its own target magnitude and displacement sign. Inference used the ordinary Spatial NCN graph.

For a positive request from image $i$ at site $s$, the extra squared cost of forcing that site to the boundary after clipping is $[|z_{is}|+t_i-|v_{is}|]_+^2$. Sum this over group members with positive targets and select the site with the lowest total. This solves the common-site assignment exactly before the filter fit. During the subsequent shared-weight solve, local patches can still give incompatible equations. Images with zero targets only require clipping. A control permuted rival labels within each true class, preserving the exact group sizes in that training round. All arms used the same architecture, 12 proposals per round, noise seeds, label budgets and evaluation images. The separate shuffle generator preserved the candidate noise stream.

| Site choice or control | Fashion, 80 labels | Fashion, 640 | MNIST, 80 | MNIST, 640 | Mean |
|---|---:|---:|---:|---:|---:|
| Independent site choice | 60.07% | 75.98% | 52.53% | 79.04% | 66.91% |
| Common site per class confusion | 59.18% | 75.66% | 53.57% | 79.30% | 66.93% |
| Common site with permuted rival labels | 59.32% | 75.56% | 52.98% | 79.38% | 66.81% |
| Noise-only incoming filters | 60.98% | 75.80% | 55.98% | 81.72% | 68.62% |

Each cell averages five training pools on the same 2,500 development examples per dataset as P18. Against independent choice, confusion grouping gained 1.04 and 0.26 percentage points on MNIST, and lost 0.90 and 0.32 on Fashion-MNIST (80 and 640 labels, respectively). It beat each site-choice control in two of four settings and lost to noise-only filters in all four. The prespecified accuracy threshold was three setting wins against each control.

The mechanism check uses all 12 first-round candidates before selection, when the three inverse arms have identical inputs, noise and targets. Grouping changed the selected site for 43.84% of positive requests on average. Mean squared error between requested and achieved pooled responses rose from 0.48003 (independent) to 0.48220 (confusion) and 0.48231 (permuted). Confusion grouping had higher error than independent choice in all four settings. A second measure divides the sum of squared displacement errors after fitting by that before fitting, each relative to its arm's own requested displacements. The mean remaining fraction rose from 36.57% to 38.80% under confusion grouping. The assignment changed substantially, but tying the grid location failed to make the shared equations easier to fit.

**Decision.** Keep independent site choice as the Spatial NCN reference. This experiment rules against the tested shared-location rule on these development splits. Allowing different locations that contain compatible local features remains an open hypothesis. No fresh test set or hyperparameter search was used.

The RTX 5060 Laptop GPU ran 80 fits. All 40 repeated P18 controls matched their training-index and complete prediction hashes. Median confusion-group fit time was 175 ms with peak additional tensor allocation of 34.1 MiB. The seed-0 Fashion checkpoint reproduced all 2,500 development predictions on CPU. Reproduce with `python -m benchmarks.spatial_ncn_benchmark --grouped --out scratch/confusion_rebuild`. [Run records](../results/ncn/spatial_confusion/results.json) · [Checkpoint](../results/ncn/spatial_confusion/fashion_spatial_ncn.pt)

## 8. Can different locations supply a compatible visual feature?

We kept Spatial NCN's graph and inverse solve and changed one construction decision. Each positive-request image first selected the lowest-cost site for its target as in the original pooled inverse. Within its true-class/strongest-rival group, it then used the other positive-request images' initial patches to choose a site by appearance. All images updated simultaneously. The inference graph requires only the trained weights.

For one region and proposal, let $p_{is}$ be the mean-centered, unit-normalized 6×6 intensity patch at site $s$ for image $i$ (zero for a constant patch). Let $s_i^0$ be its initial site. For a positive request, form the sum of $p_{j,s_j^0}$ over other positive-request group members and normalize it. Choose the nonblank site with the largest dot product against that direction. Break ties by inverse displacement cost, then site index. Keep the independent choice when no usable direction or site exists. Zero requests retain their clipped displacements. Filters still use the analytical solve and compete for admission. No gradients, pretrained features or extra labeled images enter construction.

| Construction rule | Fashion, 80 labels | Fashion, 640 | MNIST, 80 | MNIST, 640 | Mean |
|---|---:|---:|---:|---:|---:|
| Visual feature matching | 59.27% | 75.54% | 52.18% | 79.54% | 66.63% |
| Independent site choice | 60.07% | 75.98% | 52.53% | 79.04% | 66.91% |
| Common site per confusion | 59.18% | 75.66% | 53.57% | 79.30% | 66.93% |
| Visual matching with permuted rivals | 60.59% | 75.18% | 52.53% | 79.26% | 66.89% |
| Noise-only incoming filters | 60.98% | 75.80% | 55.98% | 81.72% | 68.62% |

Entries average five paired training pools, with 2,500 previously examined development images per dataset. Visual matching beat independent choice in one of four setting means, common-site choice in two, permuted-rival matching in two and noise-only filters in zero. The protocol required three wins against each. [Decision rule](plan.md#p20--match-the-visual-feature-across-locations-during-ncn-construction)

On the identical first-round proposals, 90.93% of positive requests had a usable peer direction and patch. The mean fraction of positive sites changed per run was 48.77%. Among eligible requests, cosine similarity to the original peer direction rose from 0.511 to 0.736. Mean squared error between requested and achieved pooled responses rose from 0.48003 for independent choice to 0.48636 for visual matching. It increased in all four settings. Relative displacement error rose from 36.57% to 42.13% of the initial squared error, with each arm measured against its own assigned displacements. Appearance alone was a poor proxy for whether one filter could satisfy the requested signs and amplitudes. The two prespecified advancement criteria failed.

An additional diagnostic measured agreement between pairs of positive-request images after both changed sites. The mean dot product of their normalized patch descriptors rose from 0.394 to 0.676 (blank descriptors contribute zero). All 100 runs reproduced their original predictions when repeated with this diagnostic. On the RTX 5060 Laptop GPU, visual matching took a median 235 ms per fit with at most 56.5 MiB of additional tensor allocation. The saved Fashion model reproduced all 2,500 evaluation predictions on CPU.

Reproduce with `python -m benchmarks.spatial_ncn_benchmark --visual --out scratch/visual_rebuild`. [Run records](../results/ncn/spatial_visual/results.json) · [Trained checkpoint](../results/ncn/spatial_visual/fashion_spatial_ncn.pt)
