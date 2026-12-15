# Learning without Backpropagation

*From parallel weight trials to Neural Crystallization Networks*

Shaik Mohammed Navab Alisha

Research manuscript, draft 0.1 for review, 15 December 2026

## Abstract

Can a classifier use its mistakes to specify the next neuron it needs? We study this question through a sequence of experiments on parallel weight search, moment estimation, patch matching and constructive learning. Parallel Counterfactual Trial-and-Keep (PCTK) reached 97.41% on MNIST, compared with 98.28% for backpropagation under the same 30-second budget. A Neural Crystallization Network (NCN) instead constructs a hidden unit by inverting a nonlinear response requested by the current prediction errors. This reduced mean squared deviation from the requested response from 0.6103 to 0.4092. With 80 labels, the selected unit increased held-out prediction error in all six trials.

A second NCN uses errors to weight image prototypes. In an exploratory analysis of 48 paired fits on three image datasets, assigning errors to the correct images improved accuracy by 2.72 percentage points over shuffled assignments. Direct ridge regression on the same patch inputs still led NCN by 3.96 points. The gap in favor of ridge widened in all 24 training pools when the label count rose from 80 to 640. We propose a controlled test of whether learned units add predictive information to a classifier that retains direct access to its inputs.

## 1. What should a mistake change?

Suppose a network labels a boot as a sneaker. A scalar loss can tell us whether a proposed edit helped. The vector of class errors also tells us which scores were too high or too low. Across images, those vectors identify examples that need similar corrections. Can those examples determine the weights of a new feature detector?

We separate three questions. Does assigning each error to its own example change the proposed weights? Does the resulting feature reduce the training objective? Does it improve predictions on unseen examples beyond what a simpler readout can extract? NCN lets us measure all three at the point where a single neuron enters the network.

We analyze a series of experiments conducted as the methods evolved. Each experiment has its own protocol. We use backpropagation in reference models. The proposed methods use forward evaluations, linear algebra or explicit updates. The evidence supports a construction rule and identifies where it fails to generalize. Priority for the specific algorithms remains open.[^archive]

## 2. PCTK tests many weight changes against one prediction

Random weight changes and loss-based acceptance have precedents in neural hardware and Monte Carlo training.[^search] PCTK asks how many separate decisions one cached forward pass can support. A single-hidden-layer network with 256 rectified linear units and ten outputs supplies 266 candidate row changes per minibatch.

Let X include a bias column, aⱼ be the preactivation of hidden unit j, and wⱼ the column of output weights connected to that unit. Write Z for the original logits and [u]₊ for the positive part. If only the incoming row of j changes by δⱼ, its exact counterfactual logits are

> Zⱼ = Z + ([aⱼ + Xδⱼ]₊ − [aⱼ]₊) wⱼᵀ.

Each output-row trial changes just one logit column using the cached hidden activations. All trials compare minibatch cross-entropy with the same baseline. The standard run applies every individually successful change together. Cached sequential trial-and-keep instead refreshes the state after each acceptance.[^pctk]

### A limit of simultaneous acceptance

Consider two identical inputs with opposite binary labels and a common logit difference of −2. The mean cross-entropy is 1.127. Increasing one output bias by 2.5 or decreasing the other by 2.5 moves the difference to 0.5 and the loss to 0.724. Applying both makes the difference 3 and raises loss to 1.549. Thus individual improvement cannot certify a joint update. The code includes an optional joint check. Its value in this comparison remains unmeasured.

**Table 1.** MNIST test accuracy at the best validation checkpoint, mean ± sample standard deviation over five seeds. Times and forward-equivalents (FE) are medians at the first logged test threshold. A dash indicates that no run reached it.

| Method | Accuracy (%) | Time to 95% | Time to 97% | FE to 97% |
|---|---:|---:|---:|---:|
| Block trial-and-keep | 91.99 ± 0.21 | — | — | — |
| Cached sequential | 95.84 ± 0.24 | 19.12 s | — | — |
| Parallel (PCTK) | 97.41 ± 0.13 | 5.00 s | 12.01 s | 47.34 M |
| Backpropagation, SGD | 98.28 ± 0.05 | 0.10 s | 0.198 s | 0.390 M |

PCTK gained 1.56 points over sequential search. It reached 95% sooner but required 20.26 million FE against 6.36 million. The sequential code loops over neurons in Python. Parallel scheduling and implementation both affect this timing comparison.

## 3. Moment-Compiled Networks

Can examples specify useful hidden directions directly? Moment-Compiled Networks (MCN) build a one-hidden-layer ReLU network in rounds of eigendecomposition, threshold selection and ridge regression.

Let z be an approximately whitened input and r the residual vector. MCN first averages zrᵀ. For class c, it also averages r(c)(zzᵀ − I). The global method takes leading eigenvectors of the sum of squared second-order matrices after projecting out previous directions. To limit cancellation, local MCN estimates moments within label groups and allocates directions by residual energy.[^mcn]

Histogram quantiles set hinge thresholds. A ridge solve updates the readout while earlier features stay fixed. Stein identities motivate the moments for Gaussian inputs. Whitening alone cannot make that assumption valid. Tensor methods and analytic federated learning offer related statistical constructions.[^moments]

### A restricted test of distributed learning

We simulated 100 clients sharing 50,000 MNIST examples, either randomly or with roughly two digit classes per client. MCN sums moments, histograms and readout products. Federated averaging (FedAvg) aggregates models after local gradient updates. Both use 256 hidden units and full participation.[^fed]

**Table 2.** Test accuracy in the simulation. At each budget, validation accuracy selected from 14 FedAvg settings on the skewed split and six on the random split.

| Client partition | MCN, 16 rounds | FedAvg, 16 rounds | FedAvg, 24 rounds |
|---|---:|---:|---:|
| Strong class skew | 94.07% | 92.86% | 94.25% |
| Random | 94.07% | 96.03% | 96.65% |

The 1.21-point lead under class skew disappeared by round 24. Centralized MCN reached 94.05%. These single simulations cannot establish exact invariance to data partitioning.

**Upload estimates.** MCN sent 206,687,104 scalars under class skew. The original estimate of 827 MB assumed four bytes each. The simulator gathers eight-byte values, implying 1,653 MB versus 1,303 MB for four-byte FedAvg at 16 rounds. We did not measure network traffic.[^bytes]

## 4. Patch comparisons isolate the role of image structure

A nearby patch of a digit can still match after the pen stroke shifts by a pixel. Local matching gives the classifier that flexibility before it learns which classes to favor. Analytically built patch features and learned part prototypes both have precedents.[^patchprior] Here we test what the comparison between two patches contributes beyond their individual matches.

### Competing patches

Patch Duel compares two 12 × 12 templates from different classes at the same image location. Each template takes its best centered cosine match over nine nearby positions. Four bins for the winning margin and two for match strength select one of eight class-vote vectors. Each of four rounds fits votes for 108 pairs jointly to the remaining label error by ridge regression. Later rounds can draw examples near the decision boundary and pair them with their strongest rival class.

### Shared displacement and crossed patches

Take exemplars A and B at two sites. Let Lᵢ(d) and Rⱼ(d) be the left and right matches at offset d. Each assembly must use one shared offset. The interaction compares intact pairs with pairs whose second parts have been exchanged.

> M(ij) = max over d of {Lᵢ(d) + Rⱼ(d)}.     I = M(AA) + M(BB) − M(AB) − M(BA).

The crossed unit emits the sum, two single-site contrasts and I. This is an invertible linear change of coordinates. Separate hinge functions at training quartiles make the coordinate choice matter. The controlled variants share 432 units, 5,184 hinge features, the ridge penalty and sampled templates.[^patch]

**Table 3.** Mean MNIST accuracy over seeds 0–2 on the same 10,000 test digits. Each row compares a method with its own control.

| Method | Test | Control | Test |
|---|---:|---|---:|
| Confusion-guided Duel | 97.71% | Random cross-class Duel | 97.79% |
| Crossed contrasts | 98.74% | Raw joint scores | 98.83% |
| Crossed contrasts | 98.74% | Independent matches | 98.95% |

On synthetic shapes, the label indicated whether two parts moved together. Crossed and raw joint matching both scored 100% on 4,096 held-out images, against 50.15% for independent pooling. A fixed centroid rule also solved the task. When centered internal strokes carried the label, raw joint scores averaged 99.77% across seven training budgets and crossed scores 97.34%. Geometry mattered, while the explicit interaction showed no consistent benefit.[^shapes]

## 5. Constructing an NCN neuron from prediction errors

Cascade-Correlation adds units and freezes their incoming weights. Stochastic Configuration Networks supervise random proposals and solve output weights analytically.[^growth] Bidirectional extreme learning machines (B-ELM) derive some hidden parameters from network error. A three-ReLU correction also appears in the Pupil Learning Mechanism.[^inverse] The specific rule examined here chooses the nearest displacement that would produce each requested response, then fits one shared vector to those choices.

### Request a response

Let Y contain n one-hot label rows and F the current features including a constant. A ridge readout W gives residuals R = Y − FW. The initial sketch contains 32 standardized Gaussian projections of 196 pooled pixel values. The input matrix B for a new unit contains the constant, the sketch and up to four earlier activations chosen by their association with residual energy. Draw Gaussian input vectors a and b₀ and an output direction q. Define a gate z, a starting displacement d₀ and a nonnegative target t.[^core]

> z = Ba,     d₀ = Bb₀,     t = [Rq / max(rms(Rq), 10⁻⁸)]₊.

### Invert a crossing

> h(z,d) = [z + d]₊ + [z − d]₊ − 2[z]₊ = [|d| − |z|]₊.

At z = 2, a silent unit can have any displacement between −2 and 2. An activation of 0.7 instead requires −2.7 or 2.7. Starting at −0.3 selects −2.7. In general the inverse set Sᵢ is the interval [−|zᵢ|, |zᵢ|] for zero target and the two points ±(|zᵢ| + tᵢ) for a positive target. Project each starting displacement onto its nearest feasible value uᵢ, resolving sign ties toward positive.

One shared vector may fail to attain all these values. NCN minimizes the mean squared distance to u plus μ‖b − b₀‖², giving the following system with μ = 0.03.

> (BᵀB / n + μI)b* = Bᵀu / n + μb₀.

### What the solution guarantees

Let D(b) be the mean squared distance of (Bb)ᵢ to Sᵢ. The mean squared distance to the chosen u bounds D(b) from above, with equality at b₀. Minimization therefore gives D(b*) + μ‖b* − b₀‖² ≤ D(b₀). Since h changes by at most the displacement change, mean squared activation error is bounded by D(b*). This statement concerns the fitting examples. The following experiment tests what survives on new images.

## 6. Better hidden responses can give worse predictions

### Admission and deletion

A proposed activation v is divided by its training root mean square, floored at 10⁻⁸. The objective adds mean squared score error, a ridge penalty λ = 0.03 on non-intercept coefficients and a cost of 0.0005 per live unit. Let P be diagonal with a zero for the intercept and ones elsewhere, G = FᵀF/n + λP and k = Fᵀv/n. Eliminating the old coefficients from the augmented normal equations gives the exact decrease in the ridge objective after refitting.

> Δ(v) = ‖vᵀR/n‖² / (vᵀv/n + λ − kᵀG⁻¹k).

Each of up to 32 rounds scores 12 proposals. If the best gain exceeds the unit cost, freeze the winning unit and refit. Stop if none qualifies. Removing a leaf at column j costs the squared norm of row j of W divided by entry (j,j) of G⁻¹. Delete cheaper leaves and refit. Restricting deletion to leaves keeps all other features fixed during that calculation.[^gain]

### One addition under identical starting conditions

The audit crossed two datasets (MNIST and Fashion-MNIST), two balanced budgets (80 and 640 labels) and three seeds. It fixed the starting predictions, gate, displacement and output direction. Shuffling reassigned requests between images before solving. All candidates were scored against the original requests. The winner in each arm faced 10,000 official test images after a single readout refit.[^first]

**Table 4.** Target mean squared error (MSE) averages all proposals before normalization. Gain averages the best proposal after normalization. Accuracy changes are percentage points (pp) relative to the unmodified starting classifier.

| Incoming displacement | Target MSE | Best gain | 80 labels | 640 labels |
|---|---:|---:|---:|---:|
| Keep random draw | 0.6103 | 0.01064 | −0.46 | +0.02 |
| Fit shuffled requests | 0.5189 | 0.00942 | −0.84 | −0.03 |
| Fit paired requests | 0.4092 | 0.01532 | −1.33 | +0.08 |

The paired solve gave the best average target fit and training gain. At 80 labels, its mean test score error increased by 0.05813, worsening in six of six settings. At 640 it fell by 0.00387 in six of six. Keeping random displacements produced the same directional split and a slightly larger error reduction at 640. Scarce labels affected both approaches. These diagnostics reuse previously inspected test sets.

## 7. Which part of NCN carries the improvement?

Across seven Fashion-MNIST budgets from 10 to 640 labels, the original inverse averaged 54.68% accuracy. A small convolutional network trained for 200 steps reached 65.24% and raw joint patches 68.84%. Five disjoint training pools shared the test set. Even a direct inverse-ReLU control surpassed the original in all four means of a separate two-dataset, two-budget comparison.[^global]

**Admission and locality.** Using a rotating held fold to judge a proposed unit raised mean accuracy from 60.40% to 63.19% relative to judging on the construction rows. A fixed-width crossing reached 64.29% and the starting ridge classifier 65.39%. Spatial NCN inverted a regional maximum over nine sites to construct a shared local filter. In the same four settings it reached 66.91%, while filters left at random initialization reached 68.62%. Both used errors to choose candidates.[^spatial]

### A second construction rule

Center pooled images on the training mean and normalize each to unit length xᵢ. For each of ten class directions and two random contrasts q, construct a residual-weighted prototype p. The resulting activation is a rectified cosine similarity.

> p = normalize(Σᵢ [Rᵢq]₊ xᵢ),     h(1 − xᵀp, 1) = [xᵀp]₊.

The prototype changes the representation, request directions and displacement rule together. It bypasses the inverse solve. To isolate recursion, a matched version adds centered, bounded parent activations to the prototype inputs. The flat and recursive graphs agree at the first addition.

**Table 5.** Mean accuracy (%) on eight additional pools per dataset, each with nested budgets and a shared 10,240-image evaluation set. F denotes Fashion-MNIST and M denotes MNIST.[^graph]

| Method | F, 80 | F, 640 | M, 80 | M, 640 | Mean |
|---|---:|---:|---:|---:|---:|
| Sketch ridge | 61.49 | 71.27 | 57.39 | 72.36 | 65.63 |
| Original inverse | 51.79 | 73.92 | 45.53 | 74.35 | 61.40 |
| Flat prototype | 67.08 | 75.73 | 69.08 | 85.19 | 74.27 |
| Recursive prototype | 66.23 | 75.41 | 68.32 | 83.47 | 73.36 |

The first prototype improved accuracy over ridge in 31 of 32 comparisons. By the end of growth, recursion had won only five pairs against the flat graph. It also raised mean squared score error by 0.01264. This is evidence for retaining the flat version as the reference.

## 8. What should the readout be allowed to see?

The sketch influences the residuals used to grow neurons as well as the final prediction. Removing it from an already grown graph can therefore have a different effect from removing it at the outset. On development pools with 80 labels, removing random inputs only at classification left mean accuracy at 67.43%. Removing them throughout raised it to 70.78%.[^readout]

On separate evaluation images, disabling the 32 random columns at 80 labels raised the mean from 68.01% to 70.35% across MNIST and Fashion-MNIST. The budget rule keeps the full model at 640 labels, preserving 80.71% by construction. The evidence covers those two budgets. The crossover point remains unknown.

### Returning pixels to the classifier

A hybrid grows flat prototypes without the sketch, then fits one ridge readout to the learned responses and 196 centered, unit-normalized pixels scaled by √(n/20). The scaling fixes the effective pixel penalty at 0.6 in summed loss units. A shuffled version changes the example assigned to each request while retaining label-based readout fitting and admission.

**Table 6.** Hybrid accuracy minus each control, in pp, averaged equally over 80, 160, 320 and 640 labels and eight pools per dataset. All three control margins had to be positive on every dataset for adoption.[^hybrid]

| Dataset | Budget rule | Pixels alone | Shuffled hybrid |
|---|---:|---:|---:|
| Fashion-MNIST | +1.262 | +0.874 | −0.012 |
| MNIST | +0.803 | +2.561 | +0.520 |
| KMNIST | +0.392 | +4.508 | −0.109 |

The hybrid improved over both single sources of features on average. Shuffling was slightly better on two datasets. A useful combination of representations can therefore coexist with weak evidence for the particular rule used to construct one of them.

### Which examples support this comparison?

MNIST and Fashion-MNIST reused training pools from the budget study and switched to 6,300 evaluation images per dataset from the remaining training rows. KMNIST used its 10,000 official test images. All pools within a dataset share an evaluation set. The MNIST remainder has 51 examples of digit 5 and 1,372 of digit 1. Equal weighting of classes lowers the 80-label hybrid result from 76.21% to 72.24%. We report ordinary accuracy to preserve the archived comparison and specify class-balanced accuracy for the proposed replication.[^datasets]

## 9. Why the comparison with ridge changes the conclusion

We reanalyzed an exploratory follow-up on the evaluation images from Section 8. Each fit starts with 1,728 local patch similarities, centered using training means and normalized per image. A ridge classifier uses all similarities. Patch NCN predicts through at most 32 learned prototype responses. Shuffled NCN permutes the requests before constructing each batch of candidates. All three arms share the same extracted inputs within each fit.[^local]

![Paired accuracy differences for each of eight pools per dataset at 80 and 640 labels](../figures/patch_gaps.png)

**Figure 1.** Thin lines join the two budgets within one pool. Diamonds mark means. Positive differences favor NCN. Every comparison with direct ridge slopes downward.

**Table 7.** NCN accuracy minus control in pp, averaged over 24 pairs per budget. The final two columns count NCN wins against ridge. A lower sum of squared class-score errors per image is better.

| Labels | vs. shuffled | vs. ridge | Accuracy wins | Lower error |
|---|---:|---:|---:|---:|
| 80 | +2.17 | −1.58 | 2/24 | 18/24 |
| 640 | +3.26 | −6.34 | 0/24 | 0/24 |

Across 48 comparisons, NCN averaged 73.03% accuracy, shuffled NCN 70.31% and ridge 76.99%. NCN beat shuffling in 42 pairs. Against ridge, its relative accuracy fell by 4.77 points on average from 80 to 640 labels, ranging from a 0.14-point to an 11.11-point decline across pools. The largest mean decline occurred on KMNIST (8.35 points). NCN itself improved on average. Ridge improved faster.

At 80 labels, NCN reduced mean squared score error by 0.02121 relative to ridge. At 640, it increased error by 0.05196. Width, penalty scaling and feature construction all differ. Ridge uses a fixed 0.6 penalty in summed loss units. NCN uses 0.03n on differently scaled features. This comparison cannot identify the cause of the gap.

## 10. What transfers to language?

The same crossing can encode a fitted response, an observed word association or a supplied rule. Each use requires a different control.

### Prediction from text

With eight bytes of context and 32,768 training targets from Tiny Shakespeare, NCN scored 4.319 bits per byte on 111,532 test targets. Random displacements scored 4.306 and a trigram 3.214. Lower is better. This task tests the original inverse.[^text]

A word completion model scored 6.603 bits per token on 116,500 speaker targets. A separate listener trained on 36,629 EmpatheticDialogues turns scored 5.823 on reply prediction. History and emotion supervision lowered that to 5.798. Event NCN added associations from 19,695 ATOMIC events and reached 5.789, versus 5.793 with outcome transfer disabled. Only the listener scores share a prediction task.[^dialogue]

On 1,011 similar event pairs, after removing shared words, Event NCN assigned effect annotations with 63.9% accuracy including half credit for ties. In free generation, 44 of 64 outputs repeated a complete tokenized training reply. Ranking annotations measures a different skill.[^events]

### Retention and reuse

P45 adds local token paths after corrections. It recalled all 768 teaching replies after restart. Mean per-turn loss before each update was 5.5338 bits per token with adaptive growth and 5.5326 with the frozen model. Recall did not improve average prediction on this stream.

P46 shares token transitions and uses explicit word alignment and agreement rules. After 138 corrections it solved 48/48 held-out cases each for copying, alternate phrasing and property transfer. P45 and whole-answer retrieval scored 0/48 on each. These synthetic tasks favor composition. All 160 natural dialogue probes produced identical P45 and P46 replies.[^reuse]

### What is supplied to the model?

At integer addresses, h(a − j, 1) fires only at a = j. A builder can therefore encode a grammar, dictionary or dialogue program by supplying the mapping. When the English key was withheld, random identities scored 1,024/16,384 on a 16-way task, exactly chance.[^noise]

## 11. A test of what the learned units add

The patch results suggest two competing explanations. A narrow graph may discard useful information already present in the patch vectors. Alternatively, the residual-weighted features may mostly reproduce simple class averages. The first round exposes a way to separate these accounts.

**Observation.** With an intercept alone, the initial prediction for class c is its frequency π(c). The positive part of the class residual is 1 − π(c) on that class and zero elsewhere. For a nonzero sum, normalizing the weighted sum therefore gives exactly the direction of the class mean of the normalized inputs. This holds for the ten class-axis proposals before the first edit in patch NCN. The two random contrasts and later residuals need not satisfy it. A centroid control is essential.

### Proposed experiment, pending review

**Data.** Freeze ten disjoint class-balanced training pools from CIFAR-10, with the first 80 examples of each 640-example pool balanced by class. Convert to grayscale and resize to 28 × 28 for every arm. Publish split hashes and preprocessing before opening the official test scores. This would test transfer beyond the handwritten and clothing datasets. No CIFAR-10 result is reported here.[^cifar]

**Comparisons.** Use the same sampled templates in every arm within each pool and budget. Fit direct ridge, prototype-only NCN and a joint readout on both feature blocks. Repeat the joint model with shuffled requests, class means alone and random directions. Compare 8, 16, 32 and 64 proposed additions. Keep the first-round centroid and the original inverse experiments separate.

**Selection.** Use four stratified training folds. Rebuild templates, centering, prototypes and readouts inside each fold. Tune ridge penalties for each block on the same grid of 0.06, 0.6 and 6 in summed-loss units. Pick width and penalties by mean class-balanced validation accuracy, resolving ties toward smaller models. Report both selected and fixed-width results. Match the search space for paired and shuffled proposals.

**Decision.** At 640 labels, require the selected joint model to beat direct ridge, shuffled joint features and the centroid control by at least 1.0 pp each on mean class-balanced accuracy and to beat each in at least eight of ten pools. Report the 80-label outcomes, squared errors, prediction time and model bytes regardless of outcome. Estimate uncertainty by resampling pools and test images within class while preserving paired predictions. The threshold is a proposed practical target, chosen after the present analysis. It has yet to be registered or tested.

## 12. Interpretation and reproducibility

### What the experiments establish

PCTK computes exact individual counterfactuals in parallel in a shallow network. MCN computes hidden directions from mergeable statistics. Patch classifiers expose how much useful structure a representation can supply before fitting a readout. NCN takes the further step of converting an error assigned to an example into a request for a feature.

The strongest evidence for that assignment comes from the local patch comparison. Pairing requests with the correct images helps relative to shuffling. Direct ridge still makes more correct decisions in 46 of 48 comparisons. Improving the construction of a feature and improving a classifier are separate research outcomes.

**The central open question** is whether an error-built feature contributes information that a well-tuned classifier on the same inputs cannot already use. The proposed joint readout tests that question directly. A separate experiment should compare the original inverse with random displacements, a fixed-width crossing, inverse-ReLU and a faithful implementation of published B-ELM. Match inputs, proposal counts and growth limits wherever the algorithms permit. The present prototype evidence cannot settle the value of the inverse.

### Evidence and limits

This manuscript draws on [Beyond Backprop, revision 626dee7](https://github.com/anonymus-k-dot/beyond-backprop/tree/626dee7c14ee28d1e5b602fd308442ccbce7ab46), including the earlier report [Born at the Crossing](NCN_PAPER.md). The paired analysis, PCTK counterexample and centroid derivation are retrospective additions. No new model training is claimed. Several experiments reuse evaluation images, training pools or earlier design choices. Pool counts describe repeated fits on these datasets. They cannot be interpreted as independent replications on new populations.

The following commands read stored measurements from the repository root using Python alone. The first recomputes Tables 1–4, 7 and A1 and verifies the paired split hashes. The others check Tables 5 and 6 and the budget study. An intact archive can contain a model that failed its adoption criterion.

~~~text
python -m benchmarks.paper_analysis
python verify_ncn_results.py
python -m benchmarks.verify_adaptive
python -m benchmarks.verify_hybrid --local results/ncn/local
~~~

The two analytical examples have executable checks in tests/test_paper_analysis.py. Run them with PyTorch using `python -m unittest tests.test_paper_analysis`. The [image protocols](experiments.md), [NCN experiments](NCN.md), [hybrid study](hybrid.md) and [language protocols](chat.md) give training instructions and limitations. Hardware timings refer to one NVIDIA GeForce RTX 5060 Laptop GPU. Other hardware, implementations and workloads can change the ordering. Reproducing saved arithmetic alone cannot verify a training run or establish scientific priority.

## Appendix A. Reference results and experimental settings

### A.1 Training on MNIST

All four methods in Table 1 use a 784–256–10 network. PCTK used batches of 16,384, a perturbation multiplier of 0.1 on the layer scale, no weight decay and no joint acceptance check. Sequential trials used the same batch size and a scale of 0.5. SGD used batches of 512, an initial learning rate of 0.1, decay and a weight penalty of 0.001. Thus Table 1 compares tuned procedures under a time limit. To isolate the effect of simultaneous decisions, a follow-up should match noise, minibatches and forward-equivalent budgets and record how often the combined update raises loss.[^settings]

The centralized MCN width sweep reports 93.9% for local moments versus 90.8% for random directions at width 256. At width 4,096, random directions reached 97.4%, global moments 96.6% and local moments 95.4%. These are reported values from the earlier study. The width script prints its results, so they have weaker archival support than the per-seed traces in Table 1.[^width]

### A.2 Absolute accuracy in the patch experiment

**Table A1.** Mean accuracy (%) over the eight pools in each condition of Figure 1. The independent classifier expands raw similarities at training quantiles. Direct ridge uses the same normalized similarities as patch NCN without that expansion.[^absolute]

| Dataset | Labels | NCN | Shuffled | Ridge | Independent |
|---|---:|---:|---:|---:|---:|
| Fashion-MNIST | 80 | 69.99 | 69.17 | 71.92 | 73.43 |
| Fashion-MNIST | 640 | 73.54 | 72.89 | 79.98 | 79.97 |
| MNIST | 80 | 86.64 | 83.38 | 87.86 | 88.43 |
| MNIST | 640 | 92.62 | 89.70 | 95.29 | 96.05 |
| KMNIST | 80 | 52.79 | 50.35 | 54.38 | 60.57 |
| KMNIST | 640 | 62.58 | 56.38 | 72.51 | 78.87 |

### A.3 Transfer to optical digits

An earlier transfer experiment resized UCI optical digits from 8 × 8 to 28 × 28. Across five pools and five budgets from 10 to 160 labels, independent patches averaged 87.33%, raw joint patches 86.96% and the fixed-schedule CNN 78.81%. The last 64 examples per class in file order formed a shared test set. Writer independence remains unverified. The comparison supports including independent patches in future tests of learned image features.[^optical]

[^archive]: Beyond Backprop, [Born at the Crossing](NCN_PAPER.md), December 11, 2026, §§2–5. The [experiment log](plan.md) records the development sequence. Sections 8–10 extend that report through experiment P46.

[^search]: Changju Yang et al., “[A Circuit-Based Neural Network with Hybrid Learning of Backpropagation and Random Weight Change Algorithms](https://doi.org/10.3390/s17010016),” Sensors 17 (2017), art. 16. Hong Zhao, “[Beyond Backpropagation: Monte Carlo Method Can Train Deep Neural Networks](https://arxiv.org/abs/2607.08406),” Science China Physics, Mechanics & Astronomy 69 (2026), art. 110511.

[^pctk]: [PCTK implementation](../pctk/methods.py) and [seed records](../results/main/). MNIST had 50,000 training, 10,000 validation and 10,000 test images. Validation tuning used seed 100. Runs 0–4 allowed 30 training seconds each, excluding evaluation. One FE counts one example’s forward multiply-adds.

[^mcn]: [MCN derivation and width sweep](../mcn/README.md), results 1–2, and [centralized implementation](../mcn/mcn.py).

[^moments]: Majid Janzamin, Hanie Sedghi and Anima Anandkumar, “[Beating the Perils of Non-Convexity](https://arxiv.org/abs/1506.08473),” arXiv:1506.08473 (2015). Run He et al., “[AFL: A Single-Round Analytic Approach for Federated Learning with Pre-trained Models](https://arxiv.org/abs/2405.16240),” arXiv:2405.16240 (2024).

[^fed]: Brendan McMahan et al., “[Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html),” AISTATS (2017), 1273–82. Simulation results are in the [MCN and FedAvg records](../mcn/out/).

[^bytes]: [Federated simulator](../mcn/fed.py), Link.gather and client message constructors. MB is 10⁶ bytes. Counts exclude downloads and transport overhead.

[^patchprior]: Tsung-Han Chan et al., “[PCANet: A Simple Deep Learning Baseline for Image Classification?](https://arxiv.org/abs/1404.3606),” arXiv:1404.3606 (2014). Jon Donnelly, Alina Jade Barnett and Chaofan Chen, “[Deformable ProtoPNet](https://arxiv.org/abs/2111.15000),” CVPR (2022).

[^patch]: [Patch Duel](../results/patch_duel/benchmark.json) and [crossed patches](../results/crossed_patches/benchmark.json), per-seed counts. These runs had different compute budgets from Table 1.

[^shapes]: [Alignment](../results/alignment/benchmark.json), three seeds, and [centered strokes](../results/centered_strokes/benchmark.json), five pools, 4–256 training pairs. Both used all four arrangements per test pair.

[^growth]: Scott E. Fahlman and Christian Lebiere, “[The Cascade-Correlation Learning Architecture](https://papers.nips.cc/paper_files/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html),” NeurIPS 2 (1989). Dianhui Wang and Ming Li, “[Stochastic Configuration Networks: Fundamentals and Algorithms](https://arxiv.org/abs/1702.03180),” IEEE Transactions on Cybernetics 47 (2017), 3466–79.

[^inverse]: Yimin Yang, Yaonan Wang and Xiaofang Yuan, “[Bidirectional Extreme Learning Machine for Regression Problem and Its Learning Effectiveness](https://pubmed.ncbi.nlm.nih.gov/24807932/),” IEEE TNNLS 23 (2012), 1498–1505. Rua-Huan Tsaih, Yu-Hang Chien and Shih-Yi Chien, “[Pupil Learning Mechanism](https://arxiv.org/abs/2307.16141),” arXiv:2307.16141 (2023), cramming module.

[^core]: [NCN implementation](../ncn/core.py), propose, preimage and solve_birth. Each Gaussian vector has independent entries with variance equal to the reciprocal of its dimension.

[^gain]: [NCN derivation](NCN.md) and [refit tests](../tests/test_ncn.py). The gain follows from the Schur complement of G. Exact arithmetic and fixed feature normalization are assumed.

[^first]: [First-birth audit](../results/ncn/audit.json) and [one-feature evaluation](../results/ncn/first_transfer/results.json). See Han Xiao, Kashif Rasul and Roland Vollgraf, “[Fashion-MNIST](https://arxiv.org/abs/1708.07747),” arXiv:1708.07747 (2017), and Yann LeCun et al., “[Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791),” Proceedings of the IEEE 86 (1998), 2278–2324.

[^global]: [Fashion-MNIST runs](../results/ncn/fashion.json) and [MNIST controls](../results/ncn/mnist.json). The seven budgets receive equal weight.

[^spatial]: [Admission](../results/ncn/admission/results.json) and [spatial experiments](../results/ncn/spatial/results.json) used five pools per dataset and budget, with 2,500 development images per dataset.

[^graph]: [Recursive benchmark](../results/ncn/recursive/results.json), fresh split. The [guarded prototype experiment](../results/ncn/guarded/results.json) preceded this matched test.

[^readout]: [Readout ablations](../results/ncn/readout/results.json) and [separate budget study](../results/ncn/adaptive/results.json). The latter used 2,560 evaluation images per dataset.

[^hybrid]: [Hybrid readout](../ncn/hybrid.py) and [paired counts and split manifests](../results/ncn/hybrid/), P38–P39. The budget rule uses full strength except at 80 labels.

[^datasets]: Tarin Clanuwat et al., “[Deep Learning for Classical Japanese Literature](https://arxiv.org/abs/1812.01718),” arXiv:1812.01718 (2018). [Evaluation class counts](../results/ncn/hybrid/mnist_indices.json) and [class-balanced analysis](hybrid.md).

[^local]: [P40 records](../results/ncn/local/results.json) and [local benchmark](../benchmarks/ncn_local.py). The [paired analysis](../benchmarks/paper_analysis.py) checks training prefixes and evaluation hashes against the P39 manifests. Means weight each dataset and pool equally. Each budget samples its own templates.

[^text]: [Byte experiment](../results/text_ncn/results.json), three seeds for each NCN and a deterministic trigram.

[^dialogue]: Hannah Rashkin et al., “[Towards Empathetic Open-domain Conversation Models](https://arxiv.org/abs/1811.00207)” (2019). Maarten Sap et al., “[ATOMIC](https://arxiv.org/abs/1811.00146)” (2019). See [speaker and listener protocols](chat.md), P41–P43.

[^events]: [Event evaluation](../results/event_ncn/results.json) and [pairing protocol](events.md), P44. Earlier listener experiments used the same test split.

[^reuse]: [Online stream](../results/continual_ncn/results.json) and [reuse results](../results/reuse_ncn/results.json), P45–P46. The 768-turn stream used a previously inspected validation split.

[^noise]: [Compiled programs](TEXT_NCN.md) and [noise-only control](../noise_only_meanings/README.md). The weather demonstration also encodes a supplied rule.

[^cifar]: Alex Krizhevsky, Vinod Nair and Geoffrey Hinton, [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html), University of Toronto. The proposed transformation would discard color and some spatial information.

[^settings]: [Validation tuning](../pctk/tune.py), [selected settings](../results/main/summary.md) and [training methods](../pctk/methods.py). The time budget excluded validation and test evaluation.

[^width]: [MCN report](../mcn/README.md), result 1, and [width sweep](../mcn/scale.py). The archived validation searches are separate from this test summary.

[^absolute]: [Local comparison](hybrid.md), P40, and [paired measurements](../results/ncn/local/results.json). Differences in the main text use unrounded counts.

[^optical]: Ethem Alpaydin and Cenk Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI (1998). [Transfer runs](../results/patch_transfer/optical_digits/results.json) used a common 640-image evaluation set.
