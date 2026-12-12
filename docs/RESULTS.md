# Beyond Backpropagation | Final research results

**Scope** · Experiments P1–P32 through December 11, 2026. [Research paper](NCN_PAPER.md) · [Methods and ablations](NCN.md) · [Experiment log](plan.md) · [How to check the results](#verify-the-results)

For the subsequent development comparison and current recommendation, see [How much should NCN rely on random inputs?](next.md).

**We built a network that grows from prediction errors without backpropagation.** The strongest result was a simple change to how it builds a neuron. On new low-label image pools, the first residual-weighted prototype improved accuracy in 16 of 16 runs. Letting later neurons depend on earlier ones reduced mean final accuracy from **74.27% to 73.36%**. Keep the flat prototype as the NCN reference.

**We did not obtain a general English chatbot from noise alone.** The models that learned used examples. The models that worked without fitting examples received rules, vocabulary, definitions or a mathematical function from the builder. We found no evidence of a general advantage over backpropagation or of self-improving intelligence.

## What we built and why

The original question was whether a model could learn without propagating derivatives through its layers. It led to a second question. Could a prediction error specify the weights of the next neuron directly? A third question arose in the language experiments. Where would the knowledge come from if the builder also had no examples?

| Approach | Source of information | How weights or predictions change |
|---|---|---|
| [Trial-and-keep](../pctk/methods.py) | Labeled examples and their loss | Try perturbations, reuse unchanged activations and retain useful changes in parallel. |
| [Moment-compiled networks (MCN)](../mcn/README.md) | Class statistics computed locally or summed across clients | Choose hidden directions from moments and solve for the readout analytically. |
| [Patch classifiers](../patches/crossed_patches.py) | Labeled image patches | Compare arrangements of parts, pool matches and combine class evidence. |
| [Neural Crystallization Network (NCN)](../ncn/core.py) | Labeled examples, current residuals and seeded random proposals | Synthesize new features, admit them by exact ridge gain, freeze incoming weights, refit outputs and remove dispensable leaves. |
| [Text NCN](TEXT_NCN.md) and [learned dialogue](../demos/learned_chat_ncn.py) | Text examples | Fit a growing byte predictor or estimate word and topic associations from counts. |
| [Compiled programs](../ncn_chat.py) | Human-supplied knowledge | Encode a known function or transitions in crossing units. A runtime handles parsing, state and copying. |

Solving a regression or counting examples is still learning from data. Avoiding backpropagation removes one way of computing updates. It leaves the need for a useful signal, an inductive bias and evaluation on unseen inputs.

## The decisive NCN experiment

### How an error becomes a neuron

1. Pool a 28×28 image to 196 values. Start with 32 random projections and a ridge readout. With one-hot labels $Y$, features $F$ and readout $W$, the residual is $R=Y-FW$.
2. The original rule projects the residual onto a direction $q$ and requests a nonnegative activation per example. For the crossing $h(z,d)=\max(0,|d|-|z|)$, find a displacement near the random starting value that would give each requested response. Fit one shared vector to those displacements by regularized least squares.
3. The prototype variant instead centers the pooled images on the training mean and normalizes each to a unit vector $x_i$. It constructs a direction $p$ and scores a new image with a positive cosine similarity.

$$p=\mathrm{normalize}\left(\sum_i \max(0,R_iq)\,x_i\right),\qquad h(x)=\max(0,x^\top p).$$

4. In the graph benchmark, evaluate 12 proposals per round for up to 32 rounds. Admit a feature if the decrease in penalized training error pays its cost. Freeze its incoming parameters and refit the output. A leaf can be deleted if the saving exceeds the loss from removing it.
5. The recursive variant augments the image with up to four earlier responses. The matched flat graph uses exactly the same growth and deletion rules with those links disabled. Both variants start with the same first feature.

The proof guarantees descent of the penalized **training** objective under the stated exact solves. Generalization is a separate measurement. [Derivation and pseudocode](NCN_PAPER.md#2-constructing-a-neuron) · [Prototype implementation](../ncn/guarded.py) · [Graph implementation](../ncn/core.py)

### Why we changed the first neuron

| Question | Evidence | Interpretation |
|---|---|---|
| Do residuals actually change the weights? | [Inverse audit](../results/ncn/audit.json) · First-round hidden-target mean squared error fell from 0.6103 to 0.4092. Shuffling requests gave 0.5189. | Matching errors to examples helped realize the requested activations. |
| Does this help unseen images immediately? | [One-neuron test](../results/ncn/first_transfer/results.json) · At 80 labels, the original first neuron lost 1.33 percentage points on average and raised squared error in all six runs. At 640 labels, squared error fell in all six. | The low-label failure was already present before recursion. This was a post-hoc diagnosis on previously examined test sets. |
| Can a separate fold reject harmful features? | [Admission study](../results/ncn/admission/results.json) · Rotating held-fold admission lifted the four-setting development mean from 60.47% to 63.19%. Ridge alone reached 65.39%. | More cautious selection helped but left a representation problem. |
| Which change helped most? | [P31 replication](../results/ncn/guarded/results.json) · At 80 labels the first feature changed accuracy by −0.93 points for the original, −0.04 with fold checks, +0.84 for guarded prototypes and **+1.13 for prototypes alone**. | The simple prototype improved accuracy in 15/16 runs and squared error in 14/16. Even shuffled prototypes gained 0.46 points, so the entire improvement cannot be credited to residual assignment. |

The prototype also changes access to pixels, direction selection and the activation width. This comparison does not isolate which of those changes matters most. [Detailed controls](NCN_PAPER.md#47-can-we-prevent-the-first-neuron-loss)

### Did recursion improve the prototype?

The final study recorded **532 full GPU fits** across seven methods and three partitions, plus one-round replays. The 132 overlapping baseline runs matched the earlier training hashes and first and final metrics. The table uses only the **224 fits on the new partition**. Each column averages eight pools, with 80 or 640 total labels. Each dataset has 10,240 separate evaluation images. The last column weights the four settings equally.

| Final accuracy | Fashion 80 | Fashion 640 | MNIST 80 | MNIST 640 | Mean |
|---|---:|---:|---:|---:|---:|
| Initial ridge | 61.49% | 71.27% | 57.39% | 72.36% | 65.63% |
| Original NCN | 51.79% | 73.92% | 45.53% | 74.35% | 61.40% |
| Flat prototype from P31 | 67.08% | 75.71% | 69.08% | 85.18% | 74.26% |
| **Flat graph with leaf removal** | **67.08%** | **75.73%** | **69.08%** | **85.19%** | **74.27%** |
| Recursive prototype | 66.23% | 75.41% | 68.32% | 83.47% | 73.36% |
| Recursive with random parents | 66.73% | 75.40% | 68.77% | 83.76% | 73.67% |
| Recursive with shuffled requests | 65.31% | 75.05% | 65.69% | 80.94% | 71.75% |

- **First feature.** Relative to ridge, the first prototype gained 1.39 points at 80 labels (16/16 wins) and 0.99 at 640 (15/16).
- **Final graph.** Recursion lost 0.91 points, won 5/32 pairs and improved zero of four setting means. Mean squared score error increased by 0.01264. The prespecified decision required a positive mean gain, improvements in at least three settings and lower error. All three conditions failed.
- **The connections were active.** Recursive models averaged 115.6 edges, 31.41 live units and a longest path of 13.5 units. Fourteen leaves were deleted across 32 fits. Training accuracy also fell from 93.09% to 92.42%. Overfitting alone is an insufficient explanation.
- **Cost.** On the RTX 5060 Laptop GPU, median synchronized fit time was 61.5 ms flat and 76.5 ms recursive. Peak additional PyTorch tensor allocations were 2.6 and 4.2 MiB, respectively. These exclude total process and driver memory. Both saved recursive checkpoints reproduced every evaluation class prediction on CPU.

![Paired accuracy differences from the flat graph, with positive values favoring recursion](../results/ncn/recursive/parents.png)

The pools share evaluation images and the label budgets are nested. Treat win counts as descriptive. The 0.01-point difference between the two flat variants gives little reason to claim a pruning benefit. This study compared NCN variants and ridge. A matched CNN or patch comparison on this partition remains open.

[Protocol](plan.md#p32--do-residual-weighted-prototypes-benefit-from-recursive-connections) · [Benchmark](../benchmarks/ncn_recursive_benchmark.py) · [Run records](../results/ncn/recursive/results.json) · [Fashion checkpoint](../results/ncn/recursive/fashion_recursive.pt) · [MNIST checkpoint](../results/ncn/recursive/mnist_recursive.pt)

## What the earlier experiments taught us

Compare methods within each row. Label budgets, partitions, evaluation targets and training schedules differ between rows.

| Study | Measured result | Lesson |
|---|---|---|
| [Parallel trial-and-keep (PCTK)](../results/main/summary.md) | Five MNIST seeds, 30 seconds each, best-validation checkpoint. Basic trial-and-keep 91.99%, cached sequential 95.84%, parallel 97.41%, SGD 98.28%. Median time to 97% was 12 s for parallel search and 0.198 s for SGD. | Caching and parallelism made search practical. SGD remained faster and more accurate. |
| [Federated MCN](../mcn/README.md) | At 16 rounds on 100 strongly class-skewed clients, MCN reached 94.07% with 827 MB upload. The best of 14 FedAvg configurations reached 92.86% with 1,303 MB. FedAvg reached 94.25% at 24 rounds and won on random splits. | Summed moments were useful under a narrow communication budget and client distribution. |
| [Patch Duel](../results/patch_duel/benchmark.json) and [crossed patches](../results/crossed_patches/benchmark.json) | On MNIST, confusion-guided pairs scored 97.71% versus 97.79% for random cross-class pairs. Crossed matching reached 98.74% versus **98.95%** for independent pooling. | A simpler control won both comparisons. The 98.95% belongs to a patch classifier. |
| [Shape alignment](../results/alignment/benchmark.json) and [centered strokes](../results/centered_strokes/benchmark.json) | Joint methods solved held-out alignment at 100% versus 50.15% for independent pooling. A fixed geometric rule also solved it. Across seven stroke budgets, raw joint matching averaged 99.77% versus 97.34% crossed. | Joint location can carry decisive information. The synthetic task did not establish a unique advantage for crossing. |
| [Fashion-MNIST](../results/ncn/fashion.json) | Across seven budgets from 10 to 640 labels, original NCN averaged 54.68%, small CNN 65.24%, independent patches 68.19% and raw joint patches 68.84%. | Patch methods were strong low-label controls. At a fixed 32-unit cap, separate single-seed NCN runs plateaued around 75.5% from 2,560 to 10,240 labels. |
| [Optical digits](../results/patch_transfer/optical_digits/results.json) | Across five budgets and five pools, raw patches averaged 86.96%, independent patches 87.33%, fixed-schedule CNN 78.81%. | The patch advantage over this CNN transferred. The split did not establish writer independence. The planned KMNIST download failed, so there is no KMNIST result. |
| [Spatial NCN](NCN_PAPER.md#45-can-an-image-level-error-specify-a-useful-local-filter) | On reused development images, spatial NCN beat the original in 20/20 pairs, averaging 66.91% versus 60.47%. Random incoming filters reached 68.62%. Grouping by confusion or appearance gave 66.93% and 66.63%. | Locality helped. The special inverse and site-selection refinements did not beat the random-filter control. |

## Language, programmed weights and the noise test

| Experiment | What actually supplied the knowledge | Result |
|---|---|---|
| [Next-byte prediction](../results/text_ncn/results.json) | Tiny Shakespeare, eight bytes of context, 32,768 training targets | On 111,532 test targets NCN scored 4.319 bits/byte. Random incoming displacements scored 4.306, trigram 3.214, GRU 3.221 and Transformer 3.217. Lower is better. The generated text was weak. |
| [Learned chat](../results/learned_chat_ncn/results.json) | 36,629 listener turns from EmpatheticDialogues, counts and topic associations | On 78,835 test tokens, 5.875 bits/token with the correct prompt versus 5.939 without it and 5.955 with shifted prompts. Seven of 64 sampled responses matched entire training replies. Prompt sensitivity was modest. |
| [Grammar and conversation](TEXT_NCN.md) · [word](../demos/transformer_chat_ncn.py) and [character](../demos/noise_chat_ncn.py) Transformers | Authored vocabulary, cues, transitions, copy operations and session memory | The 13-unit grammar reproduced 19 reachable distributions. The 500,000-weight character program used 496 cells. A separate 41-cell agreement program passed 42 combinations at each of two seeds. These are bounded program tests. |
| [Dictionary](../demos/dictionary_ncn.py) and [repair](../results/dictionary_ncn/repair_results.json) | WordNet 3.0, a [separate database](../results/dictionary_ncn/dictionary.sqlite) and known correct addresses | 147,306 canonical lookups. Injected faults caused 3,387 errors in 154,136 queries. Reference-guided repair reduced them to 531 and then zero. The definitions came from [WordNet](../results/dictionary_ncn/LICENSE-WordNet.txt). |
| [Temperature regression](../demos/weather_ncn.py) | An assumed rule $1.5T_{\mathrm{now}}-0.5T_{\mathrm{prev}}$ | The model computes the rule exactly. Forecasting skill on observed weather has yet to be measured. |
| [Noise-only meanings](../noise_only_meanings/README.md) and [random chat](../results/noise_chat_ncn/results.json) | Seeded random representations with the English answer key withheld from construction | Correct sense in 1,024/16,384 trials, exactly the 6.25% chance level. The random 500,000-parameter Transformer preferred the correct reply pairing in 124/256 comparisons (48.44%, chance 50%). |

Noise can distinguish identities while leaving their English names arbitrary. Swapping the hidden English labels gives the builder exactly the same observations. The noise-only task supplied no way to prefer the intended assignment. A larger parameter budget alone would leave that ambiguity in place.

## Verify the results

From the repository root, use Python 3.11. The first command needs only the standard library and the saved P31 and P32 JSON files. It recomputes the table and decision from individual counts, checks paired training hashes and first-feature agreement, and compares the overlapping runs. It does not refit models or verify raw data provenance.

~~~powershell
python verify_ncn_results.py
~~~

For tests and the final GPU experiment, install the [dependencies](../requirements.txt) in an environment with CUDA-enabled PyTorch. The recorded runs used PyTorch 2.14.0+cu130 on an RTX 5060 Laptop GPU. The benchmark loads MNIST and Fashion-MNIST through torchvision, downloading missing files into `data/`. Keep the archived [P31 records](../results/ncn/guarded/results.json) in place for the comparison. Scratch output preserves the recorded results.

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -q
python -m benchmarks.ncn_recursive_benchmark --out scratch/ncn_recursive
~~~

To use the reference, supply grayscale images shaped `[N, 28, 28]` scaled to [0, 1] and integer labels 0–9. Use training examples only for `fit`. The default variant remains the original inverse for historical comparisons.

~~~python
import ncn

model, trace = ncn.fit(train_images, train_labels, seed=0, variant="flat_graph_prototype")
predicted_labels = ncn.scores(model, test_images).argmax(dim=1)
~~~

For further replication see the [NCN experiment commands](NCN_PAPER.md#reproducibility-and-artifacts), [early MNIST runs](experiments.md#reproduce), [MCN scripts](../mcn/README.md), [text protocol](TEXT_NCN.md) and [chat interface](chat.md#shared-model-chat). The archived files include derived checkpoints, figures and a compiled dictionary. Raw dataset caches and scratch runs stay outside Git.

To try the character-level authored program, run `python ncn_chat.py --model noise-chat`. To try the separate model fitted to conversation examples, run `python ncn_chat.py --model learned-chat`. The noise-only meaning test has its own [evaluation instructions](../noise_only_meanings/README.md).

## Research claim and next experiment

The contribution worth testing is the explicit construction of a neuron from a residual request, the nearest feasible crossing displacement and a shared solve, together with the evidence showing where training gains fail to transfer. The [prior-work review](NCN_PAPER.md#3-closest-prior-work) covers constructive networks, analytical hidden-weight estimation, neuroevolution and diffusion-based search. Priority for the exact rule remains open. The successful prototype bypasses the original inverse, so its gains cannot establish that inverse's superiority.

**Next experiment.** Freeze a new evaluation partition before development. Hold pooled inputs, normalization, label pools, proposal count and size limits fixed. Compare residual-weighted prototypes against class centroids, shuffled residuals, random directions, inverse-ReLU, the original crossing and a published B-ELM implementation. Include independent patches and a fixed-schedule CNN as external references. Record first-feature and final paired accuracy, squared error, time and peak memory. This would isolate whether residual weighting adds value beyond the simpler representation. Defer deeper recursion until it beats the flat control under the same budget.
