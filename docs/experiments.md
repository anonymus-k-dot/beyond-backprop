# Image experiments and reproduction guide

Run commands from the repository root unless a section specifies a different directory.

## Image experiments at a glance

The first four experiments use MNIST. The first two build the same one-hidden-layer ReLU MLP,
`784 -> 256 -> 10`. The third and fourth use classifiers built from local image patches.
A synthetic alignment benchmark tests when the fourth design benefits from matching two parts jointly.

1. **PCTK (parallel counterfactual trial-and-keep).** A gradient-free trainer. It gets within
   0.9 points of backprop, but is much slower.
2. **MCN (moment-compiled networks).** No training loop at all: every weight is computed in
   closed form from data statistics. It loses to backprop in general, but wins in one narrow
   federated-learning setting.

3. **Patch Duel.** A digit recognizer built from competing image patches and tables of class
   votes. It averages 97.71% test accuracy across three seeds. A trained checkpoint is included.
4. **Crossed patches.** A two-site classifier compares original and exchanged patch assemblies.
   It averages 98.74% test accuracy. Its independent-patch control averages 98.95%.
5. **Neural Crystallization Network (NCN).** An analytical inverse turns prediction errors
   into incoming weights for a growing graph. Across seven Fashion-MNIST label budgets, NCN
   averaged 54.68%, the small CNN 65.24%, and raw joint patches 68.84%. The study includes
   a derivation, literature review, ablations and GPU resource measurements. [Research paper](NCN_PAPER.md) · [Extended image experiments](NCN.md)
6. **Spatial NCN.** The network grows shared local filters from prediction errors by analytically inverting a regional maximum. It beat the original NCN in all 20 paired low-label runs. A matched control that kept the candidate filters at their noise initialization scored higher on average. [Architecture, results and checkpoint usage](NCN.md#6-spatial-ncn)

## Low-label transfer to UCI optical digits

We kept the Fashion-MNIST patch classifiers and the small CNN's 200-step training schedule fixed. On the optical digits bundled with scikit-learn, raw joint patches beat the CNN on mean accuracy across the five budgets in each of five disjoint training pools. The paired gains ranged from 6.31 to 11.16 percentage points. Independent pooling beat joint matching in four pools on that same measure.

| Total labeled images | Raw joint patches | Independent patches | Small CNN |
|---:|---:|---:|---:|
| 10 | 72.84% | 73.69% | 62.66% |
| 20 | 83.59% | 83.88% | 75.75% |
| 40 | 90.53% | 91.06% | 82.38% |
| 80 | 92.84% | 92.78% | 85.56% |
| 160 | 95.00% | 95.25% | 87.72% |
| Equal-weight mean | 86.96% | 87.33% | 78.81% |

The test set contains the last 64 images of each class in file order. We reserved those 640 images before drawing the training pools and resized all images from 8×8 to 28×28. All pools share this test set. Writer independence is unverified. The backprop comparison covers one small CNN with a fixed schedule.

At 160 labels, median synchronized fit times on the RTX 5060 Laptop GPU were 38.1 ms for joint patches, 41.2 ms for independent patches and 289.4 ms for the CNN. The highest PyTorch fit allocations across the tested budgets were 76.0, 77.1 and 74.9 MiB respectively. Timings exclude preprocessing and inference. The saved joint-patch model reproduced all 640 GPU predictions on CPU.

Reproduce with `python -m benchmarks.patch_transfer optical_digits --out scratch/optical_rebuild` using scikit-learn 1.8.0 and CUDA-enabled PyTorch. [Protocol](plan.md#p17b--offline-replication-on-the-uci-optical-digits-bundled-with-scikit-learn) · [Per-run measurements and split indices](../results/patch_transfer/optical_digits/results.json) · [Trained joint-patch classifier](../results/patch_transfer/optical_digits/raw.pt)

![MNIST test accuracy vs training wall-clock](../figures/main_acc_vs_time.png)

## Experiment 1: gradient-free training (PCTK)

"Trial-and-keep" training perturbs some weights at random and keeps the change only if the
minibatch loss goes down. No derivatives are computed anywhere.

| Method | What it does |
|---|---|
| Backprop (SGD) | Reference: SGD with momentum |
| Trial-and-keep (baseline) | Perturb a random block of weights; two full forward passes per trial |
| Cached sequential TK | Perturb one neuron's fan-in row at a time; evaluate incrementally from cached activations |
| **PCTK** | Every neuron gets its own perturbation. The loss of "the network with only this neuron changed" is computed for all neurons at once from one cached forward pass, and each change is kept only if it helps on its own |

### Protocol

- Same initialisation, same minibatch sampler and same 50k/10k/10k train/validation/test split
  for every method.
- **30 s training wall-clock budget**, with evaluation time excluded.
- Hyperparameters tuned with an identical two-stage grid per method (`pctk/tune.py`), on a tuning
  seed (100) that is never reused. Selection uses **validation accuracy only**.
- Final runs use 5 seeds (0–4), run one at a time on the same machine.
- The headline number is test accuracy at the best-validation checkpoint.
- Every training multiply-add is counted, so cost is also reported in forward-equivalents (FE),
  independently of hardware.

### Results (5 seeds, mean ± sd)

| Method | Test acc. % | Time to 97% | FE to 97% |
|---|---:|---:|---:|
| Backprop (SGD) | **98.28 ± 0.05** | 0.2 s | 3.9e5 |
| PCTK | 97.41 ± 0.13 | 12 s | 4.7e7 |
| Cached sequential TK | 95.84 ± 0.24 | never | never |
| Trial-and-keep (baseline) | 91.99 ± 0.21 | never | never |

All pairwise differences are significant (Welch t-test, p < 1e-4). Full tables, including
time and FE to each accuracy target, are in [`results/main/summary.md`](../results/main/summary.md).

**Takeaways**

- Evaluating every neuron's trial in parallel was the biggest improvement: +1.6 points over
  the same per-decision work done one neuron at a time.
- Gradient-free training gets much closer to backprop than its reputation suggests, but it is
  roughly 60× slower in wall-clock and about 120× more expensive in compute to reach 97%.
- PCTK's lead over cached sequential TK is in **wall-clock only**. At equal compute, TKSeq is
  about 3× more efficient (FE to 95%: 6.4e6 vs 2.0e7). PCTK wins on time because it runs
  every neuron's trial in parallel on the GPU, while TKSeq loops over neurons in Python. A
  GPU-batched TKSeq could narrow or erase PCTK's speed lead.

## Experiment 2: closed-form networks (MCN)

Each hidden neuron's weights are an eigenvector of a matrix built from the network's current
mistakes (residual Stein moments). The readout is ridge regression. Neurons are added in rounds
and never changed. There are no gradients, no loss iterations and no random search.

Because every step reads the data only through **sums**, the method gives the same model no
matter how the data is split across machines. That makes it a natural fit for federated
learning.

**Pathological non-IID split:** 100 clients, each holding about 2 digit classes (McMahan et
al. 2017).

| H = 256 | Comm. rounds | Test acc. | Total upload |
|---|---:|---:|---:|
| **MCN-fed** | 16 | **94.07%** | **827 MB** |
| FedAvg, best of 14 configs | 16 | 92.86% | 1,303 MB |
| FedAvg | 24 | 94.25% | 1,954 MB |
| FedAvg | 200 | 97.26% | 16,282 MB |

**Takeaways**

- MCN wins only when data is highly non-IID **and** communication rounds are scarce (fewer
  than about 24).
- On a random (IID) split, FedAvg wins outright.
- Centralised accuracy plateaus around 94–97%, and at large widths random hidden directions
  overtake the derived ones.

The full derivation, width sweep and novelty check are in [`mcn/README.md`](../mcn/README.md).

## Experiment 3: Patch Duel

Each pair contains two 12×12 patches from different training digits at the same image
location. For each patch, the classifier finds its closest match at nine nearby positions
using mean-centered cosine similarity. Two measurements determine the vote: how far one
patch won by, and how well the winner matched. Training-set quartiles divide the margin
into four bins; the median divides match strength into two. Each of the resulting eight
table entries holds a vote for every digit class.

Training builds four rounds of 108 pairs. A round fits all its votes jointly to the
remaining one-hot label error by solving a ridge regression. Earlier votes stay fixed.
After the first round, examples with small correct-class margins are sampled more often,
and the second patch comes from the current strongest rival class. At prediction time the
model adds the prior and all the votes and returns the highest-scoring digit.
Training and prediction both run with PyTorch gradient tracking disabled.

| Pair selection | Seed 0 test | Seed 1 test | Seed 2 test | Mean test |
|---|---:|---:|---:|---:|
| Confusion-guided | 97.56% | 97.79% | 97.77% | 97.71% |
| Random cross-class control | 97.76% | 97.85% | 97.75% | 97.79% |

Both variants used the same fixed architecture, vote fitting and 50k/10k/10k split.
The control provides no evidence of an advantage for confusion-guided sampling.
The earlier backprop MLP averaged 98.28% on the same test set under its own training protocol.
The new timing records include first-use startup in the first run and exclude data loading
and evaluation. They do not establish a speed comparison across architectures.
Prototype patch matching and lookup-table classification have prior art. The particular
combination here has not undergone an exhaustive novelty search.
[Prototype networks](https://proceedings.neurips.cc/paper/2019/hash/adf7ee2dcf142b0e11888e72b43fcb75-Abstract.html)
and [random ferns](https://www.epfl.ch/labs/cvlab/research/completed/research-completed-surface-ferns-index-php/).

Try the saved seed-0 model on the included official MNIST test image (expected digit 7),
or supply a centered, light-on-dark 28×28 grayscale digit:

```bash
python -m patches.patch_duel predict results/patch_duel/example.png
python -m patches.patch_duel train --out scratch/patch_duel_rebuild
```

The [checkpoint](../results/patch_duel/model.pt) is usable on CPU or CUDA. The
[benchmark records](../results/patch_duel/benchmark.json) include exact validation and test
counts for all six runs.

## Experiment 4 — Crossed patches

Take two training digits A and B from different classes. Cut a patch from the same two sites
on each digit. A unit can now assemble four templates, AA, AB, BA and BB. AA and BB preserve
the original pairings. AB and BA exchange one of the parts. On a new image, both sites in
each assembly must match at the same displacement. Each assembly picks its own best displacement.
The question is whether the original pairings fit together more convincingly than the swaps.

For centered cosine matches at offsets `d`, define

```text
M[i,j] = max_d (left[i,d] + right[j,d])
interaction = M[A,A] + M[B,B] - M[A,B] - M[B,A]
```

The unit emits the sum of all four scores, the two single-site contrasts, and the interaction.
These form an invertible linear change of coordinates on the four assembly scores. The
architectural difference comes from applying a separate nonlinear encoding **after** changing
coordinates. Each channel gets three hinge functions, with knots at its training quartiles.
A ridge solve with a free intercept maps the 5,184 hinge values to ten class scores. The
templates are sampled from the training images. No step uses backpropagation.

### What the unit can distinguish

- **Alignment.** With two offsets, let the two prototypes match opposing offsets at the left
  site. At the right site, keep that ordering or reverse it. With ideal zero/one matches,
  every individual prototype still achieves a best match of one. The original versus swapped
  assembly contrast changes from +2 to −2. A constant added to one prototype's response at
  every offset cancels from this interaction. Other channels can remain sensitive to it.
- **A single-unit separation.** A constructed set of four response maps gives raw assembly
  scores `(1+x/2, 1+y/2, 1, 1)` for binary `x,y`. A binary raw-score unit with a separate
  scalar encoding per channel and a linear readout has class margin `f(x)+g(y)+c`. It cannot
  label exactly the two unequal inputs positive: the sum of the two diagonal margins equals
  the sum of the two off-diagonal margins. The crossed interaction is `(x-y)/2`; two of
  its available hinges suffice to classify all four. This proof concerns one unit on response
  maps. Multiple units, or a nonlinear readout mixing raw channels, have different capacity.
  [Executable examples](../tests/test_crossed_patches.py)

### MNIST results

The four variants share all 432 units' sampled patches, the split, feature count, ridge
penalty and seed. Every pair of the nine image sites gets twelve units. All variants use
three training quartiles per channel. The three seeds reuse the same 10,000 test digits.

| Input to the nonlinear encoding | Seed 0 test | Seed 1 test | Seed 2 test | Mean test |
|---|---:|---:|---:|---:|
| Crossed contrasts | 98.67% | 98.74% | 98.80% | 98.74% |
| Four raw shared-displacement assembly scores | 98.82% | 98.74% | 98.93% | 98.83% |
| Replace the interaction with the absolute AA–BB score gap | 98.72% | 98.80% | 98.83% | 98.78% |
| Four independently pooled site/prototype scores | 98.96% | 98.91% | 98.97% | 98.95% |

The explicit interaction gives a measurable representational difference and lost to the
independent-patch control on every MNIST seed. The historical backprop MLP averaged 98.28%
with a different architecture, training budget and seed count. The seed-0 crossed checkpoint
also scored 9,867/10,000 when reloaded on CPU and evaluated on the raw official test images.
[Per-seed validation, test and paired disagreement counts](../results/crossed_patches/benchmark.json)

### Prior-art comparison

The proposed contribution is narrow: forming a two-by-two matrix of shared-displacement
matches for two exemplars, then making its signed original-versus-swapped contrast a
nonlinear feature in a classifier trained analytically. A targeted web and scholarly search
on 2026-11-29 covered coupled and deformable part matching, prototype swapping,
pooled pairwise interactions, Haar transforms, max-plus matrix minors, and gradient-free
patch classifiers. I found the following related mechanisms and no exact description of
the full unit in the reviewed sources. Worldwide priority remains unverified.

| Earlier work | Relationship to the proposed unit |
|---|---|
| Deformable part models and Deformable ProtoPNet | Both model geometry between parts. The present unit uses two sampled exemplars, the same nine allowed translations for both sites, and a contrast across all four assemblies. [Felzenszwalb et al.](https://cs.brown.edu/people/pfelzens/papers/cacm.pdf) · [Donnelly et al.](https://arxiv.org/abs/2111.15000) |
| Counterfactual Visual Explanations | Region exchange with a distractor image is established. Goyal et al. use edits to explain a classifier's decision. Here the exchanged templates enter the classifier on every prediction. [Goyal et al.](https://proceedings.mlr.press/v97/goyal19a.html) |
| Bilinear CNNs and Haar scattering | Bilinear pooling captures local interactions by outer products. Haar scattering mixes coefficients through sums and differences before nonlinearities. Both predate this choice of coordinates. [Lin et al.](https://arxiv.org/abs/1504.07889) · [Cheng et al.](https://arxiv.org/abs/1509.09187) |
| Factorial contrasts and tropical matrix algebra | The signed interaction is the classical two-factor contrast. The score matrix is a max-plus matrix product, and the contrast is the gap between the two possible assignment sums of its two-by-two minor. These mathematical operations are established. [Factorial contrasts](https://online.stat.psu.edu/stat503/Lesson06) · [Develin et al.](https://arxiv.org/abs/math/0312114) |
| PCANet | Patch-feature image classifiers with analytically constructed filters existed before this experiment. PCANet uses PCA filters, binary hashing and histograms. [Chan et al.](https://arxiv.org/abs/1404.3606) |

```bash
python -m patches.crossed_patches predict results/patch_duel/example.png
python -m unittest -v tests.test_crossed_patches
python -m patches.crossed_patches train --out scratch/crossed_rebuild
```

The prediction command uses the [saved model](../results/crossed_patches/model.pt) and returns 7.

### Held-out shape alignment

Two 5×5 shapes appear on opposite sides of a 28×28 image. Each moves vertically by two
pixels from a fixed reference position. A positive image has both moving in the same
direction. Each shape pair appears in all four possible arrangements, so either half-image
occurs with both labels equally often. The model sees one final image per prediction.
The generator excludes previously used shapes, including their rotations and reflections.

![A held-out shape pair shown at all four combinations of vertical offsets](../results/alignment/example.png)

Training used 2,048 shape pairs (8,192 images), validation used 256 pairs, and testing
used 1,024 pairs (4,096 images). All variants used the MNIST benchmark's 432 units, hinge
encoding, ridge penalty and seeds 0–2. Only the output size changed to two classes.

| Method | Mean test accuracy | Complete test quartets correct per seed |
|---|---:|---:|
| Crossed contrasts | 100% | 1,024 / 1,024 |
| Four raw joint-match scores | 100% | 1,024 / 1,024 |
| Replace the crossed interaction with the AA–BB gap | 100% | 1,024 / 1,024 |
| Independent patch scores | 50.15% | 0 / 1,024 |
| Fixed rule comparing the two vertical centroids | 100% | 1,024 / 1,024 (no training) |

Joint matching gained 49.85 percentage points over independent pooling on this task.
The raw scores already solved every case, so the explicit crossed interaction added no
accuracy here. The centroid rule uses the known reference row and demonstrates how simple
the geometry is. The saved seed-0 checkpoint reproduced 4,096/4,096 on CPU.
Run `python -m patches.alignment --out scratch/alignment_rebuild` to repeat the GPU experiment.
[Generator and benchmark](../patches/alignment.py) · [Per-seed results](../results/alignment/benchmark.json) · [Alignment checkpoint](../results/alignment/model.pt)

### Sample efficiency on centered internal strokes

Do the crossed interaction channels help when training examples are scarce? Each image
contains two 7×7 glyphs, each with a five-pixel diagonal stroke on a random background.
The positive class has matching stroke orientations. Both variants of each glyph have
identical centers of mass and identical row and column sums. For each pair of backgrounds
we render all four stroke combinations, so each half-image occurs in both classes equally
often. A rule that knows the generator can compare one reserved pixel from each glyph and
classify every case. This is a controlled test of learning the rule from examples.

Each training size uses a nested subset of each of five disjoint training pools. The
three models share the selected images and patch templates at each size and seed. The
same 1,024 unseen shape pairs (4,096 test images) serve every comparison. Backgrounds
are unique across all pools and the test set, including rotations and reflections.
All fits use training-only quartiles and the existing ridge objective, solved in sample
space for these small sets. The table reports mean test accuracy over the five fits.

| Training pairs | Training images | Crossed | Raw joint scores | AA–BB gap |
|---:|---:|---:|---:|---:|
| 4 | 16 | 85.98% | 98.57% | 98.42% |
| 8 | 32 | 96.38% | 99.85% | 99.50% |
| 16 | 64 | 99.43% | 99.98% | 99.75% |
| 32 | 128 | 99.81% | 100% | 99.94% |
| 64 | 256 | 99.92% | 100% | 99.91% |
| 128 | 512 | 99.91% | 100% | 99.89% |
| 256 | 1,024 | 99.92% | 100% | 99.94% |

The prespecified mean across the seven training sizes was 97.34% for crossed, 99.77%
for raw joint scores and 99.62% for the gap control. Raw scored higher than crossed on
this measure in all five pools. The first tested size with at least 90% mean accuracy
was four pairs for raw and gap and eight for crossed. This experiment provides evidence
against a sample-efficiency advantage for the explicit interaction on centered strokes.
The fixed stroke positions and common synthetic test distribution limit generalization.

![Mean test accuracy across five disjoint training pools](../results/centered_strokes/learning_curve.png)

Reproduce on CUDA with `python -m patches.centered_strokes --out scratch/centered_rebuild`.
The seed-0 crossed checkpoint trained on 256 pairs reproduced 4,095/4,096 on CPU.
[Benchmark code](../patches/centered_strokes.py) · [All 105 fits](../results/centered_strokes/benchmark.json) · [Checkpoint](../results/centered_strokes/model.pt)

## Limitations

- The first four experiments use MNIST. The NCN study also uses Fashion-MNIST. The original MLP experiments use a single hidden layer.
  Generalization to harder datasets remains open.
- Wall-clock numbers come from one laptop GPU (NVIDIA RTX 5060 Laptop). The FE columns are the
  hardware-independent comparison.
- **Novelty is not established.** Split-invariant closed-form federated learning already exists
  (Analytic Federated Learning, arXiv 2405.16240, and its follow-ups). The relationship to
  DeepAFL has not been checked in detail. See the novelty section in `mcn/README.md`.

## Reproduce

For NCN, see the [offline check, tests and final GPU run](RESULTS.md#verify-the-results) and the [full benchmark commands](NCN_PAPER.md#reproducibility-and-artifacts). The commands below cover the original PCTK and MCN experiments. They require Python 3.10+ and a CUDA GPU for comparable timings. MNIST downloads automatically on the first run.

```bash
pip install -r requirements.txt

# Experiment 1
python -m pctk.tune --method PCTK          # repeat for BP, TK, TKSeq (20–25 min per method)
python -m pctk.final --exp main --methods BP TK TKSeq PCTK --seeds 0 1 2 3 4
python -m pctk.analyze                     # writes results/main/summary.md and figures/

# Experiment 2 (run from inside mcn/: the scripts write to a relative out/ folder)
cd mcn
python smoke.py 256                   # one centralised build
python scale.py                       # accuracy vs width (prints only)
python fed.py --part mcn              # federated MCN
python fed.py --part fedavg           # FedAvg baseline, 6 configs per split
python fed.py --part fedavg --splits patho --tag _ext  --hp '{"E":[5,10],"lr":[0.4,0.8],"B":[50]}'
python fed.py --part fedavg --splits patho --tag _ext2 --hp '{"E":[10,20],"lr":[0.1,0.2],"B":[50]}'
```

The last two lines add the extra pathological-split FedAvg configurations, giving the 14
compared in the table.

`pctk/tune.py` and `pctk/final.py` skip runs whose result file already exists. Use a separate checkout for a full rerun to preserve the recorded outputs.
