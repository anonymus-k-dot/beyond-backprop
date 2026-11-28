# Moment-Compiled Networks (MCN)

Build a neural network without training it: every weight is **written in closed form** from
statistics (moments) of the data. No gradients, no backprop, no loss iterations, no random
search. The output is an ordinary `784 -> H -> 10` ReLU MLP in the same format as `../common.py`,
evaluated by the same code as the backprop baseline. **You choose H (the parameter count).**

## The idea in one sentence

Each new neuron's weights are an eigenvector of a matrix built from the network's current
mistakes. Neurons are added in rounds and never changed, which makes this cascade-correlation
without gradients.

## Derivation

A one-hidden-layer network is `f(x) = A · relu(W x + b)`.

**1. Readout `A`.** With the hidden features fixed, the best squared-error readout is ridge
regression. It depends on the data only through the sums `Phi^T Phi` and `Phi^T Y`.

**2. Hidden directions `W`.** Whiten the inputs, `z = P (x - mu)`. For the residual `r(z)`,
meaning what the network still gets wrong, Stein's lemma (exact for Gaussian `z`) gives

- order 1: `E[r(z) z] = E[grad r]` (where the residual slopes)
- order 2: `E[r(z) (z z^T - I)] = E[Hessian r]` (where it curves)

A ReLU unit `relu(u·z - q)` only acts along `u`, so new neurons point along the leading
eigenvectors of these residual moments.

**3. Local moments (v2).** Global moments see only the *average* curvature, and opposite
curvatures in different regions of input space cancel. In v2 the moments are therefore also
computed inside regions (one per label). Each region gets neurons in proportion to its residual
energy, with hinge knots at that region's quantiles.

**4. Biases.** Hinges sit at quantiles of `u·z`, wherever the data lies.

**5. Rounds.** Fit readout, compute residual and moments, add new neurons, refit. Eigenvector
signs are pinned deterministically so that rounding cannot flip a neuron.

Every step reads the data only through **sums**, including the quantile knots, which come from
merged histogram counts. That is why the split-data result below holds.

## Result 1: accuracy at a fixed width (centralised)

Settings were chosen on validation only. "Random" is the identical pipeline with random
directions (a strong extreme-learning-machine baseline).

| H | MCN v1 (global) | MCN v2 (local) | random directions |
|---:|---:|---:|---:|
| 10 | **76.8%** | – | 32.6% |
| 256 | 92.8% | **93.9%** | 90.8% |
| 1024 | **95.9%** | 95.2% | 95.6% |
| 4096 | 96.6% | 95.4% | **97.4%** |

Reference at H=256 (`../results/main`): **backprop 98.28%**, PCTK 97.41%.

**Verdict: no win on accuracy.** Derived neurons beat random ones at small widths. The method
plateaus around 94–97%, and random directions overtake it at large widths. Train and
validation accuracy are about equal, so the features are the limit. Local moments helped only
at H=256 (+1.1 points). Widening the input subspace (k up to 512) added under half a point.

## Result 2: split data, the one place it wins

The 50k training examples are split across **100 clients**. In the *pathological* split
(McMahan et al. 2017), sorting by label gives each client about 2 digit classes. MCN-fed runs
the same compiler, but the server only ever receives sums from clients (`fed.py`). The
baseline is **FedAvg** (federated backprop) with the same 784→256→10 MLP and full participation.
Fourteen configurations were tried (local epochs E ∈ {1,5,10,20}, lr ∈ {0.05…0.8}), and the
best by validation was chosen at each round budget.

**Same model regardless of split.** Test accuracy: centralised 94.05%, random split 94.07%,
pathological split 94.07%. Weights agree to within ~2% (floating-point rounding).

| Pathological split, H=256 | comm. rounds | test acc | upload (all clients) |
|---|---:|---:|---:|
| **MCN-fed** | 16 | **94.07%** | **827 MB** |
| FedAvg, best of 14 configs (E=20, lr=0.2) | 16 | 92.86% | 1,303 MB |
| FedAvg | 24 | 94.25% | 1,954 MB |
| FedAvg | 200 | 97.26% | 16,282 MB |

- On the random split FedAvg wins outright: 96.03% at 16 rounds versus 94.07%.
- Client compute (estimated from operation counts, not measured): MCN uses about 2.3k
  forward-equivalents per client in total. FedAvg with E=20 for 16 rounds uses about 480k
  per client, roughly 200× more.

**Verdict: a real but narrow win.** When data is highly non-IID and communication rounds are
scarce (fewer than about 24), MCN is more accurate, uploads less, and needs far less client
compute. With more rounds, FedAvg's higher ceiling wins.

## Novelty check (honest)

- **Split-invariant closed-form federated learning is not new.** Analytic Federated Learning
  (AFL, arXiv 2405.16240) is single-round, closed-form and invariant to partitioning. It fits
  only a linear head on a **frozen pre-trained backbone**. Follow-ups add nonlinear or
  layer-wise analytic layers (DeepAFL; SAFLe, arXiv 2512.03336).
- **What MCN adds:** the hidden layer's directions are *learned from the data* (residual Stein
  moments), with no pretrained backbone and no random features, and the model is still
  split-invariant. I have not read DeepAFL in detail, so this distinction needs checking
  before any claim.
- Other relatives: principal Hessian directions (Li 1992), Stein-moment network recovery
  (Janzamin et al. 2015), cascade-correlation (1990), Recursive Feature Machines
  (arXiv 2212.13881), closed-form layer-wise weights (arXiv 2006.08539), ELM.

## Weaknesses to fix next

1. **Accuracy ceiling (~94% at H=256).** This is the main problem. Every win above would grow
   with a better ceiling.
2. Derived neurons become redundant at large widths, where random directions win. A diversity
   term in the direction choice is the obvious fix.
3. Upload is dominated by per-region k×k moment matrices. Sending only the symmetric half
   would cut it by about 2×.

## Files

- `mcn.py`: centralised compiler (`build(X, y, H, ...) -> W1, W2, macs`)
- `fed.py`: split-data compiler (sums only) and the FedAvg baseline. `--part mcn | fedavg`
- `sweep.py`, `try_local.py`: validation-only hyperparameter searches (results in `out/`)
- `scale.py`: accuracy vs width; `smoke.py`: quick single build
