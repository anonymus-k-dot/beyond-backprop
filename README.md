# Training neural networks without backprop: two honest experiments

Two small, carefully controlled experiments on alternatives to backpropagation, using the same
model throughout: a one-hidden-layer ReLU MLP, `784 -> 256 -> 10`, on MNIST.

1. **PCTK (parallel counterfactual trial-and-keep).** A gradient-free trainer. It gets within
   0.9 points of backprop, but is much slower.
2. **MCN (moment-compiled networks).** No training loop at all: every weight is computed in
   closed form from data statistics. It loses to backprop in general, but wins in one narrow
   federated-learning setting.

**Short version: backprop wins.** This repo records how close the alternatives get, what each
one costs, and the one regime where an alternative comes out ahead.

![MNIST test accuracy vs training wall-clock](figures/main_acc_vs_time.png)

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
- Hyperparameters tuned with an identical two-stage grid per method (`tune.py`), on a tuning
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
time and FE to each accuracy target, are in [`results/main/summary.md`](results/main/summary.md).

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

The full derivation, width sweep and novelty check are in [`mcn/README.md`](mcn/README.md).

## Limitations

- MNIST only, with a single hidden layer. Nothing here shows that either method scales to
  deeper networks or harder datasets.
- Wall-clock numbers come from one laptop GPU (NVIDIA RTX 5060 Laptop). The FE columns are the
  hardware-independent comparison.
- **Novelty is not established.** Split-invariant closed-form federated learning already exists
  (Analytic Federated Learning, arXiv 2405.16240, and its follow-ups). The relationship to
  DeepAFL has not been checked in detail. See the novelty section in `mcn/README.md`.

## Reproduce

Requires Python 3.10+ and a CUDA GPU for comparable timings. It also runs on CPU, but much
more slowly. MNIST downloads automatically on the first run.

```bash
pip install -r requirements.txt

# Experiment 1
python tune.py --method PCTK          # repeat for BP, TK, TKSeq (20–25 min per method)
python final.py --exp main --methods BP TK TKSeq PCTK --seeds 0 1 2 3 4
python analyze.py                     # writes results/main/summary.md and figures/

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

`tune.py` and `final.py` skip runs whose result file already exists, so delete
`results/tune/` or `results/main/` to rerun from scratch.

## Layout

| Path | Contents |
|---|---|
| `common.py` | Data split, model, evaluation, MAC accounting, timed run loop |
| `methods.py` | BP, TK, TKSeq and PCTK |
| `run.py`, `tune.py`, `final.py`, `analyze.py` | Single run, tuning, final runs, tables and figures |
| `results/` | Raw learning curves (JSON) for every tuning and final run |
| `figures/` | Accuracy vs time, FE and examples processed |
| `mcn/` | Moment-compiled networks and the federated experiment |
| `plan.md` | Plan history, decisions, dropped ideas, caveats and next steps |
