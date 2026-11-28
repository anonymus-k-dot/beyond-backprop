# Project plan and decision log

This file is the project's memory. `README.md` and `mcn/README.md` describe **what was found**.
This file records **what was planned, what was decided and why, what was dropped, and what is
still open**, so someone can take over without the chat history.

**Rule: every new plan gets added here before work starts** (a new entry at the top of
[Plan log](#plan-log)), and its outcome gets filled in when it finishes.

Last updated: 2026-11-28.

---

## Status at a glance

| Item | State |
|---|---|
| Experiment 1 (PCTK, gradient-free training) | **Finished.** Tuned, 5-seed final runs done, tables and figures built. Backprop wins. |
| Experiment 2 (MCN, closed-form networks) | **Finished as a first study.** Narrow federated win found. Accuracy ceiling (~94% at H=256) unsolved. |
| Novelty | **Not established** for either method (see [Caveats](#known-caveats)). |
| Repo | Local git repo, remote `origin` = https://github.com/anonymus-k-dot/beyond-backprop (public). See P8 for push status. |
| LinkedIn posts | Drafted in a chat session only. Not posted, not saved in the repo. |
| Active work | None. |

---

## Original goal

Started 2026-10-21. The brief was: develop a genuinely novel, simple neural-network learning
algorithm without backpropagation or gradients, starting from trial-and-keep (perturb small
blocks of weights, keep changes that lower the loss), and research existing derivative-free
methods (evolution strategies, local learning, alternative credit assignment) before claiming
novelty.

Later the goal widened to: find a new way to *build* a model (not train it), which "would need
to win somewhere: higher accuracy, less compute, or something backprop can't do".

---

## Plan log

Newest first.

### P8 — Publish to GitHub (2026-11-28) — IN PROGRESS

- **Plan:** first commit, connect https://github.com/anonymus-k-dot/beyond-backprop (created
  empty and public by the user), push `main`.
- **Decisions:** licence holder and this repo's git author name set to the full name
  "Shaik Mohammed Navab Alisha" (repo-local `git config user.name`); commits keep the email
  already in git config, which is visible publicly.
- **Status:** committed (`d08627c`) and remote added. The user is pushing it themselves
  (`git push -u origin main`). Mark this DONE once the repo shows the files on GitHub.

### P7 — Documentation for handover (2026-11-28) — DONE

- **Plan:** make the project handover-ready from files alone.
- **Done:** created this `plan.md` from the past session transcripts. In `README.md`: MCN
  reproduce commands now run from inside `mcn/` and include the two extra FedAvg runs; added
  the TKSeq-vs-PCTK compute caveat; listed `plan.md` in the layout table.

### P6 — Prepare the repo for publishing (2026-11-25) — DONE

- **Plan:** turn the folder into a public repo to link from a LinkedIn post.
- **Done:** wrote `README.md`, `.gitignore`, `requirements.txt`, `LICENSE` (MIT, holder "Ali", changed to the full name in P8
  from git config). Fixed `analyze.py`, which defaulted to a non-existent `results/final`
  folder; it now defaults to `results/main` and rebuilds `summary.md` exactly.
- **Not done at the time:** first commit, remote, push (handled in P8).

### P5 — MCN: closed-form "moment-compiled" networks (2026-11-24) — DONE

- **Why this direction:** the user wanted a model that is *built*, not trained. Ideas
  discussed first and dropped (see [Dropped ideas](#ideas-considered-and-dropped)): a
  hypernetwork that writes another model's weights, and diffusion-style denoising of random
  weights into a working model.
- **Plan:** derive hidden neurons in closed form from residual Stein moments (cascade-correlation
  without gradients), ridge-regression readout, add neurons in rounds. Then look for a setting
  where it beats backprop.
- **Steps and outcomes:**
  1. v1 (global moments): beats random directions at small width (76.8% vs 32.6% at H=10),
     plateaus ~96–97% at large H.
  2. v2 (local, per-label-region moments): +1.1 pts at H=256 only (93.9%). No accuracy win.
  3. Compute: no win; backprop is more accurate at equal compute.
  4. Federated test: since every step uses only sums, the model is split-invariant. On the
     pathological 100-client split, MCN-fed (16 rounds) 94.07% vs FedAvg best-of-14 92.86%
     at 16 rounds. FedAvg overtakes by round 24. FedAvg wins on IID.
  5. Fixed sign-flip bug: eigenvector signs are now pinned so rounding can't flip neurons
     between centralised and federated builds.
  6. Quick novelty check found Analytic Federated Learning (arXiv 2405.16240) and follow-ups.
- **Open:** see [Next steps](#next-steps-prioritised).

### P4 — Decide whether to change approach after PCTK (2026-11-23) — DECIDED: pivot

- **Question asked:** "what to do? change the approach?"
- **Reasoning recorded at the time** (why PCTK has a low ceiling):
  1. PCTK reads exactly the information needed to compute the exact gradient for this network
     (cached activations, output weights, labels), so "gradient-free" is not a real constraint
     here.
  2. Its lead over TKSeq comes from GPU parallelism, not efficiency: it uses ~3× *more*
     compute (FE) than TKSeq at equal accuracy.
  3. It keeps only the sign of each measured loss change and throws away the magnitude.
  4. It is cheap only because there is one hidden layer and a linear readout.
  5. Neuron/weight perturbation goes back to the early 1990s; evolution strategies and
     forward-gradient methods are close relatives. Novelty is thin.
- **Two options proposed, neither run:**
  - **A.** Move to networks where backprop has no true gradient (step activations, heavy
    quantisation). PCTK works unchanged; the baseline becomes backprop with the
    straight-through estimator.
  - **B.** Use the size of each loss change, not only its sign (two-sided trials already
    exist as the `anti` option), moving weights in proportion. Competitors then become
    evolution strategies and forward-gradient methods.
- **Put on hold:** GPU-efficient TKSeq, the ablations in `final.py`, a literature check.
- **What actually happened:** the user started a new direction (P5) instead.

### P3 — Final PCTK runs (2026-11-23) — DONE

- 4 methods × 5 seeds (0–4), 30 s each, run one at a time. Results in `results/main/`,
  tables in `results/main/summary.md`, figures in `figures/`.
- BP 98.28 ± 0.05, PCTK 97.41 ± 0.13, TKSeq 95.84 ± 0.24, TK 91.99 ± 0.21. All pairwise
  p < 1e-4.

### P2 — Fix the protocol and retune (2026-11-23) — DONE

- **Why:** a review of the first (120 s) tuning found: PCTK overfit (100% train, validation loss
  rising 0.15 → 0.42) because it made ~4,600 passes over the data; small batches made weights
  blow up (keep rate ~48%); GPU warm-up (~2 s) was counted as training time; there was no
  backprop baseline yet.
- **Changes:**
  - `methods.py`: `wd` (weight penalty in the keep/reject objective; SGD weight decay for BP)
    and `anti` (two-sided ±d trials, ~10% extra cost). Both off by default.
  - `run.py`: warm-up runs excluded from the timer.
  - `tune.py`: budget 120 s → 30 s; 32 configs per method; identical grids for TKSeq and PCTK
    (including sigma 0.05/0.1 and full batch 50,000); selection on best validation accuracy.
  - `analyze.py`: headline is test accuracy at the best-validation checkpoint.
- **Grid widening (stage 2):** TKSeq's and TK's best settings were at grid edges, so grids
  were extended. Nothing changed meaningfully (TK +0.07 pts). TK's best batch (8192) is still
  the largest allowed, left as is because all its settings land at 89–92%.
- **Findings:** the weight penalty did not help any trial-and-keep method; the overfitting was
  fixed by the shorter budget and sigma 0.1. Chosen settings are in `results/tune/<method>/best.json`.

### P1 — Backprop baseline (2026-11-23) — DONE

- Ran BP before retuning. It beat everything on every measure (98.3% val; ~130× less compute
  than PCTK to 95%). From here the claim was narrowed to "fastest gradient-free method tested".

### P0 — First PCTK study (2026-10-21 to 2026-11-23) — SUPERSEDED

- Built TK, TKSeq and PCTK; tuned with a 120 s budget, 16 configs per method. Superseded by P2.
  Those runs are in `results/tune_old_120s/` (gitignored, kept locally only).

---

## Ideas considered and dropped

| Idea | Why dropped / status |
|---|---|
| Hypernetwork that writes the weights of a new model of chosen size ("weight space programming from the start") | The user clarified they wanted no training at all; a hypernetwork still has to be trained. Led to MCN. |
| Diffusion-style: start from random weights and denoise them into a working model | Same reason; would need a trained denoiser over weight space. Not built. |
| PCTK direction A (non-differentiable networks vs straight-through backprop) | Proposed, never run. Still the most promising use of PCTK. |
| PCTK direction B (magnitude-weighted updates) | Proposed, never run. |
| GPU-efficient TKSeq | On hold. Needed before claiming PCTK is faster than TKSeq for any reason other than implementation. |
| Ablations (`ablate_anti`, `ablate_merge`, `ablate_nowd`, `ablate_smallB` in `final.py`) | Commands exist, **never run**. No results folder for them. |
| Full literature search for PCTK and MCN | Only quick searches done. Needed before any novelty claim. |

---

## Known caveats

Anyone continuing should know these before quoting results:

1. **At equal compute, TKSeq beats PCTK.** From `results/main/summary.md`: FE to 95% is
   6.4e6 for TKSeq vs 2.0e7 for PCTK. PCTK is ahead only in wall-clock, and TKSeq's
   wall-clock is limited by a Python per-neuron loop. (Now also stated in `README.md`.)
2. **PCTK's "gradient-free" is weak here:** it uses everything needed to compute the exact
   gradient, and its cost advantage relies on one hidden layer.
3. **MCN client compute is estimated from operation counts, not measured.**
4. **MCN width table** (`mcn/README.md`, Result 1) came from `mcn/scale.py`, which only prints;
   its raw output is not saved in the repo.
5. **MCN-fed uses default hyperparameters** (`hp = {}` in `mcn/out/fed_mcn_H256.json`), i.e. the
   defaults in `mcn/mcn.py` / `mcn/fed.py`.
6. Wall-clock numbers are from one laptop GPU (RTX 5060 Laptop). FE is the portable measure.

---

## Next steps (prioritised)

1. **Push to GitHub** (P8) if not yet done: `git push -u origin main`.
2. **Literature check for MCN**, especially DeepAFL and SAFLe (arXiv 2512.03336), before any
   novelty claim.
3. **Raise MCN's accuracy ceiling** (~94% at H=256): add a diversity term to direction choice;
   understand why random directions win at large H.
4. **Halve MCN upload** by sending only the symmetric half of each k×k moment matrix.
5. If PCTK is revisited: run direction A (step/quantised networks vs straight-through
   backprop), with B inside it; write a GPU-batched TKSeq first so the comparison is fair.
6. Save raw output from `mcn/scale.py` to `mcn/out/` so the width table is reproducible from files.

---

## Handover notes: files and commands README.md doesn't cover

**Running MCN scripts:** they write to a relative `out/` folder, so run them from inside `mcn/`
(`cd mcn; python fed.py --part mcn`). Running them from the repo root writes to `./out/`
instead of `mcn/out/`. `README.md` now shows the correct commands.

**The 14 FedAvg configurations** were three runs (pathological split for all; the first run also
did IID):

```bash
cd mcn
python fed.py --part fedavg > out/fedavg_log.txt 2>&1          # E∈{1,5}, lr∈{0.05,0.1,0.2}, patho+iid
python fed.py --part fedavg --splits patho --tag _ext  --hp '{"E":[5,10],"lr":[0.4,0.8],"B":[50]}'
python fed.py --part fedavg --splits patho --tag _ext2 --hp '{"E":[10,20],"lr":[0.1,0.2],"B":[50]}'
```

**Files not explained elsewhere:**

| Path | What it is |
|---|---|
| `run.py` | One training run → JSON learning curve. Called by `tune.py` and `final.py`. |
| `results/tune/<method>/best.json` | Chosen hyperparameters; `final.py` reads these. |
| `results/tune_old_120s/` | Superseded 120 s tuning (P0). Gitignored. |
| `mcn/out/fed_mcn_H256.json` | MCN-fed results for central / IID / pathological splits, incl. weight differences. |
| `mcn/out/fed_fedavg_H256*.json`, `fedavg_log.txt` | FedAvg learning curves (see commands above). |
| `mcn/out/sweep_{stein,random}_H256.json` | Validation-only MCN hyperparameter sweeps (`sweep.py`). |
| `mcn/out/local_H256.json` | v1 vs v2 (global vs local moments) comparison (`try_local.py`). |
| `data/mnist_split.pt` | Cached 50k/10k/10k split made by `common.load_mnist()`. Gitignored. |
| `scratch/` | Logs, smoke tests and early untuned runs (`tune_v2*.log`, `final_main.log`, `bp/`, `par.json`, `seq.json`). Gitignored. `scratch/fake/` holds copies of early scratch runs (the same run copied as several "seeds") used only to smoke-test `analyze.py`. Not real results. |
