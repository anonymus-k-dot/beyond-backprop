# Learning without backpropagation

The current question is whether a model can turn its prediction errors into useful new features. Start with [NCN](ncn/README.md).

**Latest experiment.** [Gradual rotation on independent datasets](ncn/results/gradual/README.md) gave NCN an early lead with 80 labels. The gain over immediate rotation fell from 1.01 percentage points at 32 rounds to 0.10 at 128. The earlier half-point improvement did not replicate. At 640 labels, both schedules benefited from forced growth to 256 neurons. The default stays unchanged.

[Building stronger early neurons](ncn/results/prototypes/README.md) starts with class prototypes adjusted for variation within each class, then increases rotation gradually. Current errors still rank candidates. At 640 labels the new method gained 0.65 percentage points over the previous fixed bank at 32 rounds, then trailed by 0.44 at 128.

[Does NCN need prediction errors to construct neurons?](ncn/results/ranking/README.md) On three new tasks at 640 labels and 128 allowed rounds, ranking a fixed list of label-based proposals reached 69.47% accuracy. Current-error construction reached 69.56% and frozen construction 69.59%. Current-error proposals learned faster early on. Using current errors to rank the same list beat random selection by 1.18 points at equal width.

[Which errors should build neurons?](ncn/results/feedback/README.md) Keeping initial prototype directions reduced repetition. Frozen and current construction tied within uncertainty on four datasets. On a separate two-dataset check, switching to initial directions after 32 rounds beat continuous updates by 0.58 points but lost to freezing from the start by 0.63. All methods kept ranking candidates with current errors.

[Error-weighted rotation](ncn/results/construction/README.md) increased accuracy from 71.87% to 73.58% at the 128-round cap. At equal width, close matches to existing features fell from 33.13% to 3.13%. Try the experimental `ncn.fit_rotated` alongside the original `ncn.fit`.

[Phase 1 results](ncn/results/phase1/README.md) show that pairing errors with the right images helped at 32 rounds. Updating those errors improved accuracy by 0.52 percentage points over freezing them, short of the one-point target.

The [feature redundancy study](ncn/results/redundancy/README.md) found that NCN kept proposing similar features in later rounds. Changing the candidates after 32 features helped more than penalizing repeated ones.

| Method | Status | Where to start |
|---|---|---|
| NCN · Neural Crystallization Network | Active. The reference rule grows flat prototypes from errors. | [Rule](ncn/theory/rule.md) · [Research log](ncn/research_log.md) |
| PCTK · Parallel Counterfactual Trial-and-Keep | Runnable. Each neuron proposes a change and checks its effect in isolation. | [Training](pctk/README.md) |

## Run locally

Use Python 3.11 from the repository root. Install PyTorch with CUDA support for exact GPU replay. The tests use small synthetic inputs and require no downloads.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -v
```

To rebuild the NCN reference from images, run the following command. The download flag fetches missing MNIST and Fashion-MNIST files on first use.

```powershell
python -m ncn.experiments.replay --download
```

## Where things belong

Each method has the same layout.

| Path | Contents |
|---|---|
| `theory/` | Learning rule, assumptions and derivations |
| `src/` | Implementation imported by experiments and tests |
| `experiments/` | Runnable protocols, settings and split definitions |
| `results/` | Compact, reviewed evidence. Write temporary runs under `results/runs/`. |
| `tests/` | Correctness and regression checks |
| `research_log.md` | Question, success criterion, results, limitations and decision for each experiment |
| `paper/` | Manuscript sources when ready |

[Shared code](shared/README.md) supplies datasets, comparison methods and evaluation. [Archive](archive/README.md) holds inactive work. Keep downloaded data, trained weights and scratch files out of Git.
