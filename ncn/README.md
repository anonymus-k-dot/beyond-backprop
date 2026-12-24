# Neural Crystallization Network

NCN builds a new image feature from the examples the classifier currently gets wrong. It evaluates twelve proposals, keeps the most useful one if it pays for its cost and refits the classifier. It uses no backpropagation.

Read the [learning rule](theory/rule.md), [implementation](src/core.py) and [evidence](research_log.md).

## Does gradual rotation help as the network grows?

[`fit_gradual`](src/gradual.py) uses raw class prototypes. It gradually increases the rotation sine to 0.90 by round 21. Current errors select the winners. On [three independent datasets](results/gradual/README.md) the gain over immediate rotation at 80 labels shrank from 1.01 points at 32 rounds to 0.10 at 128. At 640 labels the immediate schedule had a slightly higher mean throughout. The late gain did not replicate.

## Building stronger early neurons

[`fit_prototypes`](src/prototypes.py) discounts image directions that vary widely within each class, then increases the rotation of each prototype gradually. All candidates depend only on the training images, labels, seed and round. Current errors choose the winner.

The [comparison](results/prototypes/README.md) found a 0.65-point gain over the fixed label bank at 32 rounds with 640 labels. The gain came from the two digit tasks. CIFAR-10 lost ground. The method trailed the fixed bank by 0.44 points at 128 rounds, so it remains a short-run experiment. See the [rule and equations](theory/prototypes.md).

## Can NCN use prediction errors only to rank neurons?

The [ranking study](results/ranking/README.md) found that a fixed list of proposals came within 0.12 percentage points of both current and frozen construction on three new tasks at 640 labels and 128 allowed rounds. Current-error proposals helped more in short runs. Changing only the selector on a fixed label-based list showed that current ranking beat initial-error ranking by 2.73 points at exactly 128 features.

Three [experimental options](src/ranking.py) remove prediction errors from construction. `fit_labels` still uses overlap with earlier winners. Both `fit_bank` variants can generate every candidate before the first prediction. All use labels to fit the classifier and current errors to choose neurons.

## Which errors should build neurons?

[The feedback study](results/feedback/README.md) separates the prototype direction from the random variation around it. Using initial directions increased feature diversity. Switching to them after 32 rounds improved accuracy over continuous updates on a separate QMNIST and KMNIST test. Freezing both inputs from the start scored higher there. No variant reliably won across studies, so the default stays unchanged.

| Experimental function | Prototype direction | Probe weights |
|---|---|---|
| `fit_rotated` | Current errors | Current errors |
| [`fit_anchored`](src/anchored.py) | Initial errors | Current errors |
| `fit_anchored(..., freeze_probes=True)` | Initial errors | Initial errors |
| [`fit_delayed`](src/delayed.py) | Current for 32 rounds, then initial | Current errors |

All four use current errors to rank proposals. Initial means before adding any neurons. Set `max_births=128` for the comparison below. Only `fit_delayed` defaults to 128 so the switch can take effect.

## Experimental learner · Error-weighted rotation

[`fit_rotated`](src/rotation.py) rotates familiar prototype directions toward variation among the training examples contributing to each error request. It keeps the existing ridge scorer, pruning rule and prediction API. [Construction rule](theory/rotation.md) · [Comparison and reproduction](results/construction/README.md)

On new blocks the experimental method improved accuracy at 32 and 128 allowed rounds. It took more training time and kept more features. Updating the errors used to rank candidates helped. Updating the errors used to construct candidates did not beat freezing them at 128 rounds.

## Phase 1 · Learning from errors

The [report and reproduction guide](results/phase1/README.md) compares NCN with frozen errors, shuffled errors, random directions and direct ridge across three datasets. At 32 rounds the mean held-out accuracy was 72.99%. The [protocol](experiments/phase1/protocol.md) required four comparisons to pass. Two passed. The reference rule remains unchanged.

The [follow-up study](results/redundancy/README.md) reproduces the reversal at 128 features, measures how often NCN repeats earlier responses and tests five changes after feature 32. See the [intervention protocol](experiments/redundancy/protocol.md) and [measurements](results/redundancy/tables.md).

## Fit a model

The example uses 80 balanced training examples and reserves a separate batch for prediction. Images must be floating point tensors of shape `[N, 28, 28]` scaled to [0, 1]. Use integer labels 0 through 9.

```python
import torch
import ncn
from shared.datasets import images

data = images("mnist", download=True)
ids = torch.cat([torch.where(data.targets[:5000] == i)[0][:8] for i in range(10)])
model, trace = ncn.fit(data.data[ids].float() / 255, data.targets[ids], seed=3)
predictions = ncn.scores(model, data.data[5000:5064].float() / 255).argmax(1)
print(trace["live"], predictions.tolist())
```

To compare the learners at the study's primary cap, reuse the same images, labels and seed from above.

```python
for fit in (ncn.fit, ncn.fit_rotated, ncn.fit_anchored, ncn.fit_delayed):
    model, trace = fit(data.data[ids].float() / 255, data.targets[ids], seed=3, max_births=128)
    scores = ncn.scores(model, data.data[5000:5064].float() / 255)
    print(fit.__name__, trace["live"], scores.argmax(1).tolist())

frozen, _ = ncn.fit_anchored(data.data[ids].float() / 255, data.targets[ids],
                             seed=3, max_births=128, freeze_probes=True)
print("frozen", ncn.scores(frozen, data.data[5000:5064].float() / 255).argmax(1).tolist())
```

To test construction without prediction errors, use 640 examples. At 80 labels the initial model contains only the class prior, making `fit_labels` equivalent to frozen construction.

```python
ids640 = torch.cat([torch.where(data.targets[:5000] == i)[0][:64] for i in range(10)])
x, y = data.data[ids640].float() / 255, data.targets[ids640]
for name, fit, options in [
    ("current", ncn.fit_rotated, {}),
    ("frozen", ncn.fit_anchored, {"freeze_probes": True}),
    ("labels", ncn.fit_labels, {}),
    ("bank", ncn.fit_bank, {}),
    ("images", ncn.fit_bank, {"use_labels": False}),
]:
    model, trace = fit(x, y, seed=3, max_births=128, **options)
    pred = ncn.scores(model, data.data[5000:5064].float() / 255).argmax(1)
    print(name, trace["live"], (pred == data.targets[5000:5064]).sum().item(), "of 64")
```

Use the same data and a 32-round cap to compare the new early proposals with the previous fixed label bank.

```python
for fit in (ncn.fit_bank, ncn.fit_prototypes):
    model, trace = fit(x, y, seed=3, max_births=32)
    pred = ncn.scores(model, data.data[5000:5064].float() / 255).argmax(1)
    print(fit.__name__, trace["live"], (pred == data.targets[5000:5064]).sum().item(), "of 64")
```

To isolate gradual rotation, compare it with immediate rotation on the same 80 training rows. The cap limits the number of accepted additions. The learner may stop earlier or prune neurons.

```python
for fit in (ncn.fit_bank, ncn.fit_gradual):
    model, trace = fit(data.data[ids].float() / 255, data.targets[ids], seed=3, max_births=128)
    pred = ncn.scores(model, data.data[5000:5064].float() / 255).argmax(1)
    print(fit.__name__, trace["live"], (pred == data.targets[5000:5064]).sum().item(), "of 64")
```

`fit` and `fit_budgeted` now use the same rule. The old variant selector has been removed. Set `max_births` to cap growth or `sketch_strength` to override the input policy. Scores are raw class scores.

## Verify the reference

Run `python -m ncn.experiments.replay --download` from the repository root. The [runner](experiments/replay.py) rebuilds all 32 fits using [fixed indices](experiments/indices.json) and compares class prediction hashes, correct counts and surviving neuron counts with [the reference](results/reference.csv). It saves no models.

The original device was an RTX 5060 Laptop GPU with PyTorch 2.14.0+cu130. CPU and CUDA use different random draws. Use `--device cpu` for a diagnostic run. A GPU mismatch on a different software or hardware configuration needs investigation.
