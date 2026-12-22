# Neural Crystallization Network

NCN builds a new image feature from the examples the classifier currently gets wrong. It evaluates twelve proposals, keeps the most useful one if it pays for its cost and refits the classifier. It uses no backpropagation.

Read the [learning rule](theory/rule.md), [implementation](src/core.py) and [evidence](research_log.md).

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

To compare the two learners at the study's primary cap, reuse the same images, labels and seed from above.

```python
for fit in (ncn.fit, ncn.fit_rotated):
    model, trace = fit(data.data[ids].float() / 255, data.targets[ids], seed=3, max_births=128)
    scores = ncn.scores(model, data.data[5000:5064].float() / 255)
    print(fit.__name__, trace["live"], scores.argmax(1).tolist())
```

`fit` and `fit_budgeted` now use the same rule. The old variant selector has been removed. Set `max_births` to cap growth or `sketch_strength` to override the input policy. Scores are raw class scores.

## Verify the reference

Run `python -m ncn.experiments.replay --download` from the repository root. The [runner](experiments/replay.py) rebuilds all 32 fits using [fixed indices](experiments/indices.json) and compares class prediction hashes, correct counts and surviving neuron counts with [the reference](results/reference.csv). It saves no models.

The original device was an RTX 5060 Laptop GPU with PyTorch 2.14.0+cu130. CPU and CUDA use different random draws. Use `--device cpu` for a diagnostic run. A GPU mismatch on a different software or hardware configuration needs investigation.
