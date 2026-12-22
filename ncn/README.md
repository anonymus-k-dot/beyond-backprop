# Neural Crystallization Network

NCN builds a new image feature from the examples the classifier currently gets wrong. It evaluates twelve proposals, keeps the most useful one if it pays for its cost and refits the classifier. It uses no backpropagation.

Read the [learning rule](theory/rule.md), [implementation](src/core.py) and [evidence](research_log.md).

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

`fit` and `fit_budgeted` now use the same rule. The old variant selector has been removed. Set `max_births` to cap growth or `sketch_strength` to override the input policy. Scores are raw class scores.

## Verify the reference

Run `python -m ncn.experiments.replay --download` from the repository root. The [runner](experiments/replay.py) rebuilds all 32 fits using [fixed indices](experiments/indices.json) and compares class prediction hashes, correct counts and surviving neuron counts with [the reference](results/reference.csv). It saves no models.

The original device was an RTX 5060 Laptop GPU with PyTorch 2.14.0+cu130. CPU and CUDA use different random draws. Use `--device cpu` for a diagnostic run. A GPU mismatch on a different software or hardware configuration needs investigation.
