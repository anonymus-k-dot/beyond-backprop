# Parallel Counterfactual Trial-and-Keep

[Rule](theory/rule.md) · [Implementation](src/method.py) · [Research log](research_log.md)

From the repository root, run a short training job on MNIST with the saved [hyperparameters](experiments/presets.json). This downloads missing MNIST files and writes a local learning curve.

```powershell
python -m pctk.experiments.run --method PCTK --preset --budget 5 --seed 0 --out pctk/results/runs/seed0.json
```

Use `BP`, `TK` or `TKSeq` for the other methods. The budget measures training seconds. Use `--help` to see the remaining options. Omit `--out` for console output only.
