# Shared infrastructure

- [Datasets](datasets/__init__.py) exposes raw MNIST, Fashion-MNIST and KMNIST through `images`. The ignored `datasets/cache/` stores downloaded files. `load_mnist` prepares a seeded 50k/10k split and the official 10k test set for the MLP methods.
- [MLP utilities](baselines/mlp.py) define the network, initialization, minibatches and evaluation. [Comparison methods](baselines/trials.py) provide backpropagation, trial-and-keep and sequential trial-and-keep.
- [Timed evaluation](evaluation/timed.py) records learning curves in seconds and equivalent forward passes. It excludes evaluation from training time.

NCN uses pooled grayscale images. PCTK uses standardized flattened inputs with a bias column. Keep the input preprocessing and split fixed within a comparison.
