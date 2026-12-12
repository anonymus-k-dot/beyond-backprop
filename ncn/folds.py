"""Balanced class folds shared by guarded fitting and the admission benchmark."""
import numpy as np
import torch


FOLDS = 4


def fold_ids(labels, seed):
    rng = np.random.default_rng(1600 + seed)
    y = labels.cpu().numpy()
    folds = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        group = rng.permutation(np.flatnonzero(y == c))
        if len(group) % FOLDS or len(group) < FOLDS:
            raise ValueError("Each class must have equal representation in every fold")
        folds[group] = np.arange(len(group)) % FOLDS
    return torch.as_tensor(folds, device=labels.device)
