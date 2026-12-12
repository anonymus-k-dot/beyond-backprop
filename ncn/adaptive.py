"""Training-budget and cross-validation policies for flat prototype graphs."""
import torch
import torch.nn.functional as F

from .core import fit, scores
from .folds import FOLDS, fold_ids


STRENGTHS = (0.0, 0.25, 0.5, 1.0)


def fit_budgeted(images, labels, seed, *, max_births=None):
    """Use the P36 rule at 80 labels and the full-strength reference elsewhere.

    Evaluated only at 80 and 640 balanced labels on MNIST and Fashion-MNIST.
    """
    strength = 0.0 if len(labels) == 80 else 1.0
    model, trace = fit(images, labels, seed, "flat_graph_prototype",
                       sketch_strength=strength, max_births=max_births)
    trace["sketch_strength"] = strength
    return model, trace


@torch.inference_mode()
def fit_adaptive(images, labels, seed, *, max_births=None):
    """Select by four-fold squared error, then grow a new graph on all training rows.

    Each represented class needs a multiple of four examples. The return value
    follows fit(), with the selected strength and validation errors in the trace.
    """
    if not len(labels) or len(images) != len(labels):
        raise ValueError("Expected equally many nonempty images and labels")
    folds = fold_ids(labels, seed)
    errors = {s: [] for s in STRENGTHS}
    for fold in range(FOLDS):
        held = folds == fold
        x, y = images[~held], labels[~held]
        validation = images[held]
        target = F.one_hot(labels[held].long(), 10).double()
        for strength in STRENGTHS:
            candidate, _ = fit(x, y, seed, "flat_graph_prototype",
                               sketch_strength=strength, max_births=max_births)
            loss = (scores(candidate, validation) - target).square().sum(1).mean()
            errors[strength].append(float(loss))
    selected = min(STRENGTHS, key=lambda s: (sum(errors[s]), s))
    model, trace = fit(images, labels, seed, "flat_graph_prototype",
                       sketch_strength=selected, max_births=max_births)
    trace["sketch_strength"] = selected
    trace["fold_errors"] = errors
    return model, trace
