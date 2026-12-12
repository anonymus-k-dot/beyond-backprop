"""Fit a single ridge classifier on frozen prototypes and normalized pixels."""
import torch
import torch.nn.functional as F

from .core import fit, prototype_design, readout


@torch.inference_mode()
def refit_pixels(graph, images, labels):
    """Use the original training rows. Keep the graph and original head intact."""
    if graph["variant"] not in ("flat_graph_prototype", "flat_shuffled_prototype"):
        raise ValueError("Expected a flat prototype or shuffled control")
    # With mean squared loss and ridge 0.03 this keeps the pixel penalty at
    # 0.6 in summed-loss units. The prototype block keeps the original penalty.
    model = dict(version=2, variant="hybrid_prototype", source=graph["variant"],
                 nodes=graph["nodes"], pixel_mean=graph["pixel_mean"],
                 pixel_strength=(len(labels)/20)**.5)
    design = prototype_design(model, images)
    model["weights"], _, _ = readout(design, F.one_hot(labels.long(), 10).double())
    return model


@torch.inference_mode()
def fit_hybrid(images, labels, seed, *, max_births=None):
    """Grow without random input columns, then fit a joint pixel/prototype head.

    The returned trace describes growth before the final readout refit.
    Passing max_births=0 gives the matching pixel-only ridge control.
    """
    graph, trace = fit(images, labels, seed, "flat_graph_prototype",
                       sketch_strength=0., max_births=max_births)
    model = refit_pixels(graph, images, labels)
    trace["pixel_strength"] = model["pixel_strength"]
    return model, trace
