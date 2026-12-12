"""Flat NCN growth on independent local patch similarities."""
import torch
import torch.nn.functional as F

from . import core


def similarities(images, templates):
    from patches.crossed_patches import extract
    _, separate = extract(images, templates, independent=True)
    return separate.flatten(1).double()


def chart(values, center):
    unit = F.normalize(values - center, dim=1)
    return torch.cat((torch.ones_like(unit[:, :1]), unit), 1)


@torch.inference_mode()
def fit_features(values, templates, labels, seed, *, shuffled=False, max_births=None):
    generator = torch.Generator(device=values.device).manual_seed(seed)

    def noise(rows, cols):
        return torch.randn(rows, cols, generator=generator, device=values.device,
                           dtype=values.dtype) / rows**.5

    variant = "flat_shuffled_prototype" if shuffled else "flat_graph_prototype"
    center = values.mean(0)
    graph = dict(version=1, variant=variant, nodes=[], templates=templates, center=center)
    # The shared pruning routine indexes learned features after the 32 sketch columns.
    base = values.new_zeros(len(values), core.SKETCH + 1)
    base[:, 0] = 1.
    y = F.one_hot(labels.long(), 10).to(values.dtype)
    graph, trace = core.construct(graph, base, y, noise, seed, pixels_base=chart(values, center),
                                  max_births=max_births)
    graph.update(variant="patch_prototype", shuffled=shuffled)
    graph["weights"] = torch.cat((graph["weights"][:1], graph["weights"][core.SKETCH+1:]))
    return graph, trace


@torch.inference_mode()
def fit_patches(images, labels, seed, *, max_births=None):
    """Fit on [N,28,28] floating point images. Use ncn.scores for prediction."""
    from patches.crossed_patches import sample_templates
    templates = sample_templates(images, labels, seed)
    return fit_features(similarities(images, templates), templates, labels, seed, max_births=max_births)


def predict_features(model, values):
    x = chart(values, model["center"])
    nodes = model["nodes"]
    if not nodes:
        return x[:, :1] @ model["weights"]
    a = torch.cat([node["a"] for node in nodes], 1)
    d = torch.cat([node["d"] for node in nodes], 1)
    scale = torch.stack([node["scale"] for node in nodes])
    h = core.crossing(x @ a, x @ d) / scale
    return torch.cat((x[:, :1], h), 1) @ model["weights"]
