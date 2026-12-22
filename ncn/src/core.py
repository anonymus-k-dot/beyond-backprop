"""Flat residual-weighted prototypes with an analytically refitted readout."""
import torch
import torch.nn.functional as F

SKETCH, PROPOSALS, MAX_BIRTHS = 32, 12, 32
READOUT, NODE_COST = 0.03, 0.0005


def pixels(images):
    if images.ndim != 3 or images.shape[1:] != (28, 28) or not images.is_floating_point():
        raise ValueError("Expected floating point images shaped [N, 28, 28]")
    return F.avg_pool2d(images[:, None], 2).flatten(1).double()


def readout(design, target):
    """Ridge regression with an unpenalized intercept in column zero."""
    n = len(target)
    gram = design.T @ design / n
    gram.diagonal()[1:].add_(READOUT)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    weights = inv @ (design.T @ target / n)
    return weights, target - design @ weights, inv


def gain(design, candidates, residual, inv):
    """Exact ridge loss reduction for each candidate added individually."""
    cross = design.T @ candidates / len(design)
    schur = candidates.square().mean(0) + READOUT - (cross * (inv @ cross)).sum(0)
    return (candidates.T @ residual / len(design)).square().sum(1) / schur


def inputs(model, x):
    sketch = (x @ model["projection"] - model["mean"]) / model["scale"]
    bias = torch.ones_like(sketch[:, :1])
    base = torch.cat([bias, sketch * model["sketch_strength"]], 1)
    chart = torch.cat([bias, F.normalize(x - model["pixel_mean"], dim=1)], 1)
    return base, chart


def crossing(chart, a, d):
    return ((chart @ d).abs() - (chart @ a).abs()).clamp_min(0)


def propose(chart, residual, noise):
    """Form ten class prototypes and two random contrasts of current errors."""
    classes = residual.shape[1]
    contrasts = noise(classes, PROPOSALS - classes)
    requests = torch.cat((residual, residual @ contrasts), 1).relu()
    direction = F.normalize(chart[:, 1:].T @ requests, dim=0)
    return from_directions(chart, direction)


def from_directions(chart, direction):
    """Apply the same crossing and training RMS scaling to any unit directions."""
    bias = chart.new_ones(1, direction.shape[1])
    a = torch.cat((bias, -direction))
    d = torch.cat((bias, torch.zeros_like(direction)))
    raw = crossing(chart, a, d)
    scale = raw.square().mean(0).sqrt().clamp_min(1e-8)
    return a, d, raw / scale, scale


def fit(images, labels, seed=0, *, max_births=MAX_BIRTHS, sketch_strength=None):
    """Fit NCN. By default, suppress random input features at exactly 80 labels."""
    return _fit(images, labels, seed, max_births=max_births, sketch_strength=sketch_strength)


@torch.inference_mode()
def _fit(images, labels, seed, *, max_births=MAX_BIRTHS, sketch_strength=None,
         proposal=propose, snapshot=None, fixed_width=False):
    """Shared training loop. Experiments may vary proposals and capture fitted prefixes."""
    x = pixels(images)
    if labels.shape != (len(x),) or len(x) == 0 or labels.device != x.device:
        raise ValueError("Expected a nonempty batch and one label per image on the same device")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError("Expected integer labels from 0 to 9")
    if labels.min() < 0 or labels.max() > 9:
        raise ValueError("Expected integer labels from 0 to 9")
    if max_births is None:
        max_births = MAX_BIRTHS
    if not isinstance(max_births, int) or max_births < 0:
        raise ValueError("max_births must be a nonnegative integer")
    if sketch_strength is None:
        sketch_strength = 0.0 if len(labels) == 80 else 1.0
    if not 0 <= sketch_strength <= 1:
        raise ValueError("sketch_strength must be between 0 and 1")

    generator = torch.Generator(device=x.device).manual_seed(seed)

    def noise(rows, cols):
        return torch.randn(rows, cols, device=x.device, dtype=x.dtype, generator=generator) / rows**0.5

    projection = noise(x.shape[1], SKETCH)
    u = x @ projection
    nodes, trace = [], []
    model = dict(projection=projection, mean=u.mean(0), scale=u.std(0, unbiased=False).clamp_min(.01),
                 pixel_mean=x.mean(0), sketch_strength=float(sketch_strength), nodes=nodes)
    base, chart = inputs(model, x)
    target = F.one_hot(labels.long(), 10).double()
    design = base
    weights, residual, inv = readout(design, target)
    if snapshot is not None:
        snapshot(0, model, weights)
    for step in range(max_births):
        a, d, candidates, scale = proposal(chart, residual, noise)
        gains = gain(design, candidates, residual, inv)
        j = int(gains.argmax())
        improvement = float(gains[j])
        entry = dict(proposals=PROPOSALS, gain=improvement, accepted=False, removed=[])
        trace.append(entry)
        if not fixed_width and improvement <= NODE_COST:
            break
        nodes.append(dict(id=step, a=a[:, j:j+1].clone(), d=d[:, j:j+1].clone(), scale=scale[j].clone()))
        design = torch.cat([design, candidates[:, j:j+1]], 1)
        weights, residual, inv = readout(design, target)
        entry["accepted"] = True

        # Only learned columns can be pruned. Refit after each removal.
        while nodes and not fixed_width:
            offset = base.shape[1]
            costs = weights[offset:].square().sum(1) / inv.diagonal()[offset:]
            pos = int(costs.argmin())
            if costs[pos] >= NODE_COST:
                break
            entry["removed"].append(dict(id=nodes.pop(pos)["id"], cost=float(costs[pos])))
            col = offset + pos
            design = torch.cat([design[:, :col], design[:, col+1:]], 1)
            weights, residual, inv = readout(design, target)
        entry["objective"] = float(residual.square().sum() / len(x)
                                   + READOUT * weights[1:].square().sum() + NODE_COST * len(nodes))
        if snapshot is not None:
            snapshot(step + 1, model, weights)
    model["weights"] = weights
    return model, dict(trace=trace, live=len(nodes), sketch_strength=float(sketch_strength))


@torch.inference_mode()
def scores(model, images):
    """Return ten scores per example using only statistics fitted on training images."""
    base, chart = inputs(model, pixels(images))
    hidden = [crossing(chart, node["a"], node["d"]) / node["scale"] for node in model["nodes"]]
    return torch.cat([base, *hidden], 1) @ model["weights"]
