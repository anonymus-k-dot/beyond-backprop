"""Residual-conditioned construction of crossing units. See docs/NCN.md for equations."""
import torch
import torch.nn.functional as F


SKETCH, PROPOSALS, MAX_BIRTHS, MAX_PARENTS = 32, 12, 32, 4
READOUT, INVERSE, NODE_COST = 0.03, 0.03, 0.0005
VARIANTS = ("ncn", "random", "shuffled", "flat", "no_prune", "zero_boundary", "inverse_relu", "elm", "ridge", "fixed_width")
GUARDED_VARIANTS = ("guarded", "prototype", "guarded_prototype",
                    "shuffled_prototype", "guarded_shuffled_prototype")
GRAPH_PROTOTYPES = ("recursive_prototype", "flat_graph_prototype",
                    "random_parent_prototype", "recursive_shuffled_prototype")
# Keep the P32 method inventory unchanged when replaying that benchmark.
FLAT_CONTROLS = ("flat_shuffled_prototype", "flat_random_direction")


def pixels(images):
    return F.avg_pool2d(images[:, None], 2).flatten(1).double()


def rms(x):
    return x.square().mean(0).sqrt().clamp_min(1e-8)


def crossing(z, d):
    return (d.abs() - z.abs()).clamp_min(0)


def preimage(z, noise, t):
    sign = torch.where(noise >= 0, 1., -1.)
    return torch.where(t > 0, sign * (z.abs() + t), noise.clamp(-z.abs(), z.abs()))


def solve_birth(chart, z, initial, target, inverse_relu=False):
    n = len(chart)
    old = chart @ initial
    goal = torch.where(target > 0, target, old.clamp_max(0)) if inverse_relu else preimage(z, old, target)
    gram = chart.T @ chart / n
    gram.diagonal().add_(INVERSE)
    return torch.linalg.solve(gram, chart.T @ goal / n + INVERSE * initial)


def readout(design, y):
    n = len(y)
    gram = design.T @ design / n
    gram.diagonal()[1:].add_(READOUT)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    weights = inv @ (design.T @ y / n)
    return weights, y - design @ weights, inv


def gain(design, h, residual, inv):
    cross = design.T @ h / len(h)
    schur = h.square().mean(0) + READOUT - (cross * (inv @ cross)).sum(0)
    return (h.T @ residual / len(h)).square().sum(1) / schur


def scaffold(images, model):
    u = pixels(images) @ model["projection"]
    features = (u - model["mean"]) / model["scale"]
    strength = model.get("sketch_strength", 1.0)
    if strength != 1.0:
        features = features * strength
    return torch.cat([torch.ones_like(u[:, :1]), features], 1)


def chart_for(base, activations, parents):
    return torch.cat([base] + [activations[p] for p in parents], 1) if parents else base


def joint_chart(pixel_chart, responses, mean):
    """Give the selected parent block at most the norm of a unit pixel vector."""
    parents = (responses - mean).tanh() / responses.shape[1]**.5
    joint = F.normalize(torch.cat((pixel_chart[:, 1:], parents), dim=1), dim=1)
    return torch.cat((pixel_chart[:, :1], joint), dim=1)


def prototype_batch(chart, residual, noise, permutation=None):
    """Ten class directions and two random contrasts request shared prototypes."""
    classes = residual.shape[1]
    random = noise(classes, PROPOSALS - classes)
    requests = torch.cat((residual, residual @ random), 1).relu()
    if permutation is not None:
        requests = requests[permutation]
    direction = F.normalize(chart[:, 1:].T @ requests, dim=0)
    return cosine_batch(chart, direction)


def cosine_batch(chart, direction):
    # For unit vectors x and u, a gate 1 - x.u with displacement 1
    # makes the crossing emit the positive part of cosine similarity.
    bias = chart.new_ones(1, direction.shape[1])
    a = torch.cat((bias, -direction))
    d = torch.cat((bias, torch.zeros_like(direction)))
    raw = crossing(chart @ a, chart @ d)
    scale = rms(raw)
    return a, d, raw / scale, scale


def graph_proposals(pixels_base, cache, residual, noise, variant, seed, step):
    parents = []
    permutation = None
    if variant == "random_parent_prototype":
        rng = torch.Generator().manual_seed(320000 + 32 * seed + step)
        ids = list(cache)
        parents = [ids[i] for i in torch.randperm(len(ids), generator=rng)[:MAX_PARENTS].tolist()]
    elif variant == "flat_random_direction":
        direction = F.normalize(noise(pixels_base.shape[1] - 1, PROPOSALS), dim=0)
        return dict(parents=[]), cosine_batch(pixels_base, direction)
    elif variant not in ("flat_graph_prototype", "flat_shuffled_prototype"):
        parents = select_parents(cache, residual)
    if variant in ("recursive_shuffled_prototype", "flat_shuffled_prototype"):
        rng = torch.Generator(device=residual.device).manual_seed(310000 + 32 * seed + step)
        permutation = torch.randperm(len(residual), generator=rng, device=residual.device)
    chart = pixels_base
    metadata = dict(parents=parents)
    if parents:
        responses = torch.cat([cache[p] for p in parents], dim=1)
        metadata["parent_mean"] = responses.mean(0)
        chart = joint_chart(pixels_base, responses, metadata["parent_mean"])
    return metadata, prototype_batch(chart, residual, noise, permutation)


def select_parents(activations, residual):
    if not activations:
        return []
    ids = list(activations)
    v = torch.cat([activations[i] for i in ids], 1)
    centered = v - v.mean(0)
    error = residual.square().sum(1)
    scores = (centered.T @ (error - error.mean())).abs() / rms(centered)
    return [ids[i] for i in scores.topk(min(MAX_PARENTS, len(ids))).indices.tolist()]


def removable(nodes, weights, inv):
    """Index and exact objective increase for the cheapest leaf."""
    protected = {p for node in nodes for p in node["parents"]}
    leaves = [j for j, node in enumerate(nodes) if node["id"] not in protected]
    cols = torch.tensor(leaves, device=weights.device) + SKETCH + 1
    cost = weights[cols].square().sum(1) / inv.diagonal()[cols]
    idx = int(cost.argmin())
    return leaves[idx], float(cost[idx])


def propose(chart, residual, noise, variant, seed, step):
    """Draw and synthesize a batch using only the supplied construction examples."""
    a = noise(chart.shape[1], PROPOSALS)
    if variant == "zero_boundary":
        a.zero_()
    initial = noise(chart.shape[1], PROPOSALS)
    projected = residual @ noise(residual.shape[1], PROPOSALS)
    t = (projected / rms(projected)).relu()
    if variant == "shuffled":
        gen = torch.Generator(device=chart.device).manual_seed(100000 + seed * MAX_BIRTHS + step)
        t = t[torch.randperm(len(chart), device=chart.device, generator=gen)]
    z = chart @ a
    if variant == "fixed_width":
        d = torch.zeros_like(initial)
        d[:1] = solve_birth(chart[:, :1], z, rms(chart @ initial)[None], t)
    elif variant == "random":
        d = initial
    else:
        d = solve_birth(chart, z, initial, t, variant == "inverse_relu")
    h = (chart @ d).relu() if variant == "inverse_relu" else crossing(z, chart @ d)
    scale = rms(h)
    return a, d, h / scale, scale


@torch.inference_mode()
def fit(images, labels, seed, variant="ncn", *, max_births=None, sketch_strength=1.0):
    """Fit an image graph. Flat prototypes can attenuate standardized random features."""
    if variant not in VARIANTS + GUARDED_VARIANTS + GRAPH_PROTOTYPES + FLAT_CONTROLS:
        raise ValueError(f"Unknown NCN variant {variant}")
    if not isinstance(sketch_strength, (int, float)) or not 0 <= sketch_strength <= 1:
        raise ValueError("sketch_strength must be between 0 and 1")
    if sketch_strength != 1 and variant not in ("flat_graph_prototype", *FLAT_CONTROLS):
        raise ValueError("Only flat graph prototypes support changing sketch_strength")
    if max_births is None:
        max_births = MAX_BIRTHS
    if not isinstance(max_births, int) or max_births < 0:
        raise ValueError("max_births must be a nonnegative integer")
    dev = images.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    def noise(rows, cols):
        return torch.randn(rows, cols, device=dev, dtype=torch.float64, generator=gen) / rows**0.5
    proj = noise(196, SKETCH)
    u = pixels(images) @ proj
    model = dict(version=1, variant=variant, projection=proj, mean=u.mean(0),
                 scale=u.std(0, unbiased=False).clamp_min(.01), nodes=[])
    if sketch_strength != 1:
        model["sketch_strength"] = float(sketch_strength)
    base = scaffold(images, model)
    y = F.one_hot(labels.long(), 10).double()
    if variant in GUARDED_VARIANTS:
        from ncn.guarded import construct_guarded
        return construct_guarded(model, base, images, y, gen, seed, max_births)
    pixel_inputs = None
    if variant in GRAPH_PROTOTYPES + FLAT_CONTROLS:
        model["pixel_mean"] = pixels(images).mean(0)
        pixel_inputs = prototype_chart(images, model["pixel_mean"])
    return construct(model, base, y, noise, seed, pixels_base=pixel_inputs, max_births=max_births)


def construct(model, base, y, noise, seed, node_cost=NODE_COST, *, pixels_base=None, max_births=None):
    """Grow and refit the NCN graph on an intercept and SKETCH input columns."""
    variant = model["variant"]
    if max_births is None:
        max_births = MAX_BIRTHS
    nodes, cache, trace = model["nodes"], {}, []
    design = base
    w, residual, inv = readout(design, y)
    if variant == "elm":
        model["elm_weights"] = noise(base.shape[1], max_births)
        hidden = (base @ model["elm_weights"]).relu()
        model["elm_scale"] = rms(hidden)
        design = torch.cat([base, hidden / model["elm_scale"]], 1)
        w, residual, inv = readout(design, y)
    elif variant != "ridge":
        for step in range(max_births):
            if pixels_base is not None:
                metadata, batch = graph_proposals(pixels_base, cache, residual, noise, variant, seed, step)
            else:
                parents = [] if variant == "flat" else select_parents(cache, residual)
                metadata = dict(parents=parents)
                chart = chart_for(base, cache, parents)
                batch = propose(chart, residual, noise, variant, seed, step)
            a, d, h, scale = batch
            gains = gain(design, h, residual, inv)
            j = int(gains.argmax())
            improvement = float(gains[j])
            entry = dict(proposals=PROPOSALS, gain=improvement, accepted=False, removed=[])
            trace.append(entry)
            if improvement <= node_cost:
                break
            nodes.append(dict(id=step, **metadata, a=a[:, j:j+1].clone(),
                              d=d[:, j:j+1].clone(), scale=scale[j].clone()))
            cache[step] = h[:, j:j+1].clone()
            design = torch.cat([design, cache[step]], 1)
            w, residual, inv = readout(design, y)
            entry["accepted"] = True
            while nodes and variant != "no_prune":
                pos, cost = removable(nodes, w, inv)
                if cost >= node_cost:
                    break
                removed = nodes.pop(pos)["id"]
                del cache[removed]
                entry["removed"].append(dict(id=removed, cost=cost))
                design = chart_for(base, cache, list(cache))
                w, residual, inv = readout(design, y)
            entry["objective"] = float(residual.square().sum()/len(y) + READOUT*w[1:].square().sum()
                                       + node_cost*len(nodes))
    model["weights"] = w
    depths = {}
    for node in nodes:
        depths[node["id"]] = 1 + max((depths[p] for p in node["parents"]), default=0)
    return model, dict(trace=trace, live=max_births if variant=="elm" else len(nodes),
                       depth=max(depths.values(), default=int(variant=="elm" and max_births > 0)),
                       parent_edges=sum(len(n["parents"]) for n in nodes))


def prototype_design(model, images):
    pixel_chart = prototype_chart(images, model["pixel_mean"])
    cache = {}
    for node in model["nodes"]:
        chart = pixel_chart
        if node["parents"]:
            responses = torch.cat([cache[p] for p in node["parents"]], dim=1)
            chart = joint_chart(pixel_chart, responses, node["parent_mean"])
        cache[node["id"]] = crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]
    if "pixel_strength" in model:
        pixels_block = pixel_chart[:, 1:] * model["pixel_strength"]
        return torch.cat([pixel_chart[:, :1], *cache.values(), pixels_block], 1)
    return chart_for(scaffold(images, model), cache, list(cache))


@torch.inference_mode()
def scores(model, images):
    if model.get("variant") == "patch_prototype":
        from .local import predict_features, similarities
        return predict_features(model, similarities(images, model["templates"]))
    if "pixel_mean" in model:
        return prototype_design(model, images) @ model["weights"]
    return scores_from_base(model, scaffold(images, model))


def prototype_chart(images, mean):
    unit = F.normalize(pixels(images) - mean, dim=1)
    return torch.cat((torch.ones_like(unit[:, :1]), unit), dim=1)


def scores_from_base(model, base):
    if model["variant"] == "elm":
        h = (base @ model["elm_weights"]).relu() / model["elm_scale"]
        return torch.cat([base, h], 1) @ model["weights"]
    cache = {}
    for node in model["nodes"]:
        chart = chart_for(base, cache, node["parents"])
        d = chart @ node["d"]
        activation = d.relu() if model["variant"] == "inverse_relu" else crossing(chart @ node["a"], d)
        cache[node["id"]] = activation / node["scale"]
    return chart_for(base, cache, list(cache)) @ model["weights"]
