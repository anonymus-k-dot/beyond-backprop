"""Grow shared NCN crossing filters by inverting a regional maximum."""
import torch
import torch.nn.functional as F

import ncn


MODES = ("pooled", "broadcast", "shuffled", "noise")
GROUP_MODES = ("confusion", "permuted_rivals")
VISUAL_MODES = ("visual", "visual_permuted")
REGIONS = 4


def windows(images):
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("Spatial NCN expects [N, 28, 28] grayscale images")
    x = F.pad(F.avg_pool2d(images[:, None], 2)[:, 0], (1, 1, 1, 1))
    patches = x.unfold(1, 6, 2).unfold(2, 6, 2)
    # [quadrant, image, position within quadrant, local pixels]
    return patches.reshape(len(x), 2, 3, 2, 3, 36).permute(1, 3, 0, 2, 4, 5).reshape(4, len(x), 9, 36).double()


def local_inputs(patches, model):
    x = (patches - model["patch_mean"]) / model["patch_scale"]
    return torch.cat([torch.ones_like(x[..., :1]), x], dim=-1)


def confusion_groups(labels, scores, permutation=None):
    classes = scores.shape[1]
    rivals = scores.scatter(1, labels[:, None], -torch.inf).argmax(1)
    if permutation is not None:
        # Shuffle rivals within each true class while preserving each group's size.
        src = permutation[labels[permutation].argsort(stable=True)]
        shuffled = torch.empty_like(rivals)
        shuffled[labels.argsort(stable=True)] = rivals[src]
        rivals = shuffled
    return F.one_hot(labels * classes + rivals, classes**2).to(scores.dtype).T


def visual_sites(descriptors, independent, gap, target, membership, diagnostics=None):
    # [quadrant, image, site, pixel]. Peer sums use the initial choices only.
    idx = independent.squeeze(-2).unsqueeze(-1).expand(-1, -1, -1, descriptors.size(-1))
    selected = descriptors.gather(2, idx)
    votes = selected * (target > 0).unsqueeze(-1)
    by_image = votes.transpose(0, 1).flatten(1)
    totals = (membership @ by_image)[membership.argmax(0)]
    peers = totals.reshape_as(votes.transpose(0, 1)).transpose(0, 1) - votes
    directions = F.normalize(peers, dim=-1)
    similarity = descriptors @ directions.transpose(-2, -1)
    nonblank = descriptors.square().sum(-1, keepdim=True) > 0.5
    eligible = (target > 0) & (peers.norm(dim=-1) > 1e-10) & nonblank.any(2)
    similarity = similarity.masked_fill(~nonblank, -torch.inf)
    best = similarity == similarity.amax(2, keepdim=True)
    site = gap.masked_fill(~best, torch.inf).argmin(2, keepdim=True)
    site = torch.where(eligible.unsqueeze(2), site, independent)
    if diagnostics is not None:
        count = int(eligible.sum())
        diagnostics["eligible_requests"] = count
        diagnostics["positive_requests"] = int((target > 0).sum())
        # A blank initial patch has zero dot product with the peer direction.
        dots = descriptors @ directions.transpose(-2, -1)
        for name, choice in (("before", independent), ("after", site)):
            values = dots.gather(2, choice).squeeze(2)
            diagnostics["peer_cosine_sum_" + name] = float(values[eligible].sum())
            # Check whether the newly selected patches actually agree with each other.
            index = choice.squeeze(2).unsqueeze(-1).expand_as(selected)
            patches = descriptors.gather(2, index) * (target > 0).unsqueeze(-1)
            sums = membership @ patches.transpose(0, 1).flatten(1)
            diagnostics["pair_dot_sum_" + name] = float(sums.square().sum() - patches.square().sum())
        counts = membership @ (target > 0).to(target.dtype).transpose(0, 1).flatten(1)
        diagnostics["ordered_positive_pairs"] = int((counts * (counts-1)).sum())
    return site


def pooled_preimage(z, initial, target, membership=None, diagnostics=None, descriptors=None):
    """Euclidean projection per image/proposal; positions lie on the penultimate axis."""
    limit = z.abs() + target.unsqueeze(-2)
    clipped = initial.clamp(-limit, limit)
    gap = (limit - initial.abs()).clamp_min(0)
    site = gap.argmin(dim=-2, keepdim=True)
    if descriptors is not None:
        shared_site = visual_sites(descriptors, site, gap, target, membership, diagnostics)
    elif membership is not None:
        # Per-site cost above the unavoidable cost of clipping all coordinates.
        costs = gap.square() * (target > 0).unsqueeze(-2)
        by_image = costs.transpose(0, 1).reshape(costs.shape[1], -1)
        grouped = (membership @ by_image).reshape(-1, costs.shape[0], costs.shape[2], costs.shape[3])
        shared_site = grouped.argmin(2)[membership.argmax(0)].transpose(0, 1).unsqueeze(-2)
    if membership is not None:
        if diagnostics is not None:
            changed = (shared_site != site).squeeze(-2) & (target > 0)
            diagnostics["changed_site_fraction"] = float(changed.sum() / (target > 0).sum().clamp_min(1))
        site = shared_site
    edge = torch.where(initial >= 0, limit, -limit).gather(-2, site)
    value = torch.where(target.unsqueeze(-2) > 0, edge, clipped.gather(-2, site))
    return clipped.scatter(-2, site, value)


def synthesize(chart, a, initial, target, mode, membership=None, diagnostics=None, descriptors=None):
    # One shared fit per quadrant, with parallel proposal columns.
    flat = chart.flatten(1, 2)
    n = flat.shape[1]
    z = (flat @ a).reshape(*chart.shape[:-1], -1)
    old = (flat @ initial).reshape_as(z)
    if mode == "noise":
        weights = initial
    else:
        goal = (ncn.preimage(z, old, target.unsqueeze(-2)) if mode == "broadcast"
                else pooled_preimage(z, old, target, membership, diagnostics, descriptors))
        gram = flat.mT @ flat / n
        gram.diagonal(dim1=-2, dim2=-1).add_(ncn.INVERSE)
        weights = torch.linalg.solve(gram, flat.mT @ goal.flatten(1, 2) / n + ncn.INVERSE * initial)
    displacements = (flat @ weights).reshape_as(z)
    h = ncn.crossing(z, displacements).amax(-2)
    if diagnostics is not None and mode != "noise":
        diagnostics["pooled_mse"] = float((h-target).square().mean())
        requested = (old-goal).square().sum()
        diagnostics["unrealized_fraction"] = float((displacements-goal).square().sum() / requested.clamp_min(1e-30))
    return weights, h


def activation(chart, node):
    return ncn.crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]


@torch.inference_mode()
def fit(images, labels, seed=0, mode="pooled", diagnose_first=False):
    if mode not in (*MODES, *GROUP_MODES, *VISUAL_MODES):
        raise ValueError(f"Unknown spatial NCN mode {mode}")
    gen = torch.Generator(device=images.device).manual_seed(seed)
    shuffle = torch.Generator(device=images.device).manual_seed(18000 + seed)

    def noise(*shape):
        return torch.randn(*shape, dtype=torch.float64, device=images.device, generator=gen) / shape[-2]**0.5

    projection = noise(196, ncn.SKETCH)
    u = ncn.pixels(images) @ projection
    patches = windows(images)
    descriptors = None
    if mode in VISUAL_MODES:
        descriptors = F.normalize(patches - patches.mean(-1, keepdim=True), dim=-1)
    model = dict(version=1, architecture="spatial_ncn", mode=mode, projection=projection,
                 mean=u.mean(0), scale=u.std(0, unbiased=False).clamp_min(.01),
                 patch_mean=patches.mean((0, 1, 2)), patch_scale=patches.std((0, 1, 2), unbiased=False).clamp_min(.01),
                 nodes=[])
    local = local_inputs(patches, model)
    base = ncn.scaffold(images, model)
    design = base
    y = F.one_hot(labels.long(), 10).double()
    w, residual, inv = ncn.readout(design, y)
    nodes, maps, columns, trace = model["nodes"], {}, {}, []
    per_region = ncn.PROPOSALS // REGIONS
    for step in range(ncn.MAX_BIRTHS):
        parents = ncn.select_parents(columns, residual)[:2]
        chart = torch.cat([local] + [maps[p] for p in parents], -1) if parents else local
        a = noise(REGIONS, chart.shape[-1], per_region)
        initial = noise(*a.shape)
        projected = residual @ noise(y.shape[1], ncn.PROPOSALS)
        target = (projected / ncn.rms(projected)).relu()
        if mode == "shuffled":
            target = target[torch.randperm(len(y), device=y.device, generator=shuffle)]
        membership = None
        if mode in (*GROUP_MODES, *VISUAL_MODES):
            permutation = (torch.randperm(len(y), device=y.device, generator=shuffle)
                           if mode in ("permuted_rivals", "visual_permuted") else None)
            membership = confusion_groups(labels.long(), design @ w, permutation)
        diagnostics = {} if diagnose_first and step == 0 else None
        d, hidden = synthesize(chart, a, initial, target.reshape(len(y), REGIONS, per_region).transpose(0, 1),
                               mode, membership, diagnostics, descriptors)
        h = hidden.transpose(0, 1).reshape(len(y), -1)
        scale = ncn.rms(h)
        gains = ncn.gain(design, h / scale, residual, inv)
        j = int(gains.argmax())
        entry = dict(gain=float(gains[j]), removed=[])
        if diagnostics:
            entry["diagnostics"] = diagnostics
        trace.append(entry)
        if entry["gain"] <= ncn.NODE_COST:
            break
        region, k = divmod(j, per_region)
        node = dict(id=step, region=region, parents=parents, a=a[region, :, k:k+1].clone(),
                    d=d[region, :, k:k+1].clone(), scale=scale[j].clone())
        nodes.append(node)
        maps[step] = activation(chart, node)
        columns[step] = maps[step][region].amax(1)
        design = torch.cat([design, columns[step]], 1)
        w, residual, inv = ncn.readout(design, y)
        while nodes:
            pos, cost = ncn.removable(nodes, w, inv)
            if cost >= ncn.NODE_COST:
                break
            removed = nodes.pop(pos)["id"]
            del maps[removed], columns[removed]
            entry["removed"].append(removed)
            design = ncn.chart_for(base, columns, list(columns))
            w, residual, inv = ncn.readout(design, y)
        entry["objective"] = float(residual.square().sum()/len(y) + ncn.READOUT*w[1:].square().sum()
                                   + ncn.NODE_COST*len(nodes))
    model["weights"] = w
    return model, trace


@torch.inference_mode()
def scores(model, images):
    if model.get("architecture") != "spatial_ncn" or model.get("version") != 1:
        raise ValueError("Expected a spatial NCN v1 checkpoint")
    base = ncn.scaffold(images, model)
    local = local_inputs(windows(images), model)
    maps, columns = {}, []
    for node in model["nodes"]:
        parents = node["parents"]
        chart = torch.cat([local] + [maps[p] for p in parents], -1) if parents else local
        response = activation(chart, node)
        maps[node["id"]] = response
        columns.append(response[node["region"]].amax(1))
    return torch.cat([base] + columns, 1) @ model["weights"]
