"""Cross-fitted admission and analytical shrinkage for image NCN proposals."""
import torch

import ncn
from ncn import prototype_batch
from ncn_admission import FOLDS, fold_ids


def propose_batch(design, targets, base, cache, build, generator, variant, shuffle_seed=None):
    """Fit all proposal parameters and both sides of the ridge update on build rows."""
    def noise(rows, cols):
        return torch.randn(rows, cols, device=design.device, dtype=design.dtype,
                           generator=generator) / rows**.5

    f = design[build]
    w, residual, inv = ncn.readout(f, targets[build])
    if variant == "guarded":
        parents = ncn.select_parents({i: v[build] for i, v in cache.items()}, residual)
        chart = ncn.chart_for(base, cache, parents)
        a, d, h, scale = ncn.propose(chart[build], residual, noise, "ncn", 0, 0)
    else:
        parents, chart = [], base
        perm = None
        if shuffle_seed is not None:
            separate = torch.Generator(device=f.device).manual_seed(shuffle_seed)
            perm = torch.randperm(len(f), generator=separate, device=f.device)
        a, d, h, scale = prototype_batch(chart[build], residual, noise, perm)

    # Block ridge identity: the added prediction at a new row is the
    # residualized feature times its fitted output row, for each proposal.
    cross = f.T @ h / len(f)
    projection = inv @ cross
    schur = h.square().mean(0) + ncn.READOUT - (cross * projection).sum(0)
    cov = h.T @ residual / len(f)
    gain = cov.square().sum(1) / schur
    column = ncn.crossing(chart @ a, chart @ d) / scale
    return dict(parents=parents, a=a, d=d, scale=scale, column=column, w=w,
                projection=projection, slope=cov / schur[:, None], gain=gain, schur=schur)


def held_statistics(batch, design, targets, held):
    """Return <error, update> and ||update||² per candidate, summed over held rows."""
    f = design[held]
    error = targets[held] - f @ batch["w"]
    delta = batch["column"][held] - f @ batch["projection"]
    alignment = (delta * (error @ batch["slope"].T)).sum(0)
    energy = delta.square().sum(0) * batch["slope"].square().sum(1)
    return alignment, energy


def fold_scores(design, targets, base, cache, folds, generator, variant, shuffle_seed):
    # Restore the noise stream before every fold and the final full-budget solve.
    # Candidate j therefore uses the same random directions in each fit.
    state = generator.get_state()
    alignment, energy = [], []
    for fold in range(FOLDS):
        held = folds == fold
        generator.set_state(state)
        batch = propose_batch(design, targets, base, cache, ~held, generator, variant, shuffle_seed)
        a, b = held_statistics(batch, design, targets, held)
        alignment.append(a)
        energy.append(b)
    generator.set_state(state)
    values = torch.stack(alignment)
    dot, norm = values.sum(0), torch.stack(energy).sum(0)
    alpha = (dot / norm.clamp_min(1e-15)).clamp(0, 1)
    score = (2 * alpha * dot - alpha.square() * norm) / len(design)
    return score, alpha, (values > 0).sum(0)


def feature_factor(schur, alpha):
    """Rescale one column so its full-fit marginal prediction is multiplied by alpha."""
    return (ncn.READOUT * alpha / (ncn.READOUT * alpha + schur * (1 - alpha))).sqrt()


@torch.inference_mode()
def construct_guarded(model, base, images, targets, generator, seed, max_births=None):
    if max_births is None:
        max_births = ncn.MAX_BIRTHS
    variant = model["variant"]
    use_folds = variant.startswith("guarded")
    if use_folds:
        folds = fold_ids(targets.argmax(1), seed)
    chart = base
    if variant != "guarded":
        model["pixel_mean"] = ncn.pixels(images).mean(0)
        chart = ncn.prototype_chart(images, model["pixel_mean"])
    design = base
    trace, cache, depths = [], {}, {}
    for step in range(max_births):
        shuffle_seed = 310000 + 32 * seed + step if "shuffled" in variant else None
        if use_folds:
            score, alpha, votes = fold_scores(design, targets, chart, cache, folds, generator,
                                              variant, shuffle_seed)
        batch = propose_batch(design, targets, chart, cache, slice(None), generator, variant, shuffle_seed)
        gain = batch["gain"]
        if use_folds:
            eligible = (votes >= 3) & (alpha * gain > ncn.NODE_COST)
            ranking = score.masked_fill(~eligible, -torch.inf)
        else:
            ranking = gain
            alpha = torch.ones_like(gain)
        j = int(ranking.argmax())
        accepted = bool(ranking[j] > ncn.NODE_COST)
        entry = dict(round=step, accepted=accepted, best_training_gain=float(gain.max()))
        trace.append(entry)
        if not accepted:
            if not use_folds:
                break
            continue
        factor = feature_factor(batch["schur"][j], alpha[j])
        parents = batch["parents"]
        node = dict(id=step, parents=parents, scale=(batch["scale"][j]/factor).clone(),
                    a=batch["a"][:, j:j+1].clone(), d=batch["d"][:, j:j+1].clone())
        entry.update(candidate=j, alpha=float(alpha[j]), training_gain=float(gain[j]*alpha[j]))
        if use_folds:
            entry.update(fold_gain=float(score[j]), positive_folds=int(votes[j]))
        model["nodes"].append(node)
        depths[step] = 1 + max((depths[p] for p in parents), default=0)
        cache[step] = batch["column"][:, j:j+1] * factor
        design = torch.cat((design, cache[step]), 1)
    model["weights"], _, _ = ncn.readout(design, targets)
    return model, dict(trace=trace, live=len(cache), depth=max(depths.values(), default=0),
                       parent_edges=sum(len(node["parents"]) for node in model["nodes"]))
