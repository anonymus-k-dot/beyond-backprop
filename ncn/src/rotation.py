"""Build distinct directions from residual-weighted variation within each request."""
import torch
import torch.nn.functional as F

from . import core


def rotate(anchors, probes, strength):
    """Move unit anchors toward the component of each probe orthogonal to it."""
    tangent = probes - anchors * (probes * anchors).sum(0)
    valid = tangent.norm(dim=0) > 1e-10
    strength = strength.clamp(0, 1) * valid
    result = (1 - strength.square()).sqrt() * anchors + strength * F.normalize(tangent, dim=0)
    return torch.where(anchors.norm(dim=0) > 0, result, F.normalize(probes, dim=0))


class Rotation:
    """One instance per fit. Only live units participate in the next round."""

    def __init__(self, seed, device):
        self.rng = torch.Generator(device=device).manual_seed((seed + 4100000) % (2**63))
        self.live = None

    def observe(self, step, model, weights):
        # core._fit prunes in place before calling this hook.
        self.live = model["nodes"]

    def probes(self, x, requests):
        g = torch.randn(len(x), core.PROPOSALS, device=x.device, dtype=x.dtype, generator=self.rng)
        scale = requests.square().mean(0).sqrt().clamp_min(1e-10)
        return x.T @ (g * (requests / scale))

    def strength(self, similarity):
        return similarity

    def __call__(self, chart, residual, noise):
        x = chart[:, 1:]
        classes = residual.shape[1]
        requests = torch.cat((residual, residual @ noise(classes, core.PROPOSALS - classes)), 1).relu()
        anchors = F.normalize(x.T @ requests, dim=0)
        if not self.live:
            return core.from_directions(chart, anchors)
        previous = torch.cat([-node["a"][1:] for node in self.live], dim=1)
        overlap = (previous.T @ anchors).abs().amax(dim=0)
        directions = rotate(anchors, self.probes(x, requests), self.strength(overlap))
        return core.from_directions(chart, directions)


def fit_rotated(images, labels, seed=0, *, max_births=core.MAX_BIRTHS, sketch_strength=None):
    """Fit error-weighted rotations with the ordinary NCN stopping and pruning rules."""
    rule = Rotation(seed, images.device)
    return core._fit(images, labels, seed, proposal=rule, snapshot=rule.observe,
                     max_births=max_births, sketch_strength=sketch_strength)
