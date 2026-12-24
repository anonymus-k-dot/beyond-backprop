"""Fixed class prototypes adjusted for variation within each class."""
import torch
import torch.nn.functional as F

from . import core, rotation


class PrototypeBank:
    """Build twelve proposals from images, labels, the step and paired random draws."""

    def __init__(self, labels, seed):
        self.labels = labels
        self.rng = torch.Generator(device=labels.device).manual_seed((seed + 4100000) % (2**63))
        self.step = 0

    def prepare(self, x):
        self.classes = F.one_hot(self.labels.long(), 10).to(x.dtype)
        self.votes = torch.eye(10, device=x.device, dtype=x.dtype) - self.classes.mean(0)
        sums = x.T @ self.classes
        means = sums / self.classes.sum(0).clamp_min(1)
        within = x - self.classes @ means.T
        self.sums = self.adjust(sums, within)

    def adjust(self, sums, within):
        scatter = within.T @ within
        scatter.diagonal().add_(4 * scatter.diagonal().mean().clamp_min(1e-8))
        return torch.cholesky_solve(sums, torch.linalg.cholesky(scatter))

    def probes(self, x, mix):
        g = torch.randn(len(x), core.PROPOSALS, generator=self.rng, device=x.device, dtype=x.dtype)
        return x.T @ (g * (self.classes @ mix))

    def strength(self, step):
        return .90 * min(1., step / 20)

    def directions(self, x, noise):
        if self.step == 0:
            self.prepare(x)
        mix = torch.cat((self.votes, self.votes @ noise(10, core.PROPOSALS - 10)), 1).relu()
        axes = F.normalize(self.sums @ mix, dim=0)
        step = self.step
        self.step += 1
        if not step:
            return axes
        sine = x.new_full((core.PROPOSALS,), self.strength(step))
        return rotation.rotate(axes, self.probes(x, mix), sine)

    def __call__(self, chart, residual, noise):
        # The shared trainer passes residuals to every rule. This generator never reads them.
        return core.from_directions(chart, self.directions(chart[:, 1:], noise))


def fit_prototypes(images, labels, seed=0, *, max_births=core.MAX_BIRTHS, sketch_strength=None):
    """Use adjusted class prototypes and gradual rotation. Rank with current errors."""
    return core._fit(images, labels, seed, max_births=max_births, sketch_strength=sketch_strength,
                     proposal=PrototypeBank(labels, seed))
