"""Unadjusted class prototypes with the previously screened rotation schedule."""
import torch
import torch.nn.functional as F

from . import core
from .prototypes import PrototypeBank


class GradualBank(PrototypeBank):
    """Use raw class sums. No scatter adjustment, subgroup selection or feedback."""

    def prepare(self, x):
        self.classes = F.one_hot(self.labels.long(), 10).to(x.dtype)
        self.votes = torch.eye(10, device=x.device, dtype=x.dtype) - self.classes.mean(0)
        self.sums = x.T @ self.classes


def fit_gradual(images, labels, seed=0, *, max_births=core.MAX_BIRTHS, sketch_strength=None):
    """Ramp rotation from zero at round 1 to sine 0.90 at round 21. Rank with current errors."""
    return core._fit(images, labels, seed, max_births=max_births, sketch_strength=sketch_strength,
                     proposal=GradualBank(labels, seed))
