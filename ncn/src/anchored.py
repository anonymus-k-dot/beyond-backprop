"""Stable initial prototype directions with live residual-weighted variation."""
import torch
import torch.nn.functional as F

from . import core
from .rotation import Rotation, rotate


class AnchoredRotation(Rotation):
    """Keep one residual snapshot per fit. Never freeze ranking or the readout."""

    def __init__(self, seed, device, *, freeze_probes=False):
        super().__init__(seed, device)
        self.freeze_probes = freeze_probes
        self.initial = None

    def __call__(self, chart, residual, noise):
        if self.initial is None:
            self.initial = residual.clone()
        x = chart[:, 1:]
        classes = residual.shape[1]
        contrasts = noise(classes, core.PROPOSALS - classes)

        def requests(errors):
            return torch.cat((errors, errors @ contrasts), dim=1).relu()

        baseline = requests(self.initial)
        anchors = F.normalize(x.T @ baseline, dim=0)
        if not self.live:
            return core.from_directions(chart, anchors)
        previous = torch.cat([-node["a"][1:] for node in self.live], dim=1)
        overlap = (previous.T @ anchors).abs().amax(0)
        weights = baseline if self.freeze_probes else requests(residual)
        directions = rotate(anchors, self.probes(x, weights), overlap)
        return core.from_directions(chart, directions)


def fit_anchored(images, labels, seed=0, *, max_births=core.MAX_BIRTHS, sketch_strength=None,
                 freeze_probes=False):
    """Use initial errors to anchor proposals. Current errors always rank candidates.

    Set freeze_probes=True to use the initial errors for the random probes as well.
    The classifier keeps only the ordinary NCN prediction state.
    """
    rule = AnchoredRotation(seed, images.device, freeze_probes=freeze_probes)
    return core._fit(images, labels, seed, proposal=rule, snapshot=rule.observe,
                     max_births=max_births, sketch_strength=sketch_strength)
