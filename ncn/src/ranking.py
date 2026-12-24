"""Propose features without reading the fitted scores or residuals."""
import torch
import torch.nn.functional as F

from . import core, rotation


class LabelRotation(rotation.Rotation):
    """Use class membership for requests. Overlap still depends on past winners."""

    def __init__(self, labels, seed):
        super().__init__(seed, labels.device)
        self.requests = centered(labels)

    def __call__(self, chart, residual, noise):
        return super().__call__(chart, self.requests, noise)


def centered(labels):
    target = F.one_hot(labels.long(), 10).double()
    return target - target.mean(0)


class Bank:
    """Generate a fixed sequence lazily. No input from the readout or earlier winners."""

    def __init__(self, seed, device, labels=None):
        self.target = None if labels is None else centered(labels)
        self.generator = torch.Generator(device=device).manual_seed((seed + 4100000) % (2**63))
        self.first = True

    def __call__(self, chart, residual, noise):
        return core.from_directions(chart, self.directions(chart[:, 1:], noise))

    def directions(self, x, noise):
        def gaussian():
            return torch.randn(len(x), core.PROPOSALS, dtype=x.dtype, device=x.device, generator=self.generator)

        if self.target is None:
            return F.normalize(x.T @ gaussian(), dim=0)

        q = self.target
        requests = torch.cat((q, q @ noise(10, core.PROPOSALS - 10)), 1).relu()
        anchors = F.normalize(x.T @ requests, dim=0)
        if self.first:
            self.first = False
            return anchors
        scale = requests.square().mean(0).sqrt().clamp_min(1e-10)
        probes = x.T @ (gaussian() * (requests / scale))
        return rotation.rotate(anchors, probes, x.new_full((core.PROPOSALS,), .90))


def fit_bank(images, labels, seed=0, *, max_births=core.MAX_BIRTHS, sketch_strength=None,
             use_labels=True):
    """Fit NCN with fixed proposals. Set use_labels=False for image-only proposals.

    Both variants use true labels for the readout and current errors for selection.
    """
    bank = Bank(seed, images.device, labels if use_labels else None)
    return core._fit(images, labels, seed, proposal=bank, max_births=max_births,
                     sketch_strength=sketch_strength)


def fit_labels(images, labels, seed=0, *, max_births=core.MAX_BIRTHS, sketch_strength=None):
    """Rotate label prototypes according to overlap with the surviving neurons."""
    rule = LabelRotation(labels, seed)
    return core._fit(images, labels, seed, proposal=rule, snapshot=rule.observe,
                     max_births=max_births, sketch_strength=sketch_strength)
