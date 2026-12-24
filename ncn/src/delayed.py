"""Keep current construction early, then return to the zero-neuron anchor."""
from . import core
from .anchored import AnchoredRotation
from .rotation import Rotation


class DelayedRotation(AnchoredRotation):
    def __init__(self, seed, device, *, freeze_probes=False):
        super().__init__(seed, device, freeze_probes=freeze_probes)
        self.calls = 0

    def __call__(self, chart, residual, noise):
        self.calls += 1
        if self.calls <= 32:
            if self.initial is None:
                self.initial = residual.clone()
            return Rotation.__call__(self, chart, residual, noise)
        return super().__call__(chart, residual, noise)


def fit_delayed(images, labels, seed=0, *, max_births=128, sketch_strength=None):
    """Use current errors for 32 rounds, then anchor to initial errors with live probes."""
    rule = DelayedRotation(seed, images.device)
    return core._fit(images, labels, seed, proposal=rule, snapshot=rule.observe,
                     max_births=max_births, sketch_strength=sketch_strength)
