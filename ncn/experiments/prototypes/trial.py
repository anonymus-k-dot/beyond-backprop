"""Ablations of the fixed class prototype generator."""
import torch
from ncn.src.prototypes import PrototypeBank


class Trial(PrototypeBank):
    def __init__(self, y, seed, shrink, ramp, local):
        super().__init__(y, seed)
        self.shrink, self.ramp, self.local = shrink, ramp, local

    def adjust(self, sums, within):
        if self.local:
            self.within = within
        if self.shrink == 0:
            return sums
        if self.shrink == 4:
            return super().adjust(sums, within)
        scatter = within.T @ within
        scatter.diagonal().add_(self.shrink * scatter.diagonal().mean().clamp_min(1e-8))
        return torch.cholesky_solve(sums, torch.linalg.cholesky(scatter))

    def probes(self, x, mix):
        probes = super().probes(x, mix)
        if self.local:
            subgroup = (self.within @ probes).relu()
            return x.T @ ((self.classes @ mix) * subgroup)
        return probes

    def strength(self, step):
        return super().strength(step) if self.ramp else .90
