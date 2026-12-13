"""Append-only NCN next-token corrections with guarded, online policy selection."""
from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .core import crossing, preimage


START = "<start>"
END = "<end>"
CONFIDENCE = .97
INITIAL_RADIUS = .24
WINDOW = 8


def distance(left, right):
    """Cosine distance for sparse nonnegative unit vectors."""
    if len(left) > len(right):
        left, right = right, left
    delta = 1. - math.fsum(x * right.get(k, 0.) for k, x in left.items())
    return 0. if delta < 1e-12 else delta


def contexts(tokens, order):
    seq = [START] * order + list(tokens)
    return [tuple(seq[i:i+order]) for i in range(len(tokens)+1)]


def loss(prob):
    # Unseen output symbols have zero mass before their first observation.
    return float(-np.log2(np.maximum(prob, 1e-12)).mean())


@dataclass
class Layer:
    """One sparse prompt center shared by suffix-conditioned crossing units."""
    center: dict
    clearance: float
    radius: float
    order: int
    units: dict

    def activate(self, delta, trial=None):
        # Re-evaluate hypothetical widths only during policy testing.
        r = self.radius if trial is None else min(self.clearance, trial)
        if delta >= r:
            return {}
        # Equivalent to crossing(delta / r, displacement) at matching suffixes.
        # A suffix mismatch adds one to the gate, beyond all displacements.
        return {key: (token, height - delta/r) for key, (token, height) in self.units.items()
                if height > delta/r}

    def pack(self):
        return [[list(key), token, value] for key, (token, value) in sorted(self.units.items())]

    @classmethod
    def unpack(cls, center, clearance, radius, order, units):
        return cls(center, clearance, radius, order,
                   {tuple(key): (token, value) for key, token, value in units})


def mix_targets(probabilities, tokens, active):
    """Compute only the observed coordinates of each normalized mixture."""
    y = [*tokens, END]
    p = probabilities.copy()
    for order, units in active:
        for i, key in enumerate(contexts(tokens, order)):
            if key in units:
                word, strength = units[key]
                p[i] += strength * (float(word == y[i]) - p[i])
    return p


def propose(center, clearance, radius, tokens, p):
    """Grow only on missing probability mass. No updates to earlier layers."""
    if clearance <= 0:
        raise ValueError("Indistinguishable from a protected prompt")
    targets = [*tokens, END]
    # Choose enough causal context to disambiguate repeated phrases.
    for order in range(1, len(tokens)+2):
        keys = contexts(tokens, order)
        if len(set(keys)) == len(keys):
            break
    required = np.maximum(0., CONFIDENCE-p) / np.maximum(1.-p, 1e-12)
    values = torch.from_numpy(required)
    z = torch.zeros_like(values)
    heights = preimage(z, torch.ones_like(values), values)
    if not torch.allclose(crossing(z, heights), values):
        raise ArithmeticError("NCN inverse did not reconstruct the requested activation")
    units = {k: (t, h) for k, t, h in zip(keys, targets, heights.tolist()) if h > 0}
    return Layer(center, clearance, min(clearance, radius), order, units)


@dataclass
class GrowthPolicy:
    """Compete mutated policies on later labels before learning those labels."""
    radius: float = INITIAL_RADIUS
    rounds: int = 0
    promotions: int = 0
    observations: int = 0
    errors: list = field(default_factory=lambda: [0., 0., 0.])

    def challengers(self):
        return (self.radius, max(.04, self.radius/1.6), min(.70, self.radius*1.6))

    def observe(self, losses):
        if not all(math.isfinite(v) for v in losses):
            raise ValueError("Invalid policy score")
        if max(losses)-min(losses) < 1e-10:
            return None
        self.errors = [a+b for a, b in zip(self.errors, losses, strict=True)]
        self.observations += 1
        if self.observations < WINDOW:
            return None
        choices = self.challengers()
        means = [e/self.observations for e in self.errors]
        winner = min(range(len(means)), key=means.__getitem__)
        if means[0] - means[winner] > .01:
            self.radius = choices[winner]
            self.promotions += 1
        self.rounds += 1
        self.observations = 0
        self.errors = [0., 0., 0.]
        return dict(radii=choices, mean_bits=means, selected=self.radius)
