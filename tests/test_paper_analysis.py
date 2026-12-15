"""Small executable examples from the cross-method manuscript."""
import unittest

import torch
from torch.nn import functional as F

from ncn import core


class PaperExamples(unittest.TestCase):
    def test_two_successful_output_trials_can_increase_joint_loss(self):
        # Identical inputs, opposite labels. Only the two output biases change.
        targets = torch.tensor([0, 1])
        logits = torch.tensor([[-2., 0.], [-2., 0.]], dtype=torch.float64)
        first, second = torch.tensor([[2.5, 0.], [0., -2.5]], dtype=logits.dtype)
        base = F.cross_entropy(logits, targets)
        self.assertLess(F.cross_entropy(logits + first, targets), base)
        self.assertLess(F.cross_entropy(logits + second, targets), base)
        self.assertGreater(F.cross_entropy(logits + first + second, targets), base)

    def test_intercept_only_class_proposals_are_centroid_directions(self):
        # Unequal frequencies ensure the identity does not depend on class balance.
        rng = torch.Generator().manual_seed(41)

        def noise(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        labels = torch.arange(10).repeat_interleave(torch.arange(1, 11))
        x = noise(len(labels), 17)
        x = F.normalize(x - x.mean(0), dim=1)
        intercept = x.new_ones(len(x), 1)
        _, residual, _ = core.readout(intercept, F.one_hot(labels).double())
        chart = torch.cat([intercept, x], dim=1)
        gate, _, responses, scale = core.prototype_batch(chart, residual, noise)
        centroids = torch.stack([x[labels == c].mean(0) for c in range(10)])
        directions = F.normalize(centroids, dim=1).T
        torch.testing.assert_close(-gate[1:, :10], directions)
        torch.testing.assert_close((responses * scale)[:, :10], (x @ directions).relu())
