"""Mechanism checks for the crossed classifier on controlled patch responses."""
import unittest

import torch

from patches.crossed_patches import assembly_scores, channels, encode, fit_head, witness


class CrossedPatchTests(unittest.TestCase):
    def test_small_sample_ridge_matches_weight_space_solution(self):
        rng = torch.Generator().manual_seed(15)
        x = torch.randn(16, 11, generator=rng, dtype=torch.float64)
        labels = torch.arange(len(x)) % 2
        head = fit_head(x, labels, num_classes=2)
        h = encode(x, head["cuts"], head["scale"])
        centered = h - h.mean(0)
        target = torch.nn.functional.one_hot(labels, 2).double()
        gram = centered.T @ centered
        gram.diagonal().add_(0.001 * len(x))
        expected = torch.linalg.solve(gram, centered.T @ (target - target.mean(0)))
        torch.testing.assert_close(head["weights"], expected)
        torch.testing.assert_close(head["bias"], target.mean(0) - h.mean(0) @ expected)

    def test_alignment_and_swapped_ownership(self):
        self.assertEqual(witness(), [2.0, -2.0])

    def test_shared_shift_matches_enumeration(self):
        rng = torch.Generator().manual_seed(11)
        left, right = torch.rand(2, 3, 9, 2, generator=rng).unbind()
        expected = torch.stack([(left[..., i] + right[..., j]).amax(-1)
                                for i in (0, 1) for j in (0, 1)], dim=-1)
        torch.testing.assert_close(assembly_scores(left, right), expected)

    def test_interaction_cancels_template_offsets(self):
        rng = torch.Generator().manual_seed(12)
        left, right = torch.rand(2, 3, 9, 2, generator=rng).unbind()
        original = assembly_scores(left, right)
        shifted = assembly_scores(left + torch.tensor([0.4, -0.2]),
                                  right + torch.tensor([-0.1, 0.3]))
        torch.testing.assert_close(channels(original, "crossed")[:, -1],
                                   channels(shifted, "crossed")[:, -1])

    def test_one_unit_can_threshold_an_exclusive_or(self):
        # Two offsets, two exemplars. The second displacement has fixed right-site scores.
        bits = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        left = torch.eye(2).expand(4, -1, -1)
        right = torch.stack([bits * 0.5, torch.zeros_like(bits)], dim=1)
        raw = assembly_scores(left, right)
        torch.testing.assert_close(raw[:, :2], 1 + bits * 0.5)
        torch.testing.assert_close(raw[:, 2:], torch.ones_like(bits))
        delta = channels(raw, "crossed")[:, -1]
        # At this distribution the three training quartiles of delta are -0.125, 0, 0.125.
        # These two permitted hinges score equality below the threshold and differences above it.
        score = torch.relu(delta + 0.125) - 2 * torch.relu(delta)
        self.assertEqual((score < 0.0625).tolist(), [False, True, True, False])


if __name__ == "__main__":
    unittest.main()
