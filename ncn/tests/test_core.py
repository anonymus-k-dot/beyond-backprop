import unittest

import torch

import ncn
from ncn.experiments.replay import reference
from ncn.src.core import READOUT, gain, readout


class NCNTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(24)
        self.x = torch.rand(80, 28, 28, generator=generator)
        self.y = torch.arange(80) % 10
        self.held = torch.rand(11, 28, 28, generator=generator)

    def test_budget_rule_and_explicit_strength_agree(self):
        for count in (80, 160, 640):
            with self.subTest(count=count):
                x, y = self.x.repeat(count // 80, 1, 1), self.y.repeat(count // 80)
                model, trace = ncn.fit_budgeted(x, y, 3, max_births=2)
                expected = 0. if count == 80 else 1.
                self.assertEqual(trace["sketch_strength"], expected)
                fixed, _ = ncn.fit(x, y, 3, max_births=2, sketch_strength=expected)
                torch.testing.assert_close(ncn.scores(model, self.held), ncn.scores(fixed, self.held))

    def test_candidate_gain_equals_full_refit(self):
        generator = torch.Generator().manual_seed(8)
        x = torch.randn(48, 8, generator=generator, dtype=torch.double)
        x[:, 0] = 1
        y = torch.randn(48, 10, generator=generator, dtype=torch.double)
        candidates = torch.randn(48, 5, generator=generator, dtype=torch.double)

        def loss(design):
            weights, residual, _ = readout(design, y)
            return residual.square().sum() / len(y) + READOUT * weights[1:].square().sum()

        _, residual, inv = readout(x, y)
        expected = torch.stack([loss(x) - loss(torch.cat([x, col], 1))
                                for col in candidates.split(1, dim=1)])
        torch.testing.assert_close(gain(x, candidates, residual, inv), expected)

    def test_growth_lowers_objective_and_counts_pruned_nodes(self):
        model, trace = ncn.fit(self.x, self.y, seed=2)
        accepted = [step for step in trace["trace"] if step["accepted"]]
        self.assertGreater(len(accepted), 1)
        self.assertEqual(trace["live"], len(accepted) - sum(len(s["removed"]) for s in accepted))
        self.assertEqual(trace["live"], len(model["nodes"]))
        self.assertTrue(all(a["objective"] > b["objective"] for a, b in zip(accepted, accepted[1:])))

    def test_inference_is_reproducible_and_independent_of_batch(self):
        first, _ = ncn.fit(self.x, self.y, 1, max_births=4)
        second, _ = ncn.fit(self.x, self.y, 1, max_births=4)
        scores = ncn.scores(first, self.held.requires_grad_())
        self.assertFalse(scores.requires_grad)
        self.assertEqual(scores.shape, (11, 10))
        torch.testing.assert_close(scores, ncn.scores(second, self.held))
        torch.testing.assert_close(scores[:1], ncn.scores(first, self.held[:1]))

    def test_zero_budget_and_constant_input(self):
        for births in (0, 4):
            model, trace = ncn.fit(torch.zeros_like(self.x), self.y, max_births=births)
            self.assertEqual(trace["live"], 0)
            torch.testing.assert_close(ncn.scores(model, self.held), torch.full((11, 10), .1, dtype=torch.double))

    def test_invalid_inputs(self):
        for x, y in ((self.x[:0], self.y[:0]), (self.x, self.y[:-1]), (self.x, self.y + 1),
                     (self.x, self.y.float()), (self.x[:, :12], self.y)):
            with self.assertRaises(ValueError):
                ncn.fit(x, y)
        for kwargs in (dict(max_births=-1), dict(sketch_strength=float("nan"))):
            with self.assertRaises(ValueError):
                ncn.fit(self.x, self.y, **kwargs)

    def test_frozen_reference_is_complete_and_disjoint(self):
        reference()
