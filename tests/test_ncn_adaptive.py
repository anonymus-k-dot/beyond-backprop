import unittest

import torch
import torch.nn.functional as F

import ncn
from benchmarks.ncn_adaptive import build
from benchmarks.ncn_scaffold import centroid_scores, grow_without_sketch
from ncn.folds import fold_ids


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(24)
        self.x = torch.rand(80, 28, 28, generator=generator)
        self.y = torch.arange(80) % 10
        self.held = torch.rand(11, 28, 28, generator=generator)

    def flat(self, strength):
        return ncn.fit(self.x, self.y, 3, "flat_graph_prototype", sketch_strength=strength)[0]

    def test_budget_policy_matches_fixed_strength_and_preserves_other_budgets(self):
        for count in (80, 160, 640):
            x = self.x.repeat(count // 80, 1, 1)
            y = self.y.repeat(count // 80)
            model, trace = ncn.fit_budgeted(x, y, 3, max_births=2)
            expected = 0. if count == 80 else 1.
            self.assertEqual(trace["sketch_strength"], expected)
            fixed, _ = ncn.fit(x, y, 3, "flat_graph_prototype", max_births=2, sketch_strength=expected)
            torch.testing.assert_close(ncn.scores(model, self.held), ncn.scores(fixed, self.held))

    def test_scale_applies_after_standardization_and_survives_replay(self):
        full, weak = self.flat(1.), self.flat(.25)
        self.assertNotIn("sketch_strength", full)
        for x in (self.x, self.held):
            a, b = ncn.scaffold(x, full), ncn.scaffold(x, weak)
            torch.testing.assert_close(a[:, 0], b[:, 0])
            torch.testing.assert_close(.25 * a[:, 1:], b[:, 1:])
        old = grow_without_sketch(full, self.x, F.one_hot(self.y, 10).double(), 3)
        torch.testing.assert_close(ncn.scores(self.flat(0.), self.held), ncn.scores(old, self.held))

    def test_selection_rebuilds_preprocessing_and_graph_inside_each_fold(self):
        model, trace = ncn.fit_adaptive(self.x, self.y, 3, max_births=2)
        folds = fold_ids(self.y, 3)
        errors = {}
        for strength in (0., .25, .5, 1.):
            validation = torch.zeros(80, 10, dtype=torch.float64)
            for fold in range(4):
                test = folds == fold
                graph, _ = ncn.fit(self.x[~test], self.y[~test], 3, "flat_graph_prototype",
                                   max_births=2, sketch_strength=strength)
                validation[test] = ncn.scores(graph, self.x[test])
            errors[strength] = float((validation - F.one_hot(self.y, 10)).square().sum(1).mean())
            self.assertAlmostEqual(errors[strength], sum(trace["fold_errors"][strength])/4)
        best = min(errors, key=errors.get)
        refit, _ = ncn.fit(self.x, self.y, 3, "flat_graph_prototype",
                           max_births=2, sketch_strength=best)
        self.assertEqual(best, trace["sketch_strength"])
        torch.testing.assert_close(ncn.scores(model, self.held), ncn.scores(refit, self.held))
        self.assertLessEqual(trace["live"], 2)
        self.assertFalse(ncn.scores(model, self.held).requires_grad)

    def test_tie_uses_smallest_strength_and_invalid_inputs_fail(self):
        _, trace = ncn.fit_adaptive(torch.zeros_like(self.x), self.y, 3, max_births=0)
        self.assertEqual(trace["sketch_strength"], 0.)
        with self.assertRaises(ValueError):
            ncn.fit_adaptive(self.x[:-1], self.y[:-1], 3)
        for invalid in (-.1, float("nan"), 1.5):
            with self.assertRaises(ValueError):
                self.flat(invalid)
        with self.assertRaises(ValueError):
            ncn.fit(self.x, self.y, 3, sketch_strength=0.)

    def test_controls_are_flat_and_centroids_match_the_prior_implementation(self):
        for mode in ("random", "shuffled", "centroids"):
            model, _ = build(mode, self.x, self.y, 3)
            self.assertTrue(model["nodes"])
            self.assertTrue(all(not node["parents"] for node in model["nodes"]))
            self.assertEqual(model["sketch_strength"], 0.)
        expected = centroid_scores(model, self.x, F.one_hot(self.y, 10).double(), self.held)
        torch.testing.assert_close(ncn.scores(model, self.held), expected)
