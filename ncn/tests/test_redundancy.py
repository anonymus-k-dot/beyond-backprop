import unittest

import torch

from ncn.experiments.phase1 import run as phase1
from ncn.experiments.redundancy import run
from ncn.src import core


class RedundancyTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(5)
        self.x = torch.rand(80, 28, 28, generator=g)
        self.y = torch.arange(80) % 10
        self.held = torch.rand(20, 28, 28, generator=g)

    def test_correlation_detects_affine_copies_but_ignores_constant_columns(self):
        x = torch.tensor([-1., -1., 1., 1.])
        v = torch.tensor([-1., 1., -1., 1.])
        proposals = torch.stack([3*x + 2, -x, v, 0*x], 1)
        r = run.nearest(run.standardized(x[:, None]), run.standardized(proposals))
        torch.testing.assert_close(r, torch.tensor([1., 1., 0., 0.]))

    def test_diversity_changes_ranking_without_changing_gains(self):
        gains = torch.tensor([.4, .3])
        corr = torch.tensor([1., .1])
        self.assertEqual(run.choose(gains, corr, "diverse", None), 1)
        self.assertEqual(run.choose(gains, corr, "ncn", None), 0)

    def test_replacements_cover_class_slots_without_touching_contrasts(self):
        cycle = [k for step in range(32, 37) for k in run.replacement_slots("swap_two_classes", step)]
        self.assertEqual(cycle, list(range(10)))
        self.assertEqual(run.replacement_slots("swap_classes", 95), cycle)
        self.assertEqual(run.replacement_slots("swap_contrasts", 95), [10, 11])

    @torch.inference_mode()
    def test_fixed_width_loop_matches_phase_one(self):
        for method in ("ncn", "shuffled"):
            fitted = run.train_features(self.x, self.y, 9, method)
            expected = phase1.trajectory(self.x, self.y, 9, method, fixed=True, caps=run.WIDTHS)
            for row in run.evaluate(fitted, self.y, self.held, self.y[:20]):
                model, _ = expected[row["width"]]
                scores = core.scores(model, self.held)
                self.assertEqual(row["prediction_hash"], phase1.digest(scores.argmax(1).numpy().astype("u1")))
                torch.testing.assert_close(fitted[-1][row["width"]], model["weights"])

    @torch.inference_mode()
    def test_interventions_share_exact_initial_features_and_then_diverge(self):
        base = run.train_features(self.x, self.y, 11, "ncn")[2]
        for method in run.METHODS[2:] + run.REPLACEMENTS:
            branch = run.train_features(self.x, self.y, 11, method)[2]
            self.assertTrue(torch.equal(base[:, :32], branch[:, :32]), method)
            self.assertFalse(torch.equal(base[:, 32:], branch[:, 32:]), method)
