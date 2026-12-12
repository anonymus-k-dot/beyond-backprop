import io
import unittest

import torch
import torch.nn.functional as F

import ncn
from benchmarks.ncn_readout import designs
from ncn.hybrid import refit_pixels


class HybridTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(27)
        self.x = torch.rand(80, 28, 28, generator=rng)
        self.y = torch.arange(80) % 10
        self.test = torch.rand(13, 28, 28, generator=rng)

    def test_joint_prediction_matches_independent_ridge_solve(self):
        graph, _ = ncn.fit(self.x, self.y, 5, "flat_graph_prototype", sketch_strength=0.)
        baseline = ncn.scores(graph, self.test)
        model = refit_pixels(graph, self.x, self.y)
        torch.testing.assert_close(ncn.scores(graph, self.test), baseline)
        _, pixels, h = designs(graph, torch.cat((self.x, self.test)))
        # Solve in unscaled coordinates with separate summed-loss penalties.
        design = torch.cat((h, pixels), 1)
        penalty = torch.full((design.shape[1],), .6, dtype=torch.float64)
        penalty[0] = 0.
        penalty[1:h.shape[1]] = len(self.x)*ncn.READOUT
        train = design[:len(self.x)]
        weights = torch.linalg.solve(train.T @ train + penalty.diag(),
                                     train.T @ F.one_hot(self.y, 10).double())
        torch.testing.assert_close(ncn.scores(model, self.test), design[len(self.x):] @ weights)
        self.assertNotIn("projection", model)
        self.assertEqual(len(graph["nodes"]), len(model["nodes"]))

    def test_zero_birth_control_and_intermediate_label_counts(self):
        for n in (40, 70, 80):
            model, trace = ncn.fit_hybrid(self.x[:n], self.y[:n], 2, max_births=0)
            self.assertEqual(trace["live"], 0)
            self.assertEqual(model["weights"].shape, (197, 10))
            self.assertAlmostEqual(model["pixel_strength"]**2, n/20)
            torch.testing.assert_close(model["pixel_mean"], ncn.pixels(self.x[:n]).mean(0))

    def test_frozen_replay_and_gradient_free_growth(self):
        model, trace = ncn.fit_hybrid(self.x.requires_grad_(), self.y, 3, max_births=5)
        self.assertGreater(trace["live"], 0)
        self.assertLessEqual(trace["live"], 5)
        self.assertFalse(model["weights"].requires_grad)
        expected = ncn.scores(model, self.test)
        buf = io.BytesIO()
        torch.save(model, buf)
        buf.seek(0)
        replay = torch.load(buf, weights_only=True)
        actual = torch.cat([ncn.scores(replay, x) for x in self.test.split(4)])
        torch.testing.assert_close(actual, expected)

    def test_constant_images_are_finite_and_nonflat_graphs_rejected(self):
        images = torch.zeros_like(self.x)
        model, _ = ncn.fit_hybrid(images, self.y, 0)
        self.assertTrue(torch.isfinite(ncn.scores(model, images)).all())
        graph, _ = ncn.fit(self.x, self.y, 0, "recursive_prototype", max_births=2)
        with self.assertRaises(ValueError):
            refit_pixels(graph, self.x, self.y)
