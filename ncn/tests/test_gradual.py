import unittest

import torch
import torch.nn.functional as F

import ncn
from ncn.experiments.gradual import run
from ncn.experiments.prototypes.trial import Trial
from ncn.src import core, ranking
from ncn.src.gradual import GradualBank


class GradualTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(200)
        self.x = torch.rand(80, 28, 28, generator=rng)
        self.y = torch.arange(80) % 10
        self.test = torch.rand(17, 28, 28, generator=rng)
        pixels = core.pixels(self.x)
        self.chart = torch.cat([torch.ones(80, 1), F.normalize(pixels - pixels.mean(0), dim=1)], dim=1)

    def batches(self, rule, residual=None):
        rng = torch.Generator().manual_seed(808)

        def noise(n, k):
            return torch.randn(n, k, dtype=torch.double, generator=rng) / n**.5

        return torch.stack([rule(self.chart, residual, noise)[0] for _ in range(40)])

    def test_exact_earlier_ramp_and_residual_independence(self):
        old = self.batches(Trial(self.y, 4, 0, True, False))
        actual = self.batches(GradualBank(self.y, 4), torch.full((80, 10), torch.nan))
        self.assertTrue(torch.equal(old, actual))
        self.assertFalse(hasattr(GradualBank(self.y, 4), "observe"))

    def test_only_batches_two_through_twenty_can_change(self):
        a = self.batches(GradualBank(self.y, 3))
        b = self.batches(run.Immediate(self.y, 3))
        self.assertTrue(torch.equal(a[0], b[0]))
        for i in range(1, 20):
            self.assertFalse(torch.equal(a[i], b[i]))
        self.assertTrue(torch.equal(a[20:], b[20:]))
        torch.testing.assert_close(b, self.batches(ranking.Bank(3, "cpu", self.y)))

    def test_rotation_about_unadjusted_class_sums(self):
        directions = -self.batches(GradualBank(self.y, 17))[:, 1:, :10]
        axes = F.normalize(self.chart[:, 1:].T @ F.one_hot(self.y, 10).double(), dim=0)
        cosines = (directions * axes).sum(1)
        sine = .9 * (torch.arange(40, dtype=torch.double) / 20).clamp_max(1.)
        torch.testing.assert_close(cosines, (1 - sine.square()).sqrt()[:, None].expand_as(cosines))

    def test_public_model_matches_logged_checkpoints(self):
        for cap, _, ref in run.fit(self.x, self.y, 42, "gradual"):
            if cap in (16, 128, 256):
                model, _ = ncn.fit_gradual(self.x, self.y, seed=42, max_births=cap)
                torch.testing.assert_close(ncn.scores(model, self.test), ncn.scores(ref, self.test))

    def test_stopping_and_fixed_width_are_distinct(self):
        for fixed in (False, True):
            for cap, births, model in run.fit(torch.zeros_like(self.x), self.y, 0, "gradual", fixed):
                self.assertEqual(births, cap if fixed else 0)
                self.assertEqual(len(model["nodes"]), births)
                self.assertTrue(torch.isfinite(ncn.scores(model, self.test)).all())

    def test_seed_repeatability_with_missing_classes(self):
        models = [ncn.fit_gradual(self.x, self.y % 3, seed=5)[0] for _ in range(2)]
        self.assertTrue(torch.equal(models[0]["weights"], models[1]["weights"]))
        self.assertTrue(torch.isfinite(ncn.scores(models[0], self.test)).all())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        model, _ = ncn.fit_gradual(self.x.cuda(), self.y.cuda(), seed=4, max_births=24)
        self.assertTrue(torch.isfinite(ncn.scores(model, self.test.cuda())).all())
