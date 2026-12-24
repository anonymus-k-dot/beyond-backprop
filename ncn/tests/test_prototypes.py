import unittest

import torch
import torch.nn.functional as F

import ncn
from ncn.experiments.prototypes import run
from ncn.src import core
from ncn.src.prototypes import PrototypeBank


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(604)
        self.x = torch.rand(80, 28, 28, generator=gen)
        self.y = torch.arange(80) % 10
        self.test = torch.rand(20, 28, 28, generator=gen)
        pixels = core.pixels(self.x)
        self.pooled = F.normalize(pixels - pixels.mean(0), dim=1)
        self.chart = torch.cat([torch.ones(80, 1), self.pooled], dim=1)

    def test_first_batch_matches_independent_regularized_solve(self):
        x = self.pooled
        groups = [x[self.y == i] for i in range(10)]
        scatter = sum((g - g.mean(0)).T @ (g - g.mean(0)) for g in groups)
        system = scatter + (4 * scatter.trace() / x.shape[1]) * torch.eye(x.shape[1], dtype=x.dtype)
        expected = torch.linalg.solve(system, torch.stack([g.sum(0) for g in groups], dim=1))
        rule = PrototypeBank(self.y, 3)
        first = rule.directions(x, lambda n, k: x.new_zeros(n, k))
        torch.testing.assert_close(first[:, :10], F.normalize(expected, dim=0))

    def test_residual_and_earlier_winners_cannot_change_proposals(self):
        def batches(signal):
            rule = PrototypeBank(self.y, 6)
            self.assertFalse(hasattr(rule, "observe"))
            rng = torch.Generator().manual_seed(423)

            def noise(n, k):
                return torch.randn(n, k, generator=rng, dtype=torch.double)

            return torch.stack([rule(self.chart, signal, noise)[2] for _ in range(24)])

        expected = batches(None)
        self.assertTrue(torch.equal(expected, batches(torch.full((80, 10), torch.nan))))
        self.assertFalse(torch.equal(expected[1], expected[2]))

    def test_rotation_schedule_by_measured_cosine(self):
        rule = PrototypeBank(self.y, 7)
        for step in range(24):
            d = rule.directions(self.pooled, lambda n, k: self.pooled.new_zeros(n, k))[:, :10]
            if step == 0:
                first = d
            expected = (1 - (.9 * min(1., step / 20))**2)**.5
            torch.testing.assert_close((first * d).sum(0), d.new_full((10,), expected))

    def test_gain_still_selects_the_winner(self):
        seed = 45
        initial, _ = core.fit(self.x, self.y, seed, max_births=0)
        design, chart = core.inputs(initial, core.pixels(self.x))
        target = F.one_hot(self.y, 10).double()
        _, residual, inv = core.readout(design, target)
        generator = torch.Generator().manual_seed(seed)

        def noise(n, k):
            return torch.randn(n, k, dtype=torch.double, generator=generator) / n**.5

        noise(196, core.SKETCH)
        a, _, candidates, _ = PrototypeBank(self.y, seed)(chart, None, noise)
        gains = core.gain(design, candidates, residual, inv)
        model, trace = ncn.fit_prototypes(self.x, self.y, seed, max_births=1)
        self.assertAlmostEqual(trace["trace"][0]["gain"], float(gains.max()))
        torch.testing.assert_close(model["nodes"][0]["a"][:, 0], a[:, int(gains.argmax())])

    def test_public_model_matches_logged_snapshots(self):
        ref, _, _, _ = run.fit(self.x, self.y, 5, "adjust", False)
        for cap in run.CAPS:
            model, trace = ncn.fit_prototypes(self.x, self.y, 5, max_births=cap)
            self.assertEqual(set(model), set(ncn.fit(self.x, self.y, max_births=0)[0]))
            self.assertEqual(trace["live"], len(ref[cap]["nodes"]))
            torch.testing.assert_close(ncn.scores(model, self.test), ncn.scores(ref[cap], self.test))

    def test_missing_classes_and_singular_scatter(self):
        for x in (torch.zeros_like(self.x), self.x[:2].repeat(40, 1, 1)):
            model, _ = ncn.fit_prototypes(x, self.y % 2, max_births=5)
            self.assertTrue(torch.isfinite(ncn.scores(model, self.test)).all())
        model, trace = ncn.fit_prototypes(self.x, self.y, max_births=0)
        self.assertEqual(trace["live"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        model, _ = ncn.fit_prototypes(self.x.cuda(), self.y.cuda(), seed=5, max_births=4)
        self.assertTrue(torch.isfinite(ncn.scores(model, self.test.cuda())).all())
