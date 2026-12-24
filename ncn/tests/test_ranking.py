import unittest

import torch

import ncn
from ncn.experiments.ranking import run
from ncn.src import core


class RankingTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(41)
        self.x = torch.rand(80, 28, 28, generator=gen)
        self.y = torch.arange(80) % 10
        self.test = torch.rand(16, 28, 28, generator=gen)

    def test_labels_are_frozen_when_initial_model_is_intercept_only(self):
        for n in (67, 80):
            args = self.x[:n], self.y[:n], 6
            a, _ = ncn.fit_labels(*args, sketch_strength=0)
            b, _ = ncn.fit_anchored(*args, sketch_strength=0, freeze_probes=True)
            torch.testing.assert_close(ncn.scores(a, self.test), ncn.scores(b, self.test))

    def test_proposals_ignore_residuals_and_bank_ignores_winners(self):
        initial, _ = core.fit(self.x, self.y, 9, max_births=0)
        _, chart = core.inputs(initial, core.pixels(self.x))
        for method in ("labels", "bank", "images"):
            def draw(residual, column):
                rule = run.proposal(method, 9, self.y)
                rng = torch.Generator().manual_seed(200)

                def noise(n, k):
                    return torch.randn(n, k, dtype=chart.dtype, generator=rng) / n**.5

                result = []
                for _ in range(5):
                    a, _, candidates, _ = rule(chart, residual, noise)
                    result.append(candidates)
                    if method == "labels":
                        rule.observe(1, {"nodes": [{"a": a[:, column:column+1]}]}, None)
                return torch.stack(result)

            first = draw(None, 0)
            second = draw(torch.full((80, 10), torch.nan), 0)
            self.assertTrue(torch.equal(first, second))
            self.assertFalse(torch.equal(first[1], first[2]))
            if method == "labels":
                self.assertFalse(torch.equal(first, draw(None, 1)))
            else:
                self.assertFalse(hasattr(run.proposal(method, 9, self.y), "observe"))

    def test_image_bank_blind_to_labels(self):
        chart = torch.cat([torch.ones(80, 1), core.pixels(self.x)], dim=1)
        a = run.proposal("images", 2, self.y)
        b = run.proposal("images", 2, self.y.roll(1))
        for _ in range(3):
            self.assertTrue(torch.equal(a(chart, None, None)[2], b(chart, None, None)[2]))

    def test_fixed_selection_control_matches_ordinary_current_ranking(self):
        for source in ("images", "bank"):
            ref = run.control(self.x, self.y, 14, source + "_current")
            actual, _, _, _ = run.fit(self.x, self.y, 14, source, fixed=True)
            for cap in run.CAPS:
                self.assertEqual(len(actual[cap]["nodes"]), cap)
                torch.testing.assert_close(ncn.scores(actual[cap], self.test), ncn.scores(ref[cap], self.test))

    def test_normal_checkpoints_match_public_fit(self):
        for method, fit, kwargs in (("bank", ncn.fit_bank, {}), ("images", ncn.fit_bank, {"use_labels": False}),
                                    ("labels", ncn.fit_labels, {})):
            actual, _, _, timed = run.fit(self.x, self.y, 15, method)
            self.assertLessEqual(timed[0], 128)
            for cap in (32, 128):
                model, _ = fit(self.x, self.y, 15, max_births=cap, **kwargs)
                self.assertNotIn("target", model)
                torch.testing.assert_close(ncn.scores(actual[cap], self.test), ncn.scores(model, self.test))

    def test_constant_images_stop_and_predict_finite_scores(self):
        for fit in (ncn.fit_labels, ncn.fit_bank):
            model, trace = fit(torch.zeros_like(self.x), self.y)
            self.assertEqual(trace["live"], 0)
            self.assertTrue(torch.isfinite(ncn.scores(model, self.test)).all())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        for fit in (ncn.fit_labels, ncn.fit_bank):
            model, _ = fit(self.x.cuda(), self.y.cuda(), 9, max_births=5)
            self.assertTrue(torch.isfinite(ncn.scores(model, self.test.cuda())).all())
