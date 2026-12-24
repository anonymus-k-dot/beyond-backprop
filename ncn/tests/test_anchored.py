import unittest

import torch

import ncn
from ncn.experiments.feedback.diagnose import Diagnostic, fit
from ncn.src.anchored import AnchoredRotation


class AnchoredTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(390)
        self.x = torch.rand(80, 28, 28, generator=gen)
        self.y = torch.arange(80) % 10
        self.test = torch.rand(15, 28, 28, generator=gen)

    def test_public_predictions_match_independent_factorial_loop(self):
        for frozen, method in ((False, "anchor"), (True, "frozen")):
            reference, *_ = fit(self.x, self.y, 5, method, rule=Diagnostic(method, 5, self.y))
            for cap in (32, 128):
                model, trace = ncn.fit_anchored(self.x, self.y, 5, max_births=cap, freeze_probes=frozen)
                self.assertEqual(trace["live"], len(reference[cap]["nodes"]))
                torch.testing.assert_close(ncn.scores(model, self.test), ncn.scores(reference[cap], self.test))
                self.assertNotIn("initial", model)

    def test_only_probe_weights_change_after_first_request(self):
        class RecordProbe(AnchoredRotation):
            def probes(self, x, requests):
                self.requests = requests
                return super().probes(x, requests)

        chart = torch.cat([torch.ones(10, 1), torch.eye(10)], 1).double()
        first = torch.eye(10).double() - .1
        later = first.roll(1, 0)

        def noise(n, k):
            return chart.new_ones(n, k)

        for freeze in (False, True):
            rule = RecordProbe(13, "cpu", freeze_probes=freeze)
            a, *_ = rule(chart, first, noise)
            rule.observe(1, {"nodes": [dict(a=a[:, :1])]}, None)
            b, *_ = rule(chart, later, noise)
            torch.testing.assert_close(rule.requests[:, :10], (first if freeze else later).relu())
            torch.testing.assert_close(b[:, 1:10], a[:, 1:10])
            torch.testing.assert_close(rule.initial, first)

    def test_first_feature_and_unchanged_seed(self):
        original, _ = ncn.fit_rotated(self.x, self.y, 7, max_births=1)
        stable, _ = ncn.fit_anchored(self.x, self.y, 7, max_births=1)
        torch.testing.assert_close(ncn.scores(original, self.test), ncn.scores(stable, self.test))
        a, _ = ncn.fit_anchored(self.x, self.y, 7)
        b, _ = ncn.fit_anchored(self.x, self.y, 7)
        self.assertTrue(torch.equal(a["weights"], b["weights"]))

    def test_switch_uses_zero_neuron_errors_and_same_noise(self):
        class Switch(Diagnostic):
            def sources(self, residual, contrasts):
                self.calls = getattr(self, "calls", 0) + 1
                self.method = "current" if self.calls <= 32 else "anchor"
                return super().sources(residual, contrasts)

        rule = Switch("current", 5, self.y)
        reference, *_ = fit(self.x, self.y, 5, "delayed", rule=rule)
        self.assertGreater(rule.calls, 32)
        for cap in (32, 128):
            model, _ = ncn.fit_delayed(self.x, self.y, 5, max_births=cap)
            torch.testing.assert_close(ncn.scores(model, self.test), ncn.scores(reference[cap], self.test))
            self.assertNotIn("initial", model)

    def test_constant_inputs_and_empty_cap(self):
        for cap in (0, 16):
            model, trace = ncn.fit_anchored(torch.zeros_like(self.x), self.y, max_births=cap)
            self.assertEqual(trace["live"], 0)
            self.assertTrue(torch.isfinite(ncn.scores(model, self.test)).all())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        model, _ = ncn.fit_anchored(self.x.cuda(), self.y.cuda(), 1, max_births=5)
        self.assertTrue(torch.isfinite(ncn.scores(model, self.test.cuda())).all())
