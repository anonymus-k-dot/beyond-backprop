import unittest

import torch

from pctk import PCTK
from shared.baselines.mlp import DEV, forward
from shared.baselines.trials import BP, TK, TKSeq, ce_rows


class TrialTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(3)
        x = torch.randn(32, 785, generator=rng)
        x[:, -1] = 1
        self.data = dict(Xtr=x.to(DEV), ytr=(torch.arange(32) % 10).to(DEV))

    def test_all_methods_train_one_batch(self):
        for method in (PCTK, BP, TK, TKSeq):
            with self.subTest(method=method.__name__):
                trial = method(self.data, 8, 0, B=16)
                trial.step()
                self.assertEqual(trial.steps, 1)
                self.assertEqual(trial.sampler.examples, 16)
                self.assertTrue(all(torch.isfinite(p).all() for p in trial.params()))

    def test_merge_check_cannot_increase_batch_loss(self):
        trial = PCTK(self.data, 16, 1, B=32, merge_check=True)

        def loss():
            logits = forward(*trial.params(), self.data["Xtr"])[2]
            return torch.nn.functional.cross_entropy(logits, self.data["ytr"]).item()

        before = loss()
        trial.step()
        self.assertLessEqual(loss(), before + 1e-6)
        self.assertEqual(trial.decisions, 26)

    def test_counterfactual_losses_match_individual_evaluations(self):
        logits = self.data["Xtr"][:, :30].reshape(32, 3, 10)
        labels = self.data["ytr"]
        expected = torch.stack([torch.nn.functional.cross_entropy(z, labels) for z in logits.unbind(1)])
        torch.testing.assert_close(ce_rows(logits, labels), expected)
