import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import ncn
from ncn_guarded import feature_factor, held_statistics, propose_batch
from ncn_guarded_benchmark import first_model


class GuardedTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(8)
        self.design = torch.randn(80, 33, generator=rng, dtype=torch.float64)
        self.design[:, 0] = 1
        self.labels = torch.arange(80) % 10
        self.y = F.one_hot(self.labels, 10).double()
        self.build = torch.arange(80) < 60
        self.images = torch.rand(80, 28, 28, generator=rng)
        self.chart = ncn.prototype_chart(self.images, ncn.pixels(self.images).mean(0))

    def proposals(self, labels):
        return propose_batch(self.design, labels, self.chart, {}, self.build,
                             torch.Generator().manual_seed(1), "guarded_prototype")

    def test_held_labels_do_not_enter_proposal_or_provisional_readout(self):
        changed = self.y.clone()
        changed[~self.build] = changed[~self.build].roll(1, 1)
        normal, altered = self.proposals(self.y), self.proposals(changed)
        for key in ("a", "d", "scale", "w", "projection", "slope", "gain"):
            torch.testing.assert_close(normal[key], altered[key])

    def test_shrunken_readout_matches_explicit_held_refits(self):
        batch = self.proposals(self.y)
        held = ~self.build
        dot, energy = held_statistics(batch, self.design, self.y, held)
        base_error = self.y[held] - self.design[held] @ batch["w"]
        for j in (1, 11):
            for alpha in (0., .2, 1.):
                factor = feature_factor(batch["schur"][j], alpha)
                feature = batch["column"][:, j:j+1] * factor
                enlarged = torch.cat((self.design, feature), 1)
                w, _, _ = ncn.readout(enlarged[self.build], self.y[self.build])
                error = self.y[held] - enlarged[held] @ w
                actual = base_error.square().sum() - error.square().sum()
                torch.testing.assert_close(actual, 2*alpha*dot[j] - alpha**2*energy[j])

    def test_saved_graph_replays_first_admitted_model_and_handles_vetoes(self):
        for variant in ncn.GUARDED_VARIANTS:
            with patch.object(ncn, "MAX_BIRTHS", 3):
                model, stats = ncn.fit(self.images, self.labels, 0, variant)
            prefix = first_model(model, self.images, self.labels)
            rounds = model["nodes"][0]["id"]+1 if model["nodes"] else 3
            with patch.object(ncn, "MAX_BIRTHS", rounds):
                replay, _ = ncn.fit(self.images, self.labels, 0, variant)
            torch.testing.assert_close(ncn.scores(prefix, self.images), ncn.scores(replay, self.images))
            for row in stats["trace"]:
                if row["accepted"] and variant.startswith("guarded"):
                    self.assertGreaterEqual(row["positive_folds"], 3)
                    self.assertGreater(row["fold_gain"], ncn.NODE_COST)
                    self.assertTrue(0 < row["alpha"] <= 1)
