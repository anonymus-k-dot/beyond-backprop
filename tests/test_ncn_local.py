import unittest

import torch
import torch.nn.functional as F

import ncn
from benchmarks.ncn_local import ridge
from ncn.local import chart, similarities


class PatchPrototypeTests(unittest.TestCase):
    def test_feature_replay_matches_individual_crossings(self):
        rng = torch.Generator().manual_seed(12)
        x = torch.rand(40, 28, 28, generator=rng)
        y = torch.arange(40) % 10
        model, info = ncn.fit_patches(x, y, 4, max_births=4)
        self.assertGreater(info["live"], 0)
        self.assertEqual(info["parent_edges"], 0)
        values = similarities(x, model["templates"])
        torch.testing.assert_close(model["center"], values.mean(0))
        base = chart(values, model["center"])
        columns = [ncn.crossing(base @ node["a"], base @ node["d"]) / node["scale"]
                   for node in model["nodes"]]
        design = torch.cat([base[:, :1], *columns], 1)
        weights, _, _ = ncn.readout(design, F.one_hot(y, 10).double())
        torch.testing.assert_close(model["weights"], weights)
        torch.testing.assert_close(ncn.scores(model, x), design @ weights)
        self.assertFalse(ncn.scores(model, x).requires_grad)

    def test_no_birth_returns_intercept(self):
        x = torch.rand(20, 28, 28, generator=torch.Generator().manual_seed(9))
        model, _ = ncn.fit_patches(x, torch.arange(20) % 10, 1, max_births=0)
        torch.testing.assert_close(ncn.scores(model, x), torch.full((20, 10), .1, dtype=torch.float64))

    def test_dual_ridge_matches_primal_with_free_intercept(self):
        rng = torch.Generator().manual_seed(4)
        x = torch.randn(20, 32, generator=rng, dtype=torch.float64)
        y = torch.randn(20, 3, generator=rng, dtype=torch.float64)
        z = torch.randn(5, 32, generator=rng, dtype=torch.float64)
        design = torch.cat((torch.ones_like(x[:, :1]), x), 1)
        weights, _, _ = ncn.readout(design, y)
        self.assertAlmostEqual(ncn.READOUT * len(x), .6)
        torch.testing.assert_close(ridge(x, y, z), weights[:1] + z @ weights[1:])
