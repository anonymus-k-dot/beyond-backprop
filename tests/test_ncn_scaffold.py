import unittest

import torch
from torch.nn import functional as F

import ncn
from benchmarks.ncn_scaffold import centroid_scores, grow_without_sketch


class ScaffoldTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(19)
        self.x = torch.rand(80, 28, 28, generator=rng)
        self.held = torch.rand(9, 28, 28, generator=rng)
        y = torch.arange(80) % 10
        self.target = F.one_hot(y, 10).double()
        self.flat, _ = ncn.fit(self.x, y, 5, "flat_graph_prototype")

    def test_disabled_sketch_leaves_intercept_and_prototype_features(self):
        before = ncn.scores(self.flat, self.held)
        bare = grow_without_sketch(self.flat, self.x, self.target, 5)
        torch.testing.assert_close(ncn.scores(self.flat, self.held), before)
        self.assertTrue(bare["nodes"])
        self.assertTrue(all(not node["parents"] for node in bare["nodes"]))
        for images in (self.x, self.held):
            base = ncn.scaffold(images, bare)
            self.assertTrue((base[:, 0] == 1).all())
            self.assertEqual(base[:, 1:].count_nonzero(), 0)
        self.assertEqual(bare["weights"][1:1+ncn.SKETCH].count_nonzero(), 0)

    def test_centroid_normalization_does_not_use_evaluation_batch(self):
        def predict(images):
            return centroid_scores(self.flat, self.x, self.target, images)

        torch.testing.assert_close(predict(self.held), torch.cat([predict(x) for x in self.held.split(3)]))
