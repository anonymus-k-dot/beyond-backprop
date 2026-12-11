import unittest

import torch

import ncn
import spatial_ncn as spatial


class SpatialTests(unittest.TestCase):
    def test_visual_sites_match_peers_across_locations_and_exclude_self(self):
        # Opposite initial preferences within the first group. A singleton in the
        # second group has no eligible peer, and the fourth image has zero target.
        x, y, blank = [1., 0.], [0., 1.], [0., 0.]
        patches = torch.tensor([[[x, y, blank], [x, x, y], [y, x, y], [x, y, x]]])
        site = torch.tensor([0, 2, 0, 2]).reshape(1, 4, 1, 1)
        gap = torch.zeros(1, 4, 3, 1)
        gap[0, 1, 0, 0] = 2  # Both sites match x. Prefer site 1 on cost.
        target = torch.tensor([[[1.], [1.], [1.], [0.]]])
        groups = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1]), 2).T.float()
        diag = {}
        result = spatial.visual_sites(patches, site, gap, target, groups, diag)
        torch.testing.assert_close(result.flatten(), torch.tensor([1, 1, 0, 2]))
        self.assertEqual(diag["eligible_requests"], 2)
        self.assertEqual(diag["peer_cosine_sum_after"], 2)
        self.assertEqual(diag["ordered_positive_pairs"], 2)
        self.assertEqual(diag["pair_dot_sum_after"], 0)
        # Independent site permutations preserve matched content when the best
        # site is unique (or the inverse cost breaks the tie).
        order = torch.tensor([1, 0, 2])
        moved = spatial.visual_sites(patches[:, :, order], order[site], gap[:, :, order], target, groups)
        torch.testing.assert_close(order[moved], result)

    def test_blank_peers_leave_independent_choices_in_place(self):
        patches = torch.zeros(1, 2, 3, 2)
        site = torch.tensor([2, 1]).reshape(1, 2, 1, 1)
        target = torch.ones(1, 2, 1)
        actual = spatial.visual_sites(patches, site, torch.ones(1, 2, 3, 1), target, torch.ones(1, 2))
        torch.testing.assert_close(actual, site)

    def test_shared_site_minimizes_total_distance_for_positive_group_members(self):
        gen = torch.Generator().manual_seed(190)
        z, old = torch.randn(2, 4, 7, 9, 3, generator=gen, dtype=torch.double).unbind()
        target = torch.rand(4, 7, 3, generator=gen, dtype=torch.double)
        target[:, ::3, 1] = 0
        groups = torch.tensor([0, 0, 0, 1, 1, 2, 3])
        membership = torch.nn.functional.one_hot(groups, 5).T.double()
        u = spatial.pooled_preimage(z, old, target, membership)
        torch.testing.assert_close(ncn.crossing(z, u).amax(-2), target)
        limit = z.abs() + target.unsqueeze(-2)
        edge = torch.where(old >= 0, limit, -limit)
        clipped = old.clamp(-limit, limit)
        trials = []
        for s in range(9):
            face = clipped.clone()
            face[:, :, s] = torch.where(target > 0, edge[:, :, s], clipped[:, :, s])
            trials.append((face-old).square().sum(-2))
        for group in groups.unique():
            selected = groups == group
            optimum = torch.stack(trials)[:, :, selected].sum(2).amin(0)
            achieved = (u[:, selected]-old[:, selected]).square().sum((1, 2))
            torch.testing.assert_close(achieved, optimum)
        singletons = groups >= 2
        torch.testing.assert_close(u[:, singletons], spatial.pooled_preimage(z, old, target)[:, singletons])

    def test_rivals_exclude_true_label_and_permutation_preserves_counts(self):
        labels = torch.tensor([0, 1, 2, 0, 1, 2])
        scores = torch.tensor([[4., 3., 1.], [3., 2., 0.], [2., 1., 3.],
                               [5., 1., 4.], [0., 2., 4.], [0., 1., 2.]])
        groups = spatial.confusion_groups(labels, scores)
        permuted = spatial.confusion_groups(labels, scores, torch.arange(5, -1, -1))
        torch.testing.assert_close(groups.argmax(0), torch.tensor([1, 3, 6, 2, 5, 7]))
        torch.testing.assert_close(permuted.sum(1), groups.sum(1))
        torch.testing.assert_close(permuted.argmax(0) // 3, labels)
        self.assertFalse(torch.equal(groups, permuted))

    def test_projection_agrees_with_enumerating_every_face(self):
        g = torch.Generator().manual_seed(18)
        z, initial = torch.randn(2, 6, 9, 4, dtype=torch.double, generator=g).unbind()
        target = torch.rand(6, 4, dtype=torch.double, generator=g)
        target[::2] = 0
        initial[1] = 0  # Exercise ties between the two signs.
        actual = spatial.pooled_preimage(z, initial, target)
        torch.testing.assert_close(ncn.crossing(z, actual).amax(-2), target)
        limit = z.abs() + target[:, None]
        clipped = initial.clamp(-limit, limit)
        distances = []
        for site in range(9):
            for sign in (-1, 1):
                face = clipped.clone()
                face[:, site] = sign * limit[:, site]
                distances.append((face - initial).square().sum(-2))
        nearest = torch.stack(distances).amin(0)
        expected = torch.where(target > 0, nearest, (initial - clipped).square().sum(-2))
        torch.testing.assert_close((actual - initial).square().sum(-2), expected)

    def test_target_changes_shared_weights_and_surrogate_decreases(self):
        gen = torch.Generator().manual_seed(24)
        def draw(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=gen)
        x, a, initial = draw(4, 12, 9, 5), draw(4, 5, 3), draw(4, 5, 3)
        target = draw(4, 12, 3).relu()
        w, h = spatial.synthesize(x, a, initial, target, "pooled")
        other, _ = spatial.synthesize(x, a, initial, target.roll(1, 1), "pooled")
        self.assertGreater((w-other).norm().item(), 1e-4)
        flat = x.flatten(1, 2)
        z, old = [(flat @ k).reshape(4, 12, 9, 3) for k in (a, initial)]
        goal = spatial.pooled_preimage(z, old, target)
        new = (flat @ w).reshape_as(old)
        loss = (new-goal).square().mean((1, 2)) + ncn.INVERSE * (w-initial).square().sum(1)
        self.assertTrue((loss <= (old-goal).square().mean((1, 2)) + 1e-10).all())
        torch.testing.assert_close(h, ncn.crossing(z, new).amax(-2))

    def test_graph_replays_and_penalized_objective_decreases(self):
        x = torch.rand(40, 28, 28, generator=torch.Generator().manual_seed(33), requires_grad=True)
        model, trace = spatial.fit(x, torch.arange(40) % 10)
        objectives = [r["objective"] for r in trace if "objective" in r]
        self.assertGreater(len(objectives), 1)
        self.assertTrue(all(a > b for a, b in zip(objectives, objectives[1:])))
        seen = set()
        for node in model["nodes"]:
            self.assertTrue(set(node["parents"]) <= seen)
            seen.add(node["id"])
        output = spatial.scores(model, x)
        self.assertFalse(output.requires_grad)
        torch.testing.assert_close(output, torch.cat([spatial.scores(model, b) for b in x.split(7)]))


if __name__ == "__main__":
    unittest.main()
