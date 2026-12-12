import unittest

import torch

import ncn


class NCNTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(57)

    def noise(self, *shape):
        return torch.randn(*shape, dtype=torch.float64, generator=self.gen)

    def test_crossing_preimage_and_lipschitz_bound(self):
        z, b, u = self.noise(3, 120).unbind()
        t = u.relu()
        h = ncn.preimage(z, b, t)
        torch.testing.assert_close(ncn.crossing(z, b), (z+b).relu() + (z-b).relu() - 2*z.relu())
        torch.testing.assert_close(ncn.crossing(z, h), t)
        self.assertTrue(torch.all((ncn.crossing(z, b)-t).abs() <= (b-h).abs()+1e-12))

    def test_residual_changes_incoming_weights_with_fixed_noise(self):
        chart, z, b = self.noise(80, 9), self.noise(80, 3), self.noise(9, 3)
        t = self.noise(80, 3).relu()
        d = ncn.solve_birth(chart, z, b, t)
        other = ncn.solve_birth(chart, z, b, t.roll(1, 0))
        self.assertGreater(float((d-other).norm()), 1e-4)
        goal = ncn.preimage(z, chart @ b, t)
        def surrogate(weights):
            return (chart @ weights - goal).square().sum()/len(chart) + ncn.INVERSE*(weights-b).square().sum()
        self.assertLess(float(surrogate(d)), float(surrogate(b)))
        new = chart @ d
        true_distance = (new - ncn.preimage(z, new, t)).square().sum()/len(chart)
        self.assertLessEqual(float(true_distance + ncn.INVERSE*(d-b).square().sum()),
                             float(surrogate(b)) + 1e-10)

    def test_gain_and_deletion_agree_with_full_refits(self):
        f = self.noise(50, 8)
        f[:, 0] = 1
        y, h = self.noise(50, 3), self.noise(50, 1)
        def objective(weights, err):
            return err.square().sum()/len(err) + ncn.READOUT * weights[1:].square().sum()
        w, r, inv = ncn.readout(f, y)
        extended, e, new_inv = ncn.readout(torch.cat([f, h], 1), y)
        delta = objective(w, r) - objective(extended, e)
        torch.testing.assert_close(ncn.gain(f, h, r, inv)[0], delta)
        torch.testing.assert_close(extended[-1].square().sum()/new_inv[-1,-1], delta)

    def test_parent_is_protected_even_when_its_readout_is_zero(self):
        nodes = [dict(id=0, parents=[]), dict(id=1, parents=[0])]
        w = torch.zeros(ncn.SKETCH+3, 2)
        w[-1] = 1
        self.assertEqual(ncn.removable(nodes, w, torch.eye(len(w))), (1, 2.0))

    def test_superseded_leaf_can_pay_for_birth_and_later_dissolve(self):
        n = 64
        phase = 2 * torch.pi * torch.arange(n, dtype=torch.float64) / n
        base = torch.zeros(n, ncn.SKETCH+1, dtype=torch.float64)
        base[:, 0] = 1
        g = (1 + phase.cos())[:, None]
        h = (1 + .45*phase.cos() + (1-.45**2)**.5*phase.sin())[:, None]
        y = g.clone()
        design = base
        for feature in (h, g):
            _, residual, inv = ncn.readout(design, y)
            self.assertGreater(float(ncn.gain(design, feature, residual, inv)), ncn.NODE_COST)
            design = torch.cat([design, feature], 1)
        w, _, inv = ncn.readout(design, y)
        leaf, cost = ncn.removable([dict(id=0, parents=[]), dict(id=1, parents=[])], w, inv)
        self.assertEqual(leaf, 0)
        self.assertLess(cost, ncn.NODE_COST)

    def test_replay_and_monotone_construction(self):
        x = self.noise(90, 28, 28).float()
        y = torch.arange(len(x)) % 10
        model, info = ncn.fit(x, y, 3)
        a = ncn.scores(model, x)
        b = torch.cat([ncn.scores(model, chunk) for chunk in x.split(17)])
        torch.testing.assert_close(a, b)
        objectives = [row["objective"] for row in info["trace"] if row["accepted"]]
        self.assertTrue(objectives)
        self.assertTrue(all(i > j for i, j in zip(objectives, objectives[1:])))
        self.assertFalse(a.requires_grad)

    def test_graph_prototypes_preserve_the_first_flat_birth(self):
        x = self.noise(80, 28, 28).float()
        y = torch.arange(80) % 10
        flat, _ = ncn.fit(x, y, 7, "prototype", max_births=1)
        for mode in ("recursive_prototype", "flat_graph_prototype", "random_parent_prototype"):
            model, stats = ncn.fit(x, y, 7, mode, max_births=1)
            self.assertEqual(stats["live"], 1)
            self.assertEqual(stats["parent_edges"], 0)
            torch.testing.assert_close(model["nodes"][0]["a"], flat["nodes"][0]["a"])
            torch.testing.assert_close(ncn.scores(model, x), ncn.scores(flat, x))

    def test_recursive_prototypes_replay_frozen_parent_statistics(self):
        x = self.noise(80, 28, 28).float()
        y = torch.arange(80) % 10
        model, stats = ncn.fit(x, y, 2, "recursive_prototype")
        self.assertGreater(stats["depth"], 1)
        self.assertGreater(stats["parent_edges"], 0)
        pixel_chart = ncn.prototype_chart(x, model["pixel_mean"])
        cache = {}
        for node in model["nodes"]:
            chart = pixel_chart
            parents = node["parents"]
            self.assertLessEqual(len(parents), ncn.MAX_PARENTS)
            self.assertTrue(all(p in cache and p < node["id"] for p in parents))
            if parents:
                responses = torch.cat([cache[p] for p in parents], dim=1)
                torch.testing.assert_close(node["parent_mean"], responses.mean(0))
                chart = ncn.joint_chart(pixel_chart, responses, node["parent_mean"])
                torch.testing.assert_close(chart[:, 1:].norm(dim=1), torch.ones(len(x), dtype=chart.dtype))
            cache[node["id"]] = ncn.crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]
        design = ncn.chart_for(ncn.scaffold(x, model), cache, list(cache))
        w, _, _ = ncn.readout(design, torch.nn.functional.one_hot(y, 10).double())
        torch.testing.assert_close(w, model["weights"])
        objectives = [step["objective"] for step in stats["trace"] if step["accepted"]]
        self.assertTrue(all(a > b for a, b in zip(objectives, objectives[1:])))
        unseen = self.noise(17, 28, 28).float()
        scores = ncn.scores(model, unseen)
        torch.testing.assert_close(scores, torch.cat([ncn.scores(model, part) for part in unseen.split(4)]))
        for node in model["nodes"]:
            if node["parents"]:
                node["a"] = node["a"].clone()
                node["a"][-len(node["parents"]):] = 0
        self.assertGreater(float((ncn.scores(model, unseen) - scores).norm()), 1e-6)


if __name__ == "__main__":
    unittest.main()
