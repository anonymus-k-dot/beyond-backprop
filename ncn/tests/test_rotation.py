import unittest

import torch
from torch.nn.functional import normalize

import ncn
from ncn.experiments.construction.run import fit_path
from ncn.experiments.construction.selection import path
from ncn.experiments.construction.analyze import load, report, OUT
from ncn.src import core, rotation


class RotationTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(174)
        self.x = torch.rand(80, 28, 28, generator=rng)
        self.y = torch.arange(80) % 10
        self.held = torch.rand(23, 28, 28, generator=rng)

    def test_rotation_geometry_and_parallel_fallback(self):
        anchors = torch.eye(4, dtype=torch.double)
        probes = anchors + anchors.roll(1, 0)
        probes[:, -1] = anchors[:, -1]
        s = torch.tensor([0., .6, 1., 1.], dtype=torch.double)
        directions = rotation.rotate(anchors, probes, s)
        torch.testing.assert_close(directions.norm(dim=0), torch.ones_like(s))
        torch.testing.assert_close(directions.diag(), s.new_tensor([1., .8, 0., 1.]))

    def test_probes_exclude_examples_with_no_request(self):
        x = torch.eye(5, dtype=torch.double)
        q = torch.zeros(5, core.PROPOSALS, dtype=torch.double)
        q[1:3] = 1
        probes = rotation.Rotation(30, "cpu").probes(x, q)
        self.assertEqual(int(probes[[0, 3, 4]].count_nonzero()), 0)
        self.assertEqual(int(probes[1:3].count_nonzero()), 2 * core.PROPOSALS)

    def test_acceptance_and_pruning_update_the_reference_directions(self):
        chart = torch.cat([torch.ones(4, 1), torch.eye(4)], 1).double()
        residual = torch.eye(4, 10).double()
        rule = rotation.Rotation(1, "cpu")
        nodes = []
        rule.observe(0, {"nodes": nodes}, None)

        def noise(n, k):
            return torch.ones(n, k, dtype=torch.double)

        first = rule(chart, residual, noise)[0]
        nodes.append(dict(a=first[:, 10:11]))
        second = rule(chart, residual, noise)[0]
        self.assertLess(float((first[1:, 10] @ second[1:, 10]).abs()), 1e-7)
        nodes.clear()
        torch.testing.assert_close(first, rule(chart, residual, noise)[0])

    def test_public_fit_matches_experiment_and_preserves_first_feature(self):
        for cap, births, model, _ in fit_path(self.x, self.y, 7, "rotated", False):
            actual, trace = ncn.fit_rotated(self.x, self.y, 7, max_births=cap)
            self.assertEqual(sum(s["accepted"] for s in trace["trace"]), births)
            self.assertEqual(trace["sketch_strength"], 0.)
            torch.testing.assert_close(ncn.scores(actual, self.held), ncn.scores(model, self.held))
        original, _ = ncn.fit(self.x, self.y, 7, max_births=1)
        first, _ = ncn.fit_rotated(self.x, self.y, 7, max_births=1)
        torch.testing.assert_close(first["nodes"][0]["a"], original["nodes"][0]["a"])

    def test_seeded_repeat_is_independent_of_global_rng(self):
        first, _ = ncn.fit_rotated(self.x, self.y, 4)
        torch.rand(11)
        again, _ = ncn.fit_rotated(self.x, self.y, 4)
        self.assertTrue(torch.equal(ncn.scores(first, self.held), ncn.scores(again, self.held)))
        for node in first["nodes"]:
            direction = node["a"][1:]
            torch.testing.assert_close(direction, normalize(direction, dim=0))

    def test_constant_input_and_zero_cap_are_finite(self):
        for cap in (0, 16):
            model, trace = ncn.fit_rotated(torch.zeros_like(self.x), self.y, max_births=cap)
            self.assertEqual(trace["live"], 0)
            self.assertTrue(torch.isfinite(ncn.scores(model, self.held)).all())

    @torch.inference_mode()
    def test_selection_control_branches_only_after_32(self):
        baseline = dict(path(self.x, self.y, 5, "rotated"))
        for method in ("late_mispaired", "late_rank_mispaired"):
            changed = dict(path(self.x, self.y, 5, method))
            torch.testing.assert_close(baseline[32]["weights"], changed[32]["weights"])
            self.assertFalse(torch.equal(baseline[128]["weights"], changed[128]["weights"]))

    def test_archived_table_recomputes(self):
        self.assertEqual(report(load()), (OUT / "tables.md").read_text(encoding="utf8"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_round_trip(self):
        model, trace = ncn.fit_rotated(self.x.cuda(), self.y.cuda(), 2, max_births=4)
        self.assertEqual(trace["live"], 4)
        self.assertTrue(torch.isfinite(ncn.scores(model, self.held.cuda())).all())
