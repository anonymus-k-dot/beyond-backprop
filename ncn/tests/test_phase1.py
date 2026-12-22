import unittest

import torch

from ncn.experiments.phase1 import run
from ncn.src import core


class PhaseOneTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(41)
        self.x = torch.rand(80, 28, 28, generator=rng)
        self.y = torch.arange(80) % 10
        self.held = torch.rand(17, 28, 28, generator=rng)

    def test_prefixes_match_standalone_training(self):
        models = run.trajectory(self.x, self.y, 9, "ncn")
        for cap, (model, births) in models.items():
            ordinary, trace = core.fit(self.x, self.y, 9, max_births=cap)
            self.assertEqual(sum(step["accepted"] for step in trace["trace"]), births)
            self.assertEqual(len(model["nodes"]), trace["live"])
            torch.testing.assert_close(core.scores(model, self.held), core.scores(ordinary, self.held))

    def test_controls_have_same_start_and_fixed_capacity(self):
        starts = []
        for method in run.GROWTH:
            models = run.trajectory(self.x, self.y, 42, method, fixed=True, caps=(0, 1, 32))
            starts.append(models[0][0]["projection"])
            self.assertEqual(len(models[32][0]["nodes"]), 32)
            if method == "ncn":
                first = core.scores(models[1][0], self.held)
            if method == "frozen":
                torch.testing.assert_close(first, core.scores(models[1][0], self.held))
        for initial in starts:
            torch.testing.assert_close(starts[0], initial)

    def test_frozen_uses_initial_errors_and_shuffling_only_changes_rows(self):
        chart = torch.eye(20, dtype=torch.double)
        initial = torch.arange(200, dtype=torch.double).reshape(20, 10)
        current = initial.flip(1)

        def noise(rows, cols):
            return torch.ones(rows, cols, dtype=torch.double)

        frozen = run.proposal_for("frozen", 45)
        frozen(chart, initial, noise)
        for a, b in zip(frozen(chart, current, noise), core.propose(chart, initial, noise)):
            torch.testing.assert_close(a, b)
        shuffled = run.proposal_for("shuffled", 45)
        generator = torch.Generator().manual_seed(1000045)
        for _ in range(2):
            perm = torch.randperm(20, generator=generator)
            for a, b in zip(shuffled(chart, current, noise), core.propose(chart, current[perm], noise)):
                torch.testing.assert_close(a, b)

    def test_ridge_tuning_is_independent_of_held_out_set(self):
        _, predictions, weights, penalty = run.direct_ridge(self.x, self.y, self.held)
        _, subset, again, chosen = run.direct_ridge(self.x, self.y, self.held[:3])
        self.assertEqual(penalty, chosen)
        torch.testing.assert_close(weights, again)
        torch.testing.assert_close(predictions[:3], subset)

    def test_stopping_carries_final_model_forward(self):
        for model, births in run.trajectory(torch.zeros_like(self.x), self.y, 2, "ncn").values():
            self.assertEqual(births, 0)
            self.assertEqual(len(model["nodes"]), 0)

    def test_first_ten_proposals_at_80_are_class_mean_directions(self):
        model, _ = core.fit(self.x, self.y, max_births=0)
        base, chart = core.inputs(model, core.pixels(self.x))
        target = torch.nn.functional.one_hot(self.y, 10).double()
        _, residual, _ = core.readout(base, target)
        torch.testing.assert_close(residual.relu(), .9 * target)
        a, _, _, _ = core.propose(chart, residual, lambda n, k: chart.new_ones(n, k))
        means = torch.stack([chart[self.y == j, 1:].mean(0) for j in range(10)], dim=1)
        torch.testing.assert_close(-a[1:, :10], torch.nn.functional.normalize(means, dim=0))
