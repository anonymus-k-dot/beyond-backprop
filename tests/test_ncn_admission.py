import unittest

import numpy as np
import torch
import torch.nn.functional as F

import ncn
from benchmarks import ncn_admission as admission


class AdmissionTests(unittest.TestCase):
    def test_reserved_rows_are_disjoint_and_balanced(self):
        labels = np.tile(np.arange(10), 300)
        used = np.arange(400).reshape(2, 20, 10)
        reserved = admission.reserve(labels, used)
        self.assertEqual(len(np.unique(reserved)), 2500)
        self.assertFalse(np.intersect1d(used, reserved).size)
        np.testing.assert_array_equal(np.bincount(labels[reserved]), np.full(10, 250))

    def test_changing_held_labels_cannot_change_current_proposal_or_readouts(self):
        rng = torch.Generator().manual_seed(7)
        base = torch.randn(80, 33, dtype=torch.float64, generator=rng)
        base[:, 0] = 1
        labels = torch.arange(80) % 10
        folds = admission.fold_ids(labels, 0)
        for fold in range(4):
            self.assertTrue(torch.equal(labels[folds == fold].bincount(), torch.full((10,), 2)))
        build = folds != 0
        altered = labels.clone()
        altered[~build] = (altered[~build]+1) % 10
        def proposal(y):
            gen = torch.Generator().manual_seed(11)
            def noise(i, j):
                return torch.randn(i, j, dtype=torch.float64, generator=gen) / i**0.5
            return admission.candidate(base, {}, base, F.one_hot(y, 10).double(),
                                       build, noise, "ncn", 0, 0)
        first, second = proposal(labels), proposal(altered)
        for key in ("a", "d", "scale"):
            torch.testing.assert_close(first[0][key], second[0][key])
        for a, b in zip(first[1:], second[1:]):
            torch.testing.assert_close(a, b)

    def test_admissions_match_both_gates_and_final_full_budget_refit(self):
        rng = torch.Generator().manual_seed(21)
        x = torch.rand(80, 28, 28, generator=rng)
        y = torch.arange(80) % 10
        m, trace = admission.fit_rotated(x, y, 0, "fixed_width", True, admission.fold_ids(y, 0))
        self.assertEqual([row["fold"] for row in trace], list(range(4))*8)
        accepted = [i for i,r in enumerate(trace)
                    if min(r["ridge_gain"],r["held_mse_gain"]) > ncn.NODE_COST]
        self.assertEqual(accepted, [node["id"] for node in m["nodes"]])
        base = ncn.scaffold(x, m)
        cache = {}
        for node in m["nodes"]:
            chart = ncn.chart_for(base, cache, node["parents"])
            cache[node["id"]] = ncn.crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]
        w, _, _ = ncn.readout(ncn.chart_for(base, cache, list(cache)), F.one_hot(y,10).double())
        torch.testing.assert_close(w, m["weights"])


if __name__ == "__main__":
    unittest.main()
