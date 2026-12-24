"""Equal dataset weights and paired resampling of complete training blocks."""
import csv

import numpy as np

from .diagnose import CAPS, study


def read(path, counts, methods, fixed=False):
    table = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["track"] != ("fixed" if fixed else "normal"):
                continue
            for k in ("block", "seed", "cap", "births", "live", "hits", "labels", "train_hits", "total"):
                row[k] = int(row[k])
            key = tuple(row[k] for k in ("dataset", "block", "labels", "method", "cap"))
            study.require(key not in table and 0 <= row["live"] <= row["births"] <= row["cap"], str(key))
            study.require((row["track"] == "fixed") == fixed and (not fixed or row["live"] == row["cap"]),
                          "Unexpected growth track")
            study.require(0 <= row["hits"] <= row["total"] and 0 <= row["train_hits"] <= row["labels"], "Hits")
            row["accuracy"] = 100 * row["hits"] / row["total"]
            row["train"] = 100 * row["train_hits"] / row["labels"]
            row["support"] = 100 * float(row.get("effective_examples", 0)) / row["labels"]
            table[key] = row
    expected = 0
    for name, count in counts.items():
        for block in range(count):
            for n in study.p1.BUDGETS:
                ref = table[name, block, n, methods[0], 32]
                for method in methods:
                    last = None
                    for cap in CAPS:
                        curr = table[name, block, n, method, cap]
                        study.require(curr["total"] == ref["total"] and curr["seed"] == ref["seed"], "Pairing")
                        if last:
                            # In forced growth only the ridge part must decrease.
                            allowance = study.core.NODE_COST * (cap - last["cap"]) if fixed else 0.
                            study.require(float(curr["objective"]) <= float(last["objective"]) + allowance + 1e-9, "Loss")
                            if last["births"] < last["cap"]:
                                study.require(last["prediction_hash"] == curr["prediction_hash"], "Restart")
                        last = curr
                        expected += 1
    study.require(len(table) == expected, "Extra rows")
    return Study(table, counts)


class Study:
    def __init__(self, table, counts):
        self.table, self.counts = table, counts
        rng = np.random.default_rng(9151)
        self.draws = [rng.integers(n, size=(20000, n)) for n in counts.values()]

    def groups(self, method, field="accuracy", cap=128):
        return [np.array([[float(self.table[name, i, n, method, cap][field]) for n in study.p1.BUDGETS]
                          for i in range(size)]) for name, size in self.counts.items()]

    def mean(self, method, field="accuracy", cap=128):
        return float(np.mean([g.mean() for g in self.groups(method, field, cap)]))

    def contrast(self, weights, field="accuracy", cap=128, confidence=.95):
        arms = [self.groups(k, field, cap) for k in weights]
        paired = [sum(w * g for w, g in zip(weights.values(), batch)) for batch in zip(*arms)]
        draws = np.mean([g.mean(axis=1)[ix].mean(axis=1) for g, ix in zip(paired, self.draws)], axis=0)
        tail = (1 - confidence) / 2
        low, high = np.quantile(draws, [tail, 1-tail])
        return float(np.mean([g.mean() for g in paired])), float(low), float(high)

    def difference(self, a, b, field="accuracy", cap=128, confidence=.95):
        return self.contrast({a: 1, b: -1}, field, cap, confidence)


def interval(est):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(*est)
