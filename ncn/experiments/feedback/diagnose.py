"""Reconstruct the previous comparison and independently swap the two request inputs."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from ncn.experiments.construction import analyze as previous
from ncn.experiments.construction import run as study
from ncn.src import core, rotation

OUT = study.OUT.parent / "feedback"
FACTORS = ("current", "anchor", "probe", "frozen")
CONTROLS = ("within", "norm", "labels", "covariance")
CAPS = (32, 64, 128)


def save(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def requests(residual, contrasts):
    return torch.cat([residual, residual @ contrasts], dim=1).relu()


class Diagnostic(rotation.Rotation):
    def __init__(self, method, seed, labels, audit=False):
        super().__init__(seed, labels.device)
        self.target = F.one_hot(labels, 10).double()
        self.labels = labels
        self.method = method
        self.initial = None
        self.audit = audit
        self.stats = []
        self.shuffle = torch.Generator().manual_seed(seed + 6100000)

    def sources(self, residual, contrasts):
        initial = self.initial
        if self.method in FACTORS:
            first, now = requests(initial, contrasts), requests(residual, contrasts)
            return (first if self.method in ("anchor", "frozen") else now,
                    first if self.method in ("probe", "frozen") else now)
        if self.method == "within":
            order = torch.argsort(self.labels + torch.rand(len(residual), generator=self.shuffle))
            perm = torch.empty_like(order)
            perm[self.labels.argsort()] = order
            residual = residual[perm]
        elif self.method == "norm":
            residual = F.normalize(residual, dim=1) * initial.norm(dim=1, keepdim=True)
        elif self.method == "labels":
            residual = self.target - self.target.mean(0)
        else:
            raise ValueError(self.method)
        q = requests(residual, contrasts)
        return q, q

    def __call__(self, chart, residual, noise):
        if self.initial is None:
            self.initial = residual.clone()
        x = chart[:, 1:]
        contrasts = noise(10, 2)
        q, w = self.sources(residual, contrasts)
        u = F.normalize(x.T @ q, dim=0)
        if self.live:
            prior = torch.cat([-node["a"][1:] for node in self.live], dim=1)
            overlap = (prior.T @ u).abs().amax(0)
            direction = rotation.rotate(u, self.probes(x, w), overlap)
        else:
            overlap = u.new_zeros(core.PROPOSALS)
            direction = u
        if self.audit:
            mass = F.normalize(q[:, :10], p=1, dim=0)
            energy = F.normalize(w[:, :10].square(), p=1, dim=0)
            first = F.normalize(x.T @ self.initial.relu(), dim=0)
            self.stats.append(dict(
                matching_mass=float((mass * self.target).sum(0).mean()),
                matching_energy=float((energy * self.target).sum(0).mean()),
                effective_examples=float((1 / energy.square().sum(0).clamp_min(1e-12)).mean()),
                alignment=float((first * u[:, :10]).sum(0).mean()),
                rotation=float(overlap[:10].mean()), rms=float(residual.square().mean().sqrt())))
        return core.from_directions(chart, direction)


def fit(x, y, seed, method, fixed=False, rule=None):
    if rule is None:
        rule = study.Proposal(method, seed) if method == "covariance" else Diagnostic(method, seed, y, fixed)
    observe = rule.rotation.observe if isinstance(rule, study.Proposal) else rule.observe
    snapshots = {}

    def capture(step, model, weights):
        observe(step, model, weights)
        if step in CAPS:
            snapshots[step] = dict(model, nodes=model["nodes"].copy(), weights=weights)

    start = time.perf_counter()
    model, trace = core._fit(x, y, seed, max_births=128, fixed_width=fixed, proposal=rule, snapshot=capture)
    ms = 1000 * (time.perf_counter() - start)
    births = sum(step["accepted"] for step in trace["trace"])
    for cap in CAPS:
        snapshots.setdefault(cap, model)
    return snapshots, trace, births, ms, getattr(rule, "stats", [])


def measure(x, y, test, truth, seed, method, fixed=False, rule=None):
    models, trace, births, ms, stats = fit(x, y, seed, method, fixed, rule)
    start = 0
    for cap in CAPS:
        model = models[cap]
        live = len(model["nodes"])
        row = study.p1.metrics(core.scores(model, x), y, core.scores(model, test), truth,
                               model["weights"], core.READOUT, live)
        participation, nearest, late, high = study.diversity(model, test)
        row.update(method=method, cap=cap, track="fixed" if fixed else "normal", live=live,
                   births=min(births, cap), total=len(test), participation=participation, nearest=nearest,
                   late=late, high=high, fit_ms=round(ms, 3) if cap == 128 else "")
        if stats:
            for key in stats[0]:
                row[key] = float(np.mean([s[key] for s in stats[start:cap]]))
            row["mean_gain"] = float(np.mean([s["gain"] for s in trace["trace"][start:cap]]))
        start = cap
        yield row


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = previous.load()
    with (study.OUT / "selection.csv").open(newline="") as f:
        selection = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["width"])):
                     r["prediction_hash"] for r in csv.DictReader(f)}
    normal, fixed, matches = [], [], 0
    for name in study.splits.NAMES:
        for i, seed, pixels, labels, train, held in study.splits.pools(name):
            test, truth = pixels[held].float() / 255, labels[held]
            for n in study.p1.BUDGETS:
                ids = train[:n]
                x, y = pixels[ids].float() / 255, labels[ids]
                for exact, methods in ((False, FACTORS + CONTROLS), (True, FACTORS)):
                    for method in methods:
                        for r in measure(x, y, test, truth, seed, method, exact):
                            if method in ("current", "frozen") and (not exact or r["cap"] != 64):
                                key = "rotated" if method == "current" else "frozen"
                                ref = (selection[name, i, n, key, r["cap"]] if exact else
                                       old["fresh", name, i, n, key, "normal", r["cap"]]["prediction_hash"])
                                study.require(r["prediction_hash"] == ref, "Reconstruction failed")
                                matches += 1
                            (fixed if exact else normal).append(dict(dataset=name, block=i, labels=n, seed=seed, **r))
            if (i + 1) % 6 == 0:
                print(name, i + 1, "blocks", matches, "hashes matched", flush=True)
    study.require(matches == 600, "Incomplete replay")
    save(folder, "development.csv", normal)
    save(folder, "diagnostics.csv", fixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT.parent / "runs" / "feedback")
    run(parser.parse_args().folder)
