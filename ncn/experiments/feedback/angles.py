"""Separate the direction of the anchor from the amount of rotation."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .diagnose import OUT, core, measure, requests, rotation, save, study

VARIANTS = ("initial_angle", "initial_axis", "stronger", "compensate", "gated")


class AngleTrial(rotation.Rotation):
    def __init__(self, method, seed, labels):
        super().__init__(seed, labels.device)
        self.method = method
        self.target = F.one_hot(labels, 10)
        self.initial = None

    def __call__(self, chart, residual, noise):
        x = chart[:, 1:]
        if self.initial is None:
            self.initial = residual.clone()
        contrasts = noise(10, 2)
        q = requests(residual, contrasts)
        now = F.normalize(x.T @ q, dim=0)
        first = F.normalize(x.T @ requests(self.initial, contrasts), dim=0)
        if not self.live:
            return core.from_directions(chart, now)
        axis = first if self.method == "initial_axis" else now
        if self.method == "gated":
            # Suppress positive votes for the nine incorrect classes in the anchor only.
            votes = torch.cat([q[:, :10] * self.target, q[:, 10:]], dim=1)
            axis = F.normalize(x.T @ votes, dim=0)
        existing = torch.cat([-node["a"][1:] for node in self.live], 1)
        reference = first if self.method == "initial_angle" else now if self.method == "initial_axis" else axis
        strength = (existing.T @ reference).abs().amax(0).clamp_max(1)
        if self.method == "stronger":
            strength = strength.sqrt()
        if self.method == "compensate":
            similarity = (first * now).sum(0).clamp(-1, 1)
            strength = (1 - (1 - strength.square()) * similarity.square()).sqrt()
        directions = rotation.rotate(axis, self.probes(x, q), strength)
        return core.from_directions(chart, directions)


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for name in study.splits.NAMES:
        for i, seed, pixels, labels, ids, held in study.splits.pools(name):
            test, truth = pixels[held].float()/255, labels[held]
            for n in study.p1.BUDGETS:
                x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
                for method in VARIANTS:
                    rule = AngleTrial(method, seed, y)
                    for r in measure(x, y, test, truth, seed, method, rule=rule):
                        rows.append(dict(dataset=name, block=i, labels=n, seed=seed, **r))
        print(name, "complete", flush=True)
    save(folder, "angles.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT.parent / "runs" / "feedback")
    run(parser.parse_args().folder)
