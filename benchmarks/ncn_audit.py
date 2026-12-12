"""Fixed-state intervention and descriptive plots for the NCN benchmark."""
import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import ncn
from benchmarks import ncn_benchmark as bench


@torch.inference_mode()
def first_birth(x, y, seed, evaluation=None):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    def noise(rows, cols):
        return torch.randn(rows, cols, generator=gen, device=x.device, dtype=torch.float64) / rows**.5
    proj = noise(196, ncn.SKETCH)
    u = ncn.pixels(x) @ proj
    model = dict(projection=proj, mean=u.mean(0), scale=u.std(0, unbiased=False).clamp_min(.01))
    chart = ncn.scaffold(x, model)
    labels = F.one_hot(y, 10).double()
    readout, residual, inv = ncn.readout(chart, labels)
    gates = noise(chart.shape[1], ncn.PROPOSALS)
    z = chart @ gates
    initial = noise(chart.shape[1], ncn.PROPOSALS)
    projected = residual @ noise(10, ncn.PROPOSALS)
    t = (projected / ncn.rms(projected)).relu()
    synth = ncn.solve_birth(chart, z, initial, t)
    perm = torch.randperm(len(y), device=x.device, generator=gen)
    shuffled = ncn.solve_birth(chart, z, initial, t[perm])
    record = dict(relative_weight_change_on_shuffle=float((synth-shuffled).norm()/synth.norm()))
    if evaluation is not None:
        images, targets = evaluation
        test_chart = ncn.scaffold(images, model)
        test_labels = F.one_hot(targets, 10).double()
        baseline = test_chart @ readout
        record["baseline"] = prediction_metrics(baseline, test_labels, targets)
    for key, weights in (("noise", initial), ("synth", synth), ("shuffle", shuffled)):
        h = ncn.crossing(z, chart @ weights)
        scale = ncn.rms(h)
        gains = ncn.gain(chart, h/scale, residual, inv)
        record[key] = dict(target_mse=float((h-t).square().mean()), best_ridge_gain=float(gains.max()))
        if evaluation is not None:
            # Choose on training gain alone, then replay exactly one frozen feature.
            winner = int(gains.argmax())
            column = slice(winner, winner+1)
            train_feature = h[:, column] / scale[column]
            head, _, _ = ncn.readout(torch.cat((chart, train_feature), dim=1), labels)
            test_feature = ncn.crossing(test_chart @ gates[:, column], test_chart @ weights[:, column])
            scores = torch.cat((test_chart, test_feature / scale[column]), dim=1) @ head
            record[key].update(winner=winner, **prediction_metrics(scores, test_labels, targets))
    return record


def prediction_metrics(scores, labels, targets):
    return dict(test_error=float((scores-labels).square().sum(1).mean()),
                correct=int((scores.argmax(1) == targets).sum()), total=len(targets))


def main(out):
    audit, fixed_width, curves = [], [], {}
    for ds in ("fashion", "mnist"):
        train, test = bench.data(ds)
        indices = bench.pools(train.targets)
        for seed in range(3):
            for b in (8, 64):
                idx = indices[seed, :b].flatten()
                metrics = first_birth(train.data[idx].cuda().float()/255, train.targets[idx].cuda(), seed)
                audit.append(dict(dataset=ds, seed=seed, per_class=b, **metrics))
                row = bench.run_one("fixed_width", train, test, idx, seed, None)
                fixed_width.append(dict(dataset=ds, **row))
    rows = json.loads((out/"fashion.json").read_text())["runs"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    names = dict(ncn="NCN", raw="Raw joint patches", independent="Independent patches", cnn="Small CNN")
    for mode in bench.MAIN:
        values = np.array([[next(r["test_correct"]/100 for r in rows if r["mode"]==mode and
                                 r["seed"]==s and r["per_class"]==b) for b in bench.BUDGETS] for s in range(5)])
        mean = values.mean(0)
        curves[mode] = dict(mean=mean.tolist(), primary=float(mean.mean()),
                            primary_by_seed=values.mean(1).tolist())
        ax.plot(bench.BUDGETS, mean, marker="o", label=names[mode])
    ax.set_xscale("log", base=2)
    ax.set_xticks(bench.BUDGETS, labels=[str(b) for b in bench.BUDGETS])
    ax.set(xlabel="Labeled examples per class", ylabel="Test accuracy (%)",
           title="Fashion-MNIST with a fixed label budget")
    ax.legend(frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"fashion_accuracy.png", dpi=170)
    plt.close(fig)
    (out/"audit.json").write_text(json.dumps(dict(first_birth=audit, fixed_width=fixed_width, fashion_curves=curves),
                                                   indent=2)+"\n", encoding="utf8")
    for field in ("target_mse", "best_ridge_gain"):
        print(field, {k:statistics.mean(r[k][field] for r in audit) for k in ("noise","synth","shuffle")})
    print("relative incoming-weight change on shuffle",
          statistics.mean(r["relative_weight_change_on_shuffle"] for r in audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=bench.OUT)
    main(parser.parse_args().out)
