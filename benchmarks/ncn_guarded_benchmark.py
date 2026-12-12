"""P31: paired first-feature and 32-round NCN comparisons on two image datasets."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import ncn
from benchmarks import ncn_benchmark as bench
from benchmarks.ncn_admission import digest, reserve
from benchmarks.ncn_audit import prediction_metrics


MODES = ("ridge", "ncn", *ncn.GUARDED_VARIANTS)
OUT = bench.OUT / "guarded"


def plot_low_label(rows, path):
    """Show every paired 80-label replication alongside the dataset means."""
    import matplotlib.pyplot as plt

    names = {"ncn": "Original NCN", "guarded": "Original + fold check",
             "shuffled_prototype": "Shuffled prototype", "prototype": "Prototype",
             "guarded_prototype": "Prototype + fold check"}
    subset = [r for r in rows if r["split"] == "replication" and r["labels"] == 80]
    baselines = {(r["dataset"], r["seed"]): r["final"]["correct"] for r in subset if r["mode"] == "ridge"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, phase, title in zip(axes, ("first", "final"), ("After one neuron", "After 32 proposal rounds")):
        ax.axvline(0, color="#697886", linewidth=1)
        for index, mode in enumerate(names):
            for dataset, offset, color, label in (("fashion", .14, "#00695f", "Fashion-MNIST"),
                                                   ("mnist", -.14, "#b24e11", "MNIST")):
                gains = []
                for r in subset:
                    if r["dataset"] == dataset and r["mode"] == mode:
                        correct = r[phase]["correct"] - baselines[dataset, r["seed"]]
                        gains.append(100 * correct / r[phase]["total"])
                y = -index + offset
                ax.scatter(gains, [y]*len(gains), color=color, alpha=.35, s=19, linewidths=0)
                ax.scatter(statistics.mean(gains), y, marker="D", color=color, s=54,
                           edgecolors="white", linewidths=.6, label=label if index==0 else None)
            ax.axhline(-index-.5, color="#dfe4eb", linewidth=.8, zorder=0)
        ax.set_yticks([-i for i in range(len(names))], names.values())
        ax.set_title(title, weight="bold", pad=12)
        ax.set_xlabel("Accuracy change vs. ridge (percentage points)", labelpad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.22, right=.98, top=.87, bottom=.24, wspace=.12)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def replication_split(labels, pools):
    training = pools[1:, 64:192].reshape(8, 64, 10)
    evaluation = pools[1:, 768:].flatten()
    combined = np.concatenate((training.flatten(), evaluation))
    excluded = np.concatenate((pools[0].flatten(), pools[1:, :64].flatten(), reserve(labels, pools)))
    if np.unique(combined).size != combined.size or np.intersect1d(combined, excluded).size:
        raise ValueError("Overlapping replication rows")
    return training, evaluation


def first_model(model, x, y):
    """Replay the first accepted prefix, refitting its readout using training data only."""
    if not model["nodes"]:
        return model
    node = model["nodes"][0]
    base = ncn.scaffold(x, model)
    chart = ncn.prototype_chart(x, model["pixel_mean"]) if "pixel_mean" in model else base
    feature = ncn.crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]
    head, _, _ = ncn.readout(torch.cat((base, feature), 1), F.one_hot(y, 10).double())
    return dict(model, nodes=[node], weights=head)


def summarize(rows):
    summary = []
    for split in ("replay", "replication"):
        for dataset in ("fashion", "mnist"):
            for labels in (80, 640):
                subset = [r for r in rows if (r["split"],r["dataset"],r["labels"]) == (split,dataset,labels)]
                if not subset:
                    continue
                base = {r["seed"]:r["final"] for r in subset if r["mode"]=="ridge"}
                for mode in MODES:
                    runs = [r for r in subset if r["mode"]==mode]
                    report = dict(split=split, dataset=dataset, labels=labels, mode=mode, n=len(runs),
                                  first_round=sum(r["round_one"] for r in runs),
                                  any_birth=sum(r["live"] > 0 for r in runs),
                                  mean_live=statistics.mean(r["live"] for r in runs))
                    for phase in ("first", "final"):
                        diffs, errors, acc = [], [], []
                        for r in runs:
                            baseline = base[r["seed"]]
                            result = r[phase]
                            diffs.append(100*(result["correct"]-baseline["correct"])/result["total"])
                            errors.append(baseline["test_error"]-result["test_error"])
                            acc.append(100*result["correct"]/result["total"])
                        report[phase] = dict(accuracy=statistics.mean(acc), gain_pp=statistics.mean(diffs),
                                             error_drop=statistics.mean(errors), wins=sum(d>0 for d in diffs),
                                             lower_error=sum(d>0 for d in errors))
                    summary.append(report)
    return summary


@torch.inference_mode()
def experiment(out):
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((bench.OUT/"first_transfer/results.json").read_text())["runs"]
    records, splits = [], {}
    for dataset in ("fashion", "mnist"):
        train, test = bench.data(dataset)
        pools = bench.pools(train.targets)
        extra, held = replication_split(train.targets.numpy(), pools)
        splits[dataset] = digest(held)
        for split, source, seeds in (("replay", pools[:3], range(3)), ("replication", extra, range(10,18))):
            test_x, test_y = (test.data, test.targets) if split=="replay" else (train.data[held], train.targets[held])
            test_x = test_x.cuda().float()/255
            test_y = test_y.cuda()
            target = F.one_hot(test_y, 10).double()
            for pool, seed in zip(source, seeds):
                for budget in (8, 64):
                    indices = pool[:budget].flatten()
                    x, y = train.data[indices].cuda().float()/255, train.targets[indices].cuda()
                    for mode in MODES:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        model, stats = ncn.fit(x, y, seed, mode)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter()-start
                        peak = torch.cuda.max_memory_allocated()/2**20
                        trace = stats["trace"]
                        if any(step.get("removed") for step in trace):
                            raise ValueError("Deleted nodes prevent first-prefix replay")
                        first = first_model(model, x, y)
                        initial = prediction_metrics(ncn.scores(first, test_x), target, test_y)
                        final = prediction_metrics(ncn.scores(model, test_x), target, test_y)
                        if split=="replay" and mode in ("ridge", "ncn"):
                            reference = next(r for r in old if (r["dataset"],r["seed"],r["per_class"]) ==
                                             (dataset,seed,budget))
                            expected = reference["baseline" if mode=="ridge" else "synth"]
                            if initial["correct"]!=expected["correct"] or abs(initial["test_error"]-expected["test_error"])>1e-9:
                                raise ValueError("The original first-neuron result changed")
                        records.append(dict(dataset=dataset, split=split, mode=mode, seed=seed,
                                            labels=len(y), train_hash=digest(indices), first=initial, final=final,
                                            live=stats["live"], round_one=bool(trace and trace[0]["accepted"]),
                                            fit_seconds=elapsed, peak_mib=peak, trace=trace))
                        if dataset=="fashion" and seed==0 and budget==8 and mode in ("prototype", "guarded_prototype"):
                            path = "fashion_80.pt" if mode=="guarded_prototype" else "fashion_prototype_80.pt"
                            torch.save(model, out/path)
                print(dataset, split, seed, "complete", flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  evaluation_hashes=splits, summary=summarize(records), runs=records)
    (out/"results.json").write_text(json.dumps(report, indent=1)+"\n", encoding="utf8")
    plot_low_label(records, out/"low_labels.png")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    experiment(parser.parse_args().out)
