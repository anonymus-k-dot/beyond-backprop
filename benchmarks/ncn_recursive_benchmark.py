"""P32: paired prototype graph comparisons with frozen image partitions."""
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
from benchmarks.ncn_admission import digest
from benchmarks.ncn_audit import prediction_metrics
from benchmarks.ncn_guarded_benchmark import replication_split


OUT = bench.OUT / "recursive"
MODES = ("ridge", "ncn", "prototype", *ncn.GRAPH_PROTOTYPES)
SPLITS = ("replay", "replication", "fresh")


def partitions(train, test):
    pools = bench.pools(train.targets)
    prior, old_eval = replication_split(train.targets.numpy(), pools)
    fresh = pools[1:, 192:320].reshape(8, 64, 10)
    held = pools[1:, 512:768].flatten()
    new_rows = np.concatenate((fresh.flatten(), held))
    previous = np.concatenate((pools[0].flatten(), pools[1:, :64].flatten(), prior.flatten(), old_eval))
    if np.unique(new_rows).size != new_rows.size or np.intersect1d(new_rows, previous).size:
        raise ValueError("Overlapping evaluation or training rows")
    yield "replay", pools[:3], range(3), test.data, test.targets, "official-test"
    for name, source, seeds, ids in (("replication", prior, range(10, 18), old_eval),
                                     ("fresh", fresh, range(20, 28), held)):
        yield name, source, seeds, train.data[ids], train.targets[ids], digest(ids)


def summarize(records):
    summary = []
    for split in SPLITS:
        for dataset in ("fashion", "mnist"):
            for labels in (80, 640):
                group = [r for r in records if (r["split"], r["dataset"], r["labels"]) == (split, dataset, labels)]
                flat = {r["seed"]: r["final"] for r in group if r["mode"] == "flat_graph_prototype"}
                for mode in MODES:
                    runs = [r for r in group if r["mode"] == mode]
                    gains = [100 * (r["final"]["correct"] - flat[r["seed"]]["correct"]) /
                             r["final"]["total"] for r in runs]
                    errors = [flat[r["seed"]]["test_error"] - r["final"]["test_error"] for r in runs]
                    summary.append(dict(
                        split=split, dataset=dataset, labels=labels, mode=mode, n=len(runs),
                        accuracy=statistics.mean(100*r["final"]["correct"]/r["final"]["total"] for r in runs),
                        gain_vs_flat_pp=statistics.mean(gains), paired_sd_pp=statistics.stdev(gains),
                        wins_vs_flat=sum(g > 0 for g in gains), error_drop_vs_flat=statistics.mean(errors),
                        train_accuracy=statistics.mean(100*r["train_correct"]/labels for r in runs),
                        mean_depth=statistics.mean(r["depth"] for r in runs),
                        mean_edges=statistics.mean(r["edges"] for r in runs),
                        mean_live=statistics.mean(r["live"] for r in runs),
                        median_fit_ms=statistics.median(1000*r["fit_seconds"] for r in runs)))
    return summary


def verify_metrics(actual, expected):
    if actual["correct"] != expected["correct"] or abs(actual["test_error"] - expected["test_error"]) > 1e-9:
        raise ValueError(f"Prediction mismatch: {actual} versus {expected}")


def plot_comparison(records, path):
    from matplotlib import pyplot as plt

    rows = {(r["dataset"], r["labels"], r["seed"], r["mode"]): r["final"]
            for r in records if r["split"] == "fresh"}
    settings = [("fashion", 80), ("fashion", 640), ("mnist", 80), ("mnist", 640)]
    methods = [("recursive_prototype", "Residual-selected parents", "#067064"),
               ("random_parent_prototype", "Random parents", "#566c99"),
               ("recursive_shuffled_prototype", "Shuffled requests", "#b95723")]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.axvline(0, color="#697886", lw=1)
    for group, (dataset, labels) in enumerate(settings):
        for j, (mode, title, color) in enumerate(methods):
            gains = []
            for seed in range(20, 28):
                flat = rows[dataset, labels, seed, "flat_graph_prototype"]
                trial = rows[dataset, labels, seed, mode]
                gains.append(100 * (trial["correct"] - flat["correct"]) / flat["total"])
            y = 3 - group + (1-j)*.22
            ax.scatter(gains, [y]*len(gains), s=29, alpha=.45, color=color, linewidths=0)
            ax.scatter(statistics.mean(gains), y, marker="D", color=color, s=66, edgecolors="white",
                       linewidths=.7, label=title if group == 0 else None)
        ax.axhline(2.5-group, color="#dbe1ea", lw=.8, zorder=0)
    ax.set_yticks([3, 2, 1, 0], ["Fashion-MNIST · 80", "Fashion-MNIST · 640", "MNIST · 80", "MNIST · 640"])
    ax.set_xlabel("Accuracy change vs. prototypes without parent links (percentage points)", labelpad=9)
    ax.set_title("Do earlier neurons improve prototype predictions?", weight="bold", pad=13)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    fig.legend(loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.21, right=.97, top=.87, bottom=.24)
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def experiment(out):
    out.mkdir(parents=True, exist_ok=True)
    prior = json.loads((bench.OUT / "guarded/results.json").read_text())
    archive = {(r["dataset"], r["seed"], r["labels"], r["mode"]): r for r in prior["runs"]}
    records, manifests = [], {}
    for dataset in ("fashion", "mnist"):
        train, test = bench.data(dataset)
        manifests[dataset] = {}
        for split, source, seeds, images, targets, eval_hash in partitions(train, test):
            manifests[dataset][split] = eval_hash
            test_x = images.cuda().float()/255
            test_y = targets.cuda()
            one_hot = F.one_hot(test_y, 10).double()
            for pool, seed in zip(source, seeds):
                for budget in (8, 64):
                    indices = pool[:budget].flatten()
                    x, y = train.data[indices].cuda().float()/255, train.targets[indices].cuda()
                    initial = None
                    for mode in MODES:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        before = torch.cuda.memory_allocated()
                        start = time.perf_counter()
                        model, stats = ncn.fit(x, y, seed, mode)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        extra = (torch.cuda.max_memory_allocated()-before) / 2**20
                        # A leaf can disappear later. Rebuild the actual first round from its seed.
                        prefix, _ = ncn.fit(x, y, seed, mode, max_births=1)
                        first = prediction_metrics(ncn.scores(prefix, test_x), one_hot, test_y)
                        scores = ncn.scores(model, test_x)
                        final = prediction_metrics(scores, one_hot, test_y)
                        if mode == "prototype":
                            initial = first
                        if mode in ("recursive_prototype", "flat_graph_prototype", "random_parent_prototype"):
                            verify_metrics(first, initial)
                        if split != "fresh" and mode in ("ridge", "ncn", "prototype"):
                            ref = archive[dataset, seed, len(y), mode]
                            if digest(indices) != ref["train_hash"]:
                                raise ValueError("Training indices differ from P31")
                            verify_metrics(first, ref["first"])
                            verify_metrics(final, ref["final"])
                        pred_hash = digest(scores.argmax(1).cpu().numpy())
                        row = dict(split=split, dataset=dataset, labels=len(y), seed=seed, mode=mode,
                                   train_hash=digest(indices), first=first, final=final, prediction_hash=pred_hash,
                                   train_correct=int((ncn.scores(model, x).argmax(1)==y).sum()),
                                   live=stats["live"], depth=stats["depth"], edges=stats["parent_edges"],
                                   removed=sum(len(t.get("removed", [])) for t in stats["trace"]),
                                   fit_seconds=elapsed, extra_mib=extra)
                        if mode == "recursive_prototype" and seed == 20 and budget == 64:
                            path = out / f"{dataset}_recursive.pt"
                            torch.save(model, path)
                            saved = torch.load(path, map_location="cpu", weights_only=True)
                            predicted = ncn.scores(saved, test_x.cpu()).argmax(1)
                            if digest(predicted.numpy()) != pred_hash:
                                raise ValueError("CPU replay differs from GPU")
                            row["cpu_replay"] = True
                        records.append(row)
                print(dataset, split, seed, "complete", flush=True)
    summary = summarize(records)
    fresh = [r for r in summary if r["mode"] == "recursive_prototype" and r["split"] == "fresh"]
    gain = statistics.mean(r["gain_vs_flat_pp"] for r in fresh)
    drop = statistics.mean(r["error_drop_vs_flat"] for r in fresh)
    settings = sum(r["gain_vs_flat_pp"] > 0 for r in fresh)
    decision = dict(gain_pp=gain, error_reduction=drop, positive_settings=settings,
                    passed=gain > 0 and drop > 0 and settings >= 3)
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  manifests=manifests, decision=decision, summary=summary, runs=records)
    (out/"results.json").write_text(json.dumps(report, indent=1)+"\n", encoding="utf8")
    plot_comparison(records, out/"parents.png")
    print(len(records), "fits", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    experiment(parser.parse_args().out)
