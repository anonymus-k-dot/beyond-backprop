"""P40. Reuse the P39 patch templates and splits for a post-hoc diagnostic."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import ncn
from ncn import local
from patches.crossed_patches import sample_templates
from benchmarks.ncn_admission import digest
from benchmarks.ncn_audit import prediction_metrics
from benchmarks.ncn_benchmark import ROOT
from benchmarks.ncn_hybrid import dataset_split
from benchmarks.verify_hybrid import NAMES, load


def ridge(train, target, held):
    """Solve in sample space, leaving the intercept unpenalized."""
    center, prior = train.mean(0), target.mean(0)
    x = train - center
    gram = x @ x.T
    gram.diagonal().add_(.6)
    weights = x.T @ torch.linalg.solve(gram, target - prior)
    return (held - center) @ weights + prior


@torch.inference_mode()
def experiment(out):
    archive = ROOT / "results/ncn/hybrid"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in NAMES:
        reference = load(archive, name)
        train, test, split = dataset_split(name)
        if split != json.loads((archive / f"{name}_indices.json").read_text(encoding="utf8")):
            raise ValueError("Changed P39 rows")
        ids = split["evaluation"]
        held = test.data[ids].cuda().float()/255
        labels = test.targets[ids].cuda()
        truth = F.one_hot(labels, 10).double()
        for count in (80, 640):
            group = []
            for i, (seed, pool) in enumerate(split["training"].items()):
                seed = int(seed)
                x = train.data[pool[:count]].cuda().float()/255
                y = train.targets[pool[:count]].cuda()
                templates = sample_templates(x, y, seed)
                values = local.similarities(x, templates)
                evaluation = local.similarities(held, templates)
                center = values.mean(0)
                scores = {"ridge": ridge(F.normalize(values-center, dim=1), F.one_hot(y, 10).double(),
                                         F.normalize(evaluation-center, dim=1))}
                for mode in ("matched", "shuffled"):
                    model, _ = local.fit_features(values, templates, y, seed, shuffled=mode == "shuffled")
                    scores[mode] = local.predict_features(model, evaluation)
                    if i == 0 and mode == "matched":
                        path = out / f"{name}_{count}.pt"
                        torch.save(model, path)
                        cpu = torch.load(path, map_location="cpu", weights_only=True)
                        replay = ncn.scores(cpu, held.cpu()).argmax(1)
                        if not torch.equal(replay, scores[mode].argmax(1).cpu()):
                            raise ValueError("CPU replay differs from GPU")
                metrics = {k: prediction_metrics(v, truth, labels) for k, v in scores.items()}
                for mode in ("hybrid", "independent"):
                    metrics[mode] = {"correct": reference[seed, count, mode]["correct"], "total": len(labels)}
                group.append(metrics)
                records.append(dict(dataset=name, labels=count, seed=seed, train_hash=digest(pool[:count]),
                                    evaluation_hash=digest(ids), metrics=metrics,
                                    prediction_hash=digest(scores["matched"].argmax(1).cpu().numpy())))
            print(name, count, {k: round(mean(100*r[k]["correct"]/r[k]["total"] for r in group), 3)
                                for k in group[0]}, flush=True)
    (out / "results.json").write_text(json.dumps(dict(runs=records), indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/ncn_local")
    experiment(parser.parse_args().out)
