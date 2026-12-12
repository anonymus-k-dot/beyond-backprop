"""Run the spatial NCN study and verify the exported Fashion-MNIST model."""
import argparse
import json
import time
from pathlib import Path

import torch

from benchmarks import ncn_admission as admission
from benchmarks import ncn_benchmark as bench
from ncn import spatial


def study(out, grouped=False, visual=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this benchmark")
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((admission.OUT / "results.json").read_text())
    modes = (*spatial.MODES, "independent", "cnn")
    previous = {}
    followup = grouped or visual
    if followup:
        modes = (("pooled", "confusion", *spatial.VISUAL_MODES, "noise") if visual
                 else ("pooled", *spatial.GROUP_MODES, "noise"))
        reference_dir = "spatial_confusion" if visual else "spatial"
        reference = json.loads((bench.OUT / reference_dir / "results.json").read_text())
        previous = {(r["dataset"], r["seed"], r["labels"], r["mode"]): r for r in reference["runs"]}
    runs = []
    for dataset in ("fashion", "mnist"):
        train, _ = bench.data(dataset)
        pools = bench.pools(train.targets)
        held = admission.reserve(train.targets.numpy(), pools)
        if admission.digest(held) != original["manifests"][dataset]["holdout_sha256"]:
            raise ValueError("Evaluation split differs from P16")
        evaluation = train.data[held].float()/255
        for seed in admission.SEEDS:
            for b in admission.PER_CLASS:
                ids = pools[seed, :b].flatten()
                x, y = train.data[ids].cuda().float()/255, train.targets[ids].cuda()
                split_hash = admission.digest(ids)
                controls = [r for r in original["runs"] if r["dataset"] == dataset and r["seed"] == seed
                            and r["total_labels"] == len(ids) and r["variant"] == "ncn"
                            and r["gate"] in ("original", "held")]
                if len(controls) != 2 or any(r["train_indices_sha256"] != split_hash for r in controls):
                    raise ValueError("Training split differs from P16")
                common = dict(dataset=dataset, seed=seed, labels=len(ids), train_hash=split_hash)
                for record in ([] if followup else controls):
                    runs.append(dict(**common, mode=record["gate"]+"_ncn", correct=record["held_correct"],
                                     source="P16", live=record["live"]))
                for mode in modes:
                    torch.cuda.synchronize()
                    initial_bytes = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    is_spatial = mode in (*spatial.MODES, *spatial.GROUP_MODES, *spatial.VISUAL_MODES)
                    if is_spatial:
                        model, trace = spatial.fit(x, y, seed, mode, diagnose_first=followup)
                    else:
                        model, _ = bench.fit(mode, x, y, seed)
                        trace = []
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    peak = (torch.cuda.max_memory_allocated() - initial_bytes)/2**20
                    if is_spatial:
                        pred = torch.cat([spatial.scores(model, batch.cuda()).argmax(1).cpu()
                                          for batch in evaluation.split(256)])
                    else:
                        pred = bench.predict(mode, model, evaluation.cuda()).cpu()
                    stats = dict(**common, mode=mode, correct=int((pred == train.targets[held]).sum()),
                                 fit_seconds=seconds, fit_extra_mib=peak, prediction_hash=admission.digest(pred.numpy()))
                    if (followup and mode in ("pooled", "noise")) or (visual and mode == "confusion"):
                        ref = previous[(dataset, seed, len(ids), mode)]
                        if (ref["train_hash"], ref["prediction_hash"]) != (split_hash, stats["prediction_hash"]):
                            raise RuntimeError("Control differs from the previous spatial NCN study")
                    if is_spatial:
                        stats.update(live=len(model["nodes"]), trace=trace,
                                     edges=sum(len(node["parents"]) for node in model["nodes"]))
                    saved_mode = "visual" if visual else "confusion" if grouped else "pooled"
                    if dataset == "fashion" and seed == 0 and b == 64 and mode == saved_mode:
                        path = out / "fashion_spatial_ncn.pt"
                        torch.save(model, path)
                        cpu_model = torch.load(path, map_location="cpu", weights_only=True)
                        replay = torch.cat([spatial.scores(cpu_model, batch).argmax(1) for batch in evaluation.split(128)])
                        stats["cpu_replay_matches"] = torch.equal(replay, pred)
                        if not stats["cpu_replay_matches"]:
                            raise RuntimeError("CPU checkpoint prediction mismatch")
                    runs.append(stats)
                    del model
            print(dataset, "pool", seed, "complete", flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  manifests=original["manifests"], test_size=len(evaluation), runs=runs)
    (out / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--grouped", action="store_true", help="run the P19 confusion-group experiment")
    variant.add_argument("--visual", action="store_true", help="run the P20 visual-site experiment")
    args = parser.parse_args()
    folder = "spatial_visual" if args.visual else "spatial_confusion" if args.grouped else "spatial"
    study(args.out or bench.OUT / folder, args.grouped, args.visual)
