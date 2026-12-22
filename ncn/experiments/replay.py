"""Rebuild the 32 reference fits. Exact predictions require the original CUDA RNG."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

import ncn
from shared.datasets import images

HERE = Path(__file__).resolve().parent


def digest(values):
    return hashlib.sha256(values.cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def reference():
    splits = json.loads((HERE / "indices.json").read_text())
    with (HERE.parent / "results" / "reference.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(name, seed, count) for name in ("fashion", "mnist")
                for seed in range(30, 38) for count in (80, 640)}
    keys = {(r["dataset"], int(r["seed"]), int(r["labels"])) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("Invalid reference inventory")
    for name in ("fashion", "mnist"):
        split = splits[name]
        used = set(split["evaluation"])
        if len(used) != 2560 or len(split["evaluation"]) != len(used):
            raise ValueError("Invalid evaluation set")
        for seed in range(30, 38):
            pool = split["training"][str(seed)]
            if len(pool) != 640 or len(set(pool)) != 640 or used.intersection(pool):
                raise ValueError("Overlapping training or evaluation indices")
            used.update(pool)
        if min(used) < 0 or max(used) >= 60000:
            raise ValueError("Invalid image index")
    return splits, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing image data")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    splits, rows = reference()
    matches = 0
    for name in ("fashion", "mnist"):
        data = images(name, download=args.download)
        split = splits[name]
        if digest(data.targets) != split["labels_sha256"]:
            raise ValueError(f"{name} dataset order changed")
        held = split["evaluation"]
        evaluation = data.data[held].to(args.device).float() / 255
        for count in (80, 640):
            correct = total = 0
            for row in rows:
                if row["dataset"] != name or int(row["labels"]) != count:
                    continue
                seed = int(row["seed"])
                ids = split["training"][str(seed)][:count]
                x = data.data[ids].to(args.device).float() / 255
                y = data.targets[ids].to(args.device)
                model, trace = ncn.fit(x, y, seed)
                predictions = ncn.scores(model, evaluation).argmax(1).cpu()
                hits = int((predictions == data.targets[held]).sum())
                correct += hits
                total += len(held)
                if (digest(predictions) == row["prediction_hash"] and trace["live"] == int(row["live"])
                        and hits == int(row["correct"]) and len(held) == int(row["total"])):
                    matches += 1
                elif args.device == "cuda":
                    print(f"Mismatch for {name}, {count} labels, seed {seed}")
            print(f"{name:8} {count:3} labels  {correct / total:.2%}")
    print(f"{matches}/{len(rows)} exact CUDA reference matches on {args.device}")
    if args.device == "cuda" and matches != len(rows):
        raise SystemExit("Reference mismatch. Check the code, PyTorch version and device.")
    if args.device == "cpu":
        print("CPU results are diagnostic. CPU and CUDA random draws differ.")


if __name__ == "__main__":
    main()
