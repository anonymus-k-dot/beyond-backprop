"""Chronological evaluation of frozen, fixed-growth and adaptive NCN replies."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from demos.continual_ncn import ContinualChat, digest
from demos.event_ncn import EventChat, OUT
from demos.learned_chat_ncn import ARCHIVE, DIGEST, ROOT, load_splits, words
from ncn.continual import loss


def independent(chat, prompt):
    chat.previous.clear()
    chat.recent.clear()
    return chat.reply(prompt)


def fixtures():
    """Novel names and random assignments, independent of the model or vocabulary."""
    rng = np.random.default_rng(45)
    examples, transfer = [], []
    for room in rng.permutation(np.arange(101, 149)):
        name = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), 8))
        answer = f"The {name} exhibit is in gallery {room}."
        examples.extend([(f"Where is the {name} exhibit?", answer),
                         (f"Please tell me where the {name} exhibit is.", answer)])
        transfer.append((f"Where can I find the {name} exhibit?", answer))
    return examples, transfer


def negatives():
    rng = np.random.default_rng(46)
    names = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), 8)) for _ in range(48)]
    return [f"Where is the {name} exhibit?" for name in names] + [
        "Where is the exhibit?", "Where is the red exhibit?", "Where is the unknown exhibit?"]


def starters(rows, seen, n):
    selected = []
    for _, x, y, earlier, _ in rows:
        if earlier or not x or not y or max(len(x), len(y)) > 64 or digest(x) in seen:
            continue
        seen.add(digest(x))
        selected.append((" ".join(x), " ".join(y)))
        if len(selected) == n:
            return selected
    raise ValueError("Insufficient eligible starters")


def exact(chat, rows):
    return sum(words(independent(chat, x)) == words(y) for x,y in rows)


def mean_loss(chat, rows):
    return float(np.mean([chat.score(x, y) for x,y in rows]))


def run(path, adaptive, stream, probes, base_answers, transfer):
    chat = ContinualChat(path, adaptive=adaptive, reuse=False)
    try:
        for x in probes[:32]:
            chat.learn(x)
        blocks, decisions = [], []
        size = len(stream)//3
        for start in range(0, len(stream), size):
            chunk = stream[start:start+size]
            old = stream[:start]
            before = [chat.score(x,y) for x,y in old]
            t = time.perf_counter()
            updates = [chat.learn(x,y) for x,y in chunk]
            elapsed = time.perf_counter()-t
            for i, row in enumerate(updates):
                if row["decision"]:
                    decisions.append(dict(step=start+i+1, **row["decision"]))
            after = [chat.score(x,y) for x,y in old]
            blocks.append(dict(examples=len(chunk), added=sum(r["added"] for r in updates),
                               before_bits=float(np.mean([r["before_bits"] for r in updates])),
                               after_bits=float(np.mean([r["after_bits"] for r in updates])),
                               old_prompts=len(old),
                               old_loss_changes=sum(a!=b for a,b in zip(before, after)),
                               update_seconds=round(elapsed, 3)))
    finally:
        chat.close()
    chat = ContinualChat(path, adaptive=adaptive, reuse=False)
    try:
        drift = [independent(chat, x) != expected for x, expected in zip(probes, base_answers, strict=True)]
        report = dict(blocks=blocks, decisions=decisions, state=chat.status(),
                      before_bits=float(np.mean([b["before_bits"] for b in blocks])),
                      recalled=exact(chat, stream), locked_changes=sum(drift[:32]),
                      unlocked_changes=sum(drift[32:]), bytes=path.stat().st_size)
        if transfer:
            report.update(transfer_exact=exact(chat, transfer), transfer_bits=mean_loss(chat, transfer))
            report["negative_prompts"] = len(negatives())
            report["negative_activations"] = sum(
                bool(chat.active(chat.nearby(chat.center(words(x))))) for x in negatives())
        return report
    finally:
        chat.close()


def benchmark(archive):
    model = OUT/"model.pt"
    fingerprint = hashlib.sha256(model.read_bytes()).hexdigest()
    splits = load_splits(archive, include_context=True)
    seen = set()
    natural = starters(splits["valid"], seen, 768)
    probes = [x for x, _ in starters(splits["test"], seen, 160)]
    base = EventChat()
    answers = [independent(base, x) for x in probes]
    report = dict(checkpoint=fingerprint, archive=DIGEST, locked=32, unlocked=128)
    with TemporaryDirectory() as tmp:
        for name, (stream, transfer) in (("dialogue", (natural, [])), ("exhibits", fixtures())):
            frozen = ContinualChat(":memory:", reuse=False)
            try:
                initial = dict(before_bits=float(np.mean([loss(frozen.base_targets(words(x), words(y)))
                                                          for x,y in stream])))
                if transfer:
                    initial.update(transfer_exact=exact(base, transfer), transfer_bits=mean_loss(frozen, transfer))
            finally:
                frozen.close()
            report[name] = dict(examples=len(stream), held_out=len(transfer), frozen=initial)
            for mode in ("fixed", "adaptive"):
                part = run(Path(tmp)/f"{name}-{mode}.sqlite", mode=="adaptive", stream, probes,
                           answers, transfer)
                print(name, mode, part["state"], part["recalled"], part.get("transfer_exact"),
                      part["unlocked_changes"], flush=True)
                if (part["locked_changes"] or any(b["old_loss_changes"] for b in part["blocks"])
                        or part["recalled"] != len(stream)):
                    raise AssertionError(f"Retention check failed for {name}/{mode}")
                report[name][mode] = part
    if hashlib.sha256(model.read_bytes()).hexdigest() != fingerprint:
        raise AssertionError("Frozen checkpoint changed")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT/"scratch/continual_ncn")
    args = parser.parse_args()
    report = benchmark(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
