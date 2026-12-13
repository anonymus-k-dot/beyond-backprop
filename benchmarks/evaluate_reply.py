"""Measure deterministic NCN chat outputs with and without word-level steering."""
import argparse
import json
from pathlib import Path
import time

from benchmarks.word_generation import summarize
from demos.learned_chat_ncn import ARCHIVE, ROOT, load_splits, surface, words
from demos.reply_ncn import OUT, ReplyChat


def benchmark(path, archive, out):
    splits = load_splits(archive)
    prompts = [surface(user) for old, user, _ in splits["test"] if not old][:64]
    training = {tuple(reply) for _, _, reply in splits["train"]}
    chat = ReplyChat(path)
    metrics, samples = {}, {}
    for name in ("unsteered", "default"):
        chat.steer = name == "default"
        rows = []
        for prompt in prompts:
            chat.recent.clear()
            start = time.perf_counter()
            result = chat.reply(prompt)
            ms = (time.perf_counter()-start)*1000
            rows.append(dict(input=prompt, output=result, ms=round(ms, 2)))
        summary = summarize(rows, training)
        replies = [r["output"] for r in rows]
        summary["changed_on_rotation"] = sum(a != b for a, b in zip(replies, replies[1:]+replies[:1]))
        summary["starts_with_user_turn"] = sum(
            words(r["output"])[:len(words(r["input"]))] == words(r["input"]) for r in rows)
        metrics[name], samples[name] = summary, rows
        print(name, summary)
    out.mkdir(parents=True, exist_ok=True)
    for filename, record in (("generation", metrics), ("samples", samples)):
        (out/f"{filename}.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--model", type=Path, default=OUT / "model.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/reply_ncn")
    args = parser.parse_args()
    benchmark(args.model, args.archive, args.out)
