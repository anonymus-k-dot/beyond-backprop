"""Compare decoders and check generated text against the training turns."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from demos import learned_chat_ncn as lm
from demos.word_generation import Completion, sentence


def summarize(rows, training):
    tokens = [lm.words(r["output"]) for r in rows]
    return dict(count=len(tokens), distinct=len(set(map(tuple, tokens))),
                ended=sum(t[-1] in ".!?" for t in tokens),
                repeated_bigram=sum(len(set(zip(t, t[1:]))) < len(t)-1 for t in tokens),
                exact_train_turn=sum(tuple(t) in training for t in tokens),
                median_ms=round(median(r["ms"] for r in rows), 2))


def benchmark(out):
    splits = lm.load_splits(lm.ARCHIVE)
    generator = Completion()
    chat = lm.LearnedChat()
    test = [p for prev, p, _ in splits["test"] if not prev][:64]
    report = {}
    for mode in ("legacy", "beam", "completion"):
        examples = []
        for seed, tokens in enumerate(test):
            prompt = lm.surface(tokens)
            if mode == "completion":
                # Supply a short prefix only. No held-out suffix enters search.
                prompt = lm.surface(tokens[:4])
            rng = np.random.default_rng(seed)
            start = time.perf_counter()
            if mode == "legacy":
                output = chat.decoder.generate("", prompt, rng)
            elif mode == "beam":
                # Bypass explicit fact handling for a decoder-only comparison.
                output = lm.surface(sentence(chat.decoder, "", prompt, "", rng,
                                             limit=10, width=32, chat=True))
            else:
                output = generator.reply(prompt)
                if not output.startswith(prompt):
                    raise ValueError("Altered prefix")
            ms = (time.perf_counter()-start)*1000
            examples.append(dict(input=prompt, output=output, ms=round(ms, 2)))
        side = 1 if mode == "completion" else 2
        training = {tuple(pair[side]) for pair in splits["train"]}
        metrics = summarize(examples, training)
        print(mode, metrics, flush=True)
        report[mode] = dict(metrics=metrics, samples=examples)
    out.mkdir(parents=True, exist_ok=True)
    summary = {name: part["metrics"] for name, part in report.items()}
    (out/"generation.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    (out/"samples.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=lm.ROOT / "scratch/word_completion")
    benchmark(parser.parse_args().out)
