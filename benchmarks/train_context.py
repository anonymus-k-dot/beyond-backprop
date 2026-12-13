"""Construct a listener with a supervised intermediate layer and no backprop."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.train_reply import events, fit, indicators
from demos.context_ncn import ContextDecoder, RESPONSE, SITUATION
from demos.learned_chat_ncn import ARCHIVE, DIGEST, ROOT, UNK, V, load_splits, reweighted_event_prob
from demos.reply_ncn import cues


INPUTS, OUTPUTS = 16_000, 8_000


def strongest(gain, size):
    selected = np.argpartition(-gain.ravel(), size-1)[:size]
    if gain.ravel()[selected].min() <= 0:
        raise ValueError("Insufficient observations for situation layer")
    return np.unravel_index(selected, gain.shape)


def situation_cells(train, labels, vocab, targets):
    # Each user turn contributes once per unique cue. Never use the CSV
    # situation description, future words or previous turns as current cues.
    rows = [cues([], [vocab.get(w, UNK) for w in row[1]]) for row in train]
    counts = Counter(k for row in rows for k in row)
    active = np.array(sorted(k for k, n in counts.items() if n >= 3), dtype=np.int64)
    index = {k: i for i, k in enumerate(active)}
    x = indicators([[index[k] for k in row if k in index] for row in rows], len(active))
    classes = indicators([[labels.index(row[4])] for row in train], len(labels))
    support = np.asarray(classes.sum(axis=0)).ravel()
    table = (x.T @ classes).toarray()
    prior = support / len(rows)
    expected = table.sum(axis=1, keepdims=True) * prior
    # Positive smoothed log likelihood ratios. Select by excess evidence.
    evidence = np.log((table + 18*prior)/(expected + 18*prior))
    gain = (table - expected) * np.maximum(evidence, 0)
    i, j = strongest(np.where(table >= 3, gain, 0.), INPUTS)
    yield (SITUATION+active[i])*V+j, evidence[i, j]

    observed = (classes.T @ targets).toarray()
    expected = support[:, None] * np.asarray(targets.mean(axis=0))
    log_ratio = np.log((observed + 3)/(expected + 3))
    i, j = strongest((observed-expected)*log_ratio, OUTPUTS)
    yield (RESPONSE+2*i+(log_ratio[i, j] < 0))*V+j, abs(log_ratio[i, j])


def encode(d, row):
    def ids(seq):
        return [d.vocab.get(w, UNK) for w in seq]
    old, user, _, earlier, _ = row
    return ids(old), ids(user), [ids(turn) for turn in earlier]


def bits(d, data, contexts, **settings):
    boosts = (d.condition(*context, **settings)[0] for context in contexts)
    return -np.log2(reweighted_event_prob(d, *data, boosts))


def experiment(archive, out):
    splits = load_splits(archive, include_context=True)
    train = splits["train"]
    labels = sorted({row[4] for row in train})
    base, growth = fit([row[:3] for row in train],
                       extra_cells=lambda v, y: situation_cells(train, labels, v, y))
    d = ContextDecoder(base.net, base.tokens, labels)
    params = sum(p.numel() for p in d.net.parameters())
    assert params == 500_000
    valid = splits["valid"]
    data = events([row[:3] for row in valid], d.vocab)
    contexts = [encode(d, row) for row in valid]
    grid = []
    for memory in (0., .35, .7):
        for tone in (0., .5, 1.):
            loss = bits(d, data, contexts, memory=memory, tone=tone)
            grid.append(dict(memory=memory, tone=tone, bits=float(loss.mean())))
            print(grid[-1], flush=True)
    best = min(grid, key=lambda entry: entry["bits"])
    settings = dict(strength=d.strength, memory=best["memory"], tone=best["tone"])
    out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(weights=d.net.state_dict(), tokens=d.tokens, labels=labels,
                    settings=settings), out / "model.pt")
    report = dict(parameters=params, situation_inputs=INPUTS, situation_outputs=OUTPUTS,
                  growth=growth, corpus_sha256=DIGEST, train_turns=len(train),
                  validation_turns=len(valid), grid=grid, settings=settings)
    (out / "training.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/context_ncn")
    args = parser.parse_args()
    experiment(args.archive, args.out)
