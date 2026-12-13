"""Held-out history tests, topic-matched assignment and outcome probes."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import triu

from benchmarks.context_probes import CONTRASTS
from benchmarks.train_context import bits, encode
from benchmarks.train_reply import events, score
from demos.context_ncn import OUT, ContextChat
from demos.learned_chat_ncn import ARCHIVE, ROOT, load_splits, words
from demos.reply_ncn import load as baseline


def topic_pairs(rows):
    """Disjoint starters with shared TF-IDF vocabulary and differing labels."""
    starters = [r for r in rows if not r[3]]
    matrix = TfidfVectorizer(analyzer=lambda x: x, min_df=2, max_df=.1, binary=True).fit_transform(
        [row[1] for row in starters])
    sim = triu(matrix @ matrix.T, k=1, format="coo")
    eligible = np.flatnonzero(sim.data >= .25)
    order = np.lexsort((sim.col[eligible], sim.row[eligible], -sim.data[eligible]))
    taken, pairs = set(), []
    for k in eligible[order]:
        a, b = sim.row[k], sim.col[k]
        if a in taken or b in taken or starters[a][4] == starters[b][4]:
            continue
        pairs.extend([starters[a], starters[b]])
        taken.update((a, b))
    return pairs


def raw_pairs(history=False):
    rows = []
    for a, b, first, second in CONTRASTS:
        for user, target in ((a, first), (b, second)):
            prior = [words(user)] if history else []
            current = words("It happened yesterday.") if history else words(user)
            rows.append(([], current, words(target), prior, None))
    return rows


def assignment(model, rows, *, old=False, **kwargs):
    triples = [r[:3] for r in rows]
    data = events(triples, model.vocab)
    if old:
        def losses(inputs):
            return score(model, data, inputs, model.strength)
        inputs = triples
    else:
        def losses(inputs):
            return bits(model, data, inputs, **kwargs)
        inputs = [encode(model, r) for r in rows]
    shifted = [inputs[i ^ 1] for i in range(len(inputs))]
    margins = np.add.reduceat(losses(shifted)-losses(inputs), [0]+data[2][:-1])
    total = margins.reshape(-1, 2).sum(1)
    correct = int((total > 1e-9).sum())
    ties = int((np.abs(total) <= 1e-9).sum())
    return dict(pairs=len(total), correct=correct, ties=ties, accuracy=(correct+.5*ties)/len(total))


def evaluate(chat, test):
    d = chat.decoder
    old = baseline()
    assert old.tokens == d.tokens
    triples = [r[:3] for r in test]
    data = events(triples, d.vocab)
    contexts = [encode(d, row) for row in test]
    depth = np.array([len(row[3]) for row in test])
    later = depth > 0
    lengths = np.diff([0]+data[2])
    mask = np.repeat(later, lengths)
    deep = np.repeat(depth > 1, lengths)
    last_only = [(old, user, prior[-1:]) for old, user, prior in contexts]
    swapped = contexts.copy()
    for count in range(1, depth.max()+1):
        indices = np.flatnonzero(depth == count)
        for i, j in zip(indices, np.roll(indices, len(indices)//2)):
            swapped[i] = contexts[i][:2] + (contexts[j][2],)
    report = dict(turns=len(test), later_turns=int(later.sum()), targets=len(mask),
                  later_targets=int(mask.sum()), deeper_turns=int((depth>1).sum()),
                  deeper_targets=int(deep.sum()), likelihood={})
    for name, inputs, options in (
            ("p42", contexts, {}), ("direct", contexts, dict(memory=0., tone=0.)),
            ("no_situation", contexts, dict(tone=0.)), ("no_history", contexts, dict(memory=0.)),
            ("swapped_history", swapped, {}), ("last_only", last_only, {}), ("full", contexts, {})):
        loss = (score(old, data, triples, old.strength) if name == "p42" else
                bits(d, data, inputs, **options))
        summary = dict(bits=float(loss.mean()), later_bits=float(loss[mask].mean()),
                       deeper_bits=float(loss[deep].mean()))
        print(name, summary, flush=True)
        report["likelihood"][name] = summary
    for task, rows in (("same_topic", topic_pairs(test)), ("outcomes", raw_pairs()),
                       ("earlier_outcomes", raw_pairs(history=True))):
        report[task] = dict(p42=assignment(old, rows, old=True),
                            direct=assignment(d, rows, memory=0., tone=0.),
                            no_situation=assignment(d, rows, tone=0.),
                            full=assignment(d, rows))
        print(task, report[task], flush=True)
    report["emotion"] = {}
    for memory in [0., d.memory]:
        guessed = [d.labels[d.condition(*c, memory=memory)[1].argmax()] for c in contexts]
        hit = np.array([r[4] == g for r, g in zip(test, guessed)])
        report["emotion"][str(memory)] = dict(first=float(hit[~later].mean()), later=float(hit[later].mean()))
    report["examples"] = []
    for a, b, _, _ in CONTRASTS:
        for prompt in [a, b]:
            chat.previous.clear()
            chat.recent.clear()
            reply = chat.reply(prompt)
            # Hold the last assistant answer fixed (empty), as for raw_pairs.
            chat.recent.clear()
            followup = chat.reply("It happened yesterday.")
            report["examples"].append(dict(prompt=prompt, reply=reply, history_only=followup))
    report["different_answers"] = {
        key: sum(a[key] != b[key] for a, b in zip(report["examples"][::2], report["examples"][1::2]))
        for key in ("reply", "history_only")}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--model", type=Path, default=OUT/"model.pt")
    parser.add_argument("--out", type=Path, default=ROOT/"scratch/context_ncn")
    args = parser.parse_args()
    result = evaluate(ContextChat(args.model), load_splits(args.archive, include_context=True)["test"])
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
