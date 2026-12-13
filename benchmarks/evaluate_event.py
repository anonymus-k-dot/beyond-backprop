"""Compare conditional replies and independent assignment of unseen consequences."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import triu

from benchmarks.atomic_data import ATOMIC, read_atomic
from benchmarks.context_probes import CONTRASTS
from benchmarks.evaluate_context import assignment, raw_pairs, topic_pairs
from benchmarks.train_event import bits, contexts
from benchmarks.train_reply import events
from demos.context_ncn import load as context_model
from demos.event_ncn import EventChat, OUT
from demos.learned_chat_ncn import ARCHIVE, ROOT, load_splits, UNK, surface, words


def metric(margins):
    values = np.asarray(margins)
    wins = int((values > 1e-9).sum())
    ties = int((np.abs(values)<=1e-9).sum())
    return dict(pairs=len(values), correct=wins, ties=ties, accuracy=(wins+.5*ties)/len(values))


def matched(features):
    tf = TfidfVectorizer(analyzer=sorted, max_df=.15, binary=True).fit_transform(features)
    sim = triu(tf @ tf.T, k=1, format="coo")
    used, pairs = set(), []
    for k in np.argsort(-sim.data, kind="stable"):
        if sim.data[k] < .2:
            break
        i, j = sim.row[k], sim.col[k]
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update((i, j))
    return pairs


def graph_scores(d, old, graph):
    # Exclude training events that differ only in inflection or punctuation.
    def normalize(seq):
        return tuple(d.lemmas.get(w, w) for w in seq if w.isalpha())
    train = {normalize(r[0]) for r in graph["trn"]}
    test = [r for r in graph["tst"] if normalize(r[0]) not in train]
    sources = [set(normalize(r[0])) for r in test]
    matched_pairs = matched(sources)
    order = np.random.default_rng(44).permutation(len(test))
    random_pairs = list(zip(order[::2], order[1::2]))
    preds = np.stack([d.predict(r[0]) for r in test])
    baseline = np.stack([old.condition([], [old.vocab.get(w, UNK) for w in r[0]])[0] for r in test])
    report = dict(test_events=len(graph["tst"]), retained=len(test))
    for relation, tokens, offset, column in (
            ("effects", d.effects, 0, 1), ("reactions", d.reactions, len(d.effects), 2)):
        index = {w: i for i, w in enumerate(tokens)}
        rows = [set(normalize(row[column])) & index.keys() for row in test]
        scores = preds[:, offset:offset+len(tokens)]
        old_scores = np.zeros_like(scores)
        for i, word in enumerate(old.tokens):
            lemma = d.lemmas.get(word, word)
            if lemma in index:
                j = index[lemma]
                old_scores[:, j] = np.maximum(old_scores[:, j], baseline[:, i])
        overlap = np.array([[float(w in row) for w in tokens] for row in sources])
        variants = dict(event=scores, shuffled=scores[order], overlap=overlap, listener=old_scores)
        report[relation] = {}
        for name, pairs, mask in (("random", random_pairs, False), ("similar", matched_pairs, False),
                                  ("similar_no_copy", matched_pairs, True)):
            margins = {k: [] for k in variants}
            for i, j in pairs:
                exclude = sources[i] | sources[j] if mask else set()
                left = sorted(index[w] for w in rows[i]-exclude)
                right = sorted(index[w] for w in rows[j]-exclude)
                if not left or not right:
                    continue
                for key, values in variants.items():
                    delta = values[i]-values[j]
                    margins[key].append(float(delta[left].mean()-delta[right].mean()))
            report[relation][name] = {k: metric(v) for k, v in margins.items()}
    return report


def compare(d, rows, scale):
    inputs = contexts(d, rows)
    data = events([r[:3] for r in rows], d.vocab)
    swapped = [inputs[i ^ 1] for i in range(len(rows))]
    diff = bits(d, data, swapped, scale) - bits(d, data, inputs, scale)
    per_reply = np.add.reduceat(diff, [0]+data[2][:-1])
    return metric(per_reply.reshape(-1, 2).sum(1))


def evaluate(path, archive, atomic):
    chat = EventChat(path)
    d, old = chat.decoder, context_model()
    report = dict(graph=graph_scores(d, old, read_atomic(atomic)))
    print(report["graph"], flush=True)
    splits = load_splits(archive, include_context=True)
    test = splits["test"]
    data = events([r[:3] for r in test], d.vocab)
    inputs = contexts(d, test)
    report["bits_per_token"] = dict(disabled=float(bits(d, data, inputs, 0.).mean()),
                                    event=float(bits(d, data, inputs).mean()))
    for name, rows in (("topic", topic_pairs(test)), ("outcomes", raw_pairs()),
                       ("earlier", raw_pairs(history=True))):
        report[name] = dict(context=assignment(old, rows), disabled=compare(d, rows, 0.),
                            event=compare(d, rows, 1.))
        print(name, report[name], flush=True)
    report["examples"] = []
    for a,b,_,_ in CONTRASTS:
        for prompt in (a,b):
            chat.previous.clear()
            chat.recent.clear()
            report["examples"].append(dict(prompt=prompt, reply=chat.reply(prompt), **d.forecast(prompt)))
    report["changed_on_contrast"] = sum(a["reply"] != b["reply"] for a, b in
                                       zip(report["examples"][::2], report["examples"][1::2]))
    prompts = [surface(row[1]) for row in test if not row[3]][:64]
    training = {tuple(r[2]) for r in splits["train"]}
    replies = []
    for prompt in prompts:
        chat.previous.clear()
        chat.recent.clear()
        replies.append(tuple(words(chat.reply(prompt))))
    report["generation"] = dict(count=len(replies), distinct=len(set(replies)),
                                training_matches=sum(r in training for r in replies),
                                punctuated=sum(bool(r) and r[-1] in ".!?" for r in replies))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--atomic", type=Path, default=ATOMIC)
    parser.add_argument("--model", type=Path, default=OUT/"model.pt")
    parser.add_argument("--out", type=Path, default=ROOT/"scratch/event_ncn")
    args = parser.parse_args()
    report = evaluate(args.model, args.archive, args.atomic)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
