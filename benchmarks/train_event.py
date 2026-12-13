"""Fit sparse NCN event and response connections by closed-form ridge solves."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from scipy import linalg, sparse
from threadpoolctl import threadpool_limits

from benchmarks.atomic_data import ATOMIC, DIGEST as ATOMIC_HASH, read_atomic
from benchmarks.train_context import strongest, situation_cells
from benchmarks.train_reply import events, fit, indicators
from demos.event_ncn import BRIDGE, EVENT, EventDecoder, features
from demos.learned_chat_ncn import ARCHIVE, DIGEST, ROOT, UNK, V, load_splits, reweighted_event_prob


def lemma_table(atomic, train):
    from lemminflect import getLemma
    vocab = {w for row in atomic for part in row for w in part}
    vocab.update(w for row in train for part in row for w in part)
    aliases = {}
    for w in sorted(vocab):
        forms = getLemma(w, "VERB", lemmatize_oov=False)
        if forms and forms[0] != w:
            aliases[w] = forms[0]
    return aliases


def design(rows, columns):
    index = {w: i for i, w in enumerate(columns)}
    return indicators([sorted({index[w] for w in row if w in index}) for row in rows], len(columns))


def solve(x, y, penalty):
    """Centered normal equations. Use no intercept at inference to predict departures from the mean."""
    n = x.shape[0]
    mean_x = np.asarray(x.mean(axis=0)).ravel()
    mean_y = np.asarray(y.mean(axis=0)).ravel()
    gram = (x.T @ x).toarray() - n * np.outer(mean_x, mean_x)
    rhs = (x.T @ y).toarray() - n * np.outer(mean_x, mean_y)
    gram.flat[::len(gram)+1] += penalty
    beta = linalg.solve(gram, rhs, assume_a="pos", overwrite_b=True)
    return beta, gram.diagonal(), mean_y


def prune(beta, energy, freq, size, floor):
    # Approximate deletion cost per coefficient, balanced across output words.
    gain = beta**2 * energy[:, None] / (freq+floor)
    i, j = strongest(gain, size)
    return i, j, beta[i, j]


def connections(base, i, j, values):
    return (base+2*i+(values<0))*V+j, np.abs(values)


def within_topic(train, lemmas):
    """Pair messages by a rare shared term. The reply has no role in matching."""
    rows = [{lemmas.get(w, w) for w in user} for _, user, _ in train]
    count = Counter(w for row in rows for w in row)
    partners = np.arange(len(rows))
    groups = {}
    for i, row in enumerate(rows):
        candidates = [(count[w], w) for w in row if 8 <= count[w] < len(rows)*.10]
        if candidates:
            groups.setdefault(min(candidates)[1], []).append(i)
    for group in groups.values():
        partners[group] = np.roll(group, 1)
    return partners


def learn_cells(atomic, train, targets, meta, full):
    lemmas = meta["lemmas"]
    occurrences = [features(row[0], lemmas) for row in atomic]
    tally = Counter(f for row in occurrences for f in sorted(row))
    meta["inputs"] = sorted(f for f, count in tally.items() if 4 <= count < len(atomic)*.5)
    x = design(occurrences, meta["inputs"])
    heads = []
    for column, name, width, budget in ((1, "effects", 2048, 28_000), (2, "reactions", 512, 10_000)):
        rows = [sorted({lemmas.get(w,w) for w in row[column]}) for row in atomic]
        counts = Counter(w for row in rows for w in row)
        tokens = [w for w, count in counts.most_common() if count < len(rows)*.25][:width]
        meta[name] = tokens
        # A missing annotation is not evidence against every possible word.
        available = np.array([bool(row) for row in rows])
        beta, energy, freq = solve(x[available], design(rows, tokens)[available], 6.)
        i, j, values = prune(beta, energy, freq, budget, .003)
        height = values / np.sqrt(freq[j]+.003)
        heads.append(sparse.csr_matrix((height, (i,j)), shape=beta.shape))
        offset = 0 if column == 1 else len(meta["effects"])
        yield connections(EVENT, i, j+offset, height)
    # The only information entering the bridge is the predicted event outcome.
    dialogue = design((features(user[-64:], lemmas) for _, user, _ in train), meta["inputs"])
    latent = (dialogue @ sparse.hstack(heads, format="csr")).maximum(0).tocsr()
    latent.eliminate_zeros()
    norm = np.sqrt(np.asarray(latent.power(2).sum(axis=1)).ravel())
    latent = sparse.diags(1/np.maximum(norm, 1e-9)) @ latent
    freq = np.asarray(targets.mean(axis=0)).ravel()
    if full:
        # Subtraction cancels evidence shared by the two messages. Fit
        # differences of reply indicators using differences in forecasts.
        paired = within_topic(train, lemmas)
        latent = latent - latent[paired]
        targets = targets - targets[paired]
    beta, energy, _ = solve(latent, targets, 12.)
    i, j, values = prune(beta, energy, freq, 10_000, .002)
    yield connections(BRIDGE, i, j, values / (freq[j]+.01))


def contexts(d, rows):
    return [([d.vocab.get(w, UNK) for w in old], user[-64:], [t[-64:] for t in prior])
            for old, user, _, prior, _ in rows]


def bits(d, data, inputs, scale=1.):
    boosts = (d.condition(*row, scale=scale) for row in inputs)
    return -np.log2(reweighted_event_prob(d, *data, boosts))


def experiment(archive, atomic_path, out, first=False):
    splits = load_splits(archive, include_context=True)
    train = [r[:3] for r in splits["train"]]
    atomic = read_atomic(atomic_path)["trn"]
    labels = ["unused"] if first else sorted({r[4] for r in splits["train"]})
    meta = dict(lemmas=lemma_table(atomic, train), labels=labels)
    def extra(vocab, targets):
        if not first:
            yield from situation_cells(splits["train"], labels, vocab, targets)
        yield from learn_cells(atomic, train, targets, meta, not first)
    with threadpool_limits(limits=4):
        base, growth = fit(train, extra_cells=extra)
    d = EventDecoder(base.net, base.tokens, meta, 0., 0.)
    params = sum(p.numel() for p in d.net.parameters())
    assert params == 500_000
    out.mkdir(parents=True, exist_ok=True)
    valid = splits["valid"]
    data = events([r[:3] for r in valid], d.vocab)
    inputs = contexts(d, valid)
    components = [d.components(*row) for row in inputs]
    def loss(bridge, reaction):
        boosts = (a+bridge*b+reaction*c for a,b,c in components)
        return float(-np.log2(reweighted_event_prob(d, *data, boosts)).mean())
    grid = {s: loss(s, 0.) for s in (0., .1, .25, .5, 1.)}
    strength = min(grid, key=grid.get)
    transfer = {0.: grid[strength]}
    if not first:
        transfer.update({s: loss(strength, s) for s in (.1, .25, .5, 1.)})
    settings = dict(bridge_weight=strength, reaction_weight=min(transfer, key=transfer.get))
    torch.save(dict(weights=d.net.state_dict(), tokens=d.tokens, meta=meta, settings=settings), out/"model.pt")
    report = dict(parameters=params, event_hash=ATOMIC_HASH, dialogue_hash=DIGEST,
                  train_events=len(atomic), train_turns=len(train), validation_turns=len(valid),
                  features=len(meta["inputs"]), growth=growth, validation_bits=grid,
                  transfer_bits=transfer, settings=settings)
    print(report, flush=True)
    (out/"training.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--atomic", type=Path, default=ATOMIC)
    parser.add_argument("--out", type=Path, default=ROOT/"scratch/event_ncn")
    parser.add_argument("--first", action="store_true", help="Rebuild the initial unpaired experiment")
    args = parser.parse_args()
    experiment(args.archive, args.atomic, args.out, args.first)
