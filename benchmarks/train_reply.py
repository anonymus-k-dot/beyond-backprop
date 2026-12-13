"""Fit the gradient-free NCN listener and measure prompt dependence."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

import ncn
from demos.learned_chat_ncn import ARCHIVE, DIGEST, END, ROOT, START, UNK, V, load_splits
from demos.reply_ncn import CELLS, CUE, ReplyDecoder, ReplyNetwork, cues


LOCAL = (46_000, 54_000, 50_000)


def events(pairs, vocab):
    rows, ends = [], []
    for _, _, reply in pairs:
        seq = [START]*3 + [vocab.get(w, UNK) for w in reply] + [END]
        rows.extend(zip(seq, seq[1:], seq[2:], seq[3:]))
        ends.append(len(rows))
    data = torch.tensor(rows)
    return ReplyNetwork.context_keys(data[:, :3]), data[:, 3].numpy(), ends


def transitions(keys, y):
    # Interpolate retained masses with the shorter history. Omitted counts
    # and distinct types contribute to the backoff weight.
    for key, limit in zip(keys, LOCAL):
        code, counts = np.unique(key*V+y, return_counts=True)
        keep = np.sort(np.lexsort((code, -counts))[:limit])
        source, start, types = np.unique(code//V, return_index=True, return_counts=True)
        chosen, cuts, n = np.unique(code[keep]//V, return_index=True, return_counts=True)
        pos = source.searchsorted(chosen)
        omitted = np.add.reduceat(counts, start)[pos] - np.add.reduceat(counts[keep], cuts)
        yield code[keep], counts[keep] * np.repeat(n/(omitted+types[pos]), n)


def indicators(rows, width):
    indices = np.concatenate(rows).astype(np.int32)
    bounds = np.cumsum([0]+list(map(len, rows)))
    return sparse.csr_matrix((np.ones(len(indices)), indices, bounds), shape=(len(rows), width))


def grow(x, y, budget, rounds=1):
    """Greedy batches of positive ridge fits to residual reply-word presence."""
    support = np.asarray(x.sum(axis=0)).ravel()
    freq = np.asarray(y.mean(axis=0)).ravel()
    observed = (x.T @ y).tocoo()
    keep = observed.data >= 2
    i, j = observed.row[keep], observed.col[keep]
    count = observed.data[keep]
    residual = count - support[i]*freq[j]
    weights = np.zeros(len(i))
    stats = []
    for size in map(len, np.array_split(np.arange(budget), rounds)):
        # X_i.T @ (Y_j - mean_j - X @ W_j). Standardize gains by
        # target frequency so common words do not consume the whole budget.
        height = np.maximum(residual, 0) / (support[i]+12)
        gain = height * residual / (freq[j]+.001)
        gain[weights > 0] = 0
        chosen = np.argpartition(-gain, size-1)[:size]
        if gain[chosen].min() <= 0:
            raise ValueError("Insufficient positive residuals for the requested budget")
        # Solve one scale per reply word along this batch's direction.
        # Cues overlap, so independently fitted heights can overshoot.
        h, dest = height[chosen], j[chosen]
        delta = sparse.csr_matrix((h, (i[chosen], dest)), shape=(x.shape[1], V))
        pred = x @ delta
        cross = np.bincount(dest, h*residual[chosen], minlength=V)
        energy = np.asarray(pred.power(2).sum(axis=0)).ravel()
        denom = energy + 12*np.bincount(dest, h*h, minlength=V)
        step = cross / np.maximum(denom, 1e-12)
        weights[chosen] = h * step[dest]
        if len(stats)+1 < rounds:
            projection = (x.T @ pred).tocsr()
            residual -= np.asarray(projection[i, j]).ravel() * step[j]
        stats.append(dict(added=size, squared_error_drop=float(step @ (2*cross - energy*step))))
    selected = weights > 0
    return i[selected], j[selected], weights[selected] / (freq[j[selected]]+.0005), stats


def fit(pairs, rounds=1, *, extra_cells=None):
    counts = Counter()
    for _, prompt, target in pairs:
        counts.update(prompt)
        counts.update(target)
    tokens = ["<unk>", "<start>", "<end>"] + [w for w, _ in counts.most_common(V-3)]
    vocab = {w: i for i, w in enumerate(tokens)}
    keys, y, _ = events(pairs, vocab)
    prior = np.bincount(y, minlength=V) + .1
    local = list(transitions(keys, y))
    source, targets = [], []
    def encode(seq):
        return [vocab.get(w, UNK) for w in seq]
    for old, prompt, target in pairs:
        source.append(cues(encode(old), encode(prompt)))
        targets.append(sorted(set(encode(target))-{UNK}))
    df = Counter(w for row in source for w in row)
    active = np.array(sorted(w for w, n in df.items() if n >= 4))
    index = {w: k for k, w in enumerate(active)}
    x = indicators([[index[w] for w in row if w in index] for row in source], len(active))
    z = indicators(targets, V)
    if extra_cells is not None:
        local.extend(extra_cells(vocab, z))
    budget = CELLS - sum(len(code) for code, _ in local)
    i, j, lift, stats = grow(x, z, budget, rounds)
    local.append(((CUE+active[i])*V+j, lift))
    code, h = map(np.concatenate, zip(*local))
    order = np.argsort(code)
    net = ReplyNetwork()
    net.prior.copy_(torch.from_numpy(prior/prior.sum()))
    net.center.copy_(torch.from_numpy(code[order]//V))
    net.dest.copy_(torch.from_numpy(code[order]%V))
    height = torch.tensor(h[order], dtype=torch.float32)
    net.displacement.copy_(ncn.preimage(torch.zeros_like(height), torch.ones_like(height), height))
    return ReplyDecoder(net, tokens), stats


def score(decoder, data, pairs, strength):
    from demos.learned_chat_ncn import tilted_event_prob
    keys, y, ends = data
    if strength == 0:
        p = decoder.event_prob(keys, y)
    else:
        decoder.strength = strength
        p = tilted_event_prob(decoder, keys, y, ends, pairs, decoder.vocab)
    return -np.log2(p)


def evaluate(decoder, pairs):
    data = events(pairs, decoder.vocab)
    n = len(pairs)//2
    # Exchange whole contexts between the two halves, keeping the true
    # response prefixes fixed. Ignore an odd leftover in the pairing test.
    swapped = pairs[n:2*n] + pairs[:n] + pairs[2*n:]
    true = score(decoder, data, pairs, decoder.strength)
    wrong = score(decoder, data, swapped, decoder.strength)
    local = score(decoder, data, pairs, 0)
    margins = np.add.reduceat(wrong-true, [0]+data[2][:-1])
    delta = margins[:n] + margins[n:2*n]
    return dict(turns=len(pairs), targets=len(true),
                bits_per_token=dict(local_only=float(local.mean()), true_prompt=float(true.mean()),
                                    swapped_prompt=float(wrong.mean())),
                pairs=n, correct=int((delta > 1e-9).sum()), tied=int((abs(delta)<=1e-9).sum()),
                paired_accuracy=float(((delta>1e-9)+.5*(abs(delta)<=1e-9)).mean()))


def experiment(archive, out, rounds=1):
    splits = load_splits(archive)
    decoder, growth = fit(splits["train"], rounds)
    params = sum(p.numel() for p in decoder.net.parameters())
    assert params == 500_000
    out.mkdir(parents=True, exist_ok=True)
    valid = splits["valid"]
    data = events(valid, decoder.vocab)
    grid = {}
    for s in (0., .5, .75, 1., 1.25, 1.5):
        grid[s] = float(score(decoder, data, valid, s).mean())
        print("Validation", s, grid[s], flush=True)
    decoder.strength = min(grid, key=grid.get)
    torch.save(dict(weights=decoder.net.state_dict(), tokens=decoder.tokens,
                    strength=decoder.strength), out/"model.pt")
    report = dict(parameters=params, corpus_sha256=DIGEST, train_turns=len(splits["train"]),
                  local_cells=LOCAL, growth=growth, validation_bits=grid, strength=decoder.strength,
                  test=evaluate(decoder, splits["test"]))
    print(report["test"], flush=True)
    (out/"results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/reply_ncn")
    parser.add_argument("--rounds", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    experiment(args.archive, args.out, args.rounds)
