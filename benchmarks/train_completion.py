"""Train a 500k crossing word model on speaker turns, with no reply lookahead."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from demos import learned_chat_ncn as lm


def speakers(pairs):
    # The previous listener turn precedes the speaker. Never use the next reply.
    return [([], previous, utterance) for previous, utterance, _ in pairs if utterance]


def losses(decoder, pairs, grid):
    keys, y, _ = lm.encode_examples(decoder.net, pairs, decoder.vocab, "cpu")
    return len(y), {s: float(-np.log2(decoder.event_prob(keys, y, topic_strength=s)).mean())
                    for s in grid}


def train(archive, out):
    data = lm.load_splits(archive)
    listener = lm.load_decoder(lm.OUT/"model.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = speakers(data["train"])
    model, tokens = lm.fit(pairs, device, vocabulary=listener.tokens)
    params = sum(p.numel() for p in model.parameters())
    if params != 500_000 or not torch.isfinite(model.topic_votes).all():
        raise ValueError("Invalid speaker checkpoint")
    decoder = lm.Decoder(model, tokens)
    _, grid = losses(decoder, speakers(data["valid"]), (.25, 1, 4, 16, 64))
    strength = min(grid, key=grid.get)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.pt"
    torch.save(dict(weights=model.state_dict(), tokens=tokens, topic_strength=strength,
                    kind="speaker", corpus_sha256=lm.DIGEST), path)
    speaker = lm.load_decoder(path)
    report = dict(parameters=params, train_turns=len(pairs), validation_grid=grid,
                  corpus_sha256=lm.DIGEST, device=device, torch_version=str(torch.__version__))
    for split in ("valid", "test"):
        evaluation = speakers(data[split])
        report[split] = {}
        for name, net in (("listener", listener), ("speaker", speaker)):
            count, scores = losses(net, evaluation, [net.topic_strength])
            report[split][name] = dict(targets=count, bits_per_token=scores[net.topic_strength])
    (out / "results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=lm.ARCHIVE)
    parser.add_argument("--out", type=Path, default=lm.ROOT / "scratch/word_completion")
    args = parser.parse_args()
    train(args.archive, args.out)
