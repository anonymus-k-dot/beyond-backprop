"""Score an isolated noise-only construction. Only this module knows the key."""
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

from model import construct


# One designated ordinary sense per word. Only correctness against these pairs
# is measured. No part of this table reaches construct().
PAIRS = [
    ("acorn", "the seed of an oak"), ("anchor", "a device that holds a vessel in place"),
    ("candle", "wax with a wick used for light"), ("compass", "an instrument for finding direction"),
    ("dawn", "the first light of day"), ("elbow", "the joint in the middle of an arm"),
    ("feather", "a structure forming part of a bird's plumage"), ("glacier", "a slowly moving mass of ice"),
    ("harbor", "sheltered water where ships can stay"), ("ladder", "a frame with rungs for climbing"),
    ("mirror", "a surface used to see a reflection"), ("needle", "a slender tool for stitching"),
    ("orchard", "land planted with fruit trees"), ("pebble", "a small rounded stone"),
    ("saddle", "a seat fitted to a riding animal"), ("valley", "low land between higher areas"),
]


def hits(pred, key):
    if len(pred) != len(key):
        raise ValueError("Missing predictions")
    return sum(a == b for a, b in zip(pred, key))


def run():
    n = len(PAIRS)
    order = list(range(n))
    Random(81437).shuffle(order)
    key = [order.index(i) for i in range(n)]
    alternative = [(j+1) % n for j in key]
    if hits(key, key) != n or hits(key, alternative) != 0:
        raise AssertionError("Scorer failed planted controls")
    correct, alt, structural = [], [], []
    for seed in range(1024):
        pred, matched = construct(n, seed)
        correct.append(hits(pred, key))
        alt.append(hits(pred, alternative))
        structural.append(matched)
        if seed == 0:
            first = [dict(word=w, target=d, guessed=PAIRS[order[p]][1])
                     for (w, d), p in zip(PAIRS, pred)]
    return dict(seeds=1024, choices=n, chance=1/n, correct=sum(correct),
                guesses=n*len(correct), accuracy=mean(correct)/n,
                seed_mean_standard_error=stdev(correct)/(n*len(correct)**.5),
                relabeled_accuracy=mean(alt)/n, prototype_self_accuracy=mean(structural)/n,
                oracle_accuracy=1., deranged_oracle_accuracy=0., seed_zero=first,
                correct_per_seed=correct, relabeled_correct_per_seed=alt)


if __name__ == "__main__":
    result = run()
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print({k:v for k,v in result.items() if not isinstance(v, list)})
