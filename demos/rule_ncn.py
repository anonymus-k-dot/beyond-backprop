"""Build or run a small English word model from rules, without training text."""
import argparse
import random
import re
from pathlib import Path

import torch

import ncn


PHASES = ("start", "subject", "subject_noun", "predicate", "place_det", "place",
          "verb", "object_det", "object", "ending", "period")
ANIMALS = ("bird", "fox", "rabbit", "owl")
ANIMALS_PL = ("birds", "foxes", "rabbits", "owls")
PLACES = ("garden", "river", "bridge", "trees", "hills")
ADJECTIVES = ("small", "young", "quiet", "tired")
ADVERBS = ("quietly", "slowly", "nearby")


def grammar():
    # A lexical entry gives relative mass, next phase, and an optional assignment
    # to the subject-number register. Location and object nouns leave it unchanged.
    ordinary = {phase: {} for phase in PHASES}
    agreement = {}

    def add(table, words, weight, destination, plural=None):
        table.update({w: (weight, PHASES.index(destination), plural) for w in words})

    add(ordinary["start"], ("the",), 8, "subject")
    add(ordinary["start"], ("it", "she", "he"), 1, "verb", False)
    add(ordinary["start"], ("they",), 2, "verb", True)
    add(ordinary["subject"], ADJECTIVES, 1, "subject_noun")
    for phase in ("subject", "subject_noun"):
        add(ordinary[phase], ANIMALS, 1, "predicate", False)
        add(ordinary[phase], ANIMALS_PL, 1, "predicate", True)
    add(ordinary["predicate"], ("near", "beside"), 1, "place_det")
    add(ordinary["place_det"], ("the",), 1, "place")
    add(ordinary["place"], PLACES, 1, "verb")
    for phase in ("predicate", "verb"):
        plural = ordinary[phase].copy()
        for singular_words, plural_words, dest in (
                (("rests", "waits", "walks"), ("rest", "wait", "walk"), "ending"),
                (("follows", "watches"), ("follow", "watch"), "object_det")):
            add(ordinary[phase], singular_words, 1, dest)
            add(plural, plural_words, 1, dest)
        agreement[phase] = plural
    add(ordinary["object_det"], ("the",), 1, "object")
    add(ordinary["object"], ANIMALS + ANIMALS_PL, 1, "ending")
    add(ordinary["ending"], (".",), 4, "start", False)
    add(ordinary["ending"], ADVERBS, 1, "period")
    add(ordinary["period"], (".",), 1, "start", False)
    return ordinary, agreement


@torch.inference_mode()
def build(seed=0):
    ordinary, agreement = grammar()
    tables = [*ordinary.values(), *agreement.values()]
    words = sorted({w for table in tables for w in table})
    index = {w: i for i, w in enumerate(words)}
    gen = random.Random(seed)

    def mass(table):
        result = torch.zeros(len(words), dtype=torch.float64)
        for word, (weight, _, _) in table.items():
            result[index[word]] = weight
        return result

    def unit(delta):
        height = delta.abs().max()
        # At a matching predicate z=0. NCN's inverse picks a branch from noise.
        initial = torch.tensor(gen.gauss(0, 1), dtype=torch.float64)
        displacement = ncn.preimage(torch.zeros_like(height), initial, height)
        slope = gen.choice((-3, -2, 2, 3)) * height
        return slope, displacement, delta / height

    roots, edits, parents, transitions = [], [], [], []
    for i, phase in enumerate(PHASES):
        target = mass(ordinary[phase])
        roots.append(unit(target))
        entries = ordinary[phase].copy()
        if phase in agreement:
            residual = mass(agreement[phase]) - target
            if residual.any():
                edits.append(unit(residual))
                parents.append(i)
            entries.update(agreement[phase])
        transitions.append({w: (dest, number) for w, (_, dest, number) in entries.items()})

    def bank(units):
        slope, displacement, output = zip(*units)
        return dict(slope=torch.stack(slope), d=torch.stack(displacement), output=torch.stack(output))

    return dict(architecture="rule_ncn", version=1, words=words, phases=torch.arange(len(roots)),
                roots=bank(roots), edits=bank(edits), parents=torch.tensor(parents), transitions=transitions)


@torch.inference_mode()
def distribution(model, state, agreement=True):
    phase, plural = state
    roots = model["roots"]
    h = ncn.crossing((model["phases"] - phase) * roots["slope"], roots["d"])
    weights = h @ roots["output"]
    if agreement:
        p = model["parents"]
        active = h[p] / roots["d"][p].abs()
        edit = model["edits"]
        gate = (2 - active - int(plural)) * edit["slope"]
        weights = weights + ncn.crossing(gate, edit["d"]) @ edit["output"]
    return weights / weights.sum()


def advance(model, state, word):
    dest, number = model["transitions"][state[0]][word]
    return dest, state[1] if number is None else number


def parse(model, prompt):
    state = (0, False)
    tokens = re.findall(r"\w+|[^\w\s]", prompt.casefold())
    for pos, word in enumerate(tokens, start=1):
        probs = distribution(model, state)
        legal = [w for w, prob in zip(model["words"], probs.tolist()) if prob > 0]
        if word not in legal:
            raise ValueError(f"Word {pos} ({word!r}) is outside this grammar here. Expected {', '.join(legal)}.")
        state = advance(model, state, word)
    return tokens, state


def generate(model, prompt="", sentences=1, seed=0):
    if sentences <= 0:
        raise ValueError("The sentence count must be positive")
    tokens, state = parse(model, prompt)
    rng = random.Random(seed)
    for _ in range(sentences):
        while True:
            w = rng.choices(model["words"], weights=distribution(model, state).tolist(), k=1)[0]
            tokens.append(w)
            state = advance(model, state, w)
            if w == ".":
                break
    return " ".join(w.capitalize() if i == 0 or tokens[i-1] == "." else w
                    for i, w in enumerate(tokens)).replace(" .", ".")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--seed", type=int, default=0)
    for cmd in ("next", "generate"):
        run = sub.add_parser(cmd)
        run.add_argument("prompt", nargs="?", default="")
        run.add_argument("--model", type=Path, help="Load an exported model. By default compile in memory.")
        if cmd == "generate":
            run.add_argument("--sentences", type=int, default=1)
            run.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "build":
        model = build(args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, args.out)
    else:
        model = torch.load(args.model, map_location="cpu", weights_only=True) if args.model else build()
        if model.get("architecture") != "rule_ncn" or model.get("version") != 1:
            parser.error("Expected a rule_ncn version 1 model")
        try:
            if args.command == "generate":
                print(generate(model, args.prompt, args.sentences, args.seed))
            else:
                _, state = parse(model, args.prompt)
                for w, p in zip(model["words"], distribution(model, state).tolist()):
                    if p > 0:
                        print(f"{w:12} {p:.6f}")
        except ValueError as exc:
            parser.error(str(exc))
