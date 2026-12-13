"""Build the conversational readout and compare online transfer after restart."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import string
from tempfile import TemporaryDirectory

from benchmarks.continual_ncn import exact, independent, starters
from demos.continual_ncn import ContinualChat
from demos.event_ncn import OUT
from demos.learned_chat_ncn import ARCHIVE, DIGEST, ROOT, load_splits, surface, words
from ncn.continual import distance
from ncn.reuse import SharedReadout, lexical, vector


DATA = ROOT / "examples/conversation.jsonl"
EXCHANGE = ["hello", "why are you sorry?"]


def dialogue_diagnostics(model):
    """Development examples. Null means defer to the frozen generator."""
    data = [json.loads(line) for line in DATA.read_text(encoding="utf8").splitlines()]
    examples = [(vector(words(r["prompt"])), r["reply"]) for r in data]
    seen = {lexical(words(r["prompt"])) for r in data}
    checks = {}
    for x in [*EXCHANGE, "hey", "hi", "how are you?", "good evening", "good morning",
              "thanks", "bye", "what are you doing?", "what are you saying?", "I am sorry",
              "can you help me", "why are you sad", "I am not fine", "my friend said hello",
              "hello I lost my job", "why are you here", "what did you mean by that"]:
        tokens = words(x)
        assert lexical(tokens) not in seen
        q = vector(tokens)
        y = model.generate(tokens)
        checks[x] = dict(nearest=min(examples, key=lambda pair: distance(q, pair[0]))[1],
                         shared=surface(y) if y else None)
    return checks


def train(source):
    model = SharedReadout()
    seen = set()
    for line in source.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        x, y = words(row["prompt"]), words(row["reply"])
        if not lexical(x) or not y or lexical(x) in seen:
            raise ValueError("Empty or duplicate training example")
        seen.add(lexical(x))
        model.add(x, y)
    if any(lexical(words(s)) in seen for s in EXCHANGE):
        raise ValueError("Reported prompt leaked into conversation training")
    return model


def fixtures(seed=46):
    rng = random.Random(seed)
    def nonce():
        return "".join(rng.choices(string.ascii_lowercase, k=8))

    stream, copy, transfer, unknown = [], [], [], []
    for prompt, answer in [("My callsign is {}.", "Welcome aboard, {}!"),
                            ("{} checked in.", "I have registered {}."),
                            ("Please label {} for pickup.", "The parcel tagged {} is ready.")]:
        for i in range(18):
            name = nonce()
            (stream if i < 2 else copy).append((prompt.format(name), answer.format(name)))
    # Each identifier has three distinct facts. Recognizing its spelling
    # alone is insufficient to choose a relation.
    names = [nonce() for _ in range(18)]
    for prefix, paraphrase, output in [
            ("Locate {}.", "Which shelf holds {}?", "On shelf {}."),
            ("Route {} now.", "Where should I send {}?", "Send it to desk {}."),
            ("{} status", "How is the experiment with {} going?", "It reached stage {}.")]:
        for i, number in enumerate(rng.sample(range(100, 999), 18)):
            name = names[i]
            reply = output.format(number)
            stream.append((prefix.format(name), reply))
            (stream if i < 2 else transfer).append((paraphrase.format(name), reply))
            unknown.append(paraphrase.format(nonce()))
    # An independent experiment assigns a random signal and a distinct
    # random outcome per group. Neither prompt states group membership.
    consequence = []
    for signal, outcome in zip(rng.sample(range(1000, 2000), 6),
                               rng.sample(range(3000, 4000), 6), strict=True):
        for i in range(10):
            name = nonce()
            stream.append((f"Scan {name}.", f"Reading {signal}."))
            pair = (f"Activate {name}.", f"{name} emits pulse {outcome}.")
            (stream if i < 2 else consequence).append(pair)
    rng.shuffle(stream)
    return stream, dict(copy=copy, transfer=transfer, consequence=consequence), unknown


def nearest(stream, tasks, unknown):
    bank = [(vector(words(x)), words(y)) for x,y in stream]
    def predict(x):
        q = vector(words(x))
        return min(bank, key=lambda pair: distance(q, pair[0]))[1]
    hits = {name: sum(predict(x) == words(y) for x,y in task) for name, task in tasks.items()}
    return dict(exact=hits, recalled=sum(predict(x) == words(y) for x,y in stream),
                unknown_answers=sum(bool(predict(x)) for x in unknown),
                raw_pair_bytes=len(json.dumps(stream, separators=(",", ":")).encode()))


def run(db, readout, reuse, stream, tasks, unknown, probes):
    with closing(ContinualChat(db, readout=readout, reuse=reuse)) as chat:
        exchange = [chat.reply(x) for x in EXCHANGE]
        for x,y in stream:
            chat.learn(x,y)
    with closing(ContinualChat(db, readout=readout, reuse=reuse)) as chat:
        counts = chat.status()
        hits = {name: exact(chat, task) for name, task in tasks.items()}
        activations = 0
        for x in unknown:
            independent(chat, x)
            activations += chat.last_source != "generated"
        recalled = exact(chat, stream)
        answers = [independent(chat, x) for x in probes]
    return dict(exchange=exchange, exact=hits, recalled=recalled, unknown_activations=activations,
                state=counts, sqlite_bytes=db.stat().st_size), answers


def benchmark(readout, archive):
    path = OUT / "model.pt"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    stream, tasks, unknown = fixtures()
    seen = set()
    splits = load_splits(archive, include_context=True)
    starters(splits["valid"], seen, 768)
    probes = [x for x,_ in starters(splits["test"], seen, 160)]
    report = dict(checkpoint=before, archive=DIGEST, seed=46, taught=len(stream),
                  held_out={name:len(task) for name,task in tasks.items()},
                  unknown=len(unknown), dialogue_probes=len(probes), prompts=EXCHANGE,
                  nearest=nearest(stream, tasks, unknown))
    with TemporaryDirectory() as tmp:
        answers = []
        for name, reuse in [("p45", False), ("p46", True)]:
            report[name], result = run(Path(tmp)/(name+".db"), readout, reuse, stream, tasks, unknown, probes)
            answers.append(result)
            if report[name]["recalled"] != len(stream):
                raise AssertionError("Lost an explicit correction")
    report["changed_vs_p45"] = sum(a != b for a,b in zip(*answers, strict=True))
    if hashlib.sha256(path.read_bytes()).hexdigest() != before:
        raise AssertionError("Base checkpoint changed")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/reuse_ncn")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    readout = args.out / "readout.json"
    model = train(DATA)
    readout.write_text(json.dumps(model.pack(), separators=(",", ":"))+"\n", encoding="utf8", newline="\n")
    if not args.build_only:
        report = benchmark(readout, args.archive)
        report["conversation"] = dict(examples=len(model.centers), nodes=len(model.edges),
                                      links=sum(map(len, model.edges.values())), bytes=readout.stat().st_size,
                                      diagnostics=dialogue_diagnostics(model))
        result = json.dumps(report, indent=2)
        (args.out / "results.json").write_text(result+"\n", encoding="utf8")
        print(result)
