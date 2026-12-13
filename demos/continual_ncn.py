"""Teach the frozen Event NCN from trusted feedback, one example at a time."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from demos.event_ncn import EventChat, MEMORY, OUT
from demos.learned_chat_ncn import ROOT, START, UNK, surface, words
from ncn.continual import (CONFIDENCE, END, START as BOS, GrowthPolicy,
                           Layer, distance, loss, mix_targets, propose)


DEFAULT_STATE = ROOT / "data/continual_ncn.sqlite"
FORMAT = "ncn-online-1"


def digest(tokens):
    return hashlib.sha256(" ".join(tokens).encode()).hexdigest()


def checked(text, limit):
    if not isinstance(text, str):
        raise ValueError("Expected text")
    tokens = words(text)
    if not 1 <= len(tokens) <= limit:
        raise ValueError(f"Expected 1 to {limit} English tokens")
    return tokens


class ContinualChat(EventChat):
    """SQLite stores learned parameters and protection centers, never base weights."""
    last_source = "generated"

    def __init__(self, state=DEFAULT_STATE, *, path=OUT/"model.pt", adaptive=True):
        super().__init__(path)
        self.adaptive = adaptive
        self.layers = {}
        self.policy = GrowthPolicy()
        self.version = 0
        self.last_prompt = None
        self.state = Path(state)
        self.state.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(state), timeout=15.)
        identity = (FORMAT, hashlib.sha256(Path(path).read_bytes()).hexdigest(), int(adaptive))
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute("CREATE TABLE IF NOT EXISTS model(format TEXT, base TEXT, adaptive INTEGER)")
                saved = self.db.execute("SELECT * FROM model").fetchone()
                if saved is None:
                    self.db.execute("INSERT INTO model VALUES(?,?,?)", identity)
                elif saved != identity:
                    raise ValueError("State belongs to a different checkpoint, format or growth policy")
                self.db.execute("""CREATE TABLE IF NOT EXISTS births(
                    id INTEGER PRIMARY KEY, prompt TEXT UNIQUE, target TEXT, center TEXT,
                    clearance REAL, radius REAL, depth INTEGER, units TEXT, policy TEXT, decision TEXT)""")
                self.sync()
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    def sync(self):
        for row in self.db.execute("SELECT * FROM births WHERE id>? ORDER BY id", (self.version,)):
            idx, key, target, vec, cap, width, depth, units, policy, _ = row
            layer = Layer.unpack(json.loads(vec), cap, width, depth, json.loads(units))
            self.layers[key] = (target, layer)
            self.policy = GrowthPolicy(**json.loads(policy))
            self.version = idx

    def status(self):
        self.sync()
        return dict(observations=self.version,
                    protected=sum(target is None for target, _ in self.layers.values()),
                    neurons=sum(len(layer.units) for _, layer in self.layers.values()),
                    policy=asdict(self.policy))

    def command(self, line):
        cmd, _, arg = line.partition(" ")
        try:
            if cmd == "/stats":
                return json.dumps(self.status())
            if cmd == "/protect":
                result = self.learn(arg)
            elif cmd == "/correct":
                if not self.last_prompt:
                    raise ValueError("Send a message before correcting its reply.")
                result = self.learn(self.last_prompt, arg)
            elif cmd == "/teach":
                prompt, sep, reply = arg.partition("=>")
                if not sep:
                    raise ValueError("Use /teach message => desired reply")
                result = self.learn(prompt, reply)
            else:
                return None
        except ValueError as exc:
            return str(exc)
        return f"{result['status'].capitalize()}. Added {result['added']} neurons."

    def center(self, prompt):
        """Keep unseen spellings distinct while sharing evidence between inflections."""
        d = self.decoder
        terms = {}
        for i, w in enumerate(prompt):
            mass = d.prior[d.vocab[w]] if w in d.vocab else 1e-6
            weight = min(3., -math.log(mass)/4)
            terms[w] = weight
            terms["="+d.lemmas.get(w, w)] = .65*weight
            if i:
                terms[prompt[i-1]+" "+w] = .55*weight
        norm = math.sqrt(math.fsum(x*x for x in terms.values()))
        return {k: v/norm for k, v in terms.items()}

    def nearby(self, vector):
        return [(distance(vector, layer.center), target, layer) for target, layer in self.layers.values()]

    @staticmethod
    def active(nearby, trial=None):
        result = []
        closest = math.inf
        tied = set()
        for delta, target, layer in nearby:
            if layer.units:
                units = layer.activate(delta, trial)
                if units:
                    if delta < closest-1e-12:
                        closest = delta
                        tied.clear()
                    if abs(delta-closest) <= 1e-12:
                        tied.add(target)
                    # A tie cannot select an answer by insertion order. Clear
                    # that prefix of the network, even if a later, closer
                    # correction resolves the ambiguity.
                    if len(tied)>1:
                        result.clear()
                    else:
                        result.append((layer.order, units))
        return result

    def tilt(self, prompt, listener=(), previous=()):
        direct, shift, reaction = self.decoder.components(listener, prompt, previous)
        transfer = self.decoder.bridge_weight*shift + self.decoder.reaction_weight*reaction
        return np.minimum(1.05*(direct+transfer)+transfer, 2.7)

    def base_targets(self, prompt, tokens):
        d = self.decoder
        prefix = [START]*3 + [d.vocab.get(t, UNK) for t in tokens]
        p = d.probabilities([prefix[i:i+3] for i in range(len(tokens)+1)], self.tilt(prompt))
        return np.array([p[i, d.vocab[t]] if t in d.vocab else 0.
                         for i, t in enumerate([*tokens, END])])

    def score(self, prompt, reply):
        self.sync()
        x, y = checked(prompt, 64), checked(reply, 64)
        base = self.base_targets(x, y)
        active = self.active(self.nearby(self.center(x)))
        return loss(mix_targets(base, y, active))

    def learn(self, prompt, reply=None):
        """Append one guarded update. A missing reply explicitly protects a prompt."""
        x = checked(prompt, 64)
        y = checked(reply, 64) if reply is not None else None
        key = digest(x)
        target = digest(y) if y else None
        vector = self.center(x)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.sync()
            if key in self.layers:
                known = self.layers[key][0]
                if target is not None and target != known:
                    raise ValueError("Conflicting feedback for a protected prompt. No change made.")
                return dict(status="unchanged", added=0)
            near = self.nearby(vector)
            # The new crossing is strictly zero at every earlier center,
            # including anchors whose response came from the base network.
            clearance = min((dist for dist, _, _ in near), default=1.)
            if clearance <= 0:
                raise ValueError("Prompt features collide with a protected example")
            policy = GrowthPolicy(**asdict(self.policy))
            decision = None
            result = {}
            if y is None:
                layer = Layer(vector, clearance, 0., 0, {})
            else:
                base = self.base_targets(x, y)
                old = mix_targets(base, y, self.active(near))
                # The current example can only affect the policy of future births.
                layer = propose(vector, clearance, policy.radius, y, old)
                new = mix_targets(old, y, [(layer.order, layer.activate(0.))])
                if np.min(new) < CONFIDENCE-1e-10 or loss(new) > loss(old)+1e-10:
                    raise ArithmeticError("Candidate failed the admission check")
                if self.adaptive:
                    trials = [loss(mix_targets(base, y, self.active(near, width)))
                              for width in policy.challengers()]
                    decision = policy.observe(trials)
                result.update(before_bits=loss(old), after_bits=loss(new))
            self.db.execute("""INSERT INTO births(prompt,target,center,clearance,radius,depth,
                            units,policy,decision) VALUES(?,?,?,?,?,?,?,?,?)""",
                            (key, target, json.dumps(vector), clearance, layer.radius, layer.order,
                             json.dumps(layer.pack()), json.dumps(asdict(policy)), json.dumps(decision)))
        self.sync()
        return dict(status="protected" if y is None else "learned", added=len(layer.units),
                    radius=layer.radius, decision=decision, **result)

    def generate_online(self, prompt, active):
        d = self.decoder
        tilt = self.tilt(prompt, self.recent[-1] if self.recent else (), self.previous)
        output = []
        for _ in range(65):
            matches = []
            for order, units in active:
                suffix = tuple(([BOS]*order + output)[-order:])
                if suffix in units:
                    matches.append(units[suffix])
            if not matches and not output:
                return None
            ids = [d.vocab.get(t, UNK) for t in output[-3:]]
            p = d.probabilities([([START]*3+ids)[-3:]], tilt)[0]
            extra = {}
            for token, strength in matches:
                p *= 1.-strength
                for w in extra:
                    extra[w] *= 1.-strength
                if token in d.vocab:
                    p[d.vocab[token]] += strength
                else:
                    extra[token] = extra.get(token, 0.) + strength
            p[[START, UNK]] = 0.
            top = int(p.argmax())
            token = d.tokens[top]
            if extra:
                other = max(extra, key=extra.get)
                if extra[other] > p[top]:
                    token = other
            if token == END:
                break
            output.append(token)
        return output or None

    def reply(self, message):
        if not message.strip():
            return ""
        self.sync()
        self.last_prompt = message
        prompt = words(message)[-64:]
        active = self.active(self.nearby(self.center(prompt))) if prompt else []
        tokens = self.generate_online(prompt, active) if active else None
        if not tokens:
            self.last_source = "generated"
            return super().reply(message)
        self.last_source = "continual"
        self.previous = (self.previous + [prompt])[-MEMORY:]
        self.recent = (self.recent + [tuple(self.decoder.vocab.get(t, UNK) for t in tokens)])[-4:]
        return surface(tokens)


def learn_stream(chat, stream):
    """Process each labeled JSON line once, committing before reading the next."""
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or set(record) != {"prompt", "reply"} or record["reply"] is None:
                raise ValueError("Expected a prompt and a reply")
            result = chat.learn(record["prompt"], record["reply"])
        except ValueError as exc:
            raise ValueError(f"Line {number} rejected. Earlier commits retained. {exc}") from exc
        yield dict(line=number, **result)


if __name__ == "__main__":
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--learn", metavar="JSONL", help="Read trusted examples, or - for stdin")
    parser.add_argument("--say", action="append", default=[])
    args = parser.parse_args()
    chat = ContinualChat(args.state)
    try:
        if args.learn:
            stream = sys.stdin if args.learn == "-" else open(args.learn, encoding="utf-8-sig")
            try:
                for row in learn_stream(chat, stream):
                    print(json.dumps(row), flush=True)
            finally:
                if stream is not sys.stdin:
                    stream.close()
        for prompt in args.say:
            print(chat.reply(prompt))
        print(json.dumps(chat.status()))
    finally:
        chat.close()
