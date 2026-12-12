"""A corpus-free dialogue policy and word decoder compiled into NCN crossing units."""
import argparse
import random
import re
from pathlib import Path

import torch

import ncn
from demos.conversation_state import Dialogue


# Conditions are conjunctions. The most specific active rule takes precedence.
POLICY = [
    ((), "fallback"),
    (("hello",), "hello"), (("hello", "named"), "welcome"),
    (("bye",), "bye"), (("thanks",), "thanks"), (("help",), "help"),
    (("identity",), "identity"), (("wellbeing",), "wellbeing"),
    (("write",), "saved"), (("write", "same"), "unchanged"),
    (("write", "replace"), "changed"), (("write", "introduce"), "meet"),
    (("read",), "ask_value"), (("read", "known"), "answer"),
    (("verify",), "unknown_verify"), (("verify", "known"), "no"),
    (("verify", "known", "same"), "yes"),
    (("verify", "known", "open_list"), "unconfirmed_like"),
    (("verify", "known", "open_list", "same"), "confirmed_like"),
    (("forget",), "absent"), (("forget", "known"), "forgot"),
    (("summary",), "empty_summary"), (("summary", "known"), "summary_answer"),
    (("reverse",), "empty_reverse"), (("reverse", "known"), "reverse_answer"),
    (("clarify",), "clarify"), (("cancel",), "cancel"), (("feeling",), "empathy"),
    (("explain_memory",), "memory_source"), (("explain_model",), "model_info"),
    (("cause",), "ack_cause"), (("topic",), "topic_answer"),
]

# Authored sentence productions. Each placeholder emits a bound span from this turn.
PRODUCTIONS = {
    "fallback": ("I didn't understand that yet. Could you rephrase it?",),
    "hello": ("Hello! What should I call you?", "Hi! What's your name?"),
    "welcome": ("Hi, $name! What would you like to talk about?", "Hello again, $name."),
    "bye": ("Goodbye!", "See you later!"),
    "thanks": ("You're welcome.", "Any time."),
    "help": ("You can tell me where someone lives, teach me a term, or ask what I remember.",),
    "identity": ("I'm NCN, a small conversational model. What should we talk about?",),
    "wellbeing": ("I'm here and ready to chat. How are you doing?",),
    "saved": ("Got it. $fact.", "I'll remember that $clause."),
    "meet": ("Nice to meet you, $value.",),
    "unchanged": ("I remember. $fact.",),
    "changed": ("Thanks for the correction. $fact.",),
    "ask_value": ("$question?",),
    "answer": ("$fact.",),
    "unknown_verify": ("I don't know yet. $question?",),
    "no": ("No. $fact.",), "yes": ("Yes. $fact.",),
    "confirmed_like": ("Yes. $fact.",),
    "unconfirmed_like": ("I haven't heard that yet. $fact.",),
    "forgot": ("I've forgotten $topic.",), "absent": ("I have nothing saved about $topic.",),
    "empty_summary": ("I don't have any facts about $person yet.",),
    "summary_answer": ("Here's what I remember. $summary.",),
    "empty_reverse": ("I don't know anyone who matches that yet.",),
    "reverse_answer": ("$people.",),
    "clarify": ("$question?",), "cancel": ("Okay.",),
    "empathy": ("What's making you feel $value?", "Do you want to tell me more about feeling $value?"),
    "ack_cause": ("I see. You were feeling $mood because $value.",),
    "memory_source": ("You told me during this conversation that $clause.",),
    "model_info": ("NCN stands for Neural Crystallization Network. My dialogue rules are compiled into crossing neurons.",),
    "topic_answer": ("We were talking about $topic.",),
}


def gate_bank(count, rng):
    height = torch.ones(count, dtype=torch.float64)
    d = ncn.preimage(torch.zeros_like(height), torch.tensor([rng.gauss(0, 1) for _ in range(count)]), height)
    slope = torch.tensor(rng.choices([-3, -2, 2, 3], k=count), dtype=torch.float64)
    return {"d": d, "slope": slope}


def build(seed=0):
    rng = random.Random(seed)
    features = sorted({f for condition, _ in POLICY for f in condition})
    conditions = torch.tensor([[float(f in cond) for f in features] for cond, _ in POLICY], dtype=torch.float64)
    actions = [action for _, action in POLICY]
    # Prefix states share outgoing edges when productions start with the same symbols.
    starts, edges = {}, []
    for action in actions:
        starts[action] = len(edges)
        edges.append({})
        for production in PRODUCTIONS[action]:
            state = starts[action]
            for token in re.findall(r"\$\w+|\w+(?:'\w+)*|[^\w\s]", production) + ["<end>"]:
                if token not in edges[state]:
                    child = -1 if token == "<end>" else len(edges)
                    edges[state][token] = child
                    if child >= 0:
                        edges.append({})
                state = edges[state][token]
    symbols = sorted({s for row in edges for s in row})
    mass = torch.zeros(len(edges), len(symbols), dtype=torch.float64)
    for i, row in enumerate(edges):
        for symbol in row:
            mass[i, symbols.index(symbol)] = 1 / len(row)
    return dict(architecture="conversation_ncn", version=1, features=features, conditions=conditions,
                actions=actions, policy=gate_bank(len(actions), rng), starts=starts, edges=edges,
                symbols=symbols, mass=mass, codes=torch.arange(len(edges)), decoder=gate_bank(len(edges), rng))


def choose(model, flags):
    x = model["conditions"].new_tensor([f in flags for f in model["features"]])
    size = model["conditions"].sum(1)
    missing = size - model["conditions"] @ x
    bank = model["policy"]
    h = ncn.crossing(bank["slope"] * missing, bank["d"])
    return model["actions"][int((h * (1 + size)).argmax())]


def distribution(model, state):
    bank = model["decoder"]
    h = ncn.crossing((model["codes"] - state) * bank["slope"], bank["d"])
    return h @ model["mass"]


def realize(model, action, slots, rng):
    state = model["starts"][action]
    out = []
    while True:
        symbol = rng.choices(model["symbols"], weights=distribution(model, state).tolist())[0]
        if symbol == "<end>":
            return re.sub(r"\s+([.,?!])", r"\1", " ".join(out))
        out.append(slots[symbol[1:]] if symbol.startswith("$") else symbol)
        state = model["edges"][state][symbol]


class Chat:
    def __init__(self, model=None, seed=0):
        self.model = build() if model is None else model
        if self.model.get("architecture") != "conversation_ncn" or self.model.get("version") != 1:
            raise ValueError("Expected a conversation_ncn version 1 checkpoint")
        self.state = Dialogue()
        self.rng = random.Random(seed)

    def reply(self, utterance):
        # Split only at boundaries followed by another supported clause. Keep
        # names, places and values such as "Trinidad and Tobago" intact.
        boundary = (r"(?:(?<=[.!?])\s+|,?\s+and\s+)(?=(?:i |my |call me |"
                    r"where |what |who |does |do you |[\w'-]+ (?:lives in|likes) ))")
        return " ".join(self._reply_one(clause) for clause in re.split(boundary, utterance, flags=re.I))

    def _reply_one(self, utterance):
        flags, slots, effect = self.state.interpret(utterance)
        action = choose(self.model, flags)
        reply = realize(self.model, action, slots, self.rng)
        self.state.commit(action, effect)
        return reply


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    make = sub.add_parser("build")
    make.add_argument("--out", type=Path, required=True)
    talk = sub.add_parser("chat")
    talk.add_argument("--model", type=Path)
    talk.add_argument("--seed", type=int, default=0)
    talk.add_argument("--say", action="append", help="Repeat to run several turns in one session")
    args = parser.parse_args()
    if args.cmd == "build":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(build(), args.out)
    else:
        model = torch.load(args.model, map_location="cpu", weights_only=True) if args.model else build()
        chat = Chat(model, args.seed)
        if args.say:
            for line in args.say:
                print(chat.reply(line))
        else:
            print("NCN chat. Type /reset to clear memory or /quit to exit.")
            while True:
                try:
                    line = input("You> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if line.casefold() == "/quit":
                    break
                if line.casefold() == "/reset":
                    chat = Chat(model, args.seed)
                    print("NCN> Memory cleared.")
                elif line:
                    print("NCN>", chat.reply(line))
