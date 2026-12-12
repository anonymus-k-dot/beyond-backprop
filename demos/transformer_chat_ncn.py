"""Compile and run the corpus-free, constrained English chat Transformer."""
import argparse
import hashlib
import math
import random
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import ncn
from demos.conversation_ncn import POLICY, PRODUCTIONS
from demos.conversation_state import Dialogue


WIDTH, CELLS = 250, 500
PATH = Path(__file__).resolve().parents[1] / "results/transformer_chat_ncn/model.pt"
# Lexical cues, first response and topical continuation. These are the language prior.
TOPICS = {
    "music": ("music songs song piano guitar jazz playlist", "What have you been listening to lately?", "Is it the rhythm or the lyrics that you enjoy?"),
    "books": ("book books novel novels reading fiction", "What kind of books do you enjoy?", "What stayed with you after the last one?"),
    "food": ("cook cooking food recipe dinner baking", "What ingredients do you have on hand?", "Would you prefer something quick or something you can take your time with?"),
    "travel": ("travel trips vacation hiking exploring", "Where would you like to go?", "What would you most like to do there?"),
    "coding": ("programming coding python debugging software", "What are you building?", "What have you tried so far, and what happened?"),
    "study": ("studying study learning studying exams homework", "What subject are you working on?", "Which part feels least clear right now?"),
    "movies": ("movies movie film cinema films", "What was the last film you enjoyed?", "Which scene do you remember best?"),
    "art": ("art drawing painting sketching photography", "What do you like making?", "If you could change one thing about your latest piece, what would it be?"),
    "plans": ("plan planning organize project goals", "What would you like to accomplish?", "What is one small step you could finish today?"),
    "games": ("gaming games videogames chess puzzles", "What kinds of games do you play?", "What makes a game worth coming back to for you?"),
    "weekend": ("weekend weekends hobbies hobby bored", "Would you rather go out or spend some quiet time at home?", "What sounds most appealing about that?"),
    "chatting": ("chat talk talking conversation", "Sure. What's on your mind?", "Would you like to talk about music, books, or something you're working on?"),
    "joke": ("joke jokes pun", "Why did the bicycle fall over? It was two tired.", "That was a wheel effort."),
}
TOKEN = re.compile(r"\$\w+|\w+(?:'\w+)*|[^\w\s]")


class TransformerNCN(nn.Module):
    """One residual causal attention block followed by a residual crossing FFN."""
    def __init__(self):
        super().__init__()
        def matrix(a, b):
            return nn.Parameter(torch.zeros(a, b), requires_grad=False)
        self.q, self.k, self.v, self.o = [matrix(WIDTH, WIDTH) for _ in range(4)]
        self.gate, self.emit = matrix(WIDTH, CELLS), matrix(CELLS, WIDTH)

    def forward(self, x, attention=True):
        q, k, v = x @ self.q, x @ self.k, x @ self.v
        if attention:
            x = x + F.scaled_dot_product_attention(q[None,None], k[None,None], v[None,None],
                                                  is_causal=True)[0,0] @ self.o
        h = ncn.crossing(x @ self.gate, x.new_ones(()))
        return x + h @ self.emit


@torch.no_grad()
def compile_network():
    """Write inequalities and word codes algebraically; no example tensors or optimizer."""
    actions = {a: list(PRODUCTIONS[a]) for _, a in POLICY}
    actions["fallback"] = ["Could you tell me a little more, or ask that another way?"]
    actions["identity"] = ["I'm an NCN-written Transformer. What would you like to talk about?"]
    actions["quote"] = ["You said, $quote."]
    actions["no_quote"] = ["I haven't heard your thoughts about that yet."]
    for topic, (_, first, follow) in TOPICS.items():
        actions[topic] = [first]
        actions[topic+"_follow"] = [follow]
    # Required paths first. Use remaining capacity for optional surface variants.
    paths = [(a, options[0]) for a, options in actions.items()]
    needed = sum(len(TOKEN.findall(s)) for _, s in paths)
    if needed > CELLS:
        raise ValueError(f"Required dialogue paths need {needed} cells")
    for action, options in actions.items():
        for text in options[1:]:
            size = len(TOKEN.findall(text))
            if needed + size <= CELLS:
                paths.append((action, text))
                needed += size
    symbols = sorted({t for _, text in paths for t in TOKEN.findall(text)})
    if len(symbols) + 8 > WIDTH:
        raise ValueError("Output vocabulary exceeds residual width")
    net = TransformerNCN()
    # Coordinates: constant, offered address, priority, retrieved address,
    # emitted next address, action code, and symbol logits beginning at 8.
    net.q[0,0] = math.sqrt(WIDTH)
    net.k[2,0] = 1
    net.v[1,0] = net.o[0,3] = 1
    # Independent content coordinates match a query's topic to past turns.
    for i in range(32):
        net.q[16+i,1+i] = math.sqrt(WIDTH)
        net.k[16+i,1+i] = 1024
    net.v[6,1] = net.o[1,7] = 1
    starts = {a: [] for a in actions}
    names = list(actions)
    row = 0
    for action, text in paths:
        starts[action].append(row)
        tokens = TOKEN.findall(text)
        for i, token in enumerate(tokens):
            net.gate[0,row], net.gate[3,row] = -row, 1
            # At this exact address the crossing peaks at one. On every other
            # integer address it vanishes. Invert at z=0 to write emission mass.
            mass = ncn.preimage(torch.tensor(0.), torch.tensor(1.), torch.tensor(1.))
            net.emit[row, 8+symbols.index(token)] = mass
            net.emit[row, 4] = (row+1 if i+1 < len(tokens) else -1) * mass
            net.emit[row, 5] = names.index(action) * mass
            row += 1
    return net, dict(starts=starts, symbols=symbols, actions=names, used_cells=row)


def save(path=PATH):
    net, program = compile_network()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(version=1, weights=net.state_dict(), program=program), path)


class TransformerChat:
    def __init__(self, path=PATH, seed=0):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("version") != 1:
            raise ValueError("Unsupported chat Transformer checkpoint")
        self.net = TransformerNCN().eval()
        self.net.load_state_dict(ckpt["weights"])
        self.program = ckpt["program"]
        self.dialogue, self.rng = Dialogue(), random.Random(seed)
        self.topic = None
        self.history = []
        self.cues = {word: topic for topic,(words,_,_) in TOPICS.items() for word in words.split()}

    def offers(self, text, flags):
        choices = [("fallback", 0)]
        if self.topic and (not flags or text.casefold().strip(" ?!.") in ("more", "go on", "tell me more")):
            choices.append((self.topic+"_follow", 1))
        for word in re.findall(r"\w+", text.casefold())[-64:]:
            if word in self.cues:
                choices.append((self.cues[word], 2))
        for required, action in POLICY:
            if required and set(required) <= flags:
                choices.append((action, 3+len(required)))
        return choices

    @torch.inference_mode()
    def decode(self, offers, slots, recall=None):
        p = self.program
        x = torch.zeros(len(offers)+1, WIDTH)
        x[:,0] = 1
        for i,(action, priority) in enumerate(offers):
            x[i,1] = self.rng.choice(p["starts"][action])
            # Dominant priority, with a recency tiebreak within one priority.
            x[i,2] = 32*(128*priority+i+1)
        if recall is not None:
            # Score an exact topic signature above no_quote. Even a one-bit
            # mismatch falls below it across all 16 possible recency offsets.
            for i,(topic, _) in enumerate(self.history, 1):
                x[i,2] = -32*1024 + 1024 + i*32
                x[i,16:48] = signature(topic)
                x[i,6] = i
            x[-1,16:48] = signature(recall)
            # Query coordinates double as keys. Suppress the query attending itself.
            x[-1,2] = -64*1024
        out = []
        for step in range(CELLS):
            y = self.net(x)[-1] - x[-1]
            token = p["symbols"][int(y[8:8+len(p["symbols"])].argmax())]
            if step == 0:
                action = p["actions"][round(float(y[5]))]
                if action == "quote":
                    slots["quote"] = self.history[round(float(y[7]))-1][1]
            out.append(slots[token[1:]] if token.startswith("$") else token)
            address = round(float(y[4]))
            if address == -1:
                return action, re.sub(r"\s+([.,?!])", r"\1", " ".join(out))
            if not 0 <= address < p["used_cells"]:
                raise RuntimeError("Invalid next address")
            # The decoded next address becomes the next prefix token. Earlier
            # offers can be evicted: the continuation token dominates them.
            x = torch.zeros(2, WIDTH)
            x[:,0] = 1
            x[0,1:3] = torch.tensor([address, 64])
        raise RuntimeError("Dialogue path did not terminate")

    def reply(self, text):
        everyday = {
            "hiya": "hello", "hey there": "hello", "hello there": "hello",
            "how's it going": "how are you", "how are you doing": "how are you",
            "how's your day": "how are you", "what can we talk about": "what can you do",
            "what should i call you": "who are you", "see you": "bye",
            "thanks a lot": "thanks", "thank you so much": "thanks",
        }
        text = everyday.get(text.strip().casefold().replace("’", "'").rstrip("!?. "), text)
        recalled = re.fullmatch(r"(?:what did i say about|remind me (?:what i said )?about) (.+?)[?!.]*",
                                text.strip(), re.I)
        if recalled:
            term = recalled[1].casefold()
            topic = self.cues.get(term, term)
            offers = [("no_quote", 0)] + [("quote", 0)] * len(self.history)
            return self.decode(offers, {}, recall=topic)[1]
        flags, slots, effect = self.dialogue.interpret(text)
        if re.match(r"^(?:how about|what about|tell me about|let's talk about)\b", text.strip(), re.I):
            if any(w in self.cues for w in re.findall(r"\w+", text.casefold())):
                flags, slots, effect = set(), {}, {}
        choices = self.offers(text, flags)
        action, result = self.decode(choices, slots)
        self.dialogue.commit(action, effect)
        cues = [key for key, priority in choices if priority == 2]
        if cues:
            self.history.append((cues[-1], text.strip().rstrip(".!?")))
            self.history = self.history[-16:]
        if action in TOPICS:
            self.topic = action
        elif action.endswith("_follow") or action != "fallback":
            self.topic = None
        return result


def signature(topic):
    digest = int.from_bytes(hashlib.blake2s(topic.encode(), digest_size=4).digest(), "big")
    return torch.tensor([1. if digest & (1 << i) else -1. for i in range(32)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PATH)
    args = parser.parse_args()
    save(args.out)
