"""Write a character-level dialogue program into the 500k noise-chat Transformer."""
import argparse
import math
import re
from pathlib import Path

import torch
from torch.nn import functional as F

from demos.transformer_chat_ncn import CELLS, TransformerNCN, WIDTH


class NoiseOnlyChat:
    # Printable ASCII has a fixed encoding independent of word usage.
    alphabet = 95
    boundary = 95
    window = 128

    def __init__(self, seed=0, device="cpu"):
        self.net = TransformerNCN().eval()
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for matrix in self.net.parameters():
                matrix.normal_(std=1 / math.sqrt(matrix.shape[0]), generator=rng)
        self.net.to(device)
        self.device = device
        self.rng = torch.Generator().manual_seed(seed + 1)
        self.history = []

    def encode(self, text):
        return [ord(c) - 32 if 32 <= ord(c) <= 126 else self.boundary for c in text]

    @torch.inference_mode()
    def logits(self, ids):
        ids = torch.tensor(ids, device=self.device)
        x = F.one_hot(ids, WIDTH).float()
        # Use the block's output update as symbol evidence. Exclude its one-hot input skip.
        return (self.net(x) - x)[:, :self.alphabet]

    def reply(self, text):
        ids = (self.history + self.encode(text) + [self.boundary])[-self.window:]
        answer = []
        for _ in range(64):
            p = self.logits(ids[-self.window:])[-1].softmax(0).cpu()
            token = int(torch.multinomial(p, 1, generator=self.rng))
            ids.append(token)
            answer.append(chr(token + 32))
        self.history = (ids + [self.boundary])[-self.window:]
        return "".join(answer)

    def reply_log_likelihood(self, prompt, reply):
        prefix = self.encode(prompt) + [self.boundary]
        target = self.encode(reply)
        if not target or len(prefix) + len(target) > self.window or self.boundary in target:
            raise ValueError("The evaluation requires a short printable ASCII reply")
        logits = self.logits(prefix + target[:-1])[len(prefix)-1:]
        y = torch.tensor(target, device=self.device)
        return logits.double().log_softmax(1).gather(1, y[:, None]).mean().item()


PATH = Path(__file__).resolve().parents[1] / "results/noise_chat_ncn/english.pt"
AGREEMENT_PATH = PATH.with_name("agreement.pt")
SLOTS = ("name", "interest", "place")
COPY = 95
PAD = COPY + len(SLOTS)
LANE = PAD + 1
FIRST, SECOND = 4, 4 + LANE
NEXT, WRITE = SECOND + LANE, SECOND + LANE + 1
TEST, SKIP = WRITE + 1, WRITE + 2
CONTEXT = SKIP + 1


def english_rules():
    """Priority, cues, spoken production, optional slot write, required memory.

    ^ anchors a cue at the start. A trailing * binds the following phrase.
    These rules are read only by the weight writer.
    """
    rules = []

    def add(priority, cues, production, write="", requires="", cooking=False):
        rules.append((priority, cues.split("|"), production, write, requires, cooking))

    add(0, "", "Could you tell me a little more about that?")
    greet = "^hello|^hi|^hey|^good morning|^good evening"
    add(1, greet, "Hello! What's on your mind?")
    add(2, greet, "Hello, {name}! What's on your mind?", requires="name")
    add(4, "how are you|how's it going|how are things", "I'm here and ready to chat. How are you?")
    add(4, "who are you|what are you|your name", "I'm Noise Chat. I can remember things you tell me.")
    add(4, "^thanks|^thank you", "You're welcome!")
    add(4, "^bye|^goodbye|^see you", "Talk to you later!")
    add(5, "^my name is *|^call me *", "Nice to meet you, {name}.", write="name")
    add(5, "^i like *|^i enjoy *|^my favorite hobby is *", "You like {interest}. How did you get into that?", write="interest")
    add(5, "^i live in *|^i moved to *", "What is it like living in {place}?", write="place")
    for cues, slot, missing, recall in [
        ("what is my name|what's my name|remember my name", "name",
         "What should I call you?", "You asked me to call you {name}."),
        ("what do i like|what do i enjoy|my hobby", "interest",
         "What do you enjoy doing?", "You told me you like {interest}."),
        ("where do i live|where did i move", "place",
         "Where do you live?", "You told me you live in {place}."),
    ]:
        add(6, cues, missing)
        add(7, cues, recall, requires=slot)
    add(4, "feel sad|feel lonely|feeling sad|rough day|bad day|lost my job",
        "That sounds hard. Would you like to talk about what happened?")
    add(4, "feel nervous|i'm nervous|feel anxious|i'm worried",
        "What's worrying you most right now?")
    add(4, "good news|passed my exam|got the job", "Congratulations! How did you find out?")
    add(3, "cook|cooking|dinner|recipe", "What ingredients do you have on hand?", cooking=True)
    add(4, "eggs|an egg", "How about an omelet?", requires="cooking")
    add(4, "pasta", "You could make a pasta salad.", requires="cooking")
    add(5, "eggs and rice|rice and eggs", "You could make egg fried rice.", requires="cooking")
    add(6, "no|don't have|do not have|out of|allergic|can't eat|cannot eat",
        "What else do you have?", requires="cooking", cooking=True)
    add(3, "music|song|guitar|piano", "What have you been listening to lately?")
    add(3, "books|reading|novel", "Which book would you recommend?")
    add(3, "coding|programming|python", "What are you building?")
    add(3, "travel|trip|vacation", "Where would you like to go?")
    add(3, "tell me a joke", "Why did the bicycle fall over? It was two tired.")
    add(4, "what can you do|can you help", "Tell me your name, a hobby, or where you live.")
    profile = "what do you remember about me|what do you know about me"
    add(6, profile, "I haven't learned anything about you yet.")
    # Branch over missing slots. The same graph serves every populated subset.
    add(7, profile, [("name", "You go by {name}. "), ("interest", "You like {interest}. "),
                     ("place", "You live in {place}. ")], requires="any")
    return rules


def agreement_rules():
    """Specify present-tense be for seven pronouns and an open complement."""
    rules = [(0, [""], "Give a pronoun followed by a complement.", "", "", False)]
    for verb, subjects in [("am", ("I",)), ("is", ("He", "She", "It")), ("are", ("You", "We", "They"))]:
        for subject in subjects:
            cue = "^" + subject.lower() + " *"
            production = subject + " " + verb + " {complement}."
            rules.append((1, [cue], production, "complement", "", False))
    return rules


def spelling(text, slots=SLOTS):
    symbols = []
    for part in re.split(r"(\{\w+\})", text):
        if part.startswith("{"):
            symbols.append(COPY + slots.index(part[1:-1]))
        else:
            if any(not 32 <= ord(c) <= 126 for c in part):
                raise ValueError("Literal spellings must be printable ASCII")
            symbols.extend(ord(c) - 32 for c in part)
    if any(not 0 <= c < PAD for c in symbols):
        raise ValueError("Invalid output symbol")
    if len(symbols) % 2:
        symbols.append(PAD)
    return list(zip(symbols[::2], symbols[1::2]))


@torch.no_grad()
def write_english(seed=0, *, rules=None, slots=SLOTS):
    """Compile the ordered rules into six tensors. Cue zero is the fallback."""
    if (len(slots) > len(SLOTS) or len(set(slots)) != len(slots)
            or any(not s.isidentifier() or s in ("any", "cooking") for s in slots)):
        raise ValueError("Use at most three distinct, non-reserved slot names")
    rules = english_rules() if rules is None else list(rules)
    if not rules or rules[0][:2] != (0, [""]) or any(rules[0][3:5]):
        raise ValueError("The first rule must be an unconditional fallback with cue zero")
    net = NoiseOnlyChat(seed).net
    signs = torch.where(net.gate[1] >= 0, 1., -1.)
    for p in net.parameters():
        p.zero_()
    # The final query attends to the highest-ranked active cue. Its value
    # supplies the entry address and the index of the input span to copy.
    net.q[0, 0] = math.sqrt(WIDTH)
    net.o[0, 1] = net.o[1, 2] = 1
    net.gate[0].fill_(2)
    nodes, cues = {}, []
    for priority, labels, production, write, requires, cooking in rules:
        if not labels or not isinstance(priority, int) or not 0 <= priority <= WIDTH:
            raise ValueError("Rules require input cues and an integer priority from 0 to 250")
        if write and (write not in slots or not all(label.endswith(" *") for label in labels)):
            raise ValueError("Slot writes require a declared slot and capturing cues")
        if requires and requires not in (*slots, "any", "cooking"):
            raise ValueError(f"Unknown cue condition: {requires}")
        address = -1
        clauses = [("", production)] if isinstance(production, str) else production
        if not clauses or (write and len(clauses) != 1):
            raise ValueError("Use at least one clause and keep slot writes in single-clause rules")
        for condition, clause in reversed(clauses):
            after_clause = address
            chunks = spelling(clause, slots)
            if not chunks:
                raise ValueError("A production clause must contain an output symbol")
            reads = {slots[c - COPY] for pair in chunks for c in pair if COPY <= c < PAD}
            if not reads.issubset({condition, requires, write}):
                raise ValueError("Guard a slot before copying it or write it from the current cue")
            for pos in reversed(range(len(chunks))):
                a, b = chunks[pos]
                store = slots.index(write) + 1 if pos == 0 and write else 0
                test = slots.index(condition) + 1 if pos == 0 and condition else 0
                skip = after_clause if test else 0
                context = int(cooking and pos == 0)
                key = (a, b, address, store, test, skip, context)
                if key not in nodes:
                    row = len(nodes)
                    if row >= CELLS:
                        raise ValueError("Dialogue exceeds the crossing-cell budget")
                    # At integer address row the gate peaks at one, elsewhere at zero.
                    net.gate[0, row] = -row * signs[row]
                    net.gate[1, row] = signs[row]
                    net.emit[row, FIRST + a] = net.emit[row, SECOND + b] = 16
                    net.emit[row, NEXT], net.emit[row, WRITE] = address, store
                    net.emit[row, TEST], net.emit[row, SKIP] = test, skip
                    net.emit[row, CONTEXT] = context
                    nodes[key] = row
                address = nodes[key]
        for label in labels:
            i = len(cues)
            if 3 + i >= WIDTH:
                raise ValueError("Too many input cues")
            cues.append((label, requires))
            net.k[3+i, 0] = 32 * (1 + priority * WIDTH + i)
            net.v[3+i, 0], net.v[3+i, 1] = address, i
    return net, cues, len(nodes)


def save_english(path=PATH, *, rules=None, slots=SLOTS, seed=0):
    """Write a checkpoint for NoiseChat. The original slot layout uses version 1."""
    slots = tuple(slots)
    net, cues, used = write_english(seed, rules=rules, slots=slots)
    ckpt = dict(version=1, weights=net.state_dict(), cues=cues, cells=used)
    if slots != SLOTS:
        ckpt.update(version=2, slots=slots)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return used


class NoiseChat:
    """Decode character pairs and copy instructions from the scripted weights."""
    def __init__(self, path=PATH, device="cpu"):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["version"] not in (1, 2):
            raise ValueError("Unknown noise-chat checkpoint version")
        self.slots = SLOTS if ckpt["version"] == 1 else ckpt["slots"]
        self.net = TransformerNCN().eval()
        self.net.load_state_dict(ckpt["weights"])
        self.net.to(device)
        self.cells, self.device = ckpt["cells"], device
        self.memory, self.cues = {}, []
        self.cooking = False
        for label, requires in ckpt["cues"]:
            anchored, capture = label.startswith("^"), label.endswith(" *")
            phrase = label.removeprefix("^").removesuffix(" *")
            pattern = (r"^\s*" if anchored else r"(?<!\w)") + re.escape(phrase) + r"(?!\w)"
            if capture:
                pattern += r"\s+([^.!?;\n]+)"
            self.cues.append((re.compile(pattern, re.I), requires, capture))

    @torch.inference_mode()
    def reply(self, text):
        text = text.strip().replace("’", "'")
        offers = []
        bindings = {}
        available = set(self.memory)
        if self.memory:
            available.add("any")
        if self.cooking:
            available.add("cooking")
        for i, (pattern, requires, capture) in enumerate(self.cues):
            if requires and requires not in available:
                continue
            match = pattern.search(text)
            if match is not None or i == 0:
                if capture:
                    value = match[1].strip(" ,\t")[:96].rstrip()
                    if not value:
                        continue
                    bindings[i] = value
                offers.append(i)
        x = torch.zeros(len(offers)+1, WIDTH, device=self.device)
        x[:, 0] = 1
        x[range(len(offers)), [3+i for i in offers]] = 1
        output = []
        for step in range(self.cells):
            y = self.net(x)[-1] - x[-1]
            store = round(y[WRITE].item())
            if step == 0:
                self.cooking = bool(round(y[CONTEXT].item()))
                if store:
                    self.memory[self.slots[store-1]] = bindings[round(y[2].item())]
            test = round(y[TEST].item())
            if test and self.slots[test-1] not in self.memory:
                address = round(y[SKIP].item())
            else:
                for start in (FIRST, SECOND):
                    lane = y[start:start+LANE]
                    if lane.max().item() < 8:
                        raise RuntimeError("No character emission at the selected address")
                    symbol = int(lane.argmax())
                    if symbol < COPY:
                        output.append(chr(symbol + 32))
                    elif symbol < PAD:
                        output.append(self.memory[self.slots[symbol-COPY]])
                address = round(y[NEXT].item())
            if address == -1:
                return "".join(output).rstrip()
            if not 0 <= address < self.cells:
                raise RuntimeError("Invalid dialogue address")
            x = torch.zeros(1, WIDTH, device=self.device)
            x[0, 0], x[0, 1] = 1, address
        raise RuntimeError("Dialogue path did not terminate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--program", choices=("chat", "agreement"), default="chat")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.program == "agreement":
        path = args.out or AGREEMENT_PATH
        cells = save_english(path, rules=agreement_rules(), slots=("complement",), seed=args.seed)
    else:
        path = args.out or PATH
        cells = save_english(path, seed=args.seed)
    print(f"Wrote {cells} crossing cells to {path}")
