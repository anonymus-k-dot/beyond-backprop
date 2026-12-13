"""A listener trained on response transitions and residual word presence."""
import numpy as np
import torch
from torch import nn

from demos.learned_chat_ncn import BASE, END, ROOT, START, UNK, V, Decoder, surface, words
from demos.word_generation import UNFINISHED, distributions


OUT = ROOT / "results/reply_ncn"
CELLS = (500_000 - V) // 2
CUE = 4 * BASE
QUESTIONS = set("what what's when where why who how do did does have is are can will was were would isn't didn't".split())


def cues(history, user):
    """Keep the roles distinct. Only the current message supplies word pairs."""
    current = user[-64:]
    features = set(current) - {UNK}
    features.update(V + a*V + b for a, b in zip(current, current[1:]) if a and b)
    features.update(V + V*V + w for w in history[-16:] if w)
    return sorted(features)


class ReplyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = nn.Parameter(torch.zeros(V, dtype=torch.float64), requires_grad=False)
        self.center = nn.Parameter(torch.zeros(CELLS, dtype=torch.float64), requires_grad=False)
        self.displacement = nn.Parameter(torch.zeros(CELLS), requires_grad=False)
        self.register_buffer("dest", torch.zeros(CELLS, dtype=torch.int32))

    @staticmethod
    def context_keys(suffix, topic=None):
        # The shared sparse decoder accepts a topic argument. This model has
        # no topic classifier. Only generated words enter these three gates.
        a, b, c = suffix.T.cpu().numpy()
        return c, BASE + b*V + c, 2*BASE + (a*V+b)*V + c


class ReplyDecoder(Decoder):
    topic_strength = 1.

    def __init__(self, net, tokens, strength=1.):
        super().__init__(net, tokens)
        self.strength = strength
        self.specificity = np.zeros(V)
        cut = self.centers.searchsorted(CUE)
        np.maximum.at(self.specificity, self.dest[cut:], np.log1p(self.heights[cut:]))

    def encode(self, text):
        return [self.vocab.get(w, UNK) for w in words(text)]

    def signal(self, history, prompt):
        keys = CUE + np.asarray(cues(history, prompt), dtype=np.int64)
        positions = self.keys.searchsorted(keys).clip(max=len(self.keys)-1)
        # Centers are integers and the gate scale exceeds every displacement.
        # Only matching gates fire, at exactly the absolute displacement.
        excess = np.zeros(V)
        for i in positions[self.keys[positions] == keys]:
            sl = slice(self.starts[i], self.starts[i]+self.types[i])
            excess[self.dest[sl]] += self.heights[sl]
        return np.log1p(excess)

    def lexical_boost(self, history, prompt):
        return self.strength * self.signal(history, prompt)

    def probabilities(self, suffixes, boost):
        p = distributions(self, suffixes, 0) * np.exp(boost)
        return p / p.sum(axis=1, keepdims=True)


def load(path=OUT / "model.pt"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = ReplyNetwork().eval()
    net.load_state_dict(state["weights"])
    return ReplyDecoder(net, state["tokens"], state["strength"])


def steering(decoder, user):
    """Small, explicit decoding preferences. These never supply answer text."""
    tokens = {decoder.tokens[w] for w in user}
    bad = tokens.intersection(("failed fired hurt broke sick died accident death crashed hospital sad upset "
                               "lost lonely depressed forgot missed bad angry scared").split())
    happy = tokens.intersection("passed happy excited proud promoted married won graduated engaged thrilled".split())
    future = tokens.intersection("tomorrow next soon nervous upcoming".split())
    bias = np.zeros(V)

    def adjust(amount, terms):
        for term in terms.split():
            if term in decoder.vocab:
                bias[decoder.vocab[term]] += amount

    if bad or {"passed", "away"} <= tokens:
        adjust(-6, "love awesome happy congratulations congrats great exciting nice fun wonderful")
        adjust(.9, "sorry hope better okay tough")
    elif happy and not tokens.intersection(("not", "never", "didn't", "didnt")):
        adjust(-6, "sorry loss sad died awful terrible")
        adjust(.9, "happy great congratulations congrats proud exciting")
    if future:
        adjust(-3, "was did were been")
        adjust(.8, "hope sure luck")
    if {"how", "are", "you"} <= tokens and not bad:
        adjust(-6, "what why did sorry")
        adjust(-2, "you you're you'll")
        adjust(1., "doing fine")
        adjust(1.6, "i'm good well")
    return bias


def opening(decoder, signal, bias):
    """Allow a one-word exclamation if the opening and punctuation agree."""
    initial = decoder.probabilities([(START,)*3], signal)[0]
    initial[[START, UNK, END, *(decoder.vocab[t] for t in ".,!?;:")]] = 0
    first = int(np.argmax(initial * np.exp(1.8*signal)))
    mark = decoder.vocab["!"]
    after = decoder.probabilities([(START, START, first)], signal)[0, mark]
    if bias[first] >= 0 and signal[first] > 1.45 and (after > .3 or (signal[first] > 2.4 and after > .075)):
        return (first, mark), after < .3
    return (), False


def decode(decoder, history, user, recent=(), *, steer=True, signal=None, avoid_main=False):
    """Search from an empty listener turn, conditioning every step on the user."""
    if signal is None:
        signal = decoder.lexical_boost(history, user)
    bias = steering(decoder, user) if steer else np.zeros(V)
    intro, short = opening(decoder, signal, bias)
    if short and intro not in recent and decoder.vocab["?"] not in user:
        return intro
    stops = [decoder.vocab[w] for w in ".!?"]
    blocked = [START, UNK, END, *(decoder.vocab[w] for w in ",;:")]
    negation = {decoder.vocab[w] for w in ("not", "don't", "didn't", "dont", "didnt", "never")}
    hope = decoder.vocab["hope"]
    beams, finished = [((), 0.)], []
    for step in range(12):
        suffixes = [((START,)*3 + seq)[-3:] for seq, _ in beams]
        probs = decoder.probabilities(suffixes, signal + bias)
        probs[:, blocked] = 0.
        top = np.argpartition(probs, -18, axis=1)[:, -18:]
        pending = []
        for (seq, total), prob, choices in zip(beams, probs, top):
            for token in sorted(set(choices).union(stops)):
                token = int(token)
                lp = total + np.log(prob[token])
                if token in stops:
                    if step < 2 or decoder.tokens[seq[-1]] in UNFINISHED:
                        continue
                    if (decoder.tokens[seq[0]] in QUESTIONS) != (token == stops[-1]):
                        continue
                    candidate = seq + (token,)
                    if (candidate if avoid_main else intro + candidate) not in recent:
                        finished.append((candidate, lp))
                elif step < 11:
                    if steer and hope in seq and token in negation:
                        continue
                    if seq and (token == seq[-1] or (seq[-1], token) in zip(seq, seq[1:])):
                        continue
                    candidate = seq + (token,)
                    lp -= 2. * (token in seq) + (token in intro)
                    rank = lp + 1.2 * max(signal[t] for t in candidate)
                    pending.append((rank, candidate, lp))
        if not pending:
            break
        pending.sort(reverse=True)
        beams = [(s, lp) for _, s, lp in pending[:32]]
    keys = decoder.net.context_keys(torch.tensor([seq[-3:] for seq, _ in finished]))
    ends = decoder.event_prob(keys, np.full(len(finished), END))
    ranked = []
    for (seq, total), end in zip(finished, ends):
        score = (total + np.log(end))/(len(seq)+1)
        # Reward grounding but limit rare, unsupported and copied words.
        score += .29 * min(2.9, max(signal[t] for t in seq))
        score -= .45 * sum(decoder.specificity[t]>2.2 and signal[t]<.6 and t not in user for t in seq)
        score -= .2 * sum(t in user and t>200 and signal[t]<1.5 for t in seq)
        score -= .5 * sum(decoder.prior[t]<.0005 and signal[t]<.45 for t in seq)
        score -= .1 * max(0, len(seq)-7) + .08 * max(0, len(seq)-9)
        score += (.1 if intro else .6) * max(bias[t] for t in seq)
        ranked.append((score, seq))
    return intro + max(ranked)[1]


class ReplyChat:
    last_source = "generated"

    def __init__(self, path=OUT / "model.pt", *, steer=True):
        self.decoder = load(path)
        self.steer = steer
        self.recent = []

    def reply(self, message):
        if not message.strip():
            return ""
        history = self.recent[-1] if self.recent else ()
        ids = decode(self.decoder, history, self.decoder.encode(message), self.recent, steer=self.steer)
        self.recent = (self.recent + [ids])[-4:]
        return surface(["i'm" if self.decoder.tokens[t] == "im" else self.decoder.tokens[t] for t in ids])
