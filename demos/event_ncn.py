"""Event NCN. Predict effect and reaction words, then generate a listener turn."""
import argparse

import numpy as np
import torch
from scipy import sparse

from demos.learned_chat_ncn import BASE, END, ROOT, START, UNK, V, surface, words
from demos.context_ncn import ContextDecoder, MEMORY
from demos.reply_ncn import ReplyNetwork


OUT = ROOT / "results/event_ncn"
EVENT = 3 * BASE
BRIDGE = EVENT + BASE//2


def features(tokens, lemmas):
    seq = [lemmas.get(w, w) for w in tokens]
    return set(seq).union(a+" "+b for a, b in zip(seq, seq[1:]))


class EventDecoder(ContextDecoder):
    def __init__(self, net, tokens, meta, bridge_weight, reaction_weight):
        super().__init__(net, tokens, meta["labels"], memory=.7, tone=.5)
        self.lemmas = meta["lemmas"]
        self.inputs = {w: i for i, w in enumerate(meta["inputs"])}
        self.effects, self.reactions = meta["effects"], meta["reactions"]
        self.bridge_weight = bridge_weight
        self.reaction_weight = reaction_weight
        size = len(self.effects)+len(self.reactions)
        index = {w: len(self.effects)+i for i, w in enumerate(self.reactions)}
        shared = [(i, index[self.lemmas.get(w, w)]) for i, w in enumerate(self.labels)
                  if self.lemmas.get(w, w) in index]
        self.shared = np.array(shared, dtype=np.int64).reshape(-1, 2)

        def bank(start, stop, shape):
            # Two connection types encode excitation and inhibition. On an
            # exact integer gate match, crossing(0, d) equals abs(d).
            a, b = self.centers.searchsorted([start, stop])
            row, sign = np.divmod(self.centers[a:b]-start, 2)
            return sparse.csr_matrix((self.heights[a:b]*(1-2*sign), (row, self.dest[a:b])), shape=shape)

        self.event = bank(EVENT, BRIDGE, (len(self.inputs), size))
        self.bridge = bank(BRIDGE, 4*BASE, (size, V))

    def predict(self, tokens):
        indices = sorted(self.inputs[f] for f in features(tokens, self.lemmas) if f in self.inputs)
        return np.asarray(self.event[indices].sum(axis=0)).ravel()

    def components(self, listener, user, previous=()):
        def lexical(seq):
            return [self.vocab.get(w, UNK) for w in seq]
        direct, _ = super().condition(listener, lexical(user), [lexical(seq) for seq in previous])
        latent = self.predict(user)
        for age, earlier in enumerate(reversed(previous[-MEMORY:]), 1):
            latent += self.memory**age * self.predict(earlier)
        active = np.maximum(latent, 0.)
        shift = (active / max(np.linalg.norm(active), 1e-9)) @ self.bridge
        # Transfer only vocabulary shared by predicted reactions and the
        # dataset's label names. No event-to-emotion assignments enter here.
        roles, ids = self.shared.T
        p = active[ids]
        reaction = np.einsum("i,ij->j", p/max(1., p.sum()), self.readout[roles])
        return direct, shift, reaction

    def condition(self, listener, user, previous=(), *, scale=1.):
        direct, shift, reaction = self.components(listener, user, previous)
        return direct + scale*(self.bridge_weight*shift + self.reaction_weight*reaction)

    def forecast(self, message, limit=5, *, relative_to=None):
        """Rank positive word associations, optionally subtracting another event."""
        scores = self.predict(words(message)[-64:])
        if relative_to is not None:
            scores -= self.predict(words(relative_to)[-64:])
        cut = len(self.effects)
        def top(tokens, values):
            return [tokens[i] for i in np.argsort(-values)[:limit] if values[i] > 0]
        return dict(effects=top(self.effects, scores[:cut]), reactions=top(self.reactions, scores[cut:]))


def load(path=OUT/"model.pt"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = ReplyNetwork().eval()
    net.load_state_dict(state["weights"])
    return EventDecoder(net, state["tokens"], state["meta"], **state["settings"])


def generate(d, boost, transfer, recent):
    """Beam search with increased weight on evidence from predicted outcomes."""
    beam, done = [((), 0.)], []
    # A single copied noun can dominate the entire probability distribution.
    tilt = np.minimum(1.05*boost + transfer, 2.7)
    for _ in range(14):
        suffixes = [((START,)*3 + seq)[-3:] for seq, _ in beam]
        probs = d.probabilities(suffixes, tilt)
        probs[:, [START, UNK]] = 0
        candidates = []
        for (seq, lp), p in zip(beam, probs):
            if seq and seq not in recent:
                score = (lp + np.log(p[END]))/(len(seq)+1)**.66
                score += .25*boost[seq[0]] + .6*max(transfer[t] for t in seq)
                done.append((score, seq))
            p[END] = 0
            for idx in np.argpartition(p, -16)[-16:]:
                t = int(idx)
                if seq and (seq[-1], t) in zip(seq, seq[1:]):
                    continue
                total = lp + np.log(p[t]) - 1.5*(t in seq)
                if not seq:
                    total += .65*boost[t]
                candidates.append((total, seq+(t,)))
        if not candidates:
            break
        beam = [(s, score) for score, s in sorted(candidates, reverse=True)[:36]]
    return max(done)[1]


class EventChat:
    last_source = "generated"

    def __init__(self, path=OUT/"model.pt"):
        self.decoder = load(path)
        self.previous = []
        self.recent = []

    def reply(self, message):
        if not message.strip():
            return ""
        user = words(message)[-64:]
        listener = self.recent[-1] if self.recent else ()
        d = self.decoder
        direct, shift, reaction = d.components(listener, user, self.previous)
        transfer = d.bridge_weight*shift + d.reaction_weight*reaction
        ids = generate(d, direct+transfer, transfer, self.recent)
        self.previous = (self.previous + [user])[-MEMORY:]
        self.recent = (self.recent + [ids])[-4:]
        return surface([self.decoder.tokens[t] for t in ids])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message")
    parser.add_argument("--compare", help="Show what changes between two events")
    parser.add_argument("--model", default=OUT/"model.pt")
    args = parser.parse_args()
    chat = EventChat(args.model)
    if args.compare is not None:
        for a,b in ((args.message, args.compare), (args.compare, args.message)):
            print(a, chat.decoder.forecast(a, relative_to=b))
    else:
        print(chat.decoder.forecast(args.message))
        print(chat.reply(args.message))
