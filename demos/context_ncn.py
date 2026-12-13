"""P43. An intermediate situation estimate and bounded user-turn memory."""
import numpy as np
import torch

from demos.learned_chat_ncn import BASE, ROOT, V, surface
from demos.reply_ncn import CUE, ReplyNetwork, ReplyDecoder, cues, decode


OUT = ROOT / "results/context_ncn"
SITUATION = 5 * BASE
RESPONSE = 6 * BASE
MEMORY = 3


class ContextDecoder(ReplyDecoder):
    def __init__(self, net, tokens, labels, strength=.75, memory=.4, tone=.8):
        super().__init__(net, tokens, strength)
        self.labels = labels
        self.memory = memory
        self.tone = tone
        # Only direct word associations count toward the decoder's specificity.
        cut, mid, end = self.centers.searchsorted([CUE, SITUATION, RESPONSE])
        self.specificity.fill(0)
        np.maximum.at(self.specificity, self.dest[cut:mid], np.log1p(self.heights[cut:mid]))
        # A negative output uses a separate bank of inhibitory connections.
        # Decode sparse connectivity once. No additional fitted coefficients.
        role, sign = np.divmod(self.centers[end:]-RESPONSE, 2)
        self.readout = np.zeros((len(labels), V))
        self.readout[role, self.dest[end:]] = self.heights[end:] * (1-2*sign)
        self.readout -= self.readout.mean(axis=0)

    def evidence(self, user):
        scores = np.zeros(len(self.labels))
        keys = SITUATION + np.asarray(cues([], user), dtype=np.int64)
        pos = self.keys.searchsorted(keys).clip(max=len(self.keys)-1)
        for k in pos[self.keys[pos] == keys]:
            sl = slice(self.starts[k], self.starts[k]+self.types[k])
            scores[self.dest[sl]] += self.heights[sl]
        return scores

    def condition(self, listener, user, previous=(), *, memory=None, tone=None):
        """Return next-word log boosts and inferred class probabilities."""
        decay = self.memory if memory is None else memory
        scale = self.tone if tone is None else tone
        scores = self.evidence(user)
        signal = self.signal(listener, user)
        if decay:
            for age, turn in enumerate(reversed(previous[-MEMORY:]), 1):
                scores += decay**age * self.evidence(turn)
                # Transfer topical evidence without multiplying repeated facts.
                signal = np.maximum(signal, decay**age * self.signal([], turn))
        prob = np.exp(scores - scores.max())
        prob /= prob.sum()
        contribution = np.einsum("i,ij->j", prob, self.readout)
        return self.strength * signal + scale * contribution, prob


def load(path=OUT / "model.pt"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = ReplyNetwork().eval()
    net.load_state_dict(state["weights"])
    return ContextDecoder(net, state["tokens"], state["labels"], **state["settings"])


class ContextChat:
    last_source = "generated"

    def __init__(self, path=OUT / "model.pt"):
        self.decoder = load(path)
        self.previous = []
        self.recent = []

    def reply(self, message):
        if not message.strip():
            return ""
        user = self.decoder.encode(message)[-64:]
        listener = self.recent[-1] if self.recent else ()
        signal, _ = self.decoder.condition(listener, user, self.previous)
        # Check both the full reply and its main sentence. A new one-word
        # exclamation should not let the same follow-up question through.
        mark = self.decoder.vocab["!"]
        previous = [seq[2:] if len(seq)>2 and seq[1] == mark else seq for seq in self.recent]
        ids = decode(self.decoder, listener, user, previous, steer=False, signal=signal,
                     avoid_main=True)
        self.previous = (self.previous + [user])[-MEMORY:]
        self.recent = (self.recent + [ids])[-4:]
        return surface(["i'm" if self.decoder.tokens[t] == "im" else self.decoder.tokens[t] for t in ids])
