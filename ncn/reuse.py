"""Shared crossing readouts and variable bindings induced from token pairs."""
from collections import Counter, defaultdict
import math

from .continual import END, START, distance


def lexical(tokens):
    return tuple(w for w in tokens if w and w[0].isalnum())


def vector(tokens):
    seq = lexical(tokens)
    out = dict.fromkeys(seq, 1.)
    for a, b in zip(seq, seq[1:]):
        out[a+" "+b] = .55
    norm = math.sqrt(sum(x*x for x in out.values()))
    return {w: x/norm for w,x in out.items()}


class SharedReadout:
    """Pool matching neurons into one weighted transition graph per query."""
    def __init__(self, radius=.52, min_similarity=.65):
        self.radius = radius
        self.min_similarity = min_similarity
        self.centers = []
        self.edges = defaultdict(list)

    def add(self, x, y):
        row = len(self.centers)
        self.centers.append(vector(x))
        state = (START, START)
        for token in (*y, END):
            self.edges[state, token].append(row)
            state = (state[-1], token)

    def pack(self):
        return dict(radius=self.radius, min_similarity=self.min_similarity, centers=self.centers,
                    edges=[[list(state), token, ids] for (state, token), ids in self.edges.items()])

    @classmethod
    def unpack(cls, data):
        result = cls(data["radius"], data["min_similarity"])
        result.centers = data["centers"]
        for state, token, ids in data["edges"]:
            result.edges[tuple(state), token] = ids
        return result

    def generate(self, tokens, recent=(), labels=None):
        q = vector(tokens)
        # crossing(1 - cosine, radius) on unit vectors. Pool only when
        # several different messages support the prediction.
        votes = {}
        for i, center in enumerate(self.centers):
            delta = distance(q, center)
            if delta < self.radius:
                votes[i] = (self.radius - delta)**2
        if len(votes) < 2 or max(votes.values()) < (self.radius + self.min_similarity - 1)**2:
            return None
        # Dropping even one word can reverse the message. Only a learned
        # binding is allowed to substitute a previously unseen word.
        if any(not any(w in self.centers[i] for i in votes) for w in lexical(tokens)):
            return None
        # Personal facts also require agreement across distinct centers.
        if labels is not None:
            if len({labels[i] for i in votes}) != 1:
                return None
            if len({frozenset(self.centers[i]) for i in votes}) < 2:
                return None
        graph = defaultdict(Counter)
        for (state, token), ids in self.edges.items():
            weight = sum(votes.get(i, 0.) for i in ids)
            if weight:
                graph[state][token] += weight
        # Walk the shared next-token distribution. Distinct paths can join
        # wherever their two-token contexts agree.
        beam = [(0., (), (START, START))]
        done = []
        for _ in range(32):
            pending = []
            for score, seq, state in beam:
                options = graph[state]
                total = sum(options.values())
                for t, value in options.items():
                    lp = score + math.log(value/total)
                    if t == END:
                        done.append((lp/(len(seq)+1)**.55 - 4.*(seq in recent), seq))
                    elif (state[-1], t) not in zip(seq, seq[1:]):
                        pending.append((lp, seq+(t,), (state[-1], t)))
            if not pending:
                break
            beam = sorted(pending, reverse=True)[:24]
        if not done:
            return None
        result = max(done)[1]
        if labels is not None and result != labels[next(iter(votes))]:
            return None
        return result


class Bindings:
    """Factor parallel observations into shared contexts and token alignments.

    An input frame omits one position. A reply can vary by copying that
    position, or be a function of the observed filler. Two frames may share
    the latter function only after multiple independent agreements.
    """
    def __init__(self):
        self.frames = defaultdict(dict)
        self.index = defaultdict(set)
        self.patterns = {}
        self.contexts = defaultdict(set)

    @staticmethod
    def candidates(tokens):
        seq = lexical(tokens)
        if len(seq) >= 2:
            for i, value in enumerate(seq):
                yield (seq[:i], seq[i+1:]), value

    def add(self, x, y):
        for frame, filler in self.candidates(x):
            values = self.frames[frame]
            self.contexts[filler].add(frame)
            if filler in values and values[filler] != y:
                values[filler] = None
            else:
                values[filler] = y
                self.index[filler, y].add(frame)
            pattern = self.mask(filler, y)
            if frame not in self.patterns:
                self.patterns[frame] = pattern
            elif self.patterns[frame] != pattern:
                self.patterns[frame] = None

    def reusable(self):
        return sum(len(v) >= 2 and None not in v.values() for v in self.frames.values())

    @staticmethod
    def mask(filler, reply):
        return tuple(None if w == filler else w for w in reply)

    def by_feature(self, values, filler):
        """Use a past response as a feature for a different prediction.

        On the shared examples the feature must distinguish at least two
        outcomes, with no contradictions. Require at least two observations
        in the query's group before projecting to the missing entry.
        """
        for context in self.contexts.get(filler, ()):
            signals = self.frames[context]
            if None in signals.values():
                continue
            feature = self.mask(filler, signals[filler])
            support = Counter()
            mapping = {}
            for key in signals.keys() & values.keys():
                signal = self.mask(key, signals[key])
                outcome = self.mask(key, values[key])
                if mapping.setdefault(signal, outcome) != outcome:
                    break
                support[signal] += 1
            else:
                if support[feature] >= 2 and len(set(mapping.values())) >= 2:
                    yield tuple(filler if w is None else w for w in mapping[feature])

    def resolve(self, tokens):
        """Return (answer, block_guess). Unresolved facts veto softer matches."""
        answers = set()
        supported = False
        for frame, filler in self.candidates(tokens):
            values = self.frames.get(frame)
            if not values or len(values) < 2:
                continue
            if None in values.values():
                return None, True
            supported = True
            if filler in values:
                answers.add(values[filler])
                continue
            # Identify literal vs copied output positions by agreement across
            # different fillers. Never fabricate an unseen attribute.
            pattern = self.patterns[frame]
            if pattern and None in pattern:
                answers.add(tuple(filler if w is None else w for w in pattern))
            if pattern is None:
                answers.update(self.by_feature(values, filler))
            # Transfer a previously observed association across paraphrases.
            peers = Counter()
            for key, y in values.items():
                peers.update(self.index[key,y])
            for peer, count in peers.items():
                if peer == frame or count < 2:
                    continue
                other = self.frames[peer]
                overlap = values.keys() & other.keys()
                if (other.get(filler) and None not in other.values() and
                        len({values[k] for k in overlap}) >= 2 and
                        all(other[k] == values[k] for k in overlap)):
                    answers.add(other[filler])
        if len(answers) == 1:
            return next(iter(answers)), False
        return None, supported
