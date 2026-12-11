"""Noise-only crossing network. Input and output are integer addresses."""
from random import Random


def distance(a, b):
    return sum(abs(x-y) for x, y in zip(a, b))


def construct(count, seed, width=12):
    """Construct separated prototypes from noise and emit one slot per identity."""
    rng = Random(seed)

    def draw():
        return tuple(rng.uniform(-1, 1) for _ in range(width))

    # Select each additional prototype for separation from existing prototypes.
    candidates = [draw() for _ in range(3*count)]
    centers = [candidates.pop(0)]
    nearest = [distance(p, centers[0]) for p in candidates]
    while len(centers) < count:
        i = max(range(len(nearest)), key=nearest.__getitem__)
        center = candidates.pop(i)
        centers.append(center)
        nearest.pop(i)
        nearest = [min(old, distance(p, center)) for p, old in zip(candidates, nearest)]
    # Indices distinguish queries. Their vectors carry no word bytes or meanings.
    identities = [draw() for _ in range(count)]
    def response(x, center):
        return sum(max(0., 1.-abs(v-c)) for v, c in zip(x, center))

    def winner(x):
        return max(range(count), key=lambda j: response(x, centers[j]))

    predictions = [winner(x) for x in identities]
    # Independent structural check on the same network, without an English key.
    self_matches = sum(winner(c) == j for j, c in enumerate(centers))
    return predictions, self_matches
