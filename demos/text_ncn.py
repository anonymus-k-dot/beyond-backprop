"""Construct and sample a byte-level Neural Crystallization Network."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import ncn


CONTEXT, VOCAB, COST = 8, 256, 1e-5
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "results" / "text_ncn" / "text_ncn.pt"


def examples(part, cap, rng):
    if len(part) <= CONTEXT:
        raise ValueError("Each partition needs more than eight bytes")
    rows = torch.from_numpy(np.frombuffer(part, dtype=np.uint8).copy()).unfold(0, CONTEXT+1, 1)
    if cap and len(rows) > cap:
        rows = rows[np.sort(rng.choice(len(rows), cap, replace=False))]
    return rows[:, :-1].long(), rows[:, -1].long()


def splits(raw):
    a, b = len(raw)*8//10, len(raw)*9//10
    rng = np.random.default_rng(2100)
    return [examples(part, cap, rng) for part, cap in
            ((raw[:a], 32768), (raw[a:b], 8192), (raw[b:], None))]


def sketch(model, contexts):
    return (model["embedding"][contexts] * model["position"]).sum(1)


def base(model, u):
    return torch.cat([torch.ones_like(u[:, :1]), (u-model["mean"])/model["scale"]], dim=1)


def probabilities(scores, prior, mix):
    positive = scores.clamp_min(0)
    norm = positive.sum(1, keepdim=True)
    conditional = torch.where(norm > 0, positive/norm.clamp_min(1e-30), prior)
    return (1-mix)*conditional + mix*prior


@torch.inference_mode()
def fit(contexts, labels, valid, seed=0, variant="ncn"):
    if variant not in ("ncn", "random", "ridge"):
        raise ValueError("Unknown Text NCN variant")
    gen = torch.Generator(device=contexts.device).manual_seed(seed)
    def noise(rows, cols):
        return torch.randn(rows, cols, device=contexts.device, dtype=torch.double, generator=gen) / rows**0.5

    # Give recent byte identities stronger influence on the fixed sketch.
    lag = torch.arange(CONTEXT, 0, -1, device=contexts.device, dtype=torch.double)
    model = dict(architecture="text_ncn", version=1, variant=variant, nodes=[],
                 embedding=noise(VOCAB, ncn.SKETCH), position=noise(CONTEXT, ncn.SKETCH)/lag.sqrt()[:, None])
    u = sketch(model, contexts)
    model.update(mean=u.mean(0), scale=u.std(0, unbiased=False).clamp_min(1e-6))
    target = F.one_hot(labels, VOCAB).double()
    model["prior"] = (target.sum(0)+0.5)/(len(target)+VOCAB*0.5)
    model, info = ncn.construct(model, base(model, u), target, noise, seed, COST)
    vx, vy = valid
    s = ncn.scores_from_base(model, base(model, sketch(model, vx)))
    losses = [float(-probabilities(s, model["prior"], mix).gather(1, vy[:, None]).log2().mean())
              for mix in (0.03, 0.1, 0.3)]
    model["mix"] = (0.03, 0.1, 0.3)[int(np.argmin(losses))]
    return model, info


@torch.inference_mode()
def predict(model, contexts):
    if model.get("architecture") != "text_ncn" or model.get("version") != 1:
        raise ValueError("Expected a Text NCN v1 checkpoint")
    if contexts.ndim != 2 or contexts.shape[1] != CONTEXT:
        raise ValueError("Expected [batch, 8] byte contexts")
    scores = ncn.scores_from_base(model, base(model, sketch(model, contexts.long())))
    return probabilities(scores, model["prior"], model["mix"])


@torch.inference_mode()
def generate(model, prompt, length, seed):
    if length < 0:
        raise ValueError("Generation length must be nonnegative")
    device = model["weights"].device
    gen = torch.Generator(device=device).manual_seed(seed)
    data = bytearray(prompt.encode("utf-8"))
    for _ in range(length):
        x = torch.tensor(list(data[-CONTEXT:].rjust(CONTEXT, b" ")), device=device)[None]
        data.append(int(torch.multinomial(predict(model, x), 1, generator=gen)))
    return bytes(data).decode("utf-8", errors="replace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("corpus", type=Path)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--seed", type=int, default=0)
    sample = commands.add_parser("generate")
    sample.add_argument("prompt")
    sample.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    sample.add_argument("--bytes", type=int, default=120)
    sample.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train":
        training, valid, _ = splits(args.corpus.read_bytes())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = fit(*(t.to(device) for t in training), tuple(t.to(device) for t in valid), args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, args.out)
    else:
        model = torch.load(args.model, map_location="cpu", weights_only=True)
        print(generate(model, args.prompt, args.bytes, args.seed))
