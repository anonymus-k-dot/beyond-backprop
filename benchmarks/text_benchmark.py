"""Compare Text NCN, byte trigram, tiny GRU and tiny causal Transformer."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from demos import text_ncn as lm


SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
NCN_MODES = ("ncn", "random", "ridge")


class TinyLM(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)
        self.mode = mode
        if mode == "gru":
            self.block = nn.GRU(32, 32, batch_first=True)
        else:
            self.position = nn.Parameter(torch.zeros(lm.CONTEXT, 32))
            self.block = nn.TransformerEncoderLayer(32, 2, 64, dropout=0, batch_first=True)
            mask = torch.ones(lm.CONTEXT, lm.CONTEXT, dtype=torch.bool).triu(1)
            self.register_buffer("mask", mask, persistent=False)
        self.output = nn.Linear(32, 256)

    def forward(self, x):
        emb = self.embedding(x)
        if self.mode == "gru":
            sequence, _ = self.block(emb)
        else:
            sequence = self.block(emb + self.position, src_mask=self.mask)
        return self.output(sequence[:, -1])


def fit_neural(mode, x, y, seed):
    torch.manual_seed(seed)
    model = TinyLM(mode).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(4):
        for idx in torch.randperm(len(y), device=x.device, generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
    return model.eval()


def suffixes(x):
    return (x[:, -1], 256*x[:, -2] + x[:, -1])


def fit_trigram(x, y):
    state = dict(prior=(y.bincount(minlength=256).double()+.5)/(len(y)+128), levels=[])
    for prefix in suffixes(x):
        keys, counts = (prefix*256+y).unique(return_counts=True)
        contexts, types = (keys//256).unique(return_counts=True)
        _, totals = prefix.unique(return_counts=True)
        state["levels"].append(dict(keys=keys.int(), counts=counts.int(), prefixes=contexts.int(),
                                    types=types.int(), totals=totals.int()))
    return state


def lookup(keys, queries, values):
    pos = torch.searchsorted(keys, queries.contiguous().int()).clamp_max(len(keys)-1)
    return torch.where(keys[pos] == queries, values[pos], 0)


def trigram_probs(state, x):
    probs = state["prior"].expand(len(x), -1)
    alphabet = torch.arange(256, device=x.device)
    for prefix, level in zip(suffixes(x), state["levels"]):
        totals = lookup(level["prefixes"], prefix, level["totals"])[:, None]
        types = lookup(level["prefixes"], prefix, level["types"])[:, None]
        counts = lookup(level["keys"], prefix[:, None]*256+alphabet, level["counts"])
        probs = torch.where(totals > 0, (counts + types*probs)/(totals+types).clamp_min(1), probs)
    return probs


@torch.inference_mode()
def evaluate(model, mode, split):
    x, y = split
    bits = torch.zeros((), device=x.device, dtype=torch.double)
    classes = []
    for ctx, target in zip(x.split(1024), y.split(1024)):
        if mode in NCN_MODES:
            p = lm.predict(model, ctx)
        elif mode == "trigram":
            p = trigram_probs(model, ctx)
        else:
            p = model(ctx).double().softmax(1)
        bits -= p.gather(1, target[:, None]).log2().sum()
        classes.append(p.argmax(1))
    bpb = float(bits/len(y))
    pred = torch.cat(classes)
    return dict(bits_per_byte=bpb, perplexity=2**bpb, top1=float((pred==y).double().mean()),
                prediction_hash=hashlib.sha256(pred.byte().cpu().numpy().tobytes()).hexdigest())


def tensor_count(obj):
    if isinstance(obj, torch.Tensor):
        return obj.numel()
    if isinstance(obj, (list, dict)):
        return sum(tensor_count(v) for v in (obj.values() if isinstance(obj, dict) else obj))
    return 0


def study(corpus, out):
    raw = corpus.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Benchmark requires the original Tiny Shakespeare input.txt")
    out.mkdir(parents=True, exist_ok=True)
    train, valid, test = [tuple(t.cuda() for t in pair) for pair in lm.splits(raw)]
    runs = []
    for seed in range(3):
        for mode in (*NCN_MODES, "gru", "transformer", "trigram"):
            if mode == "trigram" and seed:
                continue
            torch.cuda.synchronize()
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            info = {}
            if mode in NCN_MODES:
                model, info = lm.fit(*train, valid, seed, mode)
            elif mode == "trigram":
                model = fit_trigram(*train)
            else:
                model = fit_neural(mode, *train, seed)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            memory = (torch.cuda.max_memory_allocated()-initial)/2**20
            state = model.state_dict() if isinstance(model, nn.Module) else model
            payload = io.BytesIO()
            torch.save(state, payload)
            result = dict(mode=mode, seed=seed, fit_seconds=elapsed, fit_extra_mib=memory,
                          checkpoint_bytes=payload.tell(), stored_scalars=tensor_count(state),
                          validation=evaluate(model, mode, valid), test=evaluate(model, mode, test), **info)
            if mode in NCN_MODES:
                result["unigram_mixture"] = model["mix"]
            if mode == "ncn" and seed == 0:
                path = out / "text_ncn.pt"
                path.write_bytes(payload.getvalue())
                cpu = torch.load(path, map_location="cpu", weights_only=True)
                cpu_metrics = evaluate(cpu, mode, tuple(t.cpu() for t in test))
                if (cpu_metrics["prediction_hash"] != result["test"]["prediction_hash"] or
                    abs(cpu_metrics["bits_per_byte"]-result["test"]["bits_per_byte"]) > 1e-9):
                    raise RuntimeError("CPU replay of Text NCN disagrees with GPU")
                result["cpu_replay"] = cpu_metrics
                result["sample"] = lm.generate(cpu, "To be, or ", 80, 0)
            runs.append(result)
            print(f"{mode} seed {seed}: {result['test']['bits_per_byte']:.4f} bits/byte", flush=True)
            del state, model
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  corpus_sha256=SHA256, corpus_bytes=len(raw), context=lm.CONTEXT,
                  sizes=[len(split[1]) for split in (train, valid, test)], runs=runs)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=lm.ROOT/"data"/"tinyshakespeare.txt")
    parser.add_argument("--out", type=Path, default=lm.DEFAULT_MODEL.parent)
    args = parser.parse_args()
    study(args.corpus, args.out)
