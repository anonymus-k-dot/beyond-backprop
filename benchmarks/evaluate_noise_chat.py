"""Fixed prompt-pair evaluation. The constructor has no access to the evaluation text."""
import json
import math
from pathlib import Path

import torch

from demos.noise_chat_ncn import NoiseOnlyChat


CASES = [
    ("Where do bees live?", "In a hive.", "Where do birds lay eggs?", "In a nest."),
    ("What can I wear on my feet?", "Try socks.", "What can I wear on my hands?", "Try gloves."),
    ("My room is dark.", "Turn on a lamp.", "My room is cold.", "Turn on the heat."),
    ("How do I cut paper?", "Use scissors.", "How do I measure paper?", "Use a ruler."),
    ("I passed my exam!", "Congratulations!", "I lost my wallet.", "I'm sorry to hear that."),
    ("What do cows drink?", "Water.", "What do cows produce?", "Milk."),
    ("How do I dry my hands?", "Use a towel.", "How do I clean my teeth?", "Use a toothbrush."),
    ("When can I see stars?", "At night.", "When can I see a sunrise?", "In the morning."),
]


def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    for seed in range(32):
        chat = NoiseOnlyChat(seed, device)
        assert sum(p.numel() for p in chat.net.parameters()) == 500_000
        margins, losses = [], []
        for left, a, right, b in CASES:
            aa = chat.reply_log_likelihood(left, a)
            bb = chat.reply_log_likelihood(right, b)
            ab = chat.reply_log_likelihood(left, b)
            ba = chat.reply_log_likelihood(right, a)
            margins.append(aa + bb - ab - ba)
            losses.extend([-aa / math.log(2), -bb / math.log(2)])
        runs.append(dict(seed=seed, wins=sum(x > 0 for x in margins),
                         ties=sum(x == 0 for x in margins),
                         mean_bits_per_character=sum(losses)/len(losses)))
    return dict(pairs=len(CASES), runs=runs, device=device, parameters=500000,
                mean_pair_accuracy=sum(r["wins"] + .5*r["ties"] for r in runs)/(len(runs)*len(CASES)),
                mean_bits_per_character=sum(r["mean_bits_per_character"] for r in runs)/len(runs),
                uniform_bits_per_character=math.log2(NoiseOnlyChat.alphabet))


if __name__ == "__main__":
    result = evaluate()
    path = Path(__file__).resolve().parents[1] / "results/noise_chat_ncn/results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print({k: v for k, v in result.items() if k != "runs"})
