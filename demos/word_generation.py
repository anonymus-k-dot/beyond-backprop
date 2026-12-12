"""End-aware search over the 500k word NCN. No extra weights or stored replies."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch


CHECKPOINT = Path(__file__).resolve().parents[1] / "results/word_completion/model.pt"
INTRO = re.compile(
    r"(?:once upon a time|(?:when I was|as) (?:a (?:little )?(?:child|kid|teenager)|younger)"
    r"|after a long day(?: at work)?|(?:when|after|before|while)\b[^.!?,]{3,70},),?", re.I)


def lexical_bias(decoder, user, boost, chat):
    """Transparent lexical steering to reduce sentiment reversals in small beams."""
    from demos.learned_chat_ncn import BASE
    words = {decoder.tokens[i] for i in user}
    positive = set("excited passed promotion promoted won adopted engaged married accepted graduated proud happy thrilled".split())
    negative = set("lost fired failed sick sad hurt upset died lonely scared accident forgot broke death depressed".split())
    if "passed" in words and "away" in words:
        negative.add("passed")
    happy = bool(words & positive) and not words & (negative | {"not", "never", "didn't"})
    bad = bool(words & negative)
    ids = decoder.vocab
    weight = np.maximum(boost - 1.15, 0.)
    favor = ""
    if chat:
        # Discourage specific nouns associated with other prompts. Derive the
        # reference lift directly from lexical neurons, without another model.
        start = decoder.centers.searchsorted(5*BASE)
        peak = np.zeros_like(boost)
        np.maximum.at(peak, decoder.dest[start:], decoder.heights[start:])
        penalty = np.maximum(peak - 1.75 - .5*boost, 0.)
        penalty[user] = 0.
        weight -= 5 * penalty
        if happy:
            favor = "congratulations congrats exciting great awesome wonderful happy proud"
        elif bad:
            favor = "sorry better difficult tough"
        elif words & {"nervous", "worried", "tomorrow", "anxious", "upcoming", "soon"}:
            favor = "hope sure luck good fine well"
        else:
            favor = "what how"
        # Strong associations with a noun can overwhelm the tone of a turn.
        if happy or bad or words & {"nervous", "worried", "anxious"}:
            weight = np.minimum(weight, .85)
    for w in favor.split():
        if w in ids:
            weight[ids[w]] += 1.15
    suppress = []
    if chat and not bad:
        suppress += "sorry loss terrible sad awful horrible".split()
    if chat and not happy:
        suppress += "congratulations congrats".split()
    if not words & {"he", "she", "him", "her", "his", "hers"}:
        suppress += "he she him her his hers".split()
    if chat and happy:
        suppress += "win will".split()
    if chat and not words & {"married", "dating", "together", "husband", "wife", "boyfriend", "girlfriend"}:
        suppress += ["together"]
    if bad:
        suppress += "awesome great exciting wonderful happy nice fun good".split()
    if happy:
        suppress += "died passed death funeral hospital accident lost".split()
    if chat and words & {"tomorrow", "upcoming", "soon", "nervous", "will", "next"}:
        suppress += "did was were went".split()
    if not chat and words & {"yesterday", "tomorrow", "today", "tonight", "last"}:
        suppress += "yesterday tomorrow today tonight".split()
    for w in suppress:
        if w in ids:
            weight[ids[w]] = -12.
    return weight


def distributions(decoder, suffixes, topic):
    """Batch the four attention heads, then evaluate only exact crossing matches."""
    keys = decoder.net.context_keys(torch.tensor(suffixes), torch.full((len(suffixes),), topic))
    p = np.tile(decoder.prior, (len(suffixes), 1))
    for level, keys_at_level in enumerate(keys):
        positions = np.searchsorted(decoder.keys, keys_at_level).clip(max=len(decoder.keys)-1)
        for row in np.flatnonzero(decoder.keys[positions] == keys_at_level):
            index = positions[row]
            size, first = decoder.types[index], decoder.starts[index]
            cells = slice(first, first+size)
            mix = size * (decoder.topic_strength if level in (0, 2) else 1.)
            # At gate zero the exact crossing output is |displacement|.
            p[row] *= mix
            p[row, decoder.dest[cells]] += decoder.heights[cells]
            p[row] /= decoder.total[index]+mix
    return p


def sentence(decoder, prefix, prompt, previous, rng, *, limit=18, temperature=.65,
             avoid=(), width=18, chat=False):
    """Return one sentence's new tokens; only the prefix occupies response slots."""
    from demos.learned_chat_ncn import START, END, UNK, words

    def encode(text):
        return [decoder.vocab.get(w, UNK) for w in words(text)]

    user, history = encode(prompt), encode(previous)
    topic, = decoder.net.topics([(history, user)], "cpu")
    boost = decoder.lexical_boost(history, user)
    prefix_ids = encode(prefix)
    initial = tuple(([START]*3 + prefix_ids)[-3:])
    prefix_pairs = set(zip(prefix_ids, prefix_ids[1:]))
    stops = [decoder.vocab[w] for w in ".!?"]
    blocked = [START, UNK, END, *(decoder.vocab[w] for w in ",;:")]
    banned = {tuple(encode(s)) for s in avoid}
    # Common words have many coincidental associations. Only the stronger
    # learned cross-speaker links should compete with local word order.
    weight = lexical_bias(decoder, user, boost, chat)
    if not chat and not prefix and INTRO.fullmatch(prompt.strip()):
        # Prefer a new clause in past tense after a time-setting introduction.
        for word in ("am", "is", "will", "i'm", "are", "can't", "it's"):
            weight[decoder.vocab[word]] = -12.
        for word in ("went", "had", "there", "saw", "got", "found", "took", "made"):
            weight[decoder.vocab[word]] = 1.9
    tilt = np.exp((1.15 if chat else .65) * weight)
    question = set("what what's when where why who how do did does have is are can will was were".split())
    beams = [((), 0.)]
    finished = []
    for step in range(limit):
        pending = []
        suffixes = [(initial + s)[-3:] for s, _ in beams]
        probs = distributions(decoder, suffixes, topic) * tilt
        probs /= probs.sum(1, keepdims=True)
        probs[:, blocked] = 0.
        top = np.argpartition(probs, -12, axis=1)[:, -12:]
        for (seq, logp), suffix, prob, choices in zip(beams, suffixes, probs, top):
            for token in sorted(set(choices).union(stops)):
                token = int(token)
                lp = float(np.log(prob[token]))
                candidate = seq + (token,)
                total = logp + lp
                if token in stops:
                    if step < min(limit-1, 2 if prefix else 3 if chat else 4) or candidate in banned:
                        continue
                    if decoder.tokens[seq[-1]] in UNFINISHED:
                        continue
                    if chat and ((decoder.tokens[seq[0]] in question) != (decoder.tokens[token] == "?")):
                        continue
                    finished.append((total, candidate))
                elif step < limit-1:
                    if (token == suffix[-1] or (suffix[-1], token) in prefix_pairs
                            or (seq and (seq[-1], token) in zip(seq, seq[1:]))):
                        continue
                    if token in seq:
                        total -= 2.
                    rank = total + 1.5 * max(weight[t] for t in candidate)
                    if temperature:
                        rank += temperature * rng.gumbel()
                    pending.append((rank, candidate, total))
        if not pending:
            break
        pending.sort(reverse=True)
        beams = [(s, lp) for _, s, lp in pending[:width]]
    if not finished:
        raise ValueError("No complete sentence within this token limit")
    keys = decoder.net.context_keys(torch.tensor([s[-3:] for _, s in finished]),
                                    torch.full((len(finished),), topic))
    ends = decoder.event_prob(keys, np.full(len(finished), END))
    ranked = []
    for (total, seq), end in zip(finished, ends):
        score = (total + np.log(end))/(len(seq)+1)
        score += (.52 if chat else .4) * max(weight[t] for t in seq) - .12 * max(0, len(seq)-8)
        if chat:
            score += .38 * min(0., min(weight[t] for t in seq))
            score -= .45 * sum(t in prev for prev in banned for t in seq[:-1] if t > 45)
            if decoder.tokens[seq[0]] in question and decoder.tokens[seq[-2]] in {"do", "for", "with"}:
                score -= .6
        ranked.append((score, seq))
    ranked.sort(reverse=True)
    if temperature:
        best = max(ranked[:24 if chat else 12],
                   key=lambda pair: pair[0] + (.28 if chat else .18)*temperature*rng.gumbel())
    else:
        best = ranked[0]
    return [decoder.tokens[i] for i in best[1]]


UNFINISHED = set("a an the to or and of if but because my your their our his than very through".split())


def complete(decoder, prefix, *, seed=0, sentences=1, max_tokens=24, temperature=.65):
    """Preserve the user's exact prefix. The token budget counts new punctuation."""
    from demos.learned_chat_ncn import surface
    if (type(sentences) is not int or type(max_tokens) is not int or
            not 1 <= sentences <= 8 or not 5 <= max_tokens <= 128 or max_tokens < 5*sentences):
        raise ValueError("Use 1–8 sentences and 5–128 new tokens, at least 5 per sentence")
    if not 0 <= temperature <= 2:
        raise ValueError("Temperature must be between 0 and 2")
    rng = np.random.default_rng(seed)
    text, recent = prefix, []
    for i in range(sentences):
        continuing = bool(text.strip()) and text.rstrip()[-1] not in ".!?"
        # A comma after an introductory time clause starts a new subject.
        intro = continuing and INTRO.fullmatch(text.strip())
        fragment = text if continuing and not intro else ""
        if intro and not text.rstrip().endswith(",") and not text[-1].isspace():
            text += ","
            max_tokens -= 1
        tokens = sentence(decoder, fragment, text, "", rng,
                          limit=min(32, max_tokens-5*(sentences-i-1)),
                          temperature=temperature, avoid=recent)
        new = surface(tokens)
        if continuing and tokens[0] != "i" and not tokens[0].startswith("i'"):
            new = new[0].lower() + new[1:]
        text += (" " if text and not text[-1].isspace() else "") + new
        recent.append(new)
        max_tokens -= len(tokens)
    return text


class Completion:
    """Continue each supplied prefix independently with the speaker checkpoint."""
    def __init__(self, seed=0, path=CHECKPOINT, **options):
        from demos.learned_chat_ncn import load_decoder
        self.decoder = load_decoder(path)
        self.seed, self.options = seed, options

    def reply(self, text):
        return complete(self.decoder, text, seed=self.seed, **self.options)


class Session:
    """Bind explicit facts outside the language model. No second network is loaded."""
    def __init__(self):
        from demos.conversation_state import Dialogue
        self.state = Dialogue()

    def answer(self, text):
        from demos.conversation_ncn import POLICY, PRODUCTIONS
        text = re.sub(r"^(hi|hello|hey)[,! ]+how are you[?!.]*$", "how are you", text, flags=re.I)
        flags, slots, effect = self.state.interpret(text)
        if not flags or flags & {"feeling", "cause"}:
            return None
        if "identity" in flags:
            return "I'm NCN, a 500,000-parameter English dialogue model."
        if "help" in flags:
            return "Tell me about your day, or type /use text to continue a sentence."
        if "explain_model" in flags:
            return "NCN stands for Neural Crystallization Network. I learned word patterns from dialogues."
        if effect.get("key", (None, None))[1] == "definition" and "known" not in flags and "write" not in flags:
            return "I don't know that definition. Try /use dictionary for a word lookup."
        matches = [(len(required), action) for required, action in POLICY
                   if required and set(required) <= flags]
        if not matches:
            return None
        action = max(matches, key=lambda item: item[0])[1]
        self.state.commit(action, effect)
        if action == "hello":
            # A subsequent message about the user's day need not be a name.
            self.state.pending = None
            return "Hello! How are you doing?"
        return re.sub(r"\$(\w+)", lambda m: slots[m[1]], PRODUCTIONS[action][0])


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Continue an English sentence with the 500k word NCN.")
    parser.add_argument("prefix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sentences", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=.65)
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    try:
        print(Completion(args.seed, args.model, sentences=args.sentences, max_tokens=args.max_tokens,
                         temperature=args.temperature).reply(args.prefix))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
