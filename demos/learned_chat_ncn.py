"""Example-written, 500k-scalar causal-attention / sparse crossing-unit word model."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import ncn


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/learned_chat_ncn"
ARCHIVE = ROOT / "data/empatheticdialogues.tar.gz"
DIGEST = "56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d"
V, D, TOPICS = 8192, 16, 24
CELLS = (500000 - 4*D*D - (2+TOPICS)*V)//2
UNK, START, END = 0, 1, 2
BASE = V**3
LEX = re.compile(r"[a-z]+(?:'[a-z]+)*|[0-9]+|[.,!?;:]")


def words(s):
    return LEX.findall(s.replace("_comma_", ",").replace("’", "'").lower())


def surface(tokens):
    s = re.sub(r"\s+([.,!?;:])", r"\1", " ".join(tokens))
    s = re.sub(r"\bi\b", "I", s)
    return re.sub(r"(^|[.!?] )([a-z])", lambda m: m[1]+m[2].upper(), s)


def load_splits(path, *, include_context=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original EmpatheticDialogues archive")
    splits, seen = {}, set()
    with tarfile.open(path, "r:gz") as archive:
        for split in ("train", "valid", "test"):
            conversations = defaultdict(list)
            with archive.extractfile(f"empatheticdialogues/{split}.csv") as stream:
                for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf8")):
                    conversations[row["conv_id"]].append(
                        (int(row["utterance_idx"]), words(row["utterance"]), row["context"]))
            if seen.intersection(conversations):
                raise ValueError("Conversation leakage between partitions")
            seen.update(conversations)
            pairs = []
            for turns in conversations.values():
                ordered = sorted(turns, key=lambda t:t[0])
                for i in range(1, len(ordered), 2):
                    pair = (ordered[i-2][1] if i>=2 else [], ordered[i-1][1], ordered[i][1])
                    if include_context:
                        earlier = [turn[1] for turn in ordered[:i-1:2]]
                        pair += (earlier, ordered[i-1][2])
                    pairs.append(pair)
            splits[split] = pairs
    return splits


class WordTransformer(nn.Module):
    """Four causal pointer heads and a sparse NCN feed-forward readout.

    Keys are exact integers in float64; destinations are sparse connectivity.
    """
    def __init__(self):
        super().__init__()
        def frozen(*size, dtype=torch.float32):
            return nn.Parameter(torch.zeros(size, dtype=dtype), requires_grad=False)
        self.q, self.k, self.v, self.o = [frozen(D,D) for _ in range(4)]
        self.salience, self.prior = frozen(V), frozen(V, dtype=torch.float64)
        self.topic_votes = frozen(V,TOPICS)
        self.center, self.displacement = frozen(CELLS, dtype=torch.float64), frozen(CELLS)
        self.register_buffer("dest", torch.zeros(CELLS, dtype=torch.int32))
        # Last query attends only to preceding memory positions. In each head
        # coordinate 0 encodes query/key score and coordinate 1 the word ID.
        for h in range(4):
            j = 4*h
            self.q[0,j], self.k[2+h,j], self.v[1,j+1], self.o[j+1,h] = 2, 1, 1, 1

    @torch.inference_mode()
    def attend(self, positions):
        # positions [batch, past length, 16]. Evaluate the last causal position
        # alone; all supplied tokens precede the target.
        n, length, _ = positions.shape
        query = positions.new_zeros(n,1,D)
        query[:,:,0] = 1
        def heads(x):
            return x.reshape(n,-1,4,4).transpose(1,2)
        y = F.scaled_dot_product_attention(heads(query@self.q), heads(positions@self.k), heads(positions@self.v))
        return ((query + y.transpose(1,2).reshape(n,1,D) @ self.o)-query)[:,0,:4].round().long()

    def topics(self, inputs, device):
        result = []
        for start in range(0, len(inputs), 256):
            batch = inputs[start:start+256]
            ids = np.zeros((len(batch),48),dtype=np.int64)
            bias = np.full(ids.shape,-1e4,dtype=np.float32)
            for i, (earlier, prompt) in enumerate(batch):
                history = earlier[-12:]
                seq = (history+prompt[-36:]) or [START]
                ids[i,:len(seq)] = seq
                bias[i,:len(seq)] = 0
                bias[i,:len(history)] = -2.5
            t = torch.as_tensor(ids,device=device)
            keys = (.4*self.salience[t]+torch.as_tensor(bias,device=device))[:,:,None]
            # A causal summary query reads only the dialogue preceding the reply.
            scores = F.scaled_dot_product_attention(torch.ones_like(keys[:,:1]),keys,self.topic_votes[t])
            result.extend(scores[:,0].argmax(-1).cpu().tolist())
        return result

    def context_keys(self, suffix, topic):
        # Each head reads one response lag; the fourth carries the previously
        # attended user/context word into the lexical crossing layer.
        ids = torch.cat([suffix, topic[:,None]], 1)
        x = torch.zeros(len(ids), 4, D, device=ids.device)
        x[:,:,1] = ids
        x[:,:,2:6] = torch.eye(4,device=ids.device)*48
        a,b,c,t = self.attend(x).T.cpu().numpy()
        return (4*BASE+t, c, BASE+t*V+c, 2*BASE+b*V+c, 3*BASE+(a*V+b)*V+c)


def encode_examples(net, pairs, vocab, device):
    def encode(seq):
        return [vocab.get(w, UNK) for w in seq]
    inputs = [(encode(old),encode(user)) for old,user,_ in pairs]
    topics = net.topics(inputs, device)
    windows, tags, ends = [], [], []
    for (_,_,reply), topic in zip(pairs,topics):
        seq = [START]*3+encode(reply)+[END]
        windows.extend(zip(seq,seq[1:],seq[2:],seq[3:]))
        tags.extend([topic]*(len(seq)-3))
        ends.append(len(tags))
    data = np.asarray(windows, dtype=np.int64)
    tags = np.asarray(tags)
    parts = [net.context_keys(torch.tensor(data[i:i+8192,:3],device=device),
                              torch.tensor(tags[i:i+8192],device=device)) for i in range(0,len(data),8192)]
    return [np.concatenate(v) for v in zip(*parts)], data[:,3], ends


def fit(pairs, device, *, vocabulary=None):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits
    freq, df = Counter(), Counter()
    for old,user,reply in pairs:
        freq.update(user)
        freq.update(reply)
        df.update(set(user))
    tokens = (["<unk>", "<start>", "<end>"]+[w for w,_ in freq.most_common(V-3)]
              if vocabulary is None else list(vocabulary))
    if len(tokens)!=V or len(set(tokens))!=V or tokens[:3] != ["<unk>", "<start>", "<end>"]:
        raise ValueError("Not enough distinct training words for the declared architecture")
    vocab = {w:i for i,w in enumerate(tokens)}
    net = WordTransformer().to(device)
    # Discover reply subjects without emotion tags. Then estimate how strongly
    # each user word predicts a subject, using training conversations only.
    vec = TfidfVectorizer(analyzer=lambda seq:seq,vocabulary=vocab,sublinear_tf=True,dtype=np.float32)
    documents = vec.fit_transform([user+reply for _,user,reply in pairs])
    with threadpool_limits(limits=4):
        latent = TruncatedSVD(64,random_state=29).fit_transform(documents)
        groups = MiniBatchKMeans(n_clusters=TOPICS,n_init=5,batch_size=1024,random_state=29).fit_predict(normalize(latent))
    tally = np.zeros((V,TOPICS))
    for (_,user,_), group in zip(pairs,groups):
        ids = list({vocab.get(word,UNK) for word in user})
        tally[ids,group] += 1
    prior = np.bincount(groups,minlength=TOPICS)/len(groups)
    votes = np.log((tally+5*prior)/((tally.sum(1,keepdims=True)+5)*prior))
    net.topic_votes.copy_(torch.tensor(votes,device=device))
    # Quantized IDF prevents common function words from drowning out topics.
    ranks = [min(6,round(math.log((len(pairs)+1)/(df[w]+1)))) if df[w]>=15 and w.isalpha() else 0 for w in tokens]
    net.salience.copy_(torch.tensor(ranks, device=device))
    keys, y, _ = encode_examples(net,pairs,vocab,device)
    counts = np.bincount(y,minlength=V)+.1
    net.prior.copy_(torch.tensor(counts/counts.sum(),device=device))
    candidates = [np.unique(k*V+y,return_counts=True) for k in keys]
    # Keep frequent transitions under an exact sparse-neuron budget, reserving
    # capacity for both local word order and prompt-dependent associations.
    lexical_cells = CELLS//8
    sequence_cells = CELLS-lexical_cells
    budgets = [int(sequence_cells*f) for f in (.13,.32,.16,.24)]
    budgets.append(sequence_cells-sum(budgets))
    selected, heights = [], []
    for (codes, mass), limit in zip(candidates,budgets):
        if len(codes)<limit:
            raise ValueError("Insufficient distinct transitions for allocation")
        best = np.lexsort((codes,-mass))[:limit]
        order = best[np.argsort(codes[best])]
        kept = codes[order]
        selected.append(kept)
        # Back off on the mass discarded by pruning, as well as on the
        # distinct continuations. Fold this into the written displacement so
        # the runtime needs no extra learned coefficients per context.
        all_keys, starts, types = np.unique(codes//V,return_index=True,return_counts=True)
        full_mass = np.add.reduceat(mass,starts)
        retained_keys, cuts, retained_types = np.unique(kept//V,return_index=True,return_counts=True)
        source = np.searchsorted(all_keys,retained_keys)
        omitted = full_mass[source] - np.add.reduceat(mass[order],cuts)
        scale = retained_types/(omitted+types[source])
        heights.append(mass[order]*np.repeat(scale,retained_types))
    # Learn cross-speaker associations separately from local word order.
    # Count distinct utterance pairs so a repeated word gets only one vote per turn.
    links = Counter()
    source_df, reply_df = Counter(), Counter()
    for _, user, reply in pairs:
        src = {vocab[w] for w in user if w in vocab and w.isalpha() and 4<=df[w]<.24*len(pairs)}
        dst = {vocab[w] for w in reply if w in vocab and w.isalpha()}
        source_df.update(src)
        reply_df.update(dst)
        links.update(i*V+j for i in src for j in dst)
    candidates = []
    for code, k in links.items():
        if k < 3:
            continue
        i,j = divmod(code,V)
        lift = math.log(k*len(pairs)/(source_df[i]*reply_df[j]))
        if lift > 0:
            candidates.append((lift*math.log1p(k)*k/(k+8),code,min(lift*k/(k+5),4.)))
    candidates.sort(reverse=True)
    chosen = candidates[:lexical_cells]
    if len(chosen)!=lexical_cells:
        raise ValueError("Insufficient cross-speaker associations")
    selected.append(np.array([5*BASE*V+c for _,c,_ in chosen],dtype=np.int64))
    heights.append(np.array([h for _,_,h in chosen]))
    code = np.concatenate(selected)
    sort_order = np.argsort(code)
    code = code[sort_order]
    height = torch.tensor(np.concatenate(heights)[sort_order],device=device,dtype=torch.float32)
    net.center.copy_(torch.tensor(code//V,device=device,dtype=torch.float64))
    net.dest.copy_(torch.tensor(code%V,device=device))
    net.displacement.copy_(ncn.preimage(torch.zeros_like(height),torch.ones_like(height),height))
    return net.cpu(), tokens


class Decoder:
    """Sparse evaluation of the crossing layer; absent integer keys activate zero units."""
    def __init__(self, net, tokens):
        self.net, self.tokens = net, tokens
        self.vocab = {w:i for i,w in enumerate(tokens)}
        self.centers = net.center.numpy().astype(np.int64)
        self.dest = net.dest.numpy().astype(np.int64)
        self.codes = self.centers*V+self.dest
        self.heights = net.displacement.abs().numpy().astype(np.float64)
        self.scale = self.heights.max()+1
        self.prior = net.prior.numpy()
        self.keys, self.starts, self.types = np.unique(self.centers,return_index=True,return_counts=True)
        self.total = np.add.reduceat(self.heights,self.starts)

    def event_prob(self, keys, y, use_topic=True, topic_strength=None):
        p = self.prior[y].copy()
        for level, k in enumerate(keys):
            if level in (0,2) and not use_topic:
                continue
            ctx = np.searchsorted(self.keys,k).clip(max=len(self.keys)-1)
            pos = np.searchsorted(self.codes,k*V+y).clip(max=len(self.codes)-1)
            # FC gate equals center - key, with displacement equal to observed
            # mass. Evaluate its closed form and sparse output destination.
            h = np.maximum(0,self.heights[pos]-self.scale*np.abs(k-self.centers[pos])) * (self.dest[pos]==y)
            strength = self.topic_strength if topic_strength is None else topic_strength
            mix = self.types[ctx]*(strength if level in (0,2) else 1)
            p = np.where(self.keys[ctx]==k,(h+mix*p)/(self.total[ctx]+mix),p)
        return p

    def next_distribution(self, suffix, topic):
        k = self.net.context_keys(torch.tensor([suffix]),torch.tensor([topic]))
        p = self.prior.copy()
        for level,arr in enumerate(k):
            key = arr.item()
            i = self.keys.searchsorted(key)
            if i==len(self.keys) or self.keys[i]!=key:
                continue
            first, size = self.starts[i], self.types[i]
            sl = slice(first,first+size)
            mix = size*(self.topic_strength if level in (0,2) else 1)
            p *= mix
            p[self.dest[sl]] += ncn.crossing((self.net.center[sl]-key)*self.scale,
                                             self.net.displacement[sl]).numpy()
            p /= self.total[i]+mix
        return p

    def lexical_boost(self, history, prompt):
        boost = np.zeros(V)
        current = set(prompt)
        for w in current | set(history[-12:]):
            key = 5*BASE+w
            i = self.keys.searchsorted(key)
            if i<len(self.keys) and self.keys[i]==key:
                sl = slice(self.starts[i],self.starts[i]+self.types[i])
                priority = 1. if w in current else .2
                lift = ncn.crossing((self.net.center[sl]-key)*self.scale,self.net.displacement[sl]).numpy()
                boost[self.dest[sl]] = np.maximum(boost[self.dest[sl]],priority*lift)
        return boost

    def generate(self, old, user, rng):
        history, prompt = ([self.vocab.get(w,UNK) for w in words(s)] for s in (old,user))
        topic, = self.net.topics([(history,prompt)],"cpu")
        boost = self.lexical_boost(history,prompt)
        multiplier = np.exp(boost)
        candidates = []
        for _ in range(16):
            suffix = [START]*3
            output, logp = [], 0.
            for step in range(32):
                p = self.next_distribution(suffix,topic)
                p[[START,UNK]] = 0
                if step < 3:
                    p[END] = 0
                if step == 0:
                    for punct in ".,!?;:":
                        p[self.vocab[punct]] = 0
                p *= multiplier
                p /= p.sum()
                top = np.argpartition(p,-32)[-32:]
                weights = p[top]**1.2
                token = int(rng.choice(top,p=weights/weights.sum()))
                logp += math.log(max(p[token],1e-30))
                if token==END:
                    break
                output.append(self.tokens[token])
                suffix = suffix[1:]+[token]
            if not output:
                continue
            repeated = len(output)-len(set(zip(output,output[1:])))-1
            topical = [self.net.topic_votes[self.vocab[w],topic].item() for w in output if w.isalpha()]
            grounding = max(topical,default=0.)
            lexical = max((boost[self.vocab[w]] for w in output),default=0.)
            score = logp/(1+len(output)) + .3*grounding + lexical - .4*repeated - (1 if len(output)>=32 else 0)
            candidates.append((score, surface(output)))
        return max(candidates)[1]


def load_decoder(path):
    """Load one sparse word model on CPU without its training archive."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = WordTransformer().eval()
    net.load_state_dict(ckpt["weights"])
    decoder = Decoder(net, ckpt["tokens"])
    decoder.topic_strength = ckpt["topic_strength"]
    return decoder


class LearnedChat:
    def __init__(self, seed=0, path=OUT/"model.pt", *, legacy=False):
        from demos.word_generation import Session
        self.decoder = load_decoder(path)
        self.rng = np.random.default_rng(seed)
        self.previous = ""
        self.legacy = legacy
        self.session = Session()
        self.recent = []
        self.last_source = None

    def reply(self, text):
        from demos.word_generation import sentence
        text = text.strip()
        if not text:
            return ""
        if self.legacy:
            result = self.decoder.generate(self.previous,text,self.rng)
            self.last_source = "legacy"
        else:
            result = self.session.answer(text)
            if result is not None:
                self.last_source = "session"
                return result
            tokens = sentence(self.decoder, "", text, self.previous, self.rng,
                              limit=10, width=32, chat=True, avoid=self.recent)
            result = surface(tokens)
            self.last_source = "generated"
            self.recent = (self.recent + [result])[-4:]
        self.previous = result
        return result


def tilted_event_prob(decoder, keys, y, ends, pairs, vocab):
    """Normalize the lexical tilt exactly, using the sparse backoff sum."""
    def boosts():
        for old, user, _ in pairs:
            history, prompt = ([vocab.get(w,UNK) for w in seq] for seq in (old,user))
            yield decoder.lexical_boost(history, prompt)
    return reweighted_event_prob(decoder, keys, y, ends, boosts())


def reweighted_event_prob(decoder, keys, y, ends, boosts):
    """Score with one vector of log probability adjustments per turn."""
    result = decoder.event_prob(keys,y)
    start = 0
    for boost, end in zip(boosts, ends, strict=True):
        multiplier = np.exp(boost)
        norm = np.full(end-start,decoder.prior @ multiplier)
        for level, all_keys in enumerate(keys):
            k, reverse = np.unique(all_keys[start:end],return_inverse=True)
            ix = decoder.keys.searchsorted(k).clip(max=len(decoder.keys)-1)
            weighted = np.zeros(len(k))
            for j in np.flatnonzero(decoder.keys[ix]==k):
                idx = ix[j]
                sl = slice(decoder.starts[idx],decoder.starts[idx]+decoder.types[idx])
                weighted[j] = decoder.heights[sl] @ multiplier[decoder.dest[sl]]
            mix = decoder.types[ix]*(decoder.topic_strength if level in (0,2) else 1)
            norm = np.where((decoder.keys[ix]==k)[reverse],
                (weighted[reverse]+mix[reverse]*norm)/(decoder.total[ix]+mix)[reverse],norm)
        result[start:end] *= multiplier[y[start:end]]/norm
        start = end
    return result


def evaluate(decoder, pairs, vocab):
    keys, y, ends = encode_examples(decoder.net,pairs,vocab,"cpu")
    # Rotate prompt-topic codes across whole turns while keeping reply prefixes.
    starts = np.asarray([0]+ends[:-1])
    topic = keys[0][starts]-4*BASE
    shuffled = keys.copy()
    rotated = np.repeat(np.roll(topic,1),np.diff([0]+ends))
    shuffled[0] = 4*BASE+rotated
    shuffled[2] = BASE+rotated*V+keys[1]
    return dict(turns=len(pairs), targets=len(y), unknown_rate=float(np.mean(y==UNK)),
                bits_per_token={name:float(-np.log2(p).mean()) for name,p in (
                    ("unigram",decoder.prior[y]),("local_only",decoder.event_prob(keys,y,False)),
                    ("topic_only",decoder.event_prob(keys,y)),
                    ("true_prompt",tilted_event_prob(decoder,keys,y,ends,pairs,vocab)),
                    ("shifted_prompt",tilted_event_prob(decoder,shuffled,y,ends,[pairs[-1],*pairs[:-1]],vocab)))})


def experiment(archive, out):
    splits = load_splits(archive)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokens = fit(splits["train"],device)
    params = sum(p.numel() for p in model.parameters())
    assert params == 500000
    out.mkdir(parents=True, exist_ok=True)
    calibration = Decoder(model,tokens)
    keys,y,_ = encode_examples(model,splits["valid"],calibration.vocab,"cpu")
    grid = {s:float(-np.log2(calibration.event_prob(keys,y,topic_strength=s)).mean()) for s in (.25,1,4,16,64)}
    strength = min(grid,key=grid.get)
    torch.save(dict(weights=model.state_dict(), tokens=tokens,topic_strength=strength),out/"model.pt")
    chat = LearnedChat(path=out/"model.pt", legacy=True)
    report = dict(parameters=params, neurons=CELLS, device=device, corpus_sha256=DIGEST,
                  train_turns=len(splits["train"]),validation_smoothing_grid=grid)
    for split in ("valid","test"):
        report[split] = evaluate(chat.decoder,splits[split],chat.decoder.vocab)
    train_replies = {" ".join(r) for _,_,r in splits["train"]}
    report["probes"] = []
    for user in ("Hello, how are you?", "I lost my job yesterday.", "I just adopted a puppy!",
                 "I feel nervous about my exam.", "My friend forgot my birthday.", "What should I cook tonight?"):
        reply = chat.reply(user)
        report["probes"].append(dict(prompt=user,reply=reply,exact_training_reply=" ".join(words(reply)) in train_replies))
    # Consecutive unseen conversations, independent of their outputs.
    unique_prompts = [p for p in splits["test"] if not p[0]][:64]
    replies = [chat.decoder.generate("",surface(user),chat.rng) for _,user,_ in unique_prompts]
    report["generation_check"] = dict(n=len(replies), distinct=len(set(replies)),
        exact_training_reply=sum(" ".join(words(r)) in train_replies for r in replies))
    (out/"results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    experiment(args.archive,args.out)
