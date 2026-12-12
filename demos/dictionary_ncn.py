"""Compile a 500,000-weight conversational dictionary NCN, or query it offline."""
import argparse
import hashlib
import os
import re
import sqlite3
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import torch

from demos import conversation_ncn as conversation
import ncn


ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "results/dictionary_ncn/dictionary.sqlite"
ARCHIVE = ROOT / "data/wordnet.zip"
DIGEST = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
BUDGET, BLOCK, PAGE = 500_000, 32, 4
PARTS = {"noun": "noun", "verb": "verb", "adjective": "adj", "adverb": "adv"}


def chat_weights(model):
    return sum(model[k].numel() for k in ("conditions", "mass")) + sum(
        t.numel() for bank in ("policy", "decoder") for t in model[bank].values())


def normalize(word):
    return "_".join(word.strip().casefold().split())


def read_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the NLTK distribution of WordNet 3.0 (see README)")
    glosses, entries, exceptions = [], defaultdict(list), defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        for pos, suffix in PARTS.items():
            def lines(name):
                return archive.read(f"wordnet/{name}").decode("ascii").splitlines()
            ids = {}
            for line in lines("data." + suffix):
                if not line or line.startswith(" "):
                    continue
                head, gloss = line.split("|", 1)
                ids[head.split(maxsplit=1)[0]] = len(glosses) + 1
                glosses.append((len(glosses)+1, pos, gloss.strip()))
            for line in lines("index." + suffix):
                if not line or line.startswith(" "):
                    continue
                fields = line.split()
                entries[fields[0]].extend(ids[offset] for offset in fields[-int(fields[2]):])
            for line in lines(suffix + ".exc"):
                form, *lemmas = line.split()
                exceptions[form].extend((pos, lemma) for lemma in lemmas)
        license_text = archive.read("wordnet/LICENSE").decode("ascii")
    return entries, glosses, exceptions, license_text


def compile_model(path, output):
    chat_count = chat_weights(conversation.build())
    slots, odd = divmod(BUDGET-chat_count, 2)
    if odd:
        raise ValueError("Incompatible chat weight budget")
    entries, glosses, exceptions, license_text = read_source(path)
    canonical = dict(entries)
    def part(i):
        return glosses[i-1][1]
    for form, roots in sorted(exceptions.items()):
        if form not in entries:
            senses = dict.fromkeys(i for pos, root in roots for i in canonical.get(root, ()) if part(i)==pos)
            if senses:
                entries[form] = list(senses)
    remaining = slots - sum(map(len, entries.values()))
    if remaining < 0:
        raise ValueError("Dictionary exceeds budget")
    # Use remaining associations for direct POS-qualified queries, prioritizing
    # long mixed-POS lists that would otherwise need the most filtering.
    for word, senses in sorted(canonical.items(), key=lambda item: (-len(item[1]), item[0])):
        if not remaining:
            break
        if len({part(i) for i in senses}) < 2:
            continue
        for pos in PARTS:
            group = [i for i in senses if part(i)==pos]
            if 0 < len(group) <= remaining:
                entries[pos+":"+word] = group
                remaining -= len(group)
    if remaining:
        raise ValueError("Insufficient complete dictionary routes for requested budget")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        db = sqlite3.connect(temporary)
        try:
            db.executescript("""
                CREATE TABLE lex(word TEXT PRIMARY KEY, code INTEGER) WITHOUT ROWID;
                CREATE TABLE gloss(id INTEGER PRIMARY KEY, pos TEXT, meaning TEXT);
                CREATE TABLE bank(id INTEGER PRIMARY KEY, weights BLOB);
                CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
            """)
            db.executemany("INSERT INTO gloss VALUES (?,?,?)", glosses)
            words = sorted(entries)
            db.executemany("INSERT INTO lex VALUES (?,?)", ((w,i) for i,w in enumerate(words)))
            for start in range(0, len(words), BLOCK):
                pairs = [(j, sense) for j,w in enumerate(words[start:start+BLOCK]) for sense in entries[w]]
                weights = torch.tensor(pairs, dtype=torch.float32)
                target = weights[:,1]
                # Opposite inverse branches have identical crossing responses.
                branch = torch.where(target.long()%2==0, 1., -1.)
                weights[:,1] = ncn.preimage(torch.zeros_like(target), branch, target)
                db.execute("INSERT INTO bank VALUES (?,?)", (start//BLOCK, weights.numpy().tobytes()))
            db.executemany("INSERT INTO meta VALUES (?,?)", [
                ("license", license_text), ("source_sha256", DIGEST), ("chat_weights", str(chat_count)),
                ("gate_scale", str(len(glosses)+1)), ("format", "1")])
            db.commit()
        finally:
            db.close()
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


class Dictionary:
    def __init__(self, path):
        self.db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
        self.meta = dict(self.db.execute("SELECT key,value FROM meta"))
        self.scale = int(self.meta["gate_scale"])
        if self.meta["format"] != "1" or int(self.meta["chat_weights"]) != chat_weights(conversation.build()):
            raise ValueError("Incompatible dictionary or chat model. Rebuild the dictionary.")

    def sense_ids(self, key):
        row = self.db.execute("SELECT code FROM lex WHERE word=?", (key,)).fetchone()
        if row is None:
            return []
        bucket, address = divmod(row[0], BLOCK)
        blob, = self.db.execute("SELECT weights FROM bank WHERE id=?", (bucket,)).fetchone()
        w = torch.frombuffer(bytearray(blob), dtype=torch.float32).reshape(-1,2)
        response = ncn.crossing((address-w[:,0])*self.scale, w[:,1])
        return response[response > 0].int().tolist()

    def lookup(self, word, pos=None):
        key = normalize(word)
        ids = self.sense_ids(pos+":"+key) if pos else []
        ids = ids or self.sense_ids(key)
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        rows = {i:(p,g) for i,p,g in self.db.execute(f"SELECT * FROM gloss WHERE id IN ({marks})", ids)}
        return [rows[i] for i in ids if not pos or rows[i][0]==pos]


class DictionaryChat:
    def __init__(self, lex):
        self.lex = lex
        self.chat = conversation.Chat()
        self.senses, self.offset = [], 0

    def page(self):
        if self.offset >= len(self.senses):
            return "No more senses in this lookup."
        end = min(len(self.senses), self.offset+PAGE)
        lines = [f"{i+1}. ({p}) {g}" for i,(p,g) in enumerate(self.senses[self.offset:end], self.offset)]
        self.offset = end
        if end < len(self.senses):
            lines.append(f"Type 'more' for the next senses ({end}/{len(self.senses)} shown).")
        return "\n".join(lines)

    def define(self, word, pos=None):
        self.senses, self.offset = self.lex.lookup(word, pos), 0
        return self.page() if self.senses else f"No dictionary entry for {word!r}" + (f" as a {pos}." if pos else ".")

    def reply(self, prompt):
        q = prompt.strip().rstrip("?.!").strip()
        if q.lower() == "more":
            return self.page()
        q = re.sub(r"^what does (.+?) mean (as (?:a|an) (?:noun|verb|adjective|adverb))$",
                   r"define \1 \2", q, flags=re.I)
        m = re.fullmatch(r"(?:define|meaning of|what is the meaning of|what's the meaning of) (.+)|what does (.+?) mean|what(?: is|'s) (.+)", q, re.I)
        if m:
            term = next(x for x in m.groups() if x)
            if not re.match(r"(my|your|his|her|their)\b|.+?'s ", term, re.I):
                term = re.sub(r"^the word ", "", term, flags=re.I)
                parsed = re.fullmatch(r"(.+?) as (?:a|an) (noun|verb|adjective|adverb)", term, re.I)
                word = (parsed[1] if parsed else term).strip("'\u201c\u201d\" ")
                pos = parsed[2].lower() if parsed else None
                if not pos and (normalize(word).replace("_"," "), "definition") in self.chat.state.facts:
                    return self.chat.reply("define "+word)
                if word.lower()=="ncn" and not pos:
                    return self.chat.reply("what is ncn")
                if re.match(r"^(?:a|an) ", word, re.I) and not self.lex.sense_ids(normalize(word)):
                    word = re.sub(r"^(?:a|an) ", "", word, flags=re.I)
                return self.define(word, pos)
        if re.fullmatch(r"[\w-]+", q) and not (self.chat.state.pending or self.chat.state.referent) and q.lower() not in (
                "hi","hey","hello","thanks","bye","goodbye","help","cancel"):
            return self.define(q)
        return self.chat.reply(prompt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    sub = parser.add_subparsers(dest="cmd", required=True)
    make = sub.add_parser("build")
    make.add_argument("--source", type=Path, default=ARCHIVE)
    query = sub.add_parser("define")
    query.add_argument("word")
    query.add_argument("--pos", choices=PARTS)
    sub.add_parser("chat")
    args = parser.parse_args()
    if args.cmd == "build":
        compile_model(args.source, args.db)
    else:
        lex = Dictionary(args.db)
        try:
            chat = DictionaryChat(lex)
            if args.cmd == "define":
                print(chat.define(args.word, args.pos))
            else:
                print("Ask for a word, type 'more' for more senses, /reset to clear memory, or /quit.")
                while True:
                    try:
                        line = input("You> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if line.casefold()=="/quit":
                        break
                    if line.casefold()=="/reset":
                        chat = DictionaryChat(lex)
                        print("Memory cleared.")
                    elif line:
                        print(chat.reply(line))
        finally:
            lex.db.close()
