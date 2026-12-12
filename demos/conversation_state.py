"""Parse bounded English dialogue into typed memory operations and response features."""
import re


SELF = "@user"
SUBJECT = r"([\w'’-]+(?: [\w'’-]+){0,2})"


def upper_first(s):
    return s[:1].upper() + s[1:]


def normalize(s):
    return " ".join(s.casefold().split())


class Dialogue:
    def __init__(self):
        self.facts = {}
        self.names = {SELF: "you"}
        self.focus = None
        self.pending = None
        self.referent = None
        self.mood = None

    def person(self, value):
        key = normalize(value)
        if key in ("i", "me", "my", "mine", "myself"):
            return SELF
        if key in ("he", "she", "they", "him", "her", "them", "his", "their"):
            if self.focus and self.focus[0] != SELF and self.focus[1] != "definition":
                return self.focus[0]
            return None
        if key in ("you", "your"):
            return None
        alias = self.facts.get((SELF, "name"))
        if alias and normalize(alias) == key:
            return SELF
        return key

    def describe(self, key, value, label=None):
        person, relation = key
        name = self.names.get(person, label or person)
        own = "your" if person == SELF else name + "'s"
        if relation == "definition":
            topic, fact, question = name, f"{name} means {value}", f"What does {name} mean"
        elif relation == "name":
            topic, fact, question = own+" name", f"{own} name is {value}", f"What is {own} name"
        elif relation == "friend":
            topic, fact, question = own+" friend", f"{value} is {own} friend", f"Who is {own} friend"
        elif relation == "origin":
            topic = f"where {name} {'are' if person == SELF else 'is'} from"
            fact = f"{name} {'are' if person == SELF else 'is'} from {value}"
            question = f"Where {'are' if person == SELF else 'is'} {name} from"
        elif relation == "home":
            topic = f"where {name} {'live' if person == SELF else 'lives'}"
            fact = f"{name} {'live' if person == SELF else 'lives'} in {value}"
            question = f"Where {'do' if person == SELF else 'does'} {name} live"
        elif relation == "likes":
            topic = f"what {name} {'like' if person == SELF else 'likes'}"
            items = value.split(", ")
            listing = ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else value
            fact = f"{name} {'like' if person == SELF else 'likes'} {listing}"
            question = f"What {'do' if person == SELF else 'does'} {name} like"
        else:
            topic = f"{own} {relation}"
            fact, question = f"{topic} is {value}", f"What is {topic}"
        return dict(person=name, topic=topic, fact=upper_first(fact), clause=fact, question=question,
                    value=value)

    def frame(self, act, person, relation, value="", correction=False):
        if relation == "definition":
            person = re.sub(r"^(?:a|an) ", "", person, flags=re.I)
        entity = normalize(person) if relation == "definition" else self.person(person)
        if entity is None:
            return {"clarify"}, {"question": "Who do you mean"}, {"referent": (act, relation, value)}
        key = (entity, relation)
        old = self.facts.get(key)
        flags = {act}
        if old is not None:
            flags.add("known")
        if act == "verify" and relation == "likes":
            flags.add("open_list")
        label = self.names.get(entity, person)
        display = value
        if act == "write":
            if old and normalize(old) == normalize(value):
                flags.add("same")
            elif old and relation == "likes" and not correction:
                if any(normalize(v) == normalize(value) for v in old.split(", ")):
                    flags.add("same")
                display = old if "same" in flags else f"{old}, {value}"
            elif old:
                flags.add("replace")
            elif key == (SELF, "name"):
                flags.add("introduce")
        else:
            display = old or ""
            if old and (normalize(old) == normalize(value) or
                        (relation == "likes" and normalize(value) in map(normalize, old.split(", ")))):
                flags.add("same")
        slots = self.describe(key, display, label)
        return flags, slots, dict(key=key, value=display, label=label)

    def interpret(self, line):
        text = " ".join(line.strip().replace("’", "'").split())
        question = text.endswith("?")
        text = text.strip(" .!?")
        text = re.sub(r"^what's\b", "what is", text, flags=re.I)
        text = re.sub(r"^where's\b", "where is", text, flags=re.I)
        def match(pattern):
            return re.fullmatch(pattern, text, flags=re.I)

        correction = bool(re.match(r"^(actually|correction|no)[,:] ", text, re.I))
        text = re.sub(r"^(actually|correction|no)[,:] ", "", text, flags=re.I)
        text = re.sub(r"^(?:remember that |please remember that )", "", text, flags=re.I)
        key = normalize(text)
        if key in ("hello", "hi", "hey", "good morning", "good evening"):
            name = self.facts.get((SELF, "name"))
            return ({"hello", "named"} if name else {"hello"}), {"name": name or ""}, {}
        social = {"bye": "bye", "goodbye": "bye", "thanks": "thanks", "thank you": "thanks",
                  "help": "help", "what can you do": "help", "who are you": "identity",
                  "what is your name": "identity", "how are you": "wellbeing",
                  "never mind": "cancel", "cancel": "cancel"}
        if key in social:
            return {social[key]}, {}, {}
        if key in ("what is ncn", "what does ncn mean", "how do you work"):
            return {"explain_model"}, {}, {}
        if key in ("how do you know", "why did you say that", "what were we talking about"):
            if self.focus in self.facts:
                slots = self.describe(self.focus, self.facts[self.focus])
                return ({"topic"} if key.startswith("what") else {"explain_memory"}), slots, {}
            return {"clarify"}, {"question": "Which fact do you mean"}, {}
        if self.mood and (m := match(r"because (.+)")):
            return {"cause"}, {"mood": self.mood, "value": m[1]}, {}
        # A greeting can introduce a substantive turn, e.g. "Hi, my name is Nila".
        text = re.sub(r"^(?:hello|hi|hey)[,!]\s*", "", text, flags=re.I)
        if self.referent and re.fullmatch(r"[\w'-]+(?: [\w'-]+){0,2}", text) and not question:
            if not re.search(r"\b(?:is|likes?|lives?|means|am|from|feel)\b", text, re.I):
                act, relation, value = self.referent
                return self.frame(act, text, relation, value)
        if m := match(r"(?:who lives in|who likes) (.+)"):
            relation = "home" if text.lower().startswith("who lives") else "likes"
            names = []
            for (owner, rel), val in self.facts.items():
                vals = val.split(", ") if rel == "likes" else [val]
                if rel == relation and any(normalize(v) == normalize(m[1]) for v in vals):
                    names.append(self.names[owner])
            return ({"reverse", "known"} if names else {"reverse"}), {"people": upper_first(" and ".join(names))}, {}
        if m := match(r"(?:what do you (?:know|remember) about|tell me about) " + SUBJECT):
            entity = self.person(m[1])
            if entity is None:
                return {"clarify"}, {"question": "Who do you mean"}, {}
            rows = [self.describe(k, v)["fact"] for k, v in self.facts.items() if k[0] == entity]
            return ({"summary", "known"} if rows else {"summary"}), {
                "summary": ". ".join(rows), "person": self.names.get(entity, m[1])}, {}
        if m := match(r"(?:and |what about |how about )" + SUBJECT):
            if self.focus:
                return self.frame("read", m[1], self.focus[1])
            return {"clarify"}, {"question": "What would you like to know about " + m[1]}, {}
        if m := match(r"(where does|what does) (my|[\w -]+'s) friend (live|like)"):
            owner = re.sub(r"'s$", "", m[2], flags=re.I)
            friend = self.facts.get((self.person(owner), "friend"))
            if friend:
                return self.frame("read", friend, "home" if m[3].lower() == "live" else "likes")
            return self.frame("read", owner, "friend")
        if m := match(r"where (?:do|does) " + SUBJECT + r" live"):
            return self.frame("read", m[1], "home")
        if m := match(r"where (?:am|is|are) " + SUBJECT + r" from"):
            return self.frame("read", m[1], "origin")
        if m := match(r"what (?:do|does) " + SUBJECT + r" like"):
            return self.frame("read", m[1], "likes")
        if m := match(r"(?:do|does) " + SUBJECT + r" (live in|like) (.+)"):
            return self.frame("verify", m[1], "home" if m[2].lower()=="live in" else "likes", m[3])
        if m := match(r"(what is|who is|do you remember|forget) (my|his|her|their|[\w -]+'s) (name|friend|favou?rite [\w -]+)"):
            owner = re.sub(r"'s$", "", m[2], flags=re.I)
            rel = normalize(m[3]).replace("favourite", "favorite")
            return self.frame("forget" if m[1].lower()=="forget" else "read", owner, rel)
        if m := match(r"forget (?:where " + SUBJECT + r" lives?|what " + SUBJECT + r" likes?)"):
            return self.frame("forget", m[1] or m[2], "home" if m[1] else "likes")
        if m := match(r"(?:what does (.+?) mean|define (.+)|what is (.+))"):
            return self.frame("read", next(g for g in m.groups() if g), "definition")
        if not question:
            if re.search(r"\b(?:don't|doesn't|do not|does not|never)\b", text, re.I):
                return set(), {}, {}
            if m := match(r"(my|[\w -]+'s) friend is (.+)"):
                return self.frame("write", re.sub(r"'s$", "", m[1], flags=re.I), "friend", m[2])
            if m := match(SUBJECT + r" (?:am|is|are) from (.+)"):
                return self.frame("write", m[1], "origin", m[2])
            if m := match(r"(?:my name is|call me) (.+)"):
                return self.frame("write", "me", "name", m[1])
            if m := match(r"(my|[\w -]+'s) (favou?rite [\w -]+?) is (.+)"):
                return self.frame("write", re.sub(r"'s$", "", m[1], flags=re.I),
                                  normalize(m[2]).replace("favourite", "favorite"), m[3])
            if m := match(SUBJECT + r" (lives? in|likes?|loves?) (.+)"):
                return self.frame("write", m[1], "home" if m[2].lower().startswith("live") else "likes",
                                  m[3], correction)
            if m := match(r"(.+?) means (.+)"):
                return self.frame("write", m[1], "definition", m[2])
            if m := match(r"(?:i feel|i'm feeling|i am feeling) (.+)"):
                return {"feeling"}, {"value": m[1]}, {"mood": m[1]}
            if re.match(r"^(?:i'm|i am) ", text, re.I):
                tail = text.split(" ", 2)[-1] if text.lower().startswith("i am ") else text[4:]
                if normalize(tail) in ("sad", "happy", "tired", "excited", "worried"):
                    return {"feeling"}, {"value": tail}, {"mood": tail}
                if re.fullmatch(r"[A-Z][\w'-]*(?: [A-Z][\w'-]*)?", tail):
                    return self.frame("write", "me", "name", tail)
            ref = self.focus if correction else self.pending
            if ref and re.fullmatch(r"[\w' -]{1,100}", text) and len(text.split()) <= 7:
                if not re.match(r"^(?:what|how|why|who|can|do|where|tell|forget|is|i|you)\b", text, re.I):
                    owner = self.names.get(ref[0], ref[0])
                    return self.frame("write", "me" if ref[0] == SELF else owner, ref[1], text, correction)
        return set(), {}, {}

    def commit(self, action, effect):
        key = effect.get("key")
        self.mood = effect.get("mood")
        self.referent = effect.get("referent")
        self.pending = None
        if key is not None:
            self.focus = key
        if action in ("meet", "saved", "changed", "unchanged"):
            self.facts[key] = effect["value"]
            self.names[key[0]] = effect["label"]
        elif action == "forgot":
            del self.facts[key]
        elif action in ("ask_value", "unknown_verify"):
            self.pending = key
            self.names.setdefault(key[0], effect["label"])
        elif action == "hello":
            self.pending = (SELF, "name")
