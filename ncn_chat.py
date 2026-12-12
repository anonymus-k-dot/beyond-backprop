"""Shared terminal chat for NCN models. Run from any directory by script path."""
import argparse
from dataclasses import dataclass
from typing import Callable, Protocol


class ChatModel(Protocol):
    def reply(self, message: str) -> str: ...


@dataclass(frozen=True)
class ModelSpec:
    description: str
    create: Callable[[], ChatModel]


def weather():
    from demos.weather_ncn import WeatherChat
    return WeatherChat()


def transformer():
    from demos.transformer_chat_ncn import TransformerChat
    return TransformerChat()


def learned_chat():
    from demos.learned_chat_ncn import LearnedChat
    return LearnedChat()


def noise_chat():
    from demos.noise_chat_ncn import NoiseChat
    return NoiseChat()


def conversation():
    from demos.conversation_ncn import Chat
    return Chat()


def dictionary():
    from demos.dictionary_ncn import DB, Dictionary, DictionaryChat

    class DictionarySession(DictionaryChat):
        def close(self):
            self.lex.db.close()

    return DictionarySession(Dictionary(DB))


MODELS = {
    "noise-chat": ModelSpec("500k weight-scripted English chat. Say hello or tell me about yourself.", noise_chat),
    "learned-chat": ModelSpec("Example-learned English replies. Type a message to begin.", learned_chat),
    "transformer": ModelSpec("500k NCN-written English chat Transformer. Say hello or pick a topic.", transformer),
    "weather": ModelSpec("One-hour temperature estimate. Type 'forecast' to begin.", weather),
    "conversation": ModelSpec("Talk about names, places and facts remembered this session.", conversation),
    "dictionary": ModelSpec("Ask for a word's meaning, or type 'more' for additional senses.", dictionary),
}
HELP = "/models lists models | /use NAME switches | /reset clears the current model session | /quit exits"


class Interface:
    def __init__(self, name="weather", registry=None):
        self.registry = MODELS if registry is None else registry
        self.sessions = {}
        self.active = name
        self.select(name)

    def select(self, name):
        if name not in self.registry:
            return f"Unknown model '{name}'. Use /models to see available models."
        if name not in self.sessions:
            self.sessions[name] = self.registry[name].create()
        self.active = name
        return f"{name}: {self.registry[name].description}"

    def discard(self, name):
        close = getattr(self.sessions.pop(name), "close", None)
        if close:
            close()

    def close(self):
        for name in list(self.sessions):
            self.discard(name)

    def handle(self, line):
        line = line.strip()
        if not line:
            return ""
        if not line.startswith("/"):
            return self.sessions[self.active].reply(line)
        command, *args = line.lower().split()
        if command == "/models":
            return "\n".join(f"{k}{' (active)' if k == self.active else ''}: {v.description}"
                             for k, v in self.registry.items())
        if command == "/use" and len(args) == 1:
            return self.select(args[0])
        if command == "/reset":
            self.discard(self.active)
            return self.select(self.active)
        if command == "/quit":
            return None
        return HELP


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="weather")
    args = parser.parse_args()
    ui = Interface(args.model)
    try:
        print(HELP)
        print(ui.select(args.model))
        while True:
            try:
                message = input(f"[{ui.active}] You> ")
            except (KeyboardInterrupt, EOFError):
                break
            answer = ui.handle(message)
            if answer is None:
                break
            if answer:
                print(answer)
    finally:
        ui.close()
