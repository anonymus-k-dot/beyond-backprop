"""Shared terminal chat for NCN models. Run from any directory by script path."""
import argparse
import sys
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


def reply_chat():
    from demos.reply_ncn import ReplyChat
    return ReplyChat()


def context_chat():
    from demos.context_ncn import ContextChat
    return ContextChat()


def event_chat():
    from demos.event_ncn import EventChat
    return EventChat()


def rsi_chat(state=None):
    from demos.continual_ncn import ContinualChat, DEFAULT_STATE
    return ContinualChat(state or DEFAULT_STATE)


def completion():
    from demos.word_generation import Completion
    return Completion()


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
    "rsi-chat": ModelSpec("Continual NCN. /teach message => reply | /correct reply | /protect message | /stats. Teaching persists across resets.", rsi_chat),
    "event-chat": ModelSpec("Experimental 500k NCN listener with learned effects and reactions.", event_chat),
    "context-chat": ModelSpec("Experimental NCN listener using up to three earlier messages. /reset clears memory.", context_chat),
    "ncn-chat": ModelSpec("500k NCN listener. Tell me about your day, or use /reset for a new conversation.", reply_chat),
    "noise-chat": ModelSpec("500k weight-scripted English chat. Say hello or tell me about yourself.", noise_chat),
    "learned-chat": ModelSpec("500k English dialogue. Tell me about your day or type /use text.", learned_chat),
    "text": ModelSpec("500k English completion. Enter a sentence beginning, e.g. I went to the park", completion),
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
        handler = getattr(self.sessions[self.active], "command", None)
        if handler:
            result = handler(line)
            if result is not None:
                return result
        return HELP


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    if not sys.stdin.isatty():
        sys.stdin.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="ncn-chat")
    parser.add_argument("--say", action="append", help="Run a turn and exit. Repeat for a conversation.")
    parser.add_argument("--show-source", action="store_true", help="Label generated replies and session operations")
    parser.add_argument("--state", help="Local SQLite file used only by rsi-chat")
    args = parser.parse_args()
    registry = MODELS.copy()
    if args.state:
        registry["rsi-chat"] = ModelSpec(MODELS["rsi-chat"].description, lambda: rsi_chat(args.state))
    ui = Interface(args.model, registry)
    try:
        if not args.say:
            print(HELP)
            print(ui.select(args.model))
        turns = iter(args.say) if args.say else None
        while True:
            try:
                message = next(turns) if turns else input(f"[{ui.active}] You> ")
            except (KeyboardInterrupt, EOFError, StopIteration):
                break
            answer = ui.handle(message)
            if answer is None:
                break
            if answer:
                source = getattr(ui.sessions[ui.active], "last_source", None)
                label = f"[{source or ui.active}] " if args.show_source and not message.strip().startswith("/") else ""
                print(label + answer)
    finally:
        ui.close()
