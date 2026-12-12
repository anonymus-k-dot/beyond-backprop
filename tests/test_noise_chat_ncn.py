import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from demos.noise_chat_ncn import FIRST, LANE, NoiseChat, NoiseOnlyChat, agreement_rules, save_english, write_english
from ncn_chat import Interface


class NoiseChatTests(unittest.TestCase):
    def test_written_agreement_generalizes_across_complements_and_seeds(self):
        subjects = {"I": "am", "You": "are", "He": "is", "She": "is",
                    "It": "is", "We": "are", "They": "are"}
        complements = ("ready", "beside the violet telescope", "under the Zorbin arch",
                       "at gate 17", "near Łódź", "still here")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "grammar.pt"
            for seed in (0, 1):
                save_english(path, rules=agreement_rules(), slots=("complement",), seed=seed)
                chat = NoiseChat(path)
                for subject, verb in subjects.items():
                    for complement in complements:
                        prompt = f"{subject} {complement}"
                        self.assertEqual(chat.reply(prompt), f"{subject} {verb} {complement}.")
                self.assertEqual(chat.reply("Alex ready"), "Give a pronoun followed by a complement.")

    def test_compiler_rejects_unbound_copy(self):
        rules = [(0, [""], "Hello, {name}.", "", "", False)]
        with self.assertRaisesRegex(ValueError, "Guard a slot"):
            write_english(rules=rules)

    def test_packaged_english_weights_match_compiler(self):
        chat = NoiseChat()
        net, cues, cells = write_english()
        self.assertEqual(cells, chat.cells)
        self.assertEqual(len(cues), len(chat.cues))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 500_000)
        for expected, actual in zip(net.parameters(), chat.net.parameters()):
            self.assertTrue(torch.equal(expected, actual))
            self.assertFalse(actual.requires_grad)

    def test_character_emissions_come_from_weights(self):
        chat = NoiseChat()
        self.assertTrue(chat.reply("Hello!").startswith("Hello"))
        with torch.no_grad():
            chat.net.emit[:, FIRST:FIRST+LANE].zero_()
        with self.assertRaisesRegex(RuntimeError, "No character emission"):
            chat.reply("Hello!")

    def test_composed_recall_for_every_combination(self):
        facts = [("My name is Zoë.", "You go by Zoë."),
                 ("I enjoy fixing clocks.", "You like fixing clocks."),
                 ("I live in Łódź.", "You live in Łódź.")]
        for count in range(4):
            for selected in combinations(facts, count):
                chat = NoiseChat()
                for prompt, _ in reversed(selected):
                    chat.reply(prompt)
                expected = " ".join(answer for _, answer in selected)
                self.assertEqual(chat.reply("What do you remember about me?"),
                                 expected or "I haven't learned anything about you yet.")

    def test_shared_chat_context_correction_and_reset(self):
        ui = Interface("noise-chat")
        self.addCleanup(ui.close)
        ui.handle("Call me Mira.")
        ui.handle("Call me Noor.")
        self.assertEqual(ui.handle("Hey!"), "Hello, Noor! What's on your mind?")
        self.assertEqual(ui.handle("What should I cook?"), "What ingredients do you have on hand?")
        self.assertEqual(ui.handle("Rice and eggs."), "You could make egg fried rice.")
        ui.handle("Any dinner ideas?")
        self.assertEqual(ui.handle("I don't have eggs."), "What else do you have?")
        self.assertEqual(ui.handle("I do not have pasta."), "What else do you have?")
        self.assertEqual(ui.handle("Pasta."), "You could make a pasta salad.")
        ui.handle("/reset")
        self.assertEqual(ui.handle("What's my name?"), "What should I call you?")
        self.assertEqual(ui.handle("Rice and eggs."), "Could you tell me a little more about that?")

    def test_constructor_is_seeded_and_independent_of_global_rng(self):
        model = NoiseOnlyChat(4)
        same = NoiseOnlyChat(4)
        other = NoiseOnlyChat(5)
        self.assertEqual(sum(p.numel() for p in model.net.parameters()), 500_000)
        for left, right in zip(model.net.parameters(), same.net.parameters()):
            self.assertFalse(left.requires_grad)
            self.assertTrue(torch.equal(left, right))
        self.assertFalse(torch.equal(model.net.q, other.net.q))

    def test_paired_scorer_only_conditions_on_earlier_characters(self):
        model = NoiseOnlyChat()
        prefix = model.encode("hello") + [model.boundary]
        terms = []
        for y in model.encode("hi"):
            terms.append(model.logits(prefix)[-1].double().log_softmax(0)[y].item())
            prefix.append(y)
        self.assertAlmostEqual(model.reply_log_likelihood("hello", "hi"), sum(terms)/2, places=5)
