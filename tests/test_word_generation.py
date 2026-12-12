import unittest

import numpy as np
import torch

from benchmarks.train_completion import speakers
from demos import learned_chat_ncn as lm
from demos import word_generation as gen
from ncn_chat import Interface


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = gen.Completion()

    def test_speaker_uses_only_previous_turn_and_shares_vocabulary(self):
        previous, text = ["how", "are", "you"], ["doing", "well"]
        pairs = [(previous, text, ["future"]), ([], [], ["ignored"])]
        self.assertEqual(speakers(pairs), [([], previous, text)])
        model = self.model.decoder
        self.assertEqual(model.tokens, lm.LearnedChat().decoder.tokens)
        self.assertEqual(sum(p.numel() for p in model.net.parameters()), 500_000)
        self.assertTrue(all(not p.requires_grad for p in model.net.parameters()))
        self.assertTrue(np.all(np.diff(model.codes) > 0))

    def test_batched_crossings_match_original_distribution(self):
        suffixes = [(1, 1, 1), (12, 40, 36), (0, 491, 2), (8191, 8191, 8191)]
        for d in (self.model.decoder, lm.LearnedChat().decoder):
            for topic in (0, 12, 23):
                p = gen.distributions(d, suffixes, topic)
                np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-7)
                for suffix, row in zip(suffixes, p):
                    np.testing.assert_allclose(row, d.next_distribution(suffix, topic), rtol=1e-7)

    def test_continuation_keeps_prefix_and_uses_only_new_token_budget(self):
        for text in ("I went to the park", "Once upon a time", "In Zürich, ", "My dog ran.", ""):
            result = gen.complete(self.model.decoder, text, max_tokens=15, sentences=3)
            self.assertTrue(result.startswith(text))
            tail = result[len(text):]
            self.assertLessEqual(len(lm.words(tail)), 15)
            self.assertEqual(sum(t in ".!?" for t in lm.words(tail)), 3)
            self.assertNotIn("<", tail)
            self.assertIn(result[-1], ".!?")

    def test_replay_and_temperature_zero_ignore_ambient_randomness(self):
        prompt = "My best friend"
        first = self.model.reply(prompt)
        self.assertEqual(self.model.reply(prompt), first)
        self.assertEqual(gen.complete(self.model.decoder, prompt, seed=1, temperature=0),
                         gen.complete(self.model.decoder, prompt, seed=2, temperature=0))
        self.assertFalse(torch.is_inference_mode_enabled())

    def test_reject_bad_generation_settings(self):
        for args in ({"temperature": float("nan")}, {"temperature": -1},
                     {"max_tokens": 4}, {"sentences": 0}, {"sentences": 3, "max_tokens": 14}):
            with self.assertRaises(ValueError):
                gen.complete(self.model.decoder, "Yesterday I", **args)

    def test_explicit_memory_is_local_and_resettable(self):
        ui = Interface("learned-chat")
        self.addCleanup(ui.close)
        ui.handle("My name is Amal.")
        ui.handle("I live in Pune.")
        self.assertEqual(ui.handle("What is my name?"), "Your name is Amal.")
        self.assertEqual(ui.sessions["learned-chat"].last_source, "session")
        ui.handle("I just got promoted at work!")
        self.assertEqual(ui.sessions["learned-chat"].last_source, "generated")
        ui.handle("/use text")
        prefix = "My first day at school"
        self.assertTrue(ui.handle(prefix).startswith(prefix))
        ui.handle("/use learned-chat")
        self.assertIn("Pune", ui.handle("Where do I live?"))
        ui.handle("/reset")
        self.assertNotIn("Amal", ui.handle("What is my name?"))

    def test_session_memory_handles_unknowns_without_generating_claims(self):
        ui = Interface("learned-chat")
        self.addCleanup(ui.close)
        self.assertIn("/use dictionary", ui.handle("What is a quasar?"))
        ui.handle("My name is Eli")
        ui.handle("Actually, my name is Ana.")
        self.assertIn("Ana", ui.handle("What's my name?"))
        ui.handle("Forget my name")
        self.assertNotIn("Ana", ui.handle("What's my name?"))
