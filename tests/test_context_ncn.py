import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.evaluate_context import assignment, raw_pairs
from benchmarks.train_context import bits, encode
from benchmarks.train_reply import events
from demos.context_ncn import ContextChat, MEMORY, RESPONSE, SITUATION, load
from demos.learned_chat_ncn import START, words
from ncn_chat import Interface


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()

    def test_fixed_budget_and_valid_banks(self):
        d = self.d
        self.assertEqual(sum(p.numel() for p in d.net.parameters()), 500_000)
        self.assertTrue(all(not p.requires_grad for p in d.net.parameters()))
        self.assertTrue((np.diff(d.codes)>0).all())
        first, last = d.centers.searchsorted([SITUATION, RESPONSE])
        self.assertEqual(last-first, 16_000)
        self.assertEqual(len(d.codes)-last, 8_000)
        self.assertTrue((d.dest[first:last] < len(d.labels)).all())
        self.assertEqual(len(d.labels), 32)
        np.testing.assert_allclose(d.readout.mean(axis=0), 0., atol=1e-14)

    def test_no_target_or_label_enters_inference(self):
        row = (["when"], ["yesterday"], ["yes"], [["i", "won"]], "proud")
        alternate = (row[0], row[1], ["no"], row[3], "sad")
        self.assertEqual(encode(self.d, row), encode(self.d, alternate))
        self.assertEqual(encode(self.d, row)[2], [self.d.encode("I won")])

    def test_no_history_can_be_recovered_and_old_messages_expire(self):
        d = self.d
        user = d.encode("It happened yesterday.")
        past = [d.encode(w) for w in ("graduated", "car", "vacation", "lost")]
        def signal(previous, **options):
            result, p = d.condition([], user, previous, **options)
            self.assertAlmostEqual(p.sum(), 1.)
            return result
        np.testing.assert_allclose(signal(past), signal(past[-MEMORY:]))
        np.testing.assert_allclose(signal(past, memory=0.), signal([]))
        np.testing.assert_allclose(signal([], tone=0.), d.lexical_boost([], user))
        self.assertFalse(np.allclose(signal(past), signal([])))
        self.assertFalse(np.allclose(signal(past), signal(past, tone=0.)))

    def test_conditional_probabilities_agree_with_teacher_forcing(self):
        d = self.d
        rows = raw_pairs(history=True)[:2]
        contexts = [encode(d, r) for r in rows]
        data = events([r[:3] for r in rows], d.vocab)
        expected = []
        start = 0
        for context, end in zip(contexts, data[2]):
            y = data[1][start:end]
            seq = [START]*3 + y.tolist()
            p = d.probabilities([seq[i:i+3] for i in range(len(y))], d.condition(*context)[0])
            np.testing.assert_allclose(p.sum(axis=1), 1.)
            expected.extend(-np.log2(p[np.arange(len(y)), y]))
            start = end
        np.testing.assert_allclose(bits(d, data, contexts), expected, rtol=1e-7)

    def test_earlier_message_breaks_identical_prompt_ties(self):
        rows = raw_pairs(history=True)
        self.assertEqual(assignment(self.d, rows, memory=0.)["ties"], len(rows)//2)
        self.assertGreater(assignment(self.d, rows)["accuracy"], .5)

    def test_cli_reset_isolated_and_no_authored_tone_rules(self):
        ui = Interface("context-chat")
        self.addCleanup(ui.close)
        with patch("demos.reply_ncn.steering", side_effect=AssertionError("handwritten bias")):
            first = ui.handle("I have a job interview tomorrow.")
            second = ui.handle("I got it!")
            self.assertFalse(second.endswith(first))
            chat = ui.sessions["context-chat"]
            self.assertEqual(len(chat.previous), 2)
            self.assertEqual(chat.reply(" "), "")
            self.assertEqual(ContextChat().previous, [])
            ui.handle("/reset")
            self.assertFalse(ui.sessions["context-chat"].previous)
            self.assertEqual(ui.handle("I have a job interview tomorrow."), first)
