import unittest

import numpy as np
import torch

from benchmarks.train_reply import LOCAL, events, grow, indicators
from demos import learned_chat_ncn as lm
from demos.reply_ncn import CELLS, CUE, ReplyChat, cues
from ncn_chat import Interface


class ReplyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = ReplyChat().decoder

    def test_budget_and_order(self):
        d = self.d
        self.assertEqual(sum(p.numel() for p in d.net.parameters()), 500_000)
        self.assertFalse(any(p.requires_grad for p in d.net.parameters()))
        self.assertEqual(np.count_nonzero(d.centers >= CUE), CELLS - sum(LOCAL))
        self.assertTrue(np.all(np.diff(d.codes) > 0))
        self.assertTrue(np.all(d.heights > 0))
        self.assertEqual(d.tokens, lm.LearnedChat().decoder.tokens)

    def test_roles_order_and_turn_boundaries(self):
        self.assertNotEqual(cues([], [10, 15]), cues([], [15, 10]))
        self.assertNotEqual(cues([10], []), cues([], [10]))
        self.assertEqual(cues([], [lm.UNK]), [])
        pairs = [([], lm.words(user), lm.words("Did you?")) for user in ("Lost my job", "Won a prize")]
        keys, y, ends = events(pairs, self.d.vocab)
        for key in keys:
            np.testing.assert_array_equal(key[:ends[0]], key[ends[0]:])
        self.assertEqual(keys[0][0], lm.START)
        self.assertEqual(y[ends[0]-1], lm.END)

    def test_analytical_fit_reduces_measured_error(self):
        x = indicators([[0], [0], [1], [1], [1], [0, 1]], 2)
        y = indicators([[3], [3], [4], [4], [4], [3]], lm.V)
        i, j, lift, stats = grow(x, y, 2, rounds=2)
        self.assertEqual(set(zip(i, j)), {(0, 3), (1, 4)})
        freq = np.asarray(y.mean(axis=0)).ravel()
        error = y.toarray() - freq
        before = np.square(error).sum()
        error[:, j] -= x[:, i].toarray() * lift * (freq[j]+.0005)
        self.assertAlmostEqual(before - np.square(error).sum(), sum(s["squared_error_drop"] for s in stats))
        self.assertTrue(all(s["squared_error_drop"] > 0 for s in stats))

    def test_probabilities_match_scoring_with_history(self):
        d = self.d
        history, user = "What kind of puppy?", "A golden retriever."
        pairs = [(lm.words(history), lm.words(user), lm.words("That sounds like a big dog."))]
        keys, y, ends = events(pairs, d.vocab)
        prob = lm.tilted_event_prob(d, keys, y, ends, pairs, d.vocab)
        signal = d.lexical_boost(d.encode(history), d.encode(user))
        self.assertFalse(np.array_equal(signal, d.lexical_boost([], d.encode(user))))
        seq = [lm.START]*3 + y.tolist()
        p = d.probabilities([seq[i:i+3] for i in range(len(y))], signal)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(p[np.arange(len(y)), y], prob, rtol=1e-7)

    def test_without_steering_new_reply_tracks_changed_subject(self):
        chat = ReplyChat(steer=False)
        for subject in ("puppy", "car"):
            chat.recent.clear()
            prompt = f"I just got a new {subject}!"
            reply = chat.reply(prompt)
            self.assertFalse(reply.lower().startswith(prompt.lower()))
            self.assertIn(subject, lm.words(reply))
            self.assertTrue(reply.endswith("?"))

    def test_chat_reset_and_switch(self):
        ui = Interface("ncn-chat")
        self.addCleanup(ui.close)
        prompt = "I have a job interview tomorrow."
        result = ui.handle(prompt)
        self.assertIn("job", lm.words(result))
        self.assertIn("congratulations", lm.words(ui.handle("I got the job!")))
        ui.handle("/reset")
        self.assertFalse(ui.sessions["ncn-chat"].recent)
        self.assertEqual(ui.handle(prompt), result)
        ui.handle("/use text")
        self.assertTrue(ui.handle("I went to the park").startswith("I went to the park"))
