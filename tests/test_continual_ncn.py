import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from demos.continual_ncn import ContinualChat, learn_stream
from ncn.continual import END, GrowthPolicy, WINDOW, mix_targets, propose
from ncn_chat import Interface


class ContinualTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"learned.sqlite"

    def open(self):
        chat = ContinualChat(self.path)
        self.addCleanup(chat.close)
        return chat

    def test_residual_birth_and_radius(self):
        p = np.array([.01, .99, .5, .2])
        tokens = ["red", "red", "red"]
        layer = propose({}, .08, .24, tokens, p)
        self.assertEqual(layer.radius, .08)
        self.assertEqual(len(layer.units), 3)
        self.assertEqual(layer.activate(.08), {})
        self.assertEqual(layer.activate(.081, .7), {})
        new = mix_targets(p, tokens, [(layer.order, layer.activate(0.))])
        np.testing.assert_allclose(new, [.97, .99, .97, .97])
        self.assertTrue(any(word == END for word, _ in layer.units.values()))

    def test_persistent_growth_new_words_no_retrain(self):
        chat = self.open()
        model = chat.decoder.net
        before = {k: v.clone() for k,v in model.state_dict().items()}
        prompt, target = "Where is the zolpax?", "Zolpax is in room 817293."
        self.assertNotIn("zolpax", chat.decoder.vocab)
        with patch("torch.autograd.backward", side_effect=AssertionError("backprop")), \
             patch("torch.autograd.grad", side_effect=AssertionError("gradients")), \
             patch("benchmarks.train_reply.fit", side_effect=AssertionError("refit")):
            update = chat.learn(prompt, target)
            self.assertGreater(update["added"], 0)
            self.assertLess(update["after_bits"], update["before_bits"])
            self.assertEqual(chat.learn(prompt, target)["added"], 0)
            self.assertEqual(chat.reply(prompt), target)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]))
        restored = self.open()
        self.assertEqual(restored.status(), chat.status())
        self.assertEqual(restored.reply(prompt), target)
        self.assertEqual(restored.last_source, "continual")

    def test_protection_and_conflict_are_atomic(self):
        chat = self.open()
        anchor = "I just lost my job today."
        expected = chat.reply(anchor)
        chat.learn(anchor)
        a, b = "I just lost my job.", "That sounds difficult."
        chat.learn(a,b)
        old = chat.score(a,b)
        chat.learn("I just lost my job!", "Can I help?")
        self.assertEqual(old, chat.score(a,b))
        self.assertEqual(chat.reply(a), b)
        self.assertEqual(self.open().reply(anchor), expected)
        size = chat.status()
        for prompt in (a, anchor):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                chat.learn(prompt, "Oops.")
        self.assertEqual(chat.status(), size)

    def test_two_open_sessions_see_committed_births(self):
        a, b = self.open(), self.open()
        a.learn("Where is luna?", "In the garden.")
        b.learn("Where is luna now?", "At the beach.")
        self.assertEqual(a.reply("Where is luna now?"), "At the beach.")
        self.assertEqual(b.reply("Where is luna?"), "In the garden.")
        self.assertEqual(a.status()["observations"], 2)
        with self.assertRaisesRegex(ValueError, "policy"):
            ContinualChat(self.path, adaptive=False)

    def test_recursive_challenge_promotion_and_rejection(self):
        policy = GrowthPolicy()
        for _ in range(WINDOW):
            decision = policy.observe([4., 5., 3.])
        self.assertEqual(decision["selected"], .384)
        self.assertAlmostEqual(policy.challengers()[2], .6144)
        for _ in range(WINDOW):
            decision = policy.observe([1., 1.5, 2.])
        self.assertEqual(decision["selected"], .384)
        self.assertEqual(policy.promotions, 1)
        self.assertEqual(policy.rounds, 2)

    def test_ambiguous_conflicting_centers_abstain_until_taught(self):
        chat = self.open()
        a = propose({"a": 1.}, 1., .5, ["green"], np.zeros(2))
        b = propose({"b": 1.}, 1., .5, ["red"], np.zeros(2))
        unknown = [(.1, "green", a), (.1, "red", b)]
        self.assertEqual(chat.active(unknown), [])
        self.assertEqual(chat.active(unknown[::-1]), [])
        c = propose({"c": 1.}, .1, .5, ["blue"], np.zeros(2))
        self.assertEqual(chat.active([*unknown, (0., "blue", c)]), [(c.order, c.activate(0.))])

    def test_failed_policy_update_leaves_no_partial_state(self):
        chat = self.open()
        before = chat.status()
        with patch.object(GrowthPolicy, "observe", side_effect=ArithmeticError("failed")):
            with self.assertRaises(ArithmeticError):
                chat.learn("What is tomorrow?", "Another day.")
        self.assertEqual(chat.status(), before)
        self.assertEqual(self.open().status(), before)

    def test_learning_rule_changes_future_units_only(self):
        chat = self.open()
        initial = None
        for i in range(18):
            x = f"How is the weather in sector {i}?"
            y = f"It is cloudy in sector {i}."
            chat.learn(x, y)
            if initial is None:
                initial = chat.score(x, y)
            chat.learn(x+" Today", y)
        later = self.open()
        self.assertGreater(later.policy.promotions, 0)
        self.assertEqual(later.policy.radius, chat.policy.radius)
        self.assertEqual(initial, later.score("How is the weather in sector 0?", "It is cloudy in sector 0."))
        self.assertEqual(later.learn("Unrelated astronomy.", "See the stars.")["radius"], chat.policy.radius)

    def test_json_stream_commits_one_line_at_a_time(self):
        chat = self.open()
        data = json.dumps({"prompt":"Hello", "reply":"Hi there!"})
        with self.assertRaisesRegex(ValueError, "Line 3"):
            list(learn_stream(chat, [data, data, "{}", data]))
        self.assertEqual(self.open().status()["observations"], 1)
        for x,y in [("hello",""), ("", "hi"), ("ok", "word "*65), ("hello", 3)]:
            with self.assertRaises(ValueError):
                chat.learn(x,y)

    def test_cli_teaching_is_explicit_and_survives_reset(self):
        with patch("demos.continual_ncn.DEFAULT_STATE", self.path):
            ui = Interface("rsi-chat")
            self.addCleanup(ui.close)
            self.assertIn("before correcting", ui.handle("/correct hi"))
            ui.handle("I missed the flight.")
            self.assertEqual(json.loads(ui.handle("/stats"))["observations"], 0)
            self.assertIn("Added", ui.handle("/correct Are you able to rebook?"))
            ui.handle("/reset")
            self.assertEqual(ui.handle("I missed the flight."), "Are you able to rebook?")
            ui.handle("/teach Which trail? => The blue trail.")
            self.assertIn("Conflicting", ui.handle("/teach Which trail? => The red trail."))
            self.assertEqual(ui.handle("Which trail?"), "The blue trail.")
