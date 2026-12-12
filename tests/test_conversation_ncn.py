import io
import unittest

import torch

from demos import conversation_ncn as lm


class ConversationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = lm.build()

    def setUp(self):
        self.chat = lm.Chat(self.model)
        self.say = self.chat.reply

    def test_open_names_two_clauses_and_correction(self):
        self.say("Hi, my name is Anik and I live in Trinidad and Tobago.")
        self.assertEqual(self.say("What's my name?"), "Your name is Anik.")
        self.assertEqual(self.say("Where do I live?"), "You live in Trinidad and Tobago.")
        self.assertIn("Port of Spain", self.say("Actually, Port of Spain."))
        self.assertIn("Port of Spain", self.say("How do you know?"))
        self.assertEqual(self.say("Where does Anik live?"), "You live in Port of Spain.")

    def test_resolution_clarification_and_followup(self):
        self.assertEqual(self.say("Where does she live?"), "Who do you mean?")
        self.assertEqual(self.say("Mira"), "Where does Mira live?")
        self.say("Pune")
        self.say("Jo lives in Kyoto.")
        self.assertEqual(self.say("Where does he live?"), "Jo lives in Kyoto.")
        self.assertEqual(self.say("What about Mira?"), "Mira lives in Pune.")
        self.assertEqual(self.say("Does Mira live in Kyoto?"), "No. Mira lives in Pune.")
        self.assertEqual(self.say("Who lives in Pune?"), "Mira.")

    def test_relationship_query_distinguishes_origin_and_home(self):
        self.say("My friend is Nila.")
        self.say("Nila is from Goa and Nila lives in Kochi.")
        self.assertEqual(self.say("Where does my friend live?"), "Nila lives in Kochi.")
        self.assertEqual(self.say("Where is she from?"), "Nila is from Goa.")

    def test_preferences_reverse_lookup_and_forgetting(self):
        self.say("I like jazz and Mira likes jazz.")
        self.say("I like cycling.")
        self.assertEqual(self.say("Who likes jazz?"), "You and Mira.")
        self.assertEqual(self.say("Do I like cycling?"), "Yes. You like jazz and cycling.")
        self.assertIn("haven't heard", self.say("Do I like running?"))
        self.say("Forget what I like.")
        self.assertEqual(self.say("Who likes jazz?"), "Mira.")
        self.assertEqual(self.say("What do I like?"), "What do you like?")

    def test_taught_definition_unknown_topic_and_cancellation(self):
        self.say("A duskbell means a flower that opens at sunset.")
        self.assertEqual(self.say("Define duskbell"), "Duskbell means a flower that opens at sunset.")
        self.assertEqual(self.say("What is a nevra?"), "What does nevra mean?")
        self.say("never mind")
        self.say("a small lamp")
        self.assertEqual(self.say("What is a nevra?"), "What does nevra mean?")

    def test_fallback_does_not_invent_or_overwrite_facts(self):
        self.say("I live in Lima.")
        self.assertIn("rephrase", self.say("Calculate tomorrow's rainfall"))
        self.say("I don't live in Rome.")
        self.assertEqual(self.say("Where do I live?"), "You live in Lima.")
        self.assertEqual(lm.Chat(self.model).reply("Where do I live?"), "Where do you live?")

    def test_units_select_policy_and_legal_symbols(self):
        for condition, action in lm.POLICY:
            self.assertEqual(lm.choose(self.model, set(condition)), action)
        for i, edges in enumerate(self.model["edges"]):
            p = lm.distribution(self.model, i)
            self.assertAlmostEqual(float(p.sum()), 1.0)
            self.assertEqual({s for s,v in zip(self.model["symbols"], p) if v > 0}, set(edges))

    def test_exported_network_replays_seeded_session(self):
        buf = io.BytesIO()
        torch.save(self.model, buf)
        buf.seek(0)
        replay = lm.Chat(torch.load(buf, weights_only=True))
        for turn in ("hello", "Tala", "I'm excited", "Because of the trip", "What's my name?"):
            self.assertEqual(self.say(turn), replay.reply(turn))


if __name__ == "__main__":
    unittest.main()
