import unittest

from demos import dictionary_ncn as lm


class DictionaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lex = lm.Dictionary(lm.DB)

    @classmethod
    def tearDownClass(cls):
        cls.lex.db.close()

    def test_weight_budget_from_stored_float32_values(self):
        dictionary_weights, = self.lex.db.execute("SELECT sum(length(weights))/4 FROM bank").fetchone()
        self.assertEqual(dictionary_weights + lm.chat_weights(lm.conversation.build()), 500000)

    def test_polysemy_pos_irregular_and_phrase(self):
        bank = self.lex.lookup("bank")
        self.assertEqual(self.lex.lookup("bank", "verb"), [s for s in bank if s[0]=="verb"])
        self.assertGreater(len(bank), 4)
        self.assertTrue(self.lex.lookup("ice cream"))
        self.assertEqual(self.lex.lookup("swam", "verb"), self.lex.lookup("swim", "verb"))
        self.assertEqual(self.lex.lookup("nonexistentwordxqz"), [])

    def test_conversational_lookup_paging_and_memory(self):
        chat = lm.DictionaryChat(self.lex)
        self.assertIn("1. (noun)", chat.reply("What is the meaning of bank?"))
        self.assertIn("5.", chat.reply("more"))
        self.assertNotIn("(noun)", chat.reply("What does bank mean as a verb?"))
        self.assertIn("(noun)", chat.reply("What is an apple?"))
        chat.reply("My name is Mira")
        self.assertIn("Mira", chat.reply("What's my name?"))
        chat.reply("Zivvle means a new sort of pen")
        self.assertIn("new sort of pen", chat.reply("Define zivvle"))
        self.assertIn("No dictionary entry", chat.reply("define qzzkpm"))


if __name__ == "__main__":
    unittest.main()
