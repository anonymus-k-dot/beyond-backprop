import unittest

import numpy as np
import torch

from demos import learned_chat_ncn as lm
from ncn_chat import Interface


class LearnedChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = lm.LearnedChat().decoder

    def test_exact_parameter_budget_and_valid_sparse_connectivity(self):
        net = self.decoder.net
        self.assertEqual(sum(p.numel() for p in net.parameters()), 500000)
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        self.assertTrue(np.all(np.diff(self.decoder.codes)>0))
        self.assertTrue((net.displacement > 0).all())
        self.assertTrue(((net.dest>=0) & (net.dest<lm.V)).all())

    def test_teacher_forcing_agrees_with_chat_probabilities(self):
        d = self.decoder
        for suffix, topic in [([1,1,1],0), ([12,32,500],4), ([8191,45,2],18)]:
            p = d.next_distribution(suffix,topic)
            self.assertAlmostEqual(p.sum(),1.)
            self.assertTrue((p>0).all())
            keys = d.net.context_keys(torch.tensor([suffix]),torch.tensor([topic]))
            y = np.arange(lm.V)
            np.testing.assert_allclose(d.event_prob([k.repeat(lm.V) for k in keys],y),p,rtol=1e-7)

    def test_conversation_reset_replays_and_generation_changes_with_prompt(self):
        ui = Interface("learned-chat")
        self.addCleanup(ui.close)
        result = ui.handle("I just adopted a puppy!")
        self.assertTrue(result.strip())
        ui.handle("/reset")
        self.assertEqual(ui.handle("I just adopted a puppy!"),result)
        ui.handle("/reset")
        other = ui.handle("I was terrified by the car accident.")
        self.assertNotEqual(other,result)

    def test_prompt_weighted_evaluation_matches_full_distribution(self):
        d = self.decoder
        pairs = [([],lm.words("I adopted a dog today."),lm.words("What kind of dog?"))]
        keys, y, ends = lm.encode_examples(d.net,pairs,d.vocab,"cpu")
        actual = lm.tilted_event_prob(d,keys,y,ends,pairs,d.vocab)
        prompt = [d.vocab.get(w,lm.UNK) for w in pairs[0][1]]
        topic, = d.net.topics([([],prompt)],"cpu")
        tilt = np.exp(d.lexical_boost([],prompt))
        self.assertGreater(tilt.max(),1.)
        suffix = [lm.START]*3
        for token,value in zip(y,actual):
            p = d.next_distribution(suffix,topic)*tilt
            self.assertAlmostEqual(value,p[token]/p.sum(),places=8)
            suffix = suffix[1:]+[int(token)]

    def test_attention_uses_previous_reply_in_absence_of_new_words(self):
        d = self.decoder
        seqs = [[d.vocab.get(t,0) for t in lm.words(s)] for s in
                ["dog puppy pet", "car driving accident", "birthday gift", "job interview"]]
        topics = d.net.topics([(s,[]) for s in seqs],"cpu")
        self.assertGreater(len(set(topics)),1)


if __name__ == "__main__":
    unittest.main()
