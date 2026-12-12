import unittest

import torch

from demos import transformer_chat_ncn as lm
from ncn_chat import Interface


class TransformerChatTests(unittest.TestCase):
    def test_compilation_count_and_checkpoint_replay(self):
        net, program = lm.compile_network()
        chat = lm.TransformerChat()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 500_000)
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        self.assertEqual(program, chat.program)
        for k, v in net.state_dict().items():
            torch.testing.assert_close(v, chat.net.state_dict()[k], atol=0, rtol=0)

    def test_every_compiled_path_and_logits(self):
        chat = lm.TransformerChat()
        p = chat.program
        x = torch.zeros(p["used_cells"], 1, lm.WIDTH)
        # Independent batch lanes encoded as single-token prefixes.
        x[:,0,0] = 1
        x[:,0,1] = torch.arange(len(x))
        # Exercise the production forward path separately, without a fake
        # adjacency between different utterances.
        emitted = torch.cat([chat.net(row)-row for row in x])
        sizes = set()
        for name, starts in p["starts"].items():
            for addr in starts:
                seq = []
                while addr >= 0:
                    self.assertNotIn(addr, sizes)
                    sizes.add(addr)
                    row = emitted[addr]
                    self.assertEqual(p["actions"][round(float(row[5]))], name)
                    seq.append(p["symbols"][int(row[8:].argmax())])
                    addr = round(float(row[4]))
                if name in lm.TOPICS:
                    self.assertEqual(seq, lm.TOKEN.findall(lm.TOPICS[name][1]))
                if name in lm.PRODUCTIONS and name not in ("identity", "fallback"):
                    self.assertIn(seq, [lm.TOKEN.findall(s) for s in lm.PRODUCTIONS[name]])
        self.assertEqual(len(sizes), p["used_cells"])

    def test_causal_mask_and_attention_ablation(self):
        chat = lm.TransformerChat()
        x = torch.zeros(3, lm.WIDTH)
        x[:,0] = 1
        x[0,1:3] = torch.tensor([chat.program["starts"]["music"][0], 32])
        y = chat.net(x)
        self.assertEqual(chat.program["actions"][int(y[1,5])], "music")
        self.assertEqual(chat.program["actions"][int(chat.net(x, attention=False)[1,5])], "fallback")
        x[2,1:3] = torch.tensor([123., 1000.])
        torch.testing.assert_close(chat.net(x)[:2], y[:2])

    def test_multi_turn_content_key_selects_older_quote(self):
        ui = Interface("transformer")
        self.addCleanup(ui.close)
        ui.handle("My name is Mira.")
        self.assertEqual(ui.handle("What's my name?"), "Your name is Mira.")
        ui.handle("I play piano with my sister.")
        ui.handle("I read books on Sundays.")
        self.assertIn("piano with my sister", ui.handle("What did I say about music?"))
        self.assertIn("books on Sundays", ui.handle("What did I say about reading?"))
        chat = ui.sessions["transformer"]
        original = chat.net.q.clone()
        chat.net.q[16:48] = 0
        self.assertIn("haven't heard", ui.handle("What did I say about reading?"))
        chat.net.q.copy_(original)
        self.assertIn("haven't heard", ui.handle("What did I say about coding?"))
        self.assertIn("bicycle", ui.handle("How about a joke?"))
        ui.handle("/reset")
        self.assertIn("haven't heard", ui.handle("What did I say about music?"))
