import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from benchmarks.train_event import bits, contexts, solve, within_topic
from benchmarks.train_reply import events
from demos.event_ncn import EVENT, BRIDGE, EventChat, load
from demos.learned_chat_ncn import BASE, START, words
from ncn_chat import Interface


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()

    def test_budget_and_sparse_connectivity(self):
        d = self.d
        self.assertEqual(sum(p.numel() for p in d.net.parameters()), 500_000)
        self.assertFalse(any(p.requires_grad for p in d.net.parameters()))
        np.testing.assert_array_equal(np.diff(d.centers.searchsorted([EVENT, BRIDGE, 4*BASE])),
                                      [38_000, 10_000])
        self.assertEqual(d.event.nnz, 38_000)
        self.assertEqual(d.bridge.nnz, 10_000)
        self.assertTrue((np.diff(d.codes)>0).all())
        self.assertGreater(d.scale, d.heights.max())

    def test_closed_form_solve_agrees_with_centered_dense_fit(self):
        x = np.array([[1.,0.], [1.,1.], [0.,1.], [1.,0.]])
        y = np.array([[1.,1.], [0.,1.], [0.,0.], [1.,0.]])
        w, _, _ = solve(sparse.csr_matrix(x), sparse.csr_matrix(y), 2.)
        xc, yc = x-x.mean(0), y-y.mean(0)
        np.testing.assert_allclose(w, np.linalg.solve(xc.T@xc + 2*np.eye(2), xc.T@yc))

    def test_no_target_leakage_and_shared_terms_cancel(self):
        d = self.d
        row = ([], words("I lost the job"), ["anything"], [], "excited")
        self.assertEqual(contexts(d, [row]), contexts(d, [row[:2]+(["other"], [], "sad")]))
        n = 100
        data = [([], [str(i//8)], [str(i)]) for i in range(n)]
        paired = within_topic(data, {})
        self.assertTrue(np.all(paired[:96] != np.arange(96)))
        self.assertTrue(np.all(paired//8 == np.arange(n)//8))
        self.assertEqual(d.forecast("I won", relative_to="I won"), dict(effects=[], reactions=[]))

    def test_predictions_use_event_words(self):
        d = self.d
        a = d.forecast("I bought a new car", relative_to="I crashed my new car")
        b = d.forecast("I crashed my new car", relative_to="I bought a new car")
        self.assertTrue(a["effects"] and b["effects"])
        self.assertTrue(set(a["effects"]).isdisjoint(b["effects"]))
        self.assertTrue(set(a["reactions"]).isdisjoint(b["reactions"]))
        self.assertEqual(d.forecast("zzzzxq"), dict(effects=[], reactions=[]))
        msg = words("I lost the job.")
        self.assertFalse(np.allclose(d.condition([], msg), d.condition([], msg, scale=0.)))

    def test_teacher_scores_match_independent_full_distributions(self):
        rows = [(words("Oh really?"), words("It happened yesterday."),
                 words("The dog won a golden trophy."), [words("My team won.")], None),
                ([], words("I got fired."), words("I am so sorry."), [], None)]
        d = self.d
        data = events([r[:3] for r in rows], d.vocab)
        inputs = contexts(d, rows)
        for scale in (0., 1.):
            expected = []
            start = 0
            for row, end in zip(inputs, data[2]):
                y = data[1][start:end]
                seq = [START]*3 + y.tolist()
                probs = d.probabilities([seq[i:i+3] for i in range(len(y))], d.condition(*row, scale=scale))
                expected.extend(-np.log2(probs[np.arange(len(y)), y]))
                start = end
            np.testing.assert_allclose(bits(d, data, inputs, scale), expected, rtol=1e-7)

    def test_no_legacy_steering_and_reset(self):
        ui = Interface("event-chat")
        self.addCleanup(ui.close)
        with patch("demos.reply_ncn.steering", side_effect=AssertionError("authored preferences")), \
             patch("demos.reply_ncn.decode", side_effect=AssertionError("legacy generation")):
            reply = ui.handle("I got the job.")
            self.assertTrue(reply.strip())
            self.assertIsInstance(ui.sessions["event-chat"], EventChat)
            ui.handle("/reset")
            self.assertFalse(ui.sessions["event-chat"].previous)
            self.assertNotEqual(reply, ui.handle("I lost the job."))
