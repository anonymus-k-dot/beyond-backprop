import unittest

import torch

from benchmarks import text_benchmark as benchmark
from demos import text_ncn as lm


class TextTests(unittest.TestCase):
    def test_causal_windows_stay_inside_splits(self):
        raw = bytes(range(180))
        for (x, y), part in zip(lm.splits(raw), (raw[:144], raw[144:162], raw[162:])):
            self.assertEqual(x[0].tolist(), list(part[:8]))
            self.assertEqual(y.tolist(), list(part[8:]))
            self.assertEqual(x[-1].tolist(), list(part[-9:-1]))

    def test_growth_probabilities_and_generation_replay(self):
        train, valid, _ = lm.splits(b"when shall we meet again?\n"*64)
        model, info = lm.fit(*train, valid, seed=2)
        p = lm.predict(model, valid[0])
        self.assertGreater(info["live"], 0)
        self.assertEqual(p.shape, (len(valid[1]), 256))
        self.assertTrue((p > 0).all())
        self.assertFalse(p.requires_grad)
        torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]))
        torch.testing.assert_close(p, torch.cat([lm.predict(model, x) for x in valid[0].split(11)]))
        self.assertEqual(lm.generate(model, "x", 12, 7), lm.generate(model, "x", 12, 7))
        self.assertEqual(lm.generate(model, "", 0, 0), "")

    def test_trigram_backs_off_and_stays_normalized_for_unseen_bytes(self):
        train, valid, _ = lm.splits(b"abaacaba"*40)
        model = benchmark.fit_trigram(*train)
        unknown = torch.full((1, 8), 255)
        probs = benchmark.trigram_probs(model, torch.cat([unknown, valid[0]]))
        torch.testing.assert_close(probs[0], model["prior"])
        torch.testing.assert_close(probs.sum(1), torch.ones_like(probs[:, 0]))
        self.assertTrue((probs > 0).all())


if __name__ == "__main__":
    unittest.main()
