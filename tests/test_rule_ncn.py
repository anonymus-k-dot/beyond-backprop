import io
import unittest

import torch

from demos import rule_ncn as lm


class RuleTests(unittest.TestCase):
    def test_reachable_states_match_symbolic_distribution(self):
        model = lm.build()
        ordinary, plural = lm.grammar()
        queue, seen = [(0, False)], set()
        while queue:
            state = queue.pop()
            if state in seen:
                continue
            seen.add(state)
            phase = lm.PHASES[state[0]]
            target = (plural.get(phase, ordinary[phase]) if state[1] else ordinary[phase])
            p = lm.distribution(model, state)
            expected = p.new_tensor([target[w][0] if w in target else 0 for w in model["words"]])
            torch.testing.assert_close(p, expected / expected.sum(), rtol=0, atol=0)
            for word, (_, dest, number) in target.items():
                reached = lm.advance(model, state, word)
                self.assertEqual(reached, (dest, state[1] if number is None else number))
                queue.append(reached)
        self.assertEqual({i for i, _ in seen}, set(range(len(lm.PHASES))))

    def test_agreement_uses_subject_across_distractors_and_depends_on_edit(self):
        model = lm.build()
        for subject in lm.ANIMALS + lm.ANIMALS_PL:
            for place in lm.PLACES:
                _, state = lm.parse(model, f"The {subject} near the {place}")
                plural = subject in lm.ANIMALS_PL
                probs = lm.distribution(model, state)
                want, wrong = ("walk", "walks") if plural else ("walks", "walk")
                self.assertGreater(float(probs[model["words"].index(want)]), 0)
                self.assertEqual(float(probs[model["words"].index(wrong)]), 0)
                if plural:
                    base = lm.distribution(model, state, agreement=False)
                    self.assertEqual(float(base[model["words"].index(want)]), 0)
        with self.assertRaisesRegex(ValueError, "Word 6"):
            lm.parse(model, "The foxes near the river walks")

    def test_generation_reparse_reload_and_seed_invariance(self):
        model = lm.build()
        buffer = io.BytesIO()
        torch.save(model, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=True)
        for seed in range(10):
            sentence = lm.generate(model, "the young foxes", 2, seed)
            self.assertEqual(sentence, lm.generate(loaded, "the young foxes", 2, seed))
            self.assertEqual(sentence, lm.generate(lm.build(seed+1), "the young foxes", 2, seed))
            self.assertEqual(lm.parse(model, sentence)[1], (0, False))
            self.assertEqual(sentence.count("."), 2)


if __name__ == "__main__":
    unittest.main()
