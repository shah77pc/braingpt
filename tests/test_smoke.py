"""Deterministic, synthetic smoke coverage; not a learning benchmark."""
import unittest
import numpy as np
from brain import CharVocab
from synthetic_demo import make_model

class BrainGPTSmokeTests(unittest.TestCase):
    def test_character_round_trip(self):
        vocab = CharVocab("abc ")
        self.assertEqual(vocab.decode(vocab.encode("abc a")), "abc a")

    def test_finite_training_and_replay(self):
        model, vocab = make_model()
        history = model.train("abc " * 8, vocab, epochs=2, sleep_per_epoch=2)
        self.assertEqual(len(history), 2)
        self.assertTrue(np.isfinite(history).all())
        self.assertGreater(len(model.replay_buffer), 0)
        self.assertTrue(all(np.isfinite(s.w).all() for s in model.all_synapses))

    def test_synthetic_generation(self):
        model, vocab = make_model()
        model.train("abc " * 8, vocab, epochs=1)
        sample = model.generate("a", vocab, length=12, rng=np.random.default_rng(9))
        self.assertTrue(sample)
        self.assertTrue(set(sample) <= set(vocab.chars))

if __name__ == "__main__":
    unittest.main()
