"""Small, offline demonstration of the original BrainGPT core."""
import numpy as np
from brain import BrainTextGenerator, CharVocab

def make_model():
    vocab = CharVocab("abc ")
    model = BrainTextGenerator(
        vocab_size=len(vocab), n_ventral=16, n_memory=8, n_dorsal=16,
        k_ventral=4, k_memory=2, k_dorsal=4, seed=7, replay_capacity=32,
    )
    return model, vocab

def main():
    model, vocab = make_model()
    history = model.train("abc " * 16, vocab, epochs=2, sleep_per_epoch=4)
    print("Measured mean reward:", history)
    print("Sample:", repr(model.generate("a", vocab, length=12,
                                       rng=np.random.default_rng(11))))

if __name__ == "__main__":
    main()
