"""Character-level vocabulary utilities."""

from __future__ import annotations


class CharVocab:
    """A fixed-alphabet character vocabulary with integer encoding.

    We use a character-level model because:
    - The brain doesn't have a sub-word tokenizer. Its "vocabulary" is
      phonemes / syllables / motor gestures, not BPE tokens.
    - Character-level keeps the input layer small (95 outputs).
    - It's the natural unit for a spiking model: spike one neuron per char.
    """

    # ASCII printable subset — covers English text well
    DEFAULT_CHARS = "".join(chr(i) for i in range(32, 127))

    def __init__(self, chars: str | None = None):
        self.chars = chars if chars is not None else self.DEFAULT_CHARS
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """Convert text to list of int indices. Unknown chars are skipped."""
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, indices) -> str:
        """Convert list/array of indices back to text."""
        return "".join(self.idx_to_char[int(i)] for i in indices)
