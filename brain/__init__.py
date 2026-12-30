"""Brain-inspired spiking network for text generation.

This package implements a small, biologically-motivated neural network
that learns character-level language modelling using local plasticity
rules (no backprop) and leaky integrate-and-fire spiking neurons.

It is NOT a brain — but it captures several principles the cortex uses:
- Spiking neurons with sparse (k-winners-take-all) activations
- Two-stream organisation (ventral semantic, dorsal predictive)
- Recurrent working memory holding recent context
- Reward-modulated Hebbian / STDP-style plasticity
- **TD-neuromodulated learning** (dopamine-like reward prediction error
  broadcast by a learned value function / "critic")
- **Sleep replay** (offline consolidation of high-reward transitions,
  analog of hippocampal sharp-wave ripples)
- **Online learning during generation** (the network can keep adapting
  while producing text, like the brain does during speech)
"""

from .neurons import LIFPopulation
from .learning import RSTDP, ModulatedHebbian
from .critic import ScalarBaseline, LinearCritic
from .replay import ReplayBuffer
from .network import BrainTextGenerator
from .text import CharVocab

__all__ = [
    "LIFPopulation",
    "RSTDP",
    "ModulatedHebbian",
    "ScalarBaseline",
    "LinearCritic",
    "ReplayBuffer",
    "BrainTextGenerator",
    "CharVocab",
]
