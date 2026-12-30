# BrainGPT — Spiking text prediction

I wanted to explore whether local, reward-modulated synaptic updates could learn character sequences without global backpropagation. BrainGPT is a compact NumPy experiment using discrete leaky-integrate-and-fire populations, sparse activity, recurrent memory, a reward baseline or linear value critic, and optional offline replay.

The three populations organize a simplified semantic, working-memory and predictive pathway. Character inputs are encoded with an explicit alphabet, and a readout estimates next-character probabilities. This is a toy research model, not a biological brain, competitive language model, or demonstrated generalization result.

## Run an offline synthetic demonstration

```sh
python -m pip install -r requirements.txt
python synthetic_demo.py
python -m unittest discover -s tests -v
```

The demo and tests use an artificial repeating character sequence generated in memory. They require no corpus, network service, credentials, saved model or GPU. The demo reports measured training reward and a short sample, not accuracy or a benchmark.

## Core modules

| Module | Purpose |
| --- | --- |
| `brain/network.py` | Three-population recurrent network, training, sampling and replay |
| `brain/neurons.py` | Leaky-integrate-and-fire population dynamics |
| `brain/learning.py` | Reward-modulated Hebbian and optional R-STDP rules |
| `brain/critic.py` | Scalar running baseline and linear value critic |
| `brain/replay.py` | Sparse transition replay |
| `brain/text.py` | Character vocabulary |

## Reproducible homeostasis pilot

In a synthetic character-sequence experiment with five paired seeds, I compared a fixed threshold with a lower fixed threshold and an adaptive threshold. Adaptive thresholding reduced epoch-8 mean dorsal silence from 40.16% to 19.77% (a reduction in all five seeds), but mean prediction accuracy decreased from 24.06% to 21.41% and log loss increased from 2.3709 to 2.9867 bits per character. The adaptive threshold reached its lower bound in all five seeds.

All three conditions had worse final mean log loss than the uniform predictor (2 bits per character; 25% accuracy). A smoothed bigram trained on the same cycle reached 0.0332 bits per character and 100% accuracy. The evaluation used phase-shifted instances of the same artificial grammar, so reducing spike silence did not demonstrate improved learning or language generalization.

[Measured results, limitations and reproduction commands](experiments/homeostasis/RESULTS.md).

![Measured synthetic homeostasis experiment](experiments/homeostasis/homeostasis-results.png)

## Scope

This source-only release preserves the seven original reusable `brain` modules byte-for-byte. The synthetic demo and tests are release scaffolding. Archived private text, checkpoints, recordings, logs and scratch files are intentionally excluded. Earlier corpus-dependent command-line wrappers are not part of this release. The public homeostasis pilot evaluates phase-shifted instances of the same deterministic synthetic grammar; it does not establish language generalization. I plan to investigate independent held-out sequences before making performance claims.
