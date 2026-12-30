# BrainGPT

### Experiment journal · dorsal threshold homeostasis

Can a quieter predictive population be made more active without losing next-character prediction? BrainGPT is a compact NumPy spiking circuit built to investigate local, reward-modulated synaptic learning. Character inputs pass through simplified semantic, working-memory and predictive populations; a readout estimates the next character. The circuit uses discrete leaky-integrate-and-fire neurons, sparse activity, recurrent memory, a reward baseline or linear value critic, and optional offline replay.

## Entry 01 · More spikes, worse prediction

Five paired seeds (7, 17, 27, 37, 47) compared three dorsal thresholds over eight training epochs. Every condition used the same 64/32/64 circuit, scalar critic, 256 balanced transitions from a four-symbol synthetic cycle, and no replay. Evaluation used 256 phase-shifted transitions from the **same grammar**, without label feedback.

| Condition | Threshold during training | Epoch-8 dorsal silence | Epoch-8 top-1 accuracy | Epoch-8 log loss |
| --- | --- | ---: | ---: | ---: |
| Control | Fixed at 1.0 | 40.16% | 24.06% | 2.3709 bits/character |
| Fixed low | Fixed at 0.5 | 27.97% | 24.30% | 2.7648 bits/character |
| Adaptive | Starts at 1.0; clipped to 0.25–2.0 | 19.77% | 21.41% | 2.9867 bits/character |

The adaptive threshold updates after training steps according to `threshold += 0.02 × (observed dorsal spike count / 8 − 1)`. It reduced silence relative to control in all five seeds, by **20.39 percentage points on average**. The fixed-low comparator reduced silence by 12.19 points. Adaptive prediction accuracy fell by 2.66 points and log loss rose by 0.6158 bits/character; all five adaptive runs reached the 0.25 threshold floor. Lower silence under this intervention did not rescue prediction.

![Three CSV-derived panels across training epochs: dorsal silence fraction, top-1 accuracy fraction, and predictive log loss in bits per character. Lines show five-seed means for control, fixed-low and adaptive thresholds; shading shows one population standard deviation across seeds.](experiments/homeostasis/homeostasis-results.svg)

*The dashed reference marks uniform prediction at 25% accuracy and 2 bits/character. A smoothed bigram trained on the same cycle reached 100% accuracy and 0.0332 bits/character; its log loss lies outside the plotted range. The checked-in [per-seed, per-epoch CSV](experiments/homeostasis/homeostasis-results.csv) and [chart generator](experiments/homeostasis/plot_homeostasis.py) supply the panel. The separate [PNG](experiments/homeostasis/homeostasis-results.png) is a mean-only summary.*

The result supports an activity effect in this specific synthetic intervention. It does not explain the cause of the prediction failure or test generalization to unfamiliar language. The full [protocol, paired comparisons and reproduction notes](experiments/homeostasis/RESULTS.md) record the prespecified endpoint and limits.

## Reproduce the entry

Use NumPy 2.3.5 for the recorded experiment. From the repository root:

```sh
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
cd experiments/homeostasis
python homeostasis_experiment.py
python plot_homeostasis.py
```

The experiment writes `homeostasis-results.csv`; the plot script reads it and writes `homeostasis-results.svg`. PowerShell commands are in the [results note](experiments/homeostasis/RESULTS.md).

## Circuit notes

| File | Role |
| --- | --- |
| `brain/network.py` | Three-population recurrent circuit, training, sampling and replay |
| `brain/neurons.py` | Leaky-integrate-and-fire population dynamics |
| `brain/learning.py` | Reward-modulated Hebbian and optional R-STDP rules |
| `brain/critic.py` | Running reward baseline and linear value critic |
| `brain/replay.py` | Sparse transition replay |
| `brain/text.py` | Character vocabulary |
| `brain/__init__.py` | Package interface |

For a short in-memory sequence demonstration, run `python synthetic_demo.py`; run the tests with `python -m unittest discover -s tests -v`. The demo reports training reward and a sample, not a prediction benchmark. Neither needs a corpus, network service, credentials, saved model or GPU.

The source release preserves the seven original `brain` modules byte-for-byte. The synthetic demo and tests are release scaffolding. Archived private text, checkpoints, recordings, logs, scratch files and earlier corpus-dependent command-line wrappers are outside this release.
