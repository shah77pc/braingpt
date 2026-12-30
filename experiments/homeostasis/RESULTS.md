# BrainGPT dorsal threshold homeostasis pilot

## Pre-specified protocol (before execution)
Five paired seeds (7,17,27,37,47), eight epochs, 256 balanced transitions in a four-symbol deterministic cycle, identical 64/32/64 LIF model and scalar critic, no replay. Control threshold 1.0; fixed-low threshold 0.5; adaptive threshold initialized 1.0 and updated after training steps only: `threshold += 0.02*(observed dorsal spike count/8 - 1)`, clipped to [0.25,2.0]. Evaluation uses 256 transitions in independent phase-shifted instances of the same grammar, no label feedback; asserts weights and threshold unchanged. Primary endpoint is epoch-8 dorsal silence; secondary endpoints are accuracy, bits/character, and threshold. Uniform and smoothed first-order baselines are comparison anchors. No held-out language generalization claim.

## Results — five paired seeds
| Condition | Epoch-8 silence | Epoch-8 accuracy | Epoch-8 bits/char | Final threshold |
| --- | ---: | ---: | ---: | ---: |
| Control | 40.16% | 24.06% | 2.3709 | 1.0 |
| Fixed low | 27.97% | 24.30% | 2.7648 | 0.5 |
| Adaptive | 19.77% | 21.41% | 2.9867 | 0.25 |

Adaptive vs control paired silence difference was -20.39 percentage points (SD 10.08 pp), with reductions in all five seeds. The fixed-low comparator also reduced silence (mean -12.19 pp, SD 8.05 pp, all five seeds). Adaptive failed to rescue prediction and worsened accuracy (-2.66 pp mean paired change) and log loss (+0.6158 bits/character). Fixed-low did not materially improve accuracy and worsened log loss (+0.3939 bits/character). The adaptive threshold saturated at its lower bound in each seed. This supports an activity effect under this intervention but not improved learning or a definitive causal explanation of learning failure.

Uniform prediction = 25% accuracy / 2 bits per character. Smoothed bigram trained on the same cyclic transitions = 100% accuracy / 0.0332 bits per character. The earlier synthetic cycle ablation remains a separate experiment.

## Reproduce
Use NumPy 2.3.5 and the original BrainGPT package. Run from the repository root, placing it on the import path and changing into the experiment directory.

Bash:
```sh
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
cd experiments/homeostasis
python homeostasis_experiment.py
python plot_homeostasis.py
```

PowerShell:
```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OPENBLAS_NUM_THREADS = "1"
Set-Location experiments/homeostasis
python homeostasis_experiment.py
python plot_homeostasis.py
```

The optional Windows PowerShell script `render_homeostasis_png.ps1` uses System.Drawing to render the separate PNG mean-only summary from the same CSV.
Run with one BLAS thread for predictable resource use. Output CSV and SVG are generated in the current directory. No network, corpus, checkpoints, or additional dependencies are needed to run the experiment or render the vector chart.

The work is a synthetic controlled diagnostic, not evidence of learning language, a biological brain model, or a production benchmark.
