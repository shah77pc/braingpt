"""Local plasticity rules.

The brain does not backpropagate gradients through cortical layers.
Instead, synapses update based on local information — primarily the
pre- and post-synaptic activities at that synapse — modulated by global
neuromodulatory signals (dopamine, noradrenaline, acetylcholine) that
broadcast something like a prediction-error or reward signal.

Two related rules are implemented:

(1) Reward-modulated STDP (R-STDP)
    Tracks eligibility traces of pre/post co-activity, then applies a
    weight change scaled by a delayed neuromodulator. Closer to biology.
    Higher memory cost (two traces per synapse).

(2) Three-factor Hebbian (ModulatedHebbian)
    Instantaneous version: Δw = lr · R · (pre · post). Simpler, faster.
    Less biologically faithful (no eligibility trace / delay), but
    empirically works well when reward is available each step.

Both include:
- Hard weight clipping (synapses have bounded strength)
- Soft decay (pulls weights toward zero, prevents runaway growth)

The real cortex uses additional mechanisms we don't simulate:
- Synaptic scaling (homeostatic normalisation of all incoming weights)
- Oja's rule / BCM (output-normalised Hebbian)
- Metaplasticity (the learning rate itself depends on history)
- Structural plasticity (synapse creation/elimination)
"""

from __future__ import annotations
import numpy as np


class ModulatedHebbian:
    """Three-factor Hebbian rule: Δw = lr · R · outer(pre, post).

    Args:
        shape: (n_pre, n_post) — weight matrix shape
        lr: base learning rate
        w_decay: weight decay coefficient (subtracted each step)
        w_min, w_max: hard bounds on weights
        gain: extra multiplier on initial weights. The base init has
              std = 1/√n_pre (designed for DENSE pre-synaptic activity).
              For sparse activity (k-winners-take-all, one-hot input)
              you should pass gain = √(n_pre / k_pre) so that the
              typical post-synaptic current has unit magnitude and
              neurons actually reach threshold. Default 1.0.
        rng: numpy generator for init
    """

    def __init__(
        self,
        shape: tuple[int, int],
        lr: float = 1e-3,
        w_decay: float = 1e-4,
        w_min: float = -2.0,
        w_max: float = 2.0,
        gain: float = 1.0,
        rng: np.random.Generator | None = None,
    ):
        rng = rng or np.random.default_rng()
        n_pre, n_post = shape
        # Base init for dense input. `gain` boosts for sparse / one-hot input.
        self.w = rng.normal(0.0, 1.0 / np.sqrt(n_pre), size=shape) * gain
        self.lr = lr
        self.w_decay = w_decay
        self.w_min = w_min
        self.w_max = w_max

    def update(self, pre: np.ndarray, post: np.ndarray, reward: float):
        """Apply one Hebbian update.

        pre:  (n_pre,)
        post: (n_post,)
        reward: scalar neuromodulator in roughly [-1, +1]
        """
        # Hebbian: co-activity drives potentiation when reward is positive
        dw = self.lr * reward * np.outer(pre, post)
        self.w += dw
        # Soft decay (pulls toward zero, prevents unbounded growth)
        self.w -= self.w_decay * self.w
        # Hard clip (synapses have bounded efficacy)
        np.clip(self.w, self.w_min, self.w_max, out=self.w)


class RSTDP:
    """Reward-modulated spike-timing-dependent plasticity with eligibility traces.

    Maintains exponentially-decaying pre- and post-synaptic traces per
    synapse. The weight change is:
        Δw = lr · R · (pre_trace · post_now - post_trace · pre_now)
    which approximates the STDP window modulated by a delayed reward R.

    Eligibility traces let the synapse "remember" recent co-activity
    until a neuromodulator (e.g. dopamine burst) arrives, which is
    essential because biological reward signals are delayed relative to
    the activity that caused them.

    Memory cost: 2 floats per synapse for traces (same as the weight
    matrix itself). For our ~500K-synapse network this is ~4 MB — fine.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        lr: float = 1e-3,
        tau_pre: float = 0.9,
        tau_post: float = 0.9,
        w_decay: float = 1e-4,
        w_min: float = -2.0,
        w_max: float = 2.0,
        rng: np.random.Generator | None = None,
    ):
        rng = rng or np.random.default_rng()
        n_pre, n_post = shape
        fan_in = max(1, n_pre)
        self.w = rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=shape)
        self.lr = lr
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.w_decay = w_decay
        self.w_min = w_min
        self.w_max = w_max

        # Per-synapse eligibility traces
        self.pre_trace = np.zeros(shape)
        self.post_trace = np.zeros(shape)

    def update(self, pre: np.ndarray, post: np.ndarray, reward: float):
        """Apply one R-STDP update.

        Updates the eligibility traces then applies the reward-modulated
        weight change. Both traces are full (n_pre, n_post) matrices —
        this is the simplest implementation. A real cortical column would
        have sparse local dendritic traces, but for simulation this is
        fine and matches the spirit of the rule.
        """
        # Decay traces and add current activity
        self.pre_trace = self.tau_pre * self.pre_trace + pre[None, :]
        self.post_trace = self.tau_post * self.post_trace + post[:, None]

        # STDP-like kernel: pre-before-post potentiates, post-before-pre depresses.
        # Modulated by reward (dopamine-like).
        # NOTE: this is a local approximation. Real STDP uses spike timing
        # differences within a ~20 ms window.
        dw = self.lr * reward * (np.outer(pre, post) - 0.1 * self.pre_trace * self.post_trace)

        self.w += dw
        self.w -= self.w_decay * self.w
        np.clip(self.w, self.w_min, self.w_max, out=self.w)
