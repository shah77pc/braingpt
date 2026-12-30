"""Leaky integrate-and-fire (LIF) spiking neuron population.

This is a discretised simulation of cortical spiking dynamics. Real
cortical neurons:
- Have a membrane potential that decays toward rest
- Integrate synaptic input as current
- Emit an all-or-nothing spike when potential crosses threshold
- Reset and enter a brief refractory period after firing
- Are extremely sparse (typical cortex: ~1-5% active at any moment)

We approximate these in discrete time. k-winners-take-all (k-WTA) gives
the sparsity. Refractory prevents the same neuron dominating every step.

What this is NOT:
- Hodgkin-Huxley (no ion channel dynamics)
- Adaptive exponential (no spike-frequency adaptation)
- Conductance-based (we use current-based synapses)

These abstractions keep the simulation tractable while preserving the
qualitative dynamics that matter for learning: sparsity, reset, and
competition between neurons.
"""

from __future__ import annotations
import numpy as np


class LIFPopulation:
    """A population of leaky integrate-and-fire spiking neurons."""

    def __init__(
        self,
        n: int,
        tau: float = 0.9,
        v_rest: float = 0.0,
        v_thresh: float = 1.0,
        v_reset: float = 0.0,
        refractory_steps: int = 2,
        k_wta: int | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.n = n
        self.tau = tau  # membrane decay constant (0=no memory, 1=forever)
        self.v_rest = v_rest
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.refractory_steps = refractory_steps
        self.k_wta = k_wta if k_wta is not None else n
        self.rng = rng or np.random.default_rng()

        # State
        self.v = np.zeros(n)              # membrane potential
        self.spikes = np.zeros(n)         # current-step spikes (binary)
        self.refractory = np.zeros(n, dtype=int)  # countdown

    def reset(self):
        """Clear all state (called between sequences)."""
        self.v[:] = 0.0
        self.spikes[:] = 0.0
        self.refractory[:] = 0

    def step(self, I: np.ndarray) -> np.ndarray:
        """Advance one timestep given input current I (shape (n,)).

        Returns the binary spike vector for this step.
        """
        assert I.shape == (self.n,), f"expected I shape ({self.n},), got {I.shape}"

        # 1. Membrane decay + integration
        self.v = self.v_rest + (self.v - self.v_rest) * self.tau + I

        # 2. Refractory neurons cannot integrate or fire
        in_refrac = self.refractory > 0
        self.v[in_refrac] = self.v_reset
        self.refractory[in_refrac] -= 1

        # 3. Determine which neurons cross threshold
        above_thresh = self.v >= self.v_thresh

        # 4. k-WTA competition: only the top-k by membrane voltage fire
        if self.k_wta < self.n:
            # Threshold for top-k: k-th largest voltage
            if self.k_wta == 1:
                kth = self.v.max()
            else:
                kth = np.partition(self.v, -self.k_wta)[-self.k_wta]
            spikes = (above_thresh & (self.v >= kth)).astype(np.float64)
        else:
            spikes = above_thresh.astype(np.float64)

        # 5. Reset and start refractory for spiked neurons
        just_spiked = spikes > 0
        self.v[just_spiked] = self.v_reset
        self.refractory[just_spiked] = self.refractory_steps

        self.spikes = spikes
        return spikes

    def __repr__(self):
        return (f"LIFPopulation(n={self.n}, k_wta={self.k_wta}, "
                f"tau={self.tau}, v_thresh={self.v_thresh})")
