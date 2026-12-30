"""Value baseline with TD-style learning.

Real cortex uses dopamine as a neuromodulator that broadcasts something
like a reward prediction error (RPE):

    δ = r - V(s)

where V(s) is a baseline representing "how much reward do I typically
get from states like this". When δ > 0, dopamine bursts (better than
expected — strengthen the synapses that just fired). When δ < 0, it
dips (worse than expected — depress them). When δ = 0, no change
(outcome as expected — the brain's standard "ok, no update needed"
signal).

There are two biologically-plausible versions of V(s):

(A) A SCALAR BASELINE — a single number tracking the recent average
    reward across all states. Models tonic dopamine level. Stable,
    robust, and gives a uniform prediction error (δ = r - mean(r))
    that is centered around zero. This is what the original REINFORCE
    algorithm (Williams 1992) used as its variance-reduction baseline,
    and it's the simplest possible "critic".

(B) A STATE-DEPENDENT LINEAR FUNCTION — V(s) = w · s, where s is a
    population spike vector. Models phasic dopamine driven by
    state-specific value estimates. Can give finer-grained credit
    assignment but is fragile: with sparse, rapidly-changing
    representations, V(s) can swing wildly and destabilise learning.

This module supports BOTH. Use ScalarBaseline for stability
(recommended default). Use LinearCritic when you have stable,
distributed state representations and want maximum credit assignment.

For both: the broadcast neuromodulator is δ = r - V(s).

Memory cost: ScalarBaseline is just one float. LinearCritic is one
weight vector (n_state floats) plus a per-state-element trace.
"""
from __future__ import annotations
import numpy as np


class ScalarBaseline:
    """Running-mean reward baseline.

    V is a single scalar tracking the recent average reward via
    exponential moving average:

        V ← V + lr_baseline · (r - V)
        δ = r - V

    This is the simplest "critic": it does no temporal credit
    assignment beyond removing the mean. It's exactly the
    variance-reduction baseline used in classical REINFORCE, and
    it corresponds to tonic dopamine level in the brain (which
    sets the baseline around which phasic bursts/dips occur).

    Robust, never destabilises, and gives a centered learning
    signal that lets the Hebbian rule potentiate "what worked" and
    depress "what didn't" without a constant drift.
    """

    def __init__(
        self,
        lr_baseline: float = 5e-3,
        init_value: float = 0.0,
    ):
        self.lr_baseline = lr_baseline
        self.V = float(init_value)

    def reset(self):
        self.V = 0.0

    def value(self, state=None) -> float:
        """V is a scalar — state argument is ignored."""
        return self.V

    def begin_step(self, prev_state=None):
        """No-op for scalar baseline."""
        pass

    def td_update(self, reward: float, curr_state=None) -> float:
        """Compute RPE and update the running mean.

        Args:
            reward: scalar task reward observed this step.
            curr_state: ignored (kept for API compatibility).

        Returns:
            delta: reward prediction error δ = r - V (the "dopamine" signal).
        """
        delta = reward - self.V
        self.V += self.lr_baseline * delta
        return delta


class LinearCritic:
    """State-dependent value function with TD(0) + eligibility trace.

    V(s) = w · s   (linear readout of state spikes)

    Δw = α · δ · e        δ = r + γ·V(s') - V(s)

    More expressive than ScalarBaseline (each state gets its own
    value) but more fragile: when the state representation is highly
    variable step-to-step (sparse k-WTA populations, for instance),
    V(s) can swing wildly and destabilise learning.

    Usage per timestep:
        critic.begin_step(s_prev)      # at the start
        ... do work, observe r, observe s_t ...
        delta = critic.td_update(r, s_t)   # at the end
    """

    def __init__(
        self,
        n_in: int,
        lr: float = 5e-4,
        gamma: float = 0.9,
        tau_trace: float = 0.7,
        w_min: float = -1.5,
        w_max: float = 1.5,
        rng: np.random.Generator | None = None,
    ):
        rng = rng or np.random.default_rng()
        self.n_in = n_in
        self.lr = lr
        self.gamma = gamma
        self.tau_trace = tau_trace
        self.w_min = w_min
        self.w_max = w_max
        # Small random init — biases V toward ~0 initially.
        self.w = rng.normal(0.0, 0.05, size=n_in)
        self.trace = np.zeros(n_in)
        self.last_V = 0.0

    def reset(self):
        self.trace[:] = 0.0
        self.last_V = 0.0

    def value(self, state: np.ndarray) -> float:
        return float(self.w @ state)

    def begin_step(self, prev_state: np.ndarray):
        self.last_V = self.value(prev_state)

    def td_update(self, reward: float, curr_state: np.ndarray) -> float:
        V_curr = self.value(curr_state)
        delta = reward + self.gamma * V_curr - self.last_V
        # Critic update — local Hebbian rule.
        self.w += self.lr * delta * self.trace
        # Refresh for next step.
        self.trace = self.tau_trace * self.trace + curr_state
        self.last_V = V_curr
        np.clip(self.w, self.w_min, self.w_max, out=self.w)
        return delta
