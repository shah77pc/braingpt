"""Brain-like spiking network for next-token prediction.

Architecture (one timestep, left-to-right):

    char[t] (one-hot)
         │
         ▼
    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │ ventral  │───▶│ memory   │───▶│ dorsal   │───▶ output logits
    │  (LIF)   │    │  (LIF,   │    │  (LIF)   │     → softmax → char[t+1]
    │ semantic │    │ recurrent│    │ predict  │
    └──────────┘    └──────────┘    └──────────┘
         ▲              ▲  ▲             ▲
         │              │  └─────────────┘  (recurrent memory loop)
         │              │
      syn_in_ven    syn_ven_mem, syn_mem_mem, syn_mem_dor, syn_dor_out

                              ▲
                              │
                         critic reads s_mem → V(s)
                              │
                       δ = r + γ·V(s') - V(s)    ← TD error
                              │
                       dopamine-like neuromodulator broadcast

Cortical analogues (approximate):
- ventral  ↔ anterior temporal cortex / angular gyrus (semantic hub)
- memory   ↔ prefrontal-hippocampal recurrent loops (working memory)
- dorsal   ↔ inferior frontal gyrus / premotor (sequencing, prediction)
- readout  ↔ motor cortex / articulatory planning
- critic   ↔ VTA / orbitofrontal value representations

Learning — three mechanisms, modelled after the brain:

1. REWARD-MODULATED HEBIAN (online, every step)
       Δw = α · δ · (pre · post)
   where δ is the TD error computed by the critic — the "dopamine"
   signal. δ > 0 → potentiate, δ < 0 → depress, δ ≈ 0 → nothing.
   This replaces the simpler "2·P(correct)−1" reward used in the
   earliest version: now the modulator carries true prediction-error
   information (surprise), not raw correctness.

2. SLEEP REPLAY (offline, between epochs)
   The replay buffer stores high-reward (input, target) transitions
   experienced during wake. During sleep the network re-presents them,
   applying the same Hebbian rule. Models hippocampal sharp-wave
   ripples driving cortical consolidation (Buzsáki 1989, Wilson &
   McNaughton 1994).

3. ONLINE LEARNING DURING GENERATION
   If `learn_online=True` is passed to `generate()`, the network also
   updates its weights from its own outputs (with a scaled-down
   learning rate). Models the brain's ability to keep refining its
   internal models during speech / reading — humans don't train-then-
   freeze, they continually adapt.

This is still a tiny network (~500K synapses + small critic). It cannot
learn language the way a human brain does. But the principles it uses
are the same ones the cortex uses for sequence prediction.
"""
from __future__ import annotations
from contextlib import contextmanager

import numpy as np

from .neurons import LIFPopulation
from .learning import ModulatedHebbian
from .critic import ScalarBaseline, LinearCritic
from .replay import ReplayBuffer
from .text import CharVocab


def _orthogonal(shape, gain=0.1, rng=None):
    """Approximately orthogonal (n_out, n_in) weight matrix.

    Used to initialise the recurrent memory synapses so their dynamics
    don't blow up — orthogonal matrices have spectral radius ~1, scaled
    by `gain` to keep the system below instability.
    """
    rng = rng or np.random.default_rng()
    n_out, n_in = shape
    A = rng.standard_normal((n_out, n_in))
    Q, _ = np.linalg.qr(A)
    if Q.shape[1] < n_in:
        extra = rng.standard_normal((n_out, n_in - Q.shape[1]))
        Q = np.concatenate([Q, extra], axis=1)
    return Q[:, :n_in] * gain


class BrainTextGenerator:
    """Spiking network that learns character-level text prediction.

    All brain-like features are on by default. To fall back to the
    simpler original behaviour, pass use_critic=False, use_replay=False,
    and learn_online=False.
    """

    def __init__(
        self,
        vocab_size: int,
        n_ventral: int = 512,
        n_memory: int = 256,
        n_dorsal: int = 512,
        k_ventral: int = 24,
        k_memory: int = 12,
        k_dorsal: int = 24,
        lr: float = 2e-3,
        seed: int = 42,
        use_rstdp: bool = False,
        # --- New brain-like features ---
        use_critic: bool = True,
        critic_type: str = "scalar",
        lr_baseline: float = 5e-3,
        lr_critic: float = 5e-4,
        gamma: float = 0.9,
        use_replay: bool = True,
        replay_capacity: int = 256,
    ):
        rng = np.random.default_rng(seed)

        self.vocab_size = vocab_size
        self.lr = lr
        self.n_memory = n_memory

        # Three LIF populations
        self.ventral = LIFPopulation(
            n_ventral, tau=0.85, v_thresh=1.0, k_wta=k_ventral, rng=rng)
        self.memory = LIFPopulation(
            n_memory, tau=0.95, v_thresh=1.0, k_wta=k_memory, rng=rng)
        self.dorsal = LIFPopulation(
            n_dorsal, tau=0.85, v_thresh=1.0, k_wta=k_dorsal, rng=rng)

        # Synapses (each is a (n_pre, n_post) weight matrix).
        # We import RSTDP lazily to avoid a circular import at module load.
        if use_rstdp:
            from .learning import RSTDP
            cls = RSTDP
        else:
            cls = ModulatedHebbian

        # Each layer needs a gain of sqrt(n_pre / k_pre) so that the
        # typical post-synaptic current has unit magnitude given the
        # expected number of active pre-synaptic neurons (k_pre). This
        # is what lets LIF neurons actually reach threshold and spike.
        # For one-hot input, k_pre = 1.
        gain_in_ven   = np.sqrt(vocab_size  / 1)        # one-hot
        gain_ven_mem  = np.sqrt(n_ventral   / k_ventral)
        gain_mem_dor  = np.sqrt(n_memory    / k_memory)
        gain_dor_out  = np.sqrt(n_dorsal    / k_dorsal)

        self.syn_in_ven   = cls((vocab_size, n_ventral), lr=lr, rng=rng,
                                 gain=gain_in_ven)
        self.syn_ven_mem  = cls((n_ventral,  n_memory),  lr=lr, rng=rng,
                                 gain=gain_ven_mem)
        # Recurrent memory: orthogonal init for stable dynamics.
        # Orthogonal has spectral radius ~1; we keep the original 0.1 gain
        # to stay well inside the stable regime.
        mem_rec = ModulatedHebbian((n_memory, n_memory), lr=lr * 0.5, rng=rng)
        mem_rec.w = _orthogonal((n_memory, n_memory), gain=0.1, rng=rng)
        self.syn_mem_mem = mem_rec
        self.syn_mem_dor = cls((n_memory, n_dorsal),  lr=lr, rng=rng,
                                 gain=gain_mem_dor)
        self.syn_dor_out  = cls((n_dorsal, vocab_size), lr=lr, rng=rng,
                                 gain=gain_dor_out)

        self.all_synapses = [
            self.syn_in_ven, self.syn_ven_mem, self.syn_mem_mem,
            self.syn_mem_dor, self.syn_dor_out,
        ]

        # --- Critic (value baseline for RPE) ---
        # Default is the stable ScalarBaseline (running mean of rewards,
        # analogous to tonic dopamine). Pass critic_type="linear" for the
        # more expressive but fragile state-dependent linear critic.
        self.use_critic = use_critic
        self.critic_type = critic_type
        if use_critic:
            if critic_type == "linear":
                self.critic = LinearCritic(
                    n_in=n_memory, lr=lr_critic, gamma=gamma, rng=rng,
                )
            else:
                # ScalarBaseline — stable, robust default.
                self.critic = ScalarBaseline(lr_baseline=lr_baseline)
        else:
            self.critic = None

        # --- Replay buffer (sleep consolidation) ---
        self.use_replay = use_replay
        self.replay_buffer = ReplayBuffer(capacity=replay_capacity)

        # Bookkeeping
        self.last_reward = 0.0
        self.last_delta = 0.0
        self.last_V = 0.0
        self.last_probs: np.ndarray | None = None
        self.step_count = 0

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def reset(self):
        """Reset all neuron and critic state. Call between independent sequences."""
        self.ventral.reset()
        self.memory.reset()
        self.dorsal.reset()
        if self.critic is not None:
            self.critic.reset()
        self.step_count = 0

    # ------------------------------------------------------------------
    # Forward pass + learning
    # ------------------------------------------------------------------
    def step(self, char_idx: int, target_idx: int | None = None):
        """Process one character. Optionally learn to predict `target_idx`.

        Returns (logits, reward). If `target_idx is None`, no learning
        occurs and reward is 0.0.

        Learning signal flow (when `target_idx is given`):
          1. Snapshot s_{t-1} (memory spikes BEFORE this step's update)
          2. Compute V(s_{t-1}) via critic
          3. Forward pass through populations → s_t
          4. Read out prediction; compute task reward r = 2·P(correct) − 1
          5. Compute V(s_t) and TD error  δ = r + γ·V(s_t) − V(s_{t-1})
          6. Update all synapses (Hebbian, gated by δ)
          7. Update critic weights (Δw = α_c · δ · eligibility_trace)
          8. Store (input, target, reward) in replay buffer for sleep
        """
        # 1. Snapshot s_{t-1} (memory spikes from previous step) for the critic.
        if self.use_critic:
            self.critic.begin_step(self.memory.spikes)

        # 2. Forward pass
        x = np.zeros(self.vocab_size)
        x[char_idx] = 1.0
        I_ven = self.syn_in_ven.w.T @ x
        I_mem = (self.syn_ven_mem.w.T @ self.ventral.spikes
                 + self.syn_mem_mem.w.T @ self.memory.spikes)
        I_dor = self.syn_mem_dor.w.T @ self.memory.spikes
        s_ven = self.ventral.step(I_ven)
        s_mem = self.memory.step(I_mem)
        s_dor = self.dorsal.step(I_dor)

        # Readout
        logits = self.syn_dor_out.w.T @ s_dor
        probs = self._softmax(logits)
        self.last_probs = probs

        # 3. Reward and TD error
        reward = 0.0
        delta = 0.0
        if target_idx is not None:
            # Binary correct/incorrect reward. We previously used a
            # "smoothed" reward (2·P(correct) − 1), but at init the
            # network is uncertain so this is near −1 almost every step
            # — Hebbian updates become uniformly *depressing*, which
            # collapses the weights. A binary signal (+1 if top-1 ==
            # target, −1 otherwise) lets the critic (or the raw rule)
            # cleanly potentiate synapses that contributed to a hit
            # and depress those that contributed to a miss.
            pred_idx = int(probs.argmax())
            reward = 1.0 if pred_idx == target_idx else -1.0

            if self.use_critic:
                # Critic returns δ = r - V(s) (or TD variant), which is
                # broadcast as the neuromodulator.
                if self.critic_type == "linear":
                    delta = self.critic.td_update(reward=reward, curr_state=s_mem)
                    self.last_V = self.critic.last_V
                else:
                    delta = self.critic.td_update(reward=reward)
                    self.last_V = self.critic.V
            else:
                # No critic → fall back to raw task reward as neuromodulator.
                delta = reward

            # 4. Synapse updates (Hebbian, gated by neuromodulator δ).
            # For dorsal→output we use the target one-hot as the "post"
            # signal so the gradient still flows even when the dorsal
            # population was silent (chicken-and-egg problem).
            target_onehot = np.zeros(self.vocab_size)
            target_onehot[target_idx] = 1.0
            self.syn_in_ven.update(x,    s_ven, delta)
            self.syn_ven_mem.update(s_ven, s_mem, delta)
            self.syn_mem_mem.update(s_mem, s_mem, delta)
            self.syn_mem_dor.update(s_mem, s_dor, delta)
            self.syn_dor_out.update(s_dor, target_onehot, delta)

            # 5. Replay buffer for sleep consolidation.
            if self.use_replay:
                self.replay_buffer.add(char_idx, target_idx, reward)

        self.last_reward = reward
        self.last_delta = delta
        self.step_count += 1
        return logits, reward

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    @staticmethod
    def _softmax(x):
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    @contextmanager
    def _scaled_lr(self, scale: float):
        """Temporarily scale all synapse learning rates.

        Used by online-during-generation learning, where we want a
        smaller learning rate than during training.
        """
        saved = [s.lr for s in self.all_synapses]
        for s in self.all_synapses:
            s.lr *= scale
        try:
            yield
        finally:
            for s, lr in zip(self.all_synapses, saved):
                s.lr = lr

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        text: str,
        vocab: CharVocab,
        epochs: int = 1,
        log_every: int = 1,
        shuffle: bool = False,
        sleep_per_epoch: int = 0,
        sleep_at_end: int = 0,
    ):
        """Train online on a text corpus.

        Each character is presented once per epoch. After each char the
        network predicts the next char and updates weights using
        reward-modulated Hebbian learning (gated by TD error δ).

        Args:
            text:          raw training text
            vocab:         CharVocab instance
            epochs:        passes through the training data
            log_every:     print progress every N epochs
            shuffle:       randomise presentation order each epoch
            sleep_per_epoch: offline replay steps between epochs (0 = none)
            sleep_at_end:  offline replay steps after the final epoch
        """
        idxs = vocab.encode(text)
        if len(idxs) < 2:
            raise ValueError("text too short to train on")

        history = []
        for epoch in range(epochs):
            self.reset()
            order = np.random.permutation(len(idxs) - 1) if shuffle \
                else np.arange(len(idxs) - 1)

            rewards = np.zeros(len(order))
            deltas = np.zeros(len(order))
            for j, i in enumerate(order):
                _, r = self.step(idxs[i], target_idx=idxs[i + 1])
                rewards[j] = r
                deltas[j] = self.last_delta

            mean_r = float(rewards.mean())
            mean_d = float(deltas.mean())
            history.append(mean_r)
            if (epoch + 1) % log_every == 0:
                critic_str = ""
                if self.use_critic:
                    critic_str = f"  V={self.last_V:+.3f}  <d>={mean_d:+.3f}"
                buf_str = ""
                if self.use_replay and len(self.replay_buffer) > 0:
                    s = self.replay_buffer.stats()
                    buf_str = f"  buffer={s['size']}(<r>={s['mean_reward']:+.2f})"
                print(f"  epoch {epoch+1}/{epochs}  "
                      f"mean reward = {mean_r:+.4f}  "
                      f"(loss = {-mean_r:.4f})"
                      f"{critic_str}{buf_str}")

            # Offline sleep consolidation between epochs.
            if sleep_per_epoch > 0:
                sleep_r = self.sleep(n_replays=sleep_per_epoch)
                if (epoch + 1) % log_every == 0:
                    print(f"           sleep: {sleep_per_epoch} replays, "
                          f"mean replay reward = {sleep_r:+.4f}")

        # Final sleep consolidation.
        if sleep_at_end > 0:
            sleep_r = self.sleep(n_replays=sleep_at_end)
            print(f"  final sleep: {sleep_at_end} replays, "
                  f"mean replay reward = {sleep_r:+.4f}")

        return history

    # ------------------------------------------------------------------
    # Sleep (offline consolidation)
    # ------------------------------------------------------------------
    def sleep(self, n_replays: int = 32,
              rng: np.random.Generator | None = None) -> float:
        """Offline consolidation: replay high-reward transitions.

        Models hippocampal sharp-wave ripples during slow-wave sleep.
        The network re-experiences transitions it got right during wake,
        strengthening the synapses that encoded them.

        We do NOT reset the network between replays — real cortical
        replay during sleep occurs while cortex is in an ongoing state,
        and transitions flow through working memory as they would during
        wake.

        Returns:
            mean reward observed during replay (useful for diagnostics).
        """
        if not self.use_replay or len(self.replay_buffer) == 0:
            return 0.0
        transitions = self.replay_buffer.sample(n_replays, rng=rng)
        if not transitions:
            return 0.0
        rewards = np.zeros(len(transitions))
        for j, (input_idx, target_idx, _stored_reward) in enumerate(transitions):
            _, r = self.step(input_idx, target_idx=target_idx)
            rewards[j] = r
        return float(rewards.mean())

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(
        self,
        seed_text: str,
        vocab: CharVocab,
        length: int = 200,
        temperature: float = 1.0,
        reset_state: bool = True,
        rng: np.random.Generator | None = None,
        learn_online: bool = False,
        online_lr_scale: float = 0.2,
    ) -> str:
        """Generate text by sampling from the network's predicted distribution.

        Seed characters are presented without learning to warm up working
        memory, then the network autoregressively samples its own outputs.

        Args:
            learn_online:     if True, keep updating weights from generated
                              outputs (with reduced learning rate). Models
                              the brain's ability to continue learning
                              during speech / reading.
            online_lr_scale:  factor to multiply the base LR by during online
                              updates. Smaller = more conservative.
        """
        rng = rng or np.random.default_rng()
        if reset_state:
            self.reset()

        seed_idxs = vocab.encode(seed_text)
        if not seed_idxs:
            seed_idxs = [0]

        # Warm up: feed all seed chars except the last through the network.
        for idx in seed_idxs[:-1]:
            self.step(idx)

        generated = list(seed_text)
        last_idx = seed_idxs[-1]

        # Use a scaled-down LR for online learning during generation.
        ctx = self._scaled_lr(online_lr_scale) if learn_online else _NullCtx()
        with ctx:
            for _ in range(length):
                # Forward pass: feed the last char, get prediction.
                logits, _ = self.step(last_idx)
                scaled = np.clip(logits / max(1e-6, temperature), -50, 50)
                probs = self._softmax(scaled)
                nxt = int(rng.choice(self.vocab_size, p=probs))
                generated.append(vocab.idx_to_char[nxt])

                if learn_online:
                    # Re-present the just-generated char with itself as target.
                    # The "reward" here measures self-consistency: how much
                    # probability mass the network placed on the char it
                    # actually generated. High self-consistency → positive δ
                    # → potentiate the current activation pattern. Low →
                    # dip → destabilise.
                    # Models the brain's predictive self-modelling during
                    # continuous language use.
                    self.step(nxt, target_idx=nxt)
                last_idx = nxt

        return "".join(generated)


class _NullCtx:
    """No-op context manager used when learn_online is False."""
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
