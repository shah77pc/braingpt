"""Replay buffer for offline consolidation (sleep replay).

During wake, cortical and hippocampal circuits encode ongoing experience
into sparsely-active neural ensembles. During slow-wave sleep, sharp-
wave ripples in the hippocampus replay these ensembles in compressed
sequences, driving synaptic changes in cortex that *consolidate* the
memory — moving it from hippocampal short-term storage into more
permanent cortical representations.

This buffer stores high-reward (input, target) transitions experienced
during training. The network's `sleep()` method samples from this buffer
and re-presents the transitions, strengthening the synapses that
encoded the corresponding patterns.

A few biological details we approximate:
- We preferentially keep HIGH-reward transitions. The brain replays
  successful episodes more than failures (reward-driven replay).
- At capacity, the LOWEST-reward entry is replaced when a better one
  arrives. Memory consolidation is competitive: strong memories
  outcompete weak ones.
- Transitions are sampled uniformly during sleep (real hippocampal
  replay is biased toward recent and rewarded experiences; we keep
  it simple).
"""
from __future__ import annotations
import numpy as np


class ReplayBuffer:
    """Fixed-capacity buffer of high-reward (input, target, reward) transitions.

    Entries are stored as a list of (input_idx, target_idx, reward) tuples.
    Replacement policy: when at capacity, evict the entry with the
    lowest reward if the new entry has a higher reward than it.
    """

    def __init__(self, capacity: int = 256, min_reward: float = 0.0):
        """
        Args:
            capacity:   max number of transitions to store.
            min_reward: don't bother storing transitions below this reward.
                        (Default 0.0 — only "correct-leaning" transitions
                        get consolidated, matching the brain's bias toward
                        replaying successful outcomes.)
        """
        self.capacity = capacity
        self.min_reward = min_reward
        self.entries: list[tuple[int, int, float]] = []
        self.total_added = 0  # diagnostic: total transitions seen

    def add(self, input_idx: int, target_idx: int, reward: float):
        """Record a transition if it's rewarding enough."""
        self.total_added += 1
        if reward < self.min_reward:
            return
        entry = (int(input_idx), int(target_idx), float(reward))
        if len(self.entries) < self.capacity:
            self.entries.append(entry)
            return
        # At capacity — replace the lowest-reward entry if we beat it.
        rewards = np.array([e[2] for e in self.entries])
        worst = int(rewards.argmin())
        if reward > rewards[worst]:
            self.entries[worst] = entry

    def sample(self, n: int, rng: np.random.Generator | None = None
               ) -> list[tuple[int, int, float]]:
        """Uniformly sample up to n transitions without replacement."""
        if not self.entries:
            return []
        rng = rng or np.random.default_rng()
        n = min(n, len(self.entries))
        idxs = rng.choice(len(self.entries), size=n, replace=False)
        return [self.entries[int(i)] for i in idxs]

    def __len__(self) -> int:
        return len(self.entries)

    def stats(self) -> dict:
        """Return summary stats (for logging / debugging)."""
        if not self.entries:
            return {
                "size": 0, "mean_reward": 0.0, "min_reward": 0.0,
                "max_reward": 0.0, "total_added": self.total_added,
            }
        rewards = np.array([e[2] for e in self.entries])
        return {
            "size": int(len(self.entries)),
            "mean_reward": float(rewards.mean()),
            "min_reward": float(rewards.min()),
            "max_reward": float(rewards.max()),
            "total_added": int(self.total_added),
        }
