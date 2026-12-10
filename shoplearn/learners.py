"""The three learning functions of Lab 07: value iteration's backup, Q-learning's choice and update.

Conventions shared with ``lab08_core``: ``q`` has shape (states, actions); an order that does not
fit on the shelf is marked ``False`` in ``mask`` and holds ``-inf`` in a Q table.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One Bellman optimality lookahead: ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition probabilities, shape (actions, states, states).
        reward: Expected one-day reward, shape (states, actions).
        mask: Boolean (states, actions), True where the order fits on the shelf.
        v: Current state values, shape (states,).
        gamma: Discount factor.

    Returns:
        ``q`` of shape (states, actions); ``-inf`` where the order does not fit.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """Pick an order: a random legal one with probability ``epsilon``, else the best legal one.

    One uniform number is always drawn first, then (only when exploring) one more to pick the
    random order, so the stream of ``rng`` is used the same way on every run. Ties between best
    orders go to the smaller order.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    best = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(best))


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Q-learning update of ``q[state, action]``, in place:

    ``Q += alpha * (reward + gamma * max_a' Q(next_state, a') - Q)``, the max over legal orders.
    """
    best_next = np.where(mask[next_state], q[next_state], -np.inf).max()
    q[state, action] += alpha * (reward + gamma * best_next - q[state, action])
