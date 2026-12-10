"""Q-learning as a run that can be stopped and continued.

``advance`` is the loop of ``lab08_core.run_q_learning`` cut open: everything that loop keeps in
local variables (the table, the visit counts, the shop with its demand stream, the agent's own
random stream, the current stock) lives in a ``Run`` instead, so a run can be written to disk
and carried on later. The arithmetic is copied from ``run_q_learning`` unchanged, so for the same
fee, seed, days and settings both produce the same table bit for bit (a test checks this).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


def shop_params(fee: int) -> ShopParams:
    """The lab's shop with delivery fee ``fee``."""
    return ShopParams(order_fixed_cost=fee)


@dataclass
class Run:
    """All that is needed to continue Q-learning exactly where it stopped.

    Attributes:
        fee, seed, alpha, half_life, epsilon: The settings of the run (they never change).
        days_trained: Days of experience so far, over all sessions.
        q: Q table, shape (states, actions); ``-inf`` where an order does not fit.
        visits: How often each (state, action) pair has been updated (drives the step size).
        env: The shop, including its demand stream and the day of the current episode.
        agent_rng: The agent's own random stream (exploration).
        stock: Stock the agent sees now (the state of the next day).
    """

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    stock: int


def start(fee: int, seed: int, alpha: float, half_life: float, epsilon: float) -> Run:
    """A run at day 0, seeded the way ``run_q_learning`` seeds itself."""
    params = shop_params(fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    stock, _ = env.reset(seed=env_seed)
    return Run(fee, seed, alpha, half_life, epsilon, 0, q, visits, env, agent_rng, stock)


def advance(run: Run, days: int) -> None:
    """Train ``run`` for ``days`` more days (in place). Earlier days are not replayed."""
    mask = legal_mask(run.env.params)
    state = run.stock
    for _ in range(days):
        action = int(epsilon_greedy(run.q, state, run.epsilon, mask, run.agent_rng))
        next_state, reward, terminated, truncated, _ = run.env.step(action)
        step = run.alpha / (1.0 + run.visits[state, action] / run.half_life)
        run.visits[state, action] += 1
        q_update(run.q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = run.env.reset()  # seed=None keeps the demand stream going
    run.stock = state
    run.days_trained += days
