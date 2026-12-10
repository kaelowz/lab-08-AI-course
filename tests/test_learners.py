"""The three learning functions, against the supplied checks and a few extra cases."""

import numpy as np
import pytest

from lab08_core import (
    ShopParams,
    check_bellman_backup,
    check_q_learning,
    legal_mask,
    run_value_iteration,
    transition_model,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_check_bellman_backup():
    check_bellman_backup(bellman_backup)


def test_supplied_check_q_learning():
    check_q_learning(epsilon_greedy, q_update)


def test_backup_marks_illegal_orders_with_minus_infinity():
    params = ShopParams()
    p_next, reward = transition_model(params)
    mask = legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isfinite(q[mask]).all()
    assert (q[~mask] == -np.inf).all()


def test_value_iteration_converges_with_our_backup():
    result = run_value_iteration(ShopParams(order_fixed_cost=200), 0.95, bellman_backup)
    assert result.detail.endswith("sweeps")
    assert np.isfinite(result.score)


def test_greedy_choice_ignores_illegal_orders_and_breaks_ties_low():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[8, :3] = [5.0, 5.0, 1.0]  # stock 8: only orders 0..2 fit; 0 and 1 tie
    rng = np.random.default_rng(0)
    assert epsilon_greedy(q, 8, 0.0, mask, rng) == 0
    q[8, 3:] = 100.0  # illegal entries must not win, whatever the table holds
    assert epsilon_greedy(q, 8, 0.0, mask, rng) == 0


def test_exploration_stays_legal_and_is_reproducible():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    run_a = [epsilon_greedy(q, 9, 0.5, mask, rng_a) for _ in range(200)]
    run_b = [epsilon_greedy(q, 9, 0.5, mask, rng_b) for _ in range(200)]
    assert run_a == run_b
    assert set(run_a) <= {0, 1}


def test_update_with_zero_step_changes_nothing_and_full_step_reaches_target():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[6, :5] = [0.0, 3.0, 0.0, 0.0, 0.0]
    q_update(q, 2, 1, 10.0, 6, 0.0, 0.95, mask)
    assert q[2, 1] == 0.0
    q_update(q, 2, 1, 10.0, 6, 1.0, 0.95, mask)
    assert q[2, 1] == pytest.approx(10.0 + 0.95 * 3.0)
