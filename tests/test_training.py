"""The training loop: identical to run_q_learning, and splittable at any day."""

import numpy as np
import pytest

from lab08_core import greedy_policy, legal_mask, run_q_learning
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import advance, shop_params, start

SETTINGS = [
    # fee, seed, alpha, half_life, epsilon
    (0, 0, 0.5, 50.0, 0.2),
    (200, 7, 0.5, 50.0, 0.2),
    (35, 123, 0.9, float("inf"), 0.0),
    (500, 4, 0.1, 3.0, 1.0),
]


def reference_table(fee, seed, days, alpha, half_life, epsilon):
    """The Q table that run_q_learning builds, caught through the array it passes to us."""
    seen = []

    def choose(q, state, eps, mask, rng):
        seen.append(q)
        return epsilon_greedy(q, state, eps, mask, rng)

    run_q_learning(shop_params(fee), GAMMA, days, seed, choose, q_update, alpha, half_life,
                   epsilon)
    return seen[0]


def same_table(a, b):
    return a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("fee, seed, alpha, half_life, epsilon", SETTINGS)
@pytest.mark.parametrize("days", [1, 99, 100, 101, 350])
def test_matches_run_q_learning_bit_for_bit(fee, seed, alpha, half_life, epsilon, days):
    run = start(fee, seed, alpha, half_life, epsilon)
    advance(run, days)
    expected = reference_table(fee, seed, days, alpha, half_life, epsilon)
    assert same_table(run.q, expected)


def test_policy_matches_run_q_learning():
    run = start(200, 3, 0.5, 50.0, 0.2)
    advance(run, 400)
    ref = run_q_learning(shop_params(200), GAMMA, 400, 3, epsilon_greedy, q_update)
    ours = greedy_policy(run.q, legal_mask(run.env.params))
    assert np.array_equal(ours.probs, ref.policy.probs)


@pytest.mark.parametrize("first, second", [(1, 1), (1, 99), (99, 1), (100, 100), (37, 263),
                                           (250, 51), (101, 99), (300, 1)])
def test_two_sessions_equal_one(first, second):
    """Train A days, carry on for B days (state taken from memory): same as A + B at once."""
    split = start(200, 11, 0.5, 50.0, 0.2)
    advance(split, first)
    advance(split, second)
    whole = start(200, 11, 0.5, 50.0, 0.2)
    advance(whole, first + second)
    assert same_table(split.q, whole.q)
    assert same_table(split.visits, whole.visits)
    assert split.env.get_state() == whole.env.get_state()
    assert split.days_trained == whole.days_trained == first + second


def test_advance_only_plays_the_new_days(monkeypatch):
    run = start(200, 2, 0.5, 50.0, 0.2)
    advance(run, 80)
    calls = []
    original = type(run.env).step

    def counting_step(self, action):
        calls.append(action)
        return original(self, action)

    monkeypatch.setattr(type(run.env), "step", counting_step)
    advance(run, 20)
    assert len(calls) == 20


def test_every_day_is_one_visit():
    run = start(0, 5, 0.5, 50.0, 0.2)
    advance(run, 321)
    assert run.visits.sum() == run.days_trained == 321
    assert run.env.get_state()["day"] == 321 % 100
