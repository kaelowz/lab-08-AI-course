"""Validation of the numbers that define a run, shared by the command line and the checkpoint.

Every function takes an already-parsed value and returns it (as the right type) or raises
``ValueError`` with a short message that names the setting.
"""

from __future__ import annotations

import math


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value}")
    return value


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if math.isnan(value):
        raise ValueError(f"{name} must not be NaN")
    return float(value)


def check_fee(value: object) -> int:
    """Delivery fee: an integer >= 0."""
    return _integer("fee", value, 0)


def check_days(value: object) -> int:
    """Days to train: an integer >= 1."""
    return _integer("days", value, 1)


def check_days_trained(value: object) -> int:
    """Days already trained, as saved in a checkpoint: an integer >= 0."""
    return _integer("days_trained", value, 0)


def check_seed(value: object) -> int:
    """Seed of the run: an integer >= 0."""
    return _integer("seed", value, 0)


def check_n_seeds(value: object) -> int:
    """Number of seeds to compare over: an integer >= 2 (a spread needs two runs)."""
    return _integer("n-seeds", value, 2)


def check_alpha(value: object) -> float:
    """First step size: a number in (0, 1]."""
    number = _number("alpha", value)
    if not 0.0 < number <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {number}")
    return number


def check_half_life(value: object) -> float:
    """Step-size half-life in visits: a number > 0, ``inf`` allowed."""
    number = _number("half-life", value)
    if not number > 0.0:
        raise ValueError(f"half-life must be > 0 (or inf), got {number}")
    return number


def check_epsilon(value: object) -> float:
    """Exploration probability: a number in [0, 1]."""
    number = _number("epsilon", value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"epsilon must be in [0, 1], got {number}")
    return number
