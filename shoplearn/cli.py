"""Command line: ``python -m shoplearn {train,evaluate,compare}``.

Exit codes: 0 success, 1 a run-time problem (bad checkpoint, mismatch on resume, unwritable
output), 2 a usage problem (missing or out-of-range argument). A problem prints one line on
standard error and never a traceback; ``--out`` is written only after everything has succeeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from lab08_core import (
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn import GAMMA, checkpoint, settings
from shoplearn.checkpoint import CheckpointError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import Run, advance, shop_params, start

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class RunError(Exception):
    """A problem that is not about the command line syntax (exit code 1)."""


class Parser(argparse.ArgumentParser):
    """ArgumentParser whose errors are one line on stderr, exit code 2."""

    def error(self, message: str) -> NoReturn:
        self.exit(2, f"{self.prog}: error: {message}\n(see '{self.prog} --help')\n")


def _typed(parse: Callable[[str], Any], check: Callable[[Any], Any]) -> Callable[[str], Any]:
    """Turn ``text`` into a value with ``parse``, then validate it with ``check``."""

    def convert(text: str) -> Any:
        try:
            return check(parse(text))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    return convert


def _int(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{text!r} is not an integer") from None


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None


def build_parser() -> argparse.ArgumentParser:
    """The three sub-commands and their arguments."""
    parser = Parser(prog="python -m shoplearn", description="Q-learning shop that remembers.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND",
                                     parser_class=Parser)

    train = commands.add_parser("train", help="learn, save a checkpoint, or continue one")
    train.add_argument("--fee", required=True, type=_typed(_int, settings.check_fee),
                       help="delivery fee, integer >= 0")
    train.add_argument("--days", required=True, type=_typed(_int, settings.check_days),
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", required=True, type=_typed(_int, settings.check_seed),
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, type=Path, help="checkpoint file to write")
    train.add_argument("--resume", type=Path, help="checkpoint file to continue from")
    train.add_argument("--alpha", type=_typed(_float, settings.check_alpha),
                       help=f"first step size in (0, 1] (default {DEFAULT_ALPHA})")
    train.add_argument("--half-life", dest="half_life",
                       type=_typed(_float, settings.check_half_life),
                       help=f"step-size half-life in visits, > 0 or inf (default "
                            f"{DEFAULT_HALF_LIFE:g})")
    train.add_argument("--epsilon", type=_typed(_float, settings.check_epsilon),
                       help=f"exploration in [0, 1] (default {DEFAULT_EPSILON})")
    train.set_defaults(handler=cmd_train)

    evaluate = commands.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    evaluate.add_argument("file", metavar="FILE", type=Path, help="checkpoint file")
    evaluate.set_defaults(handler=cmd_evaluate)

    compare = commands.add_parser("compare", help="run the three routes of Lab 07")
    compare.add_argument("--fee", required=True, type=_typed(_int, settings.check_fee),
                         help="delivery fee, integer >= 0")
    compare.add_argument("--days", required=True, type=_typed(_int, settings.check_days),
                         help="days of Q-learning, integer >= 1")
    compare.add_argument("--n-seeds", dest="n_seeds", required=True,
                         type=_typed(_int, settings.check_n_seeds),
                         help="number of seeds 0..K-1, integer >= 2")
    compare.set_defaults(handler=cmd_compare)
    return parser


def _verify_resume(run: Run, args: argparse.Namespace) -> None:
    """Every setting given on the command line must equal the one in the checkpoint."""
    given = [("fee", args.fee, run.fee), ("seed", args.seed, run.seed),
             ("alpha", args.alpha, run.alpha), ("half-life", args.half_life, run.half_life),
             ("epsilon", args.epsilon, run.epsilon)]
    for name, value, saved in given:
        if value is not None and value != saved:
            raise RunError(f"--{name} {value:g} does not match the checkpoint ({name} {saved:g})")


def cmd_train(args: argparse.Namespace) -> None:
    """Train for ``--days`` days, from scratch or from ``--resume``, then write ``--out``."""
    checkpoint.check_writable(args.out)
    if args.resume is not None:
        run = checkpoint.load(args.resume)
        _verify_resume(run, args)
    else:
        run = start(
            args.fee, args.seed,
            DEFAULT_ALPHA if args.alpha is None else args.alpha,
            DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
    advance(run, args.days)
    checkpoint.save(run, args.out)
    print(f"trained {args.days} days ({run.days_trained} in total), saved to {args.out}")


def q_hash(q: np.ndarray) -> str:
    """SHA-256 of the Q table as little-endian float64 bytes (``-inf`` for illegal orders)."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Print one JSON object describing the greedy policy of a checkpoint."""
    run = checkpoint.load(args.file)
    params = shop_params(run.fee)
    policy = greedy_policy(run.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    report = {
        "days_trained": run.days_trained,
        "fee": run.fee,
        "seed": run.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": q_hash(run.q),
    }
    print(json.dumps(report, allow_nan=False))


def cmd_compare(args: argparse.Namespace) -> None:
    """Run value iteration, the order-up-to sweep and Q-learning, print one JSON object."""
    comparison = compare_strategies(
        shop_params(args.fee), GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
        update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    report = {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
              "optimum": comparison.optimum, "routes": comparison.rows()}
    if not all(math.isfinite(row["score_mean"]) for row in report["routes"]):
        raise RunError("a route produced a non-finite score")
    print(json.dumps(report, allow_nan=False))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (CheckpointError, RunError) as exc:
        print(f"{build_parser().prog}: error: {exc}", file=sys.stderr)
        return 1
    return 0
