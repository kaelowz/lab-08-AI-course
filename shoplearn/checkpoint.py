"""Saving and loading a ``Run``.

File format (version 1): one JSON object ::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "body": {...}}

``body`` holds the settings, the day count, the stock, the demand stream and agent stream states
as the generators report them, and the two tables. A table is stored as the base64 of its
little-endian float64 bytes, so every value (``-inf`` included) comes back bit for bit; JSON
numbers would not carry ``-inf``. ``sha256`` is the hash of the canonical text of ``body``: a
truncated or edited file does not match it.

Loading checks everything it can: format name, version, checksum, types, ranges, the shape and
legality pattern of the tables, and that the visit counts add up to the days trained. Whatever
is wrong becomes a ``CheckpointError`` with a short message.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn import settings
from shoplearn.training import Run, shop_params

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint cannot be read or written; the message says why, in one line."""


def _encode_table(table: np.ndarray) -> str:
    raw = np.ascontiguousarray(table, dtype="<f8").tobytes()
    return base64.b64encode(raw).decode("ascii")


def _decode_table(text: object, shape: tuple[int, int], name: str) -> np.ndarray:
    if not isinstance(text, str):
        raise ValueError(f"{name} is not a string")
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError(f"{name} is not valid base64") from exc
    if len(raw) != shape[0] * shape[1] * 8:
        raise ValueError(f"{name} has {len(raw)} bytes, expected {shape[0] * shape[1] * 8}")
    return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float64)


def _digest(body: dict[str, Any]) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _body(run: Run) -> dict[str, Any]:
    return {
        "fee": run.fee,
        "seed": run.seed,
        "alpha": run.alpha,
        "half_life": "inf" if run.half_life == float("inf") else run.half_life,
        "epsilon": run.epsilon,
        "days_trained": run.days_trained,
        "stock": run.stock,
        "q": _encode_table(run.q),
        "visits": _encode_table(run.visits),
        "env": run.env.get_state(),
        "agent_rng": run.agent_rng.bit_generator.state,
    }


def dumps(run: Run) -> str:
    """The text of the checkpoint file for ``run``."""
    body = _body(run)
    document = {"format": FORMAT, "version": VERSION, "sha256": _digest(body), "body": body}
    return json.dumps(document, sort_keys=True, indent=1, allow_nan=False) + "\n"


def check_writable(path: Path) -> None:
    """Fail early (before any training) if ``path`` cannot be written."""
    if path.is_dir():
        raise CheckpointError(f"cannot write {path}: it is a directory")
    if not path.parent.is_dir():
        raise CheckpointError(f"cannot write {path}: directory {path.parent} does not exist")


def save(run: Run, path: Path) -> None:
    """Write ``run`` to ``path`` atomically: the old file stays intact if anything goes wrong."""
    check_writable(path)
    text = dumps(run)
    tmp_name = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except OSError as exc:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)
        raise CheckpointError(f"cannot write {path}: {exc.strerror or exc}") from exc


def _restore(body: dict[str, Any]) -> Run:
    fee = settings.check_fee(body["fee"])
    seed = settings.check_seed(body["seed"])
    alpha = settings.check_alpha(body["alpha"])
    raw_half_life = body["half_life"]
    half_life = settings.check_half_life(
        float("inf") if raw_half_life == "inf" else raw_half_life)
    epsilon = settings.check_epsilon(body["epsilon"])
    days = settings.check_days_trained(body["days_trained"])
    params = shop_params(fee)
    mask = legal_mask(params)
    q = _decode_table(body["q"], mask.shape, "q")
    visits = _decode_table(body["visits"], mask.shape, "visits")
    if np.isnan(q).any() or not np.isfinite(q[mask]).all() or not (q[~mask] == -np.inf).all():
        raise ValueError("q must be finite for legal orders and -inf for the others")
    if not np.isfinite(visits).all() or (visits < 0).any() or (visits != np.floor(visits)).any():
        raise ValueError("visits must be non-negative whole numbers")
    if visits[~mask].any() or visits.sum() != days:
        raise ValueError("visit counts do not add up to the days trained")
    env = InventoryEnv(params)
    env.set_state(body["env"])
    stock = body["stock"]
    if isinstance(stock, bool) or not isinstance(stock, int) or stock != env.get_state()["stock"]:
        raise ValueError("stock does not match the saved shop")
    if env.get_state()["day"] != days % params.horizon or env.get_state()["rng"] is None:
        raise ValueError("saved shop is not at the day the day count implies")
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = body["agent_rng"]
    return Run(fee, seed, alpha, half_life, epsilon, days, q, visits, env, agent_rng, stock)


def load(path: Path) -> Run:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, unreadable, damaged, or of a version this
            program does not read.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint not found: {path}") from exc
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror or exc}") from exc
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise CheckpointError(f"{path} is damaged: it is not a complete checkpoint file") from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    version = document.get("version")
    if isinstance(version, bool) or version != VERSION:
        raise CheckpointError(
            f"{path} has format version {version!r}; this program reads version {VERSION}")
    body = document.get("body")
    try:
        if not isinstance(body, dict) or document.get("sha256") != _digest(body):
            raise ValueError("checksum does not match")
        return _restore(body)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"{path} is damaged: {exc}") from exc
