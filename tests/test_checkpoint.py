"""Writing and reading checkpoints: exact round trip, and every way a file can be wrong."""

import json

import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import advance, start


@pytest.fixture
def run():
    r = start(200, 9, 0.5, 50.0, 0.2)
    advance(r, 230)
    return r


@pytest.fixture
def saved(run, tmp_path):
    path = tmp_path / "ck.json"
    checkpoint.save(run, path)
    return path


def rewrite(path, edit, *, fix_checksum=False):
    """Load the JSON of a checkpoint, let ``edit`` change it, write it back."""
    document = json.loads(path.read_text())
    edit(document)
    if fix_checksum:
        document["sha256"] = checkpoint._digest(document["body"])
    path.write_text(json.dumps(document))


def test_round_trip_is_exact(run, saved):
    back = checkpoint.load(saved)
    assert back.q.tobytes() == run.q.tobytes()  # -inf included
    assert back.visits.tobytes() == run.visits.tobytes()
    assert back.env.get_state() == run.env.get_state()
    assert back.agent_rng.bit_generator.state == run.agent_rng.bit_generator.state
    assert (back.fee, back.seed, back.alpha, back.half_life, back.epsilon, back.stock) == (
        run.fee, run.seed, run.alpha, run.half_life, run.epsilon, run.stock)
    assert back.days_trained == 230


def test_loaded_run_continues_like_the_original(run, saved):
    back = checkpoint.load(saved)
    advance(back, 170)
    advance(run, 170)
    assert back.q.tobytes() == run.q.tobytes()


def test_infinite_half_life_round_trips(tmp_path):
    r = start(0, 1, 0.5, float("inf"), 0.2)
    advance(r, 10)
    checkpoint.save(r, tmp_path / "c.json")
    assert checkpoint.load(tmp_path / "c.json").half_life == float("inf")


def test_same_run_gives_same_file_bytes(run, tmp_path):
    checkpoint.save(run, tmp_path / "a.json")
    checkpoint.save(run, tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError, match="cannot read"):
        checkpoint.load(tmp_path)


@pytest.mark.parametrize("keep", [0, 1, 50, 500, -20])
def test_truncated_file(saved, keep):
    data = saved.read_bytes()
    saved.write_bytes(data[:keep])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(saved)


@pytest.mark.parametrize("junk", [b"", b"hello", b"\xff\xfe\x00", b"[]", b"42", b"null", b"{}"])
def test_garbage(saved, junk):
    saved.write_bytes(junk)
    with pytest.raises(CheckpointError):
        checkpoint.load(saved)


def test_flipped_byte_is_caught_by_checksum(saved):
    text = saved.read_text()
    index = text.index('"q": "') + 20
    flipped = "A" if text[index] != "A" else "B"
    saved.write_text(text[:index] + flipped + text[index + 1:])
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(saved)


def test_other_format_version(saved):
    rewrite(saved, lambda d: d.update(version=2))
    with pytest.raises(CheckpointError, match="version 2"):
        checkpoint.load(saved)


def test_not_a_checkpoint(saved):
    rewrite(saved, lambda d: d.update(format="something else"))
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(saved)


def test_missing_field(saved):
    rewrite(saved, lambda d: d["body"].pop("q"), fix_checksum=True)
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(saved)


@pytest.mark.parametrize("field, value", [
    ("fee", -1), ("fee", 1.5), ("seed", -3), ("alpha", 0.0), ("alpha", 2), ("epsilon", 1.5),
    ("half_life", 0), ("days_trained", -1), ("days_trained", 231), ("stock", 3),
    ("q", "not base64!"), ("visits", "AAAA"),
])
def test_consistent_checksum_but_impossible_content(saved, field, value):
    rewrite(saved, lambda d: d["body"].update({field: value}), fix_checksum=True)
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(saved)


def test_save_does_not_touch_the_old_file_when_it_cannot_write(run, saved, tmp_path):
    before = saved.read_bytes()
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.save(run, tmp_path / "no_such_dir" / "ck.json")
    with pytest.raises(CheckpointError, match="directory"):
        checkpoint.save(run, tmp_path)
    assert saved.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ck.json"]


def test_save_leaves_no_temporary_file(run, tmp_path):
    checkpoint.save(run, tmp_path / "ck.json")
    assert [p.name for p in tmp_path.iterdir()] == ["ck.json"]

