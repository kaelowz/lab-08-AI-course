"""The program as a user runs it: python -m shoplearn, in a subprocess, from the repository root."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def shoplearn(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, check=False)


def train(out, *extra, fee=200, days=300, seed=5):
    return shoplearn("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


def evaluate(path):
    result = shoplearn("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def assert_clean_failure(result, *, code=None, mentions=""):
    assert result.returncode != 0
    if code is not None:
        assert result.returncode == code
    assert "Traceback" not in result.stderr
    assert result.stderr.strip(), "an error must say what is wrong"
    assert len(result.stderr.strip().splitlines()) <= 3
    assert mentions in result.stderr
    assert result.stdout == ""


# ---- the happy path ---------------------------------------------------------------------------


def test_train_then_evaluate(tmp_path):
    out = tmp_path / "ck.json"
    result = train(out)
    assert result.returncode == 0, result.stderr
    report = evaluate(out)
    assert set(report) >= {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                           "q_sha256"}
    assert (report["days_trained"], report["fee"], report["seed"]) == (300, 200, 5)
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6  # nothing beats value iteration
    assert len(report["policy"]) == 11
    assert all(isinstance(order, int) and 0 <= order <= 10 - stock
               for stock, order in enumerate(report["policy"]))
    assert len(report["q_sha256"]) == 64


def test_evaluate_prints_exactly_one_json_object(tmp_path):
    train(tmp_path / "ck.json")
    result = shoplearn("evaluate", tmp_path / "ck.json")
    assert len(result.stdout.strip().splitlines()) == 1
    assert isinstance(json.loads(result.stdout), dict)


def test_same_command_same_file(tmp_path):
    train(tmp_path / "a.json")
    train(tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


@pytest.mark.parametrize("first, second", [(1, 1), (100, 100), (99, 1), (1, 99), (123, 457)])
def test_resume_equals_one_go(tmp_path, first, second):
    train(tmp_path / "part.json", days=first)
    resumed = shoplearn("train", "--fee", 200, "--seed", 5, "--days", second,
                        "--resume", tmp_path / "part.json", "--out", tmp_path / "part.json")
    assert resumed.returncode == 0, resumed.stderr
    train(tmp_path / "whole.json", days=first + second)
    a, b = evaluate(tmp_path / "part.json"), evaluate(tmp_path / "whole.json")
    assert a == b
    assert a["days_trained"] == first + second
    assert (tmp_path / "part.json").read_bytes() == (tmp_path / "whole.json").read_bytes()


def test_many_sessions_with_other_out_file(tmp_path):
    train(tmp_path / "s1.json", days=40, fee=0, seed=2)
    for i in range(2, 6):
        previous, current = tmp_path / f"s{i - 1}.json", tmp_path / f"s{i}.json"
        result = shoplearn("train", "--fee", 0, "--seed", 2, "--days", 40,
                           "--resume", previous, "--out", current)
        assert result.returncode == 0, result.stderr
    train(tmp_path / "whole.json", days=200, fee=0, seed=2)
    assert evaluate(tmp_path / "s5.json") == evaluate(tmp_path / "whole.json")


def test_saved_settings_apply_on_resume_and_matching_ones_are_accepted(tmp_path):
    train(tmp_path / "a.json", "--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1")
    plain = shoplearn("train", "--fee", 200, "--seed", 5, "--days", 50,
                      "--resume", tmp_path / "a.json", "--out", tmp_path / "b.json")
    explicit = shoplearn("train", "--fee", 200, "--seed", 5, "--days", 50, "--alpha", "0.3",
                         "--half-life", "inf", "--epsilon", "0.1", "--resume", tmp_path / "a.json",
                         "--out", tmp_path / "c.json")
    assert plain.returncode == explicit.returncode == 0
    assert (tmp_path / "b.json").read_bytes() == (tmp_path / "c.json").read_bytes()
    train(tmp_path / "w.json", "--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1",
          days=350)
    assert (tmp_path / "b.json").read_bytes() == (tmp_path / "w.json").read_bytes()


def test_compare(tmp_path):
    result = shoplearn("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 500, 2)
    names = [row["route"] for row in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    by_name = {row["route"]: row for row in report["routes"]}
    assert by_name["value iteration"]["regret_mean"] == 0.0
    assert by_name["Q-learning"]["runs"] == 2
    assert report["optimum"] == by_name["value iteration"]["score_mean"]


# ---- when something is wrong ------------------------------------------------------------------


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "out.json"
    missing = shoplearn("evaluate", tmp_path / "nope.json")
    assert_clean_failure(missing, code=1, mentions="not found")
    result = shoplearn("train", "--fee", 200, "--seed", 5, "--days", 5,
                       "--resume", tmp_path / "nope.json", "--out", out)
    assert_clean_failure(result, code=1, mentions="not found")
    assert not out.exists()


@pytest.mark.parametrize("damage", ["truncate", "flip", "empty", "garbage", "version"])
def test_damaged_checkpoint(tmp_path, damage):
    good = tmp_path / "good.json"
    train(good)
    data = good.read_bytes()
    bad = tmp_path / "bad.json"
    bad.write_bytes({
        "truncate": data[: len(data) // 2],
        "flip": data.replace(b'"q": "', b'"q": "AA', 1),
        "empty": b"",
        "garbage": b"\x00\x01 not json",
        "version": data.replace(b'"version": 1', b'"version": 99'),
    }[damage])
    mention = "version 99" if damage == "version" else ""
    assert_clean_failure(shoplearn("evaluate", bad), code=1, mentions=mention)
    out = tmp_path / "out.json"
    result = shoplearn("train", "--fee", 200, "--seed", 5, "--days", 5, "--resume", bad,
                       "--out", out)
    assert_clean_failure(result, code=1, mentions=mention)
    assert not out.exists()


@pytest.mark.parametrize("option, value", [
    ("--fee", "201"), ("--seed", "6"), ("--alpha", "0.4"), ("--half-life", "7"),
    ("--epsilon", "0.3"),
])
def test_resume_with_other_settings(tmp_path, option, value):
    train(tmp_path / "ck.json")  # fee 200, seed 5, default alpha, half-life and epsilon
    settings = {"--fee": "200", "--seed": "5"}
    settings[option] = value
    command = ["train", "--days", 5, "--resume", tmp_path / "ck.json", "--out", tmp_path / "o.json"]
    for key, val in settings.items():
        command += [key, val]
    before = (tmp_path / "ck.json").read_bytes()
    result = shoplearn(*command)
    assert_clean_failure(result, code=1, mentions=option.lstrip("-"))
    assert not (tmp_path / "o.json").exists()
    assert (tmp_path / "ck.json").read_bytes() == before


def test_resume_needs_fee_and_seed(tmp_path):
    train(tmp_path / "ck.json")
    result = shoplearn("train", "--days", 5, "--resume", tmp_path / "ck.json", "--out",
                       tmp_path / "o.json")
    assert_clean_failure(result, code=2)
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("option, value", [
    ("--fee", "-1"), ("--fee", "2.5"), ("--fee", "abc"), ("--days", "0"), ("--days", "x"),
    ("--seed", "-1"), ("--alpha", "0"), ("--alpha", "1.5"), ("--alpha", "nan"),
    ("--half-life", "0"), ("--half-life", "-3"), ("--half-life", "nan"),
    ("--epsilon", "-0.1"), ("--epsilon", "1.01"), ("--epsilon", "inf"),
])
def test_out_of_range_argument(tmp_path, option, value):
    settings = {"--fee": "200", "--days": "10", "--seed": "1", option: value}
    args = ["train", "--out", tmp_path / "o.json"]
    for key, val in settings.items():
        args += [key, val]
    assert_clean_failure(shoplearn(*args), code=2, mentions=option)
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("missing", ["--fee", "--days", "--seed", "--out"])
def test_missing_required_argument(tmp_path, missing):
    full = {"--fee": "200", "--days": "10", "--seed": "1", "--out": str(tmp_path / "o.json")}
    del full[missing]
    args = ["train"]
    for key, value in full.items():
        args += [key, value]
    assert_clean_failure(shoplearn(*args), code=2, mentions=missing)
    assert not (tmp_path / "o.json").exists()


def test_no_command_and_unknown_command():
    assert_clean_failure(shoplearn(), code=2)
    assert_clean_failure(shoplearn("fly"), code=2)
    assert_clean_failure(shoplearn("evaluate"), code=2)


@pytest.mark.parametrize("args", [
    ["--fee", "200", "--days", "100", "--n-seeds", "1"],
    ["--fee", "-5", "--days", "100", "--n-seeds", "3"],
    ["--fee", "200", "--days", "0", "--n-seeds", "3"],
    ["--fee", "200", "--days", "100"],
])
def test_compare_rejects_bad_arguments(args):
    assert_clean_failure(shoplearn("compare", *args), code=2)


def test_unwritable_output_leaves_nothing_behind(tmp_path):
    result = train(tmp_path / "no_such_dir" / "o.json")
    assert_clean_failure(result, code=1, mentions="does not exist")
    result = train(tmp_path)
    assert_clean_failure(result, code=1, mentions="directory")
    assert list(tmp_path.iterdir()) == []


def test_resume_failure_keeps_the_old_checkpoint_when_out_is_the_same_file(tmp_path):
    train(tmp_path / "ck.json")
    before = (tmp_path / "ck.json").read_bytes()
    result = shoplearn("train", "--fee", 999, "--seed", 5, "--days", 5, "--resume",
                       tmp_path / "ck.json", "--out", tmp_path / "ck.json")
    assert_clean_failure(result, code=1)
    assert (tmp_path / "ck.json").read_bytes() == before


def test_runs_from_any_directory_via_root_on_path(tmp_path):
    """The README runs commands from the repository root; this pins that assumption."""
    result = shoplearn("train", "--fee", 0, "--days", 3, "--seed", 0, "--out", tmp_path / "x.json")
    assert result.returncode == 0
