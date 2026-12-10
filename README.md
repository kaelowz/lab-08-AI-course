# shoplearn: a shop learner that remembers

A tabular Q-learning agent for a one-product inventory shop (the shop of Lab 07, Reinforcement
Learning, Narxoz University), packaged as a program. It can learn for a while, save what it
learned to a checkpoint file, and **continue in a later session exactly where it stopped**:
training A days and then B more days gives the same table, bit for bit, as training A + B days
at once, and the second session does not replay the first.

The discount factor is 0.95 everywhere. Design decisions are in [DESIGN.md](DESIGN.md).

## Requirements

* Python 3.12 and git
* the packages in `requirements.txt` (exact versions: numpy, pytest, ruff)

## Install

From a fresh clone, in the repository root:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root with the environment active.

## Use

### Train and evaluate

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 1 --out run.json
python -m shoplearn evaluate run.json
```

`evaluate` prints one JSON object: `days_trained`, `fee`, `seed`, `score` (exact discounted
return of the greedy policy of the table), `optimum` (value iteration), `regret`
(`optimum - score`), `policy` (the order for stock 0..10) and `q_sha256` (a hash of the table).

### Continue a run in a later session

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 1 --resume run.json --out run.json
```

`--fee` and `--seed` must be repeated and must match the file. `--alpha`, `--half-life` and
`--epsilon` may be left out (the saved values apply); if given they must match. `--out` may be
the file you resume from.

### Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 5
```

Runs the order-up-to sweep, value iteration and Q-learning (seeds 0 to 4) and prints one JSON
object with one entry per route.

### Arguments of `train`

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee | integer >= 0 | required |
| `--days` | days to train in this run | integer >= 1 | required |
| `--seed` | seed of the run | integer >= 0 | required |
| `--out` | checkpoint file to write | a path | required |
| `--resume` | checkpoint file to continue from | an existing checkpoint | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life, in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

### When something is wrong

A missing, damaged or wrong-version checkpoint, an argument that is missing or out of range, a
resume whose settings differ from the file, or an output path that cannot be written, gives a
one-line message on standard error and a non-zero exit code (1 for a problem with a file or a
resume, 2 for a bad command line). No traceback is printed and `--out` is not written.

## Test

```bash
pytest          # all tests, about 15 seconds
ruff check .    # lint
```

GitHub Actions runs `ruff`, `pytest` and a train, resume, evaluate smoke run on every push
(`.github/workflows/ci.yml`).

## Layout

```
lab08_core.py          the supplied shop and harness (unchanged)
shoplearn/
  learners.py          bellman_backup, epsilon_greedy, q_update
  training.py          the Q-learning loop as a Run that can be continued
  checkpoint.py        saving and loading a Run (JSON, version 1, checksum)
  settings.py          validation of fee, days, seed, alpha, half-life, epsilon
  cli.py, __main__.py  the command line
tests/                 pytest tests
DESIGN.md              what is saved and why, tool choices, failures, AI use
```
