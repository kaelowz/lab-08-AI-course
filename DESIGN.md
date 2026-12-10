# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| fee, seed, alpha, half-life, epsilon | Saved | They define the run. A resume must use the same ones, so they are compared with the command line. |
| Days trained (all sessions) | Saved | `evaluate` reports it; it also equals the sum of the visit counts, which is checked on load. |
| Q table (11 x 11, `-inf` for orders that do not fit) | Saved | It is the result of the learning. Stored as the raw float64 bytes, so every bit comes back. |
| Visit count of every (state, action) pair | Saved | The step size of the next update is `alpha / (1 + visits / half-life)`; without the counts a resume would use the wrong step. |
| State of the demand stream (the shop's generator) and the day of the current episode | Saved | The next day's demand must be the one a single long run would have seen; the episode day decides when the 100-day episode is cut. |
| State of the agent's own generator | Saved | The next exploration draw must continue the same stream. |
| Current stock | Saved | It is the state of the next day. It is also inside the shop state, and the two are checked against each other on load. |
| Shop parameters other than the fee | Recomputed | They are the defaults of `ShopParams`; the fee is the only thing the program changes. |
| Discount factor 0.95 | Recomputed (constant in the code) | It is the same for every run of the program. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They follow from the table. Storing them could only let them disagree with it. |

**Why not save only fee, seed and days, and replay them?** Replaying has two problems. The first is cost: resuming would have to redo every earlier day. Measured on this
machine, training 200000 days in one go took 4.0 s, while resuming that run for 100 more days
took 0.15 s, almost all of it start-up; replay would cost the full 4.0 s again plus the new days, and
more with every session. The second is that replay is only correct while the code
is exactly the same: if the learner functions, the defaults or the random stream of the numpy version
change, the replayed table silently differs from the one the user had before, and nothing notices.
A saved state stays valid whatever happened to the code, and it is checked on load.

## 2. Tools and storage

- **Checkpoint format**: one JSON file (version number, SHA-256 of the body, tables as base64 of
  float64 bytes). Considered: `numpy.savez` and `pickle`. JSON can be read and checked by eye, carries a
  version and the generator states naturally, and cannot run code when loaded (pickle can).
  `-inf` is not a JSON number, hence the base64 tables, which also make the round trip exact. The price is
  about a third more bytes than raw binary: the whole file is 3357 bytes.
- **Command line library**: `argparse` from the standard library. Considered: `click` and `typer`. The
  program has three small commands, so a dependency would add pinning and install work for no gain. Error
  messages were made one-liners by overriding `ArgumentParser.error`.
- **Test tool**: `pytest`. Considered: `unittest`. Parametrised tests and `tmp_path` keep the
  many "same test, different input" cases (resume split points, damaged files, bad arguments) short.
- **Dependency pinning**: `requirements.txt` with exact `==` versions, installed in a virtual environment
  on Python 3.12. Considered: `uv sync` with `uv.lock`. Both are allowed; plain pip needs nothing
  installed beyond Python, so anyone who clones the repository can follow the README.
- **CI**: GitHub Actions (`.github/workflows/ci.yml`), on every push and pull request: install the pins on
  Python 3.12, `ruff check`, `pytest`, and a train, resume, evaluate smoke run of the real command line.
  Considered: running tests only locally. The repository is on GitHub, so the workflow costs nothing and the
  result is visible on every commit.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | Exit 1, "checkpoint not found", no `--out` written | `test_missing_file`, `test_missing_checkpoint` |
| Checkpoint is a directory or unreadable | Exit 1, "cannot read checkpoint" | `test_directory_instead_of_file` |
| Checkpoint truncated, empty or not JSON | Exit 1, "is damaged" | `test_truncated_file`, `test_garbage`, `test_damaged_checkpoint` |
| One byte of the checkpoint changed | Exit 1, checksum mismatch | `test_flipped_byte_is_caught_by_checksum` |
| Other format name or version | Exit 1, names the version found and the one read | `test_other_format_version`, `test_not_a_checkpoint` |
| Checkpoint with a valid checksum but impossible content (out-of-range setting, wrong table, days that do not add up) | Exit 1, "is damaged" | `test_consistent_checksum_but_impossible_content`, `test_missing_field` |
| Argument missing, not a number, out of range, `nan` | Exit 2, one line naming the argument, no `--out` written | `test_out_of_range_argument`, `test_missing_required_argument`, `test_compare_rejects_bad_arguments` |
| Resume with a different fee, seed, alpha, half-life or epsilon | Exit 1, says which setting differs; old file untouched | `test_resume_with_other_settings`, `test_resume_failure_keeps_the_old_checkpoint_when_out_is_the_same_file` |
| `--out` in a missing directory, or a directory | Exit 1 before any training | `test_unwritable_output_leaves_nothing_behind`, `test_save_does_not_touch_the_old_file_when_it_cannot_write` |
| Crash or full disk while writing `--out` | The file is written to a temporary name and renamed, so an old checkpoint stays whole and no temporary file is left | `test_save_leaves_no_temporary_file` |

**Not handled:** a checkpoint that someone edited on purpose and then recomputed the checksum for (for
example, one Q value changed to another finite number) is accepted, because the content is still
consistent. The checksum finds accidents, not forgery. Catching it would need a signature made
with a secret key that the program keeps, which a program run from a public repository does not have.

## 4. AI-use declaration

Tool: Claude (Anthropic, model Claude Sonnet 5.5) in its agent mode in a chat session, at the
student's request.

What it produced: everything in this repository that is not the supplied template. That is
`shoplearn/` (`learners.py`, `training.py`, `checkpoint.py`, `settings.py`, `cli.py`,
`__main__.py`), `tests/`, `.github/workflows/ci.yml`, `requirements.txt`, `pyproject.toml`, this `README.md`
and this file. The commits were made in the order of the history. The three learner functions in
`learners.py` were written fresh to the Lab 07 signatures. The numbers quoted in this file
(4.0 s, 0.15 s, 3357 bytes) were printed by the program and by `time` on the machine where the
work was done. `lab08_core.py` is the supplied file, unchanged.

The student is responsible for the submission, has to be able to explain every line, and has to
check the claims above against the code before handing it in.
