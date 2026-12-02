# Contributing

This repository is part of [scarlett-kit](https://github.com/tickernelz/scarlett-kit): replacement console runtime DLLs and tools that let a retail Xbox Series build boot and run on a PC. Everything here is measured against the real binary first: a function either does the console's work through a real PC object or returns an honest failure with one log line. Help that keeps that rule is welcome, and so is help that proves a rule wrong.

## Build and test from a clean clone

The README's `03 / try it` section lists the prerequisites. The commands for this repository:

```sh
git clone https://github.com/tickernelz/scarlett-shaders.git
cd scarlett-shaders
python3 vectors.py
python3 -m unittest discover -s tests
```

`vectors.py` must report `fail=0` and the unit tests must be OK. The gates that need game data take its path as an argument; the README lists them.

## Checks every change must pass

Run these before you open a pull request; CI runs the same ones.

```sh
python3 vectors.py
python3 -m unittest discover -s tests
bash tools/check-file-size.sh
python3 tools/check-comments.py
git grep -inE 'zha[-_]?[0-9]{3,}'
```

`check-file-size.sh` fails a tracked file above 2000 lines unless it is listed in `.filesize-allow`, and warns above the 1000-line target. `check-comments.py` must end with `0 findings`. The task-id grep must print nothing; it exits 1 when the tree is clean.

## Evidence in a pull request

- Paste the command you ran and the number it printed, before and after the change.
- Never change a recorded number without the command that produced it.
- Regenerate a generated file with the command recorded next to it; never hand-edit it.
- Say what the run or measurement did, and how you knew.

## Code rules

- **No comments in source.** Intent lives in names and structure.
- **No bloated comments or docstrings.** A docstring or doc comment is one line, two only when a caller cannot use the symbol otherwise. No block of three or more comment lines outside a license header at the top of a file, no comment on every line or every function, and comment lines stay under 10% of the code lines of a file. `python3 tools/check-comments.py` enforces this in CI and `python3 tools/test_check_comments.py` holds its controls; a repository with third-party or generated code lists those paths in `.comments-allow`.
- **No fake success.** Never return success without the real object behind it; a failure returns an honest error and one log line.
- **Small files.** Keep every hand-written file under the 1,000-line target; the hard cap is 2,000 lines and CI fails above it.
- **One topic per pull request.** A split or a rename is its own change.
- **Conventional Commits**, imperative, under 72 characters; the body says why and how it was verified.
- **Branch named after the topic**, never after a ticket or a person.
- **English only** in code, docs, paths, branch names and commit messages.

## Where to start

The README's contributing section lists the open areas. If you want one, open an issue that says which and what you will measure first.
