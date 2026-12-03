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

A repository that builds DLLs must produce the same sha256 twice. Every command must pass, and the README lists the expected numbers.

## Checks every change must pass

Run these before you open a pull request; CI runs the same ones.

```sh
python3 vectors.py
python3 -m unittest discover -s tests
bash tools/check-file-size.sh
python3 tools/check-comments.py
bash tools/check-task-ids.sh .
ruff check --select F821 lift evaluate vectors.py tests
```

`check-file-size.sh` fails a tracked file above 2000 lines unless it is listed in `.filesize-allow`, and warns above the 1000-line target. `check-comments.py` must end with `0 findings`. `check-task-ids.sh` must print nothing and exit 0. `ruff check --select F821` must report no undefined names, which no vector catches on its own.

## Evidence in a pull request

- Paste the command you ran and the number it printed, before and after the change.
- Never change a recorded number without the command that produced it.
- Regenerate a generated file with the command recorded next to it; never hand-edit it.
- Say what the run or measurement did, and how you knew.
The `pr-format` job in `.github/workflows/pr.yml` checks the title and body every time a pull request opens, gets new commits, or has its title or body edited. It fails when:

- the title is not a Conventional Commit (`type(scope): subject`, at most 72 characters) or carries an internal task or milestone code;
- a template section is missing, empty, or still holds the template text;
- `Why` has no sentence that gives the reason;
- `How it was verified` holds no evidence;
- a checklist item is removed, or left unticked without the reason after it;
- the title or body is not English.

Evidence the job accepts: a command with its output in a code block, or with the result after `#` on the same line; a command in backticks followed by what it printed; a before and after number; a test name; a link to a CI run or log. "Tested locally" alone fails. Check a draft with `python3 tools/check-pr.py --title '<title>' --body-file body.md`; `python3 tools/test_check_pr.py` holds its controls.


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
