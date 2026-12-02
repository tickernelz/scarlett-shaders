# Contributing

## Checks to run before opening a pull request

    python3 vectors.py
    python3 -m unittest discover -s tests
    python3 tools/check-comments.py
    git grep -inE 'zha[-_]?[0-9]{3,}'

The first three must pass. The last must print nothing and exit 1. The same checks run in CI.

## Evidence in a pull request

- Paste the command you ran and the number it printed, before and after the change.
- Put new files under `evidence/<topic-words>/`, named after what they prove, never after a ticket.
- Do not hand-edit generated JSON such as `compute_binding_plan.json`; regenerate it with the command in its
  `generator` field and commit the result.
- Never change a recorded number without the command that produced it. If a rename touches evidence paths, the
  file bytes stay identical.

## File size

Keep every hand-written file under 1,000 lines. CI fails source and docs above 2,000 lines. Generated JSON such as
compute_binding_plan.json is exempt.

## Style

- No comments in source. Intent lives in names and structure.
- **No bloated comments or docstrings.** A docstring or doc comment is one line, two only when a caller cannot use the symbol otherwise. No block of three or more comment lines outside a license header at the top of a file, no comment on every line or every function, and comment lines stay under 10% of the code lines of a file. `python3 tools/check-comments.py` enforces this in CI and `python3 tools/test_check_comments.py` holds its controls; a repository with third-party or generated code lists those paths in `.comments-allow`.
- English only, in code, docs, paths, branch names and commit messages.
- One feature per pull request, with a subject in Conventional Commits form.
