#!/usr/bin/env python3
"""Positive and negative controls for check-pr.py."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "check-pr.py"
TEMPLATE = Path(__file__).resolve().parent.parent / ".github" / "pull_request_template.md"
TASK = "Z" + "HA-999"
MILESTONE = "M" + "1b"
LOCAL_WORDS = "y" + "ang " + "tid" + "ak"

TITLE = "fix(heap): round every allocation up to the console page size"
WHAT = "The heap allocator now rounds every request up to the 64 KiB page size the console uses."
WHY = "Two titles crashed on their first allocation because the returned block was not page aligned."
FENCED = "```sh\n$ bash test.sh\nRESULT: ALL PASSED\n$ bash build.sh && bash build.sh\nsha256 identical\n```"
ANNOTATED = "```\npython3 tools/check-comments.py   # 0 findings\nbash tools/check-task-ids.sh .   # no output, exit 0\n```"
LINKED = (
    "CI run https://github.com/tickernelz/scarlett-xmem/actions/runs/123456 is green. "
    "Allocation failures before: 14 per boot, after: 0."
)
INLINE = "`bash test.sh` printed RESULT: ALL PASSED and `python3 tools/check-comments.py` printed 0 findings."
TEST_NAMED = "The new test_rounds_to_page_size covers the 1-byte and 65537-byte requests."
COMMANDS_ONLY = "```sh\nbash test.sh\nbash build.sh\n```"


def labels():
    return [
        line.split("]", 1)[1].strip()
        for line in TEMPLATE.read_text().splitlines()
        if line.lstrip().startswith("- [")
    ]


def checklist(unticked=None, drop=None):
    lines = []
    for label in labels():
        if label == drop:
            continue
        if unticked and label in unticked:
            lines.append(f"- [ ] {label}{unticked[label]}")
        else:
            lines.append(f"- [x] {label}")
    return "\n".join(lines)


def body(what=WHAT, why=WHY, verified=FENCED, items=None, skip=()):
    parts = {
        "What changes": what,
        "Why": why,
        "How it was verified": verified,
        "Checklist": checklist() if items is None else items,
    }
    return "\n\n".join(f"## {name}\n\n{text}" for name, text in parts.items() if name not in skip) + "\n"


def run(title, text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "body.md"
        path.write_bytes(text.encode())
        return subprocess.run(
            [sys.executable, str(CHECKER), "--title", title, "--body-file", str(path)],
            capture_output=True,
            text=True,
        )


PASSING = {
    "fenced command and output": (TITLE, body()),
    "annotated commands": ("ci: fail on bloated comments", body(verified=ANNOTATED)),
    "run link and before after": ("perf(heap)!: drop the second lookup", body(verified=LINKED)),
    "inline command with result": ("docs: link the submodule documents", body(verified=INLINE)),
    "test name": ("test(heap): cover the page rounding", body(verified=TEST_NAMED)),
    "unticked with reason": (
        TITLE,
        body(items=checklist({"Two identical builds where the repository builds DLLs": ": no DLL is built here"})),
    ),
    "crlf line endings": (TITLE, body().replace("\n", "\r\n")),
}

FAILING = {
    "title not conventional": ("Round every allocation up", body(), "title-format"),
    "title empty": ("", body(), "title-format"),
    "title too long": ("fix(heap): " + "round " * 12, body(), "title-length"),
    "title task id": (f"fix(heap): round allocations for {TASK}", body(), "task-id"),
    "title milestone": (f"feat(graphics): finish the {MILESTONE} swap chain", body(), "task-id"),
    "body task id": (TITLE, body(what=f"{WHAT} Tracked in {TASK}."), "task-id"),
    "empty body": (TITLE, "", "section-missing"),
    "section missing": (TITLE, body(skip=("Why",)), "section-missing"),
    "section empty": (TITLE, body(why="<!-- left as it was -->"), "section-empty"),
    "placeholder left": (TITLE, None, "placeholder"),
    "why without reason": (TITLE, body(why="See logs."), "why-reason"),
    "tested locally": (TITLE, body(verified="Tested locally, works fine."), "evidence"),
    "commands without output": (TITLE, body(verified=COMMANDS_ONLY), "evidence"),
    "unticked without reason": (TITLE, body(items=checklist({"Docs updated": ""})), "checklist-reason"),
    "item removed": (TITLE, body(items=checklist(drop="English only")), "checklist-removed"),
    "no checklist items": (TITLE, body(items="All done."), "checklist-removed"),
    "not english": (TITLE, body(what=f"{WHAT} Ini {LOCAL_WORDS} benar."), "language"),
}


def placeholder_body():
    text = TEMPLATE.read_text()
    start = text.index("## Why")
    comment = text[text.index("<!--", start) : text.index("-->", start) + 3]
    return body(why=comment[4:-3].strip())


class CheckPullRequest(unittest.TestCase):
    def test_complete_bodies_pass(self):
        for name, (title, text) in PASSING.items():
            with self.subTest(name):
                result = run(title, text)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("0 findings", result.stdout)

    def test_each_rule_fails(self):
        for name, (title, text, rule) in FAILING.items():
            with self.subTest(name):
                result = run(title, placeholder_body() if text is None else text)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f"{rule}:", result.stdout)

    def test_unedited_template_fails(self):
        result = run(TITLE, TEMPLATE.read_text())
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("section-empty:", result.stdout)
        self.assertIn("checklist-reason:", result.stdout)

    def test_long_space_runs_finish_quickly(self):
        text = body() + "## a" + " " * 20000 + "b\n- [x] a" + " " * 60000 + "b\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "body.md"
            path.write_text(text)
            result = subprocess.run(
                [sys.executable, str(CHECKER), "--title", TITLE, "--body-file", str(path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_body_from_environment(self):
        result = subprocess.run(
            [sys.executable, str(CHECKER)],
            env={"PR_TITLE": TITLE, "PR_BODY": body(), "PATH": ""},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
