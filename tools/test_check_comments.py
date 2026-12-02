#!/usr/bin/env python3
"""Positive and negative controls for check-comments.py."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "check-comments.py"

FAILING = {
    "block.c": ("int a;\n// one\n// two\n// three\nint b;\n", "comment-block"),
    "star_block.c": ("int a;\n/* one\n   two\n   three */\nint b;\n", "comment-block"),
    "block.sh": ("#!/bin/sh\necho a\n# one\n# two\n# three\necho b\n", "comment-block"),
    "docstring.py": ('def f():\n    """One.\n\n    Three.\n    """\n    return 1\n', "docstring"),
    "doc.rs": ("/// One.\n/// Two.\n/// Three.\nfn f() {}\n", "docstring"),
    "javadoc.cpp": ("/**\n * One.\n */\nint f();\n", "docstring"),
    "every_line.py": ("a = 1  # set a\nb = 2  # set b\nc = 3  # set c\n", "trailing-comments"),
    "every_line.c": ("int a; // a\nint b; // b\nint c; // c\n", "trailing-comments"),
    "mixed.rs": ("/// a\n/// b\n// c\nfn f() {}\n", "comment-block"),
    "mixed.py": ('def f():\n    """One.\n    Two."""\n    # three\n    return 1\n', "comment-block"),
    "doc_pairs.c": ("/** one */\n/** two */\n// three\nint a;\n", "comment-block"),
    "fake_header.c": ("// compute f(c) here\n// then g\n// then h\nint a;\n", "comment-block"),
    "license_word.c": ("// the license field\n// a\n// b\nint a;\n", "comment-block"),
    "late_license.c": ("// One.\n// Two.\n// See the license.\nint a;\n", "comment-block"),
    "arithmetic.sh": ("#!/bin/sh\nx=$((a<<b))\n# one\n# two\n# three\necho $x\n", "comment-block"),
    "broken.py": ("def f(:\n    return 1\n", "parse-error"),
    "dense.c": ("".join(f"int v{i};\n" + ("// note\n" if i % 8 == 0 else "") for i in range(60)), "comment-density"),
}

PASSING = {
    "license.c": "// SPDX-License-Identifier: MIT\n// Copyright 2026 The authors\nint a;\n",
    "license_long.c": "/*\n * Copyright 2026 The authors\n * Licensed under the Apache License, Version 2.0.\n */\nint a;\n",
    "shebang.sh": "#!/bin/sh\n# One.\n# Two.\necho a\n",
    "one_line.py": 'def f():\n    """Return one."""\n    return 1\n',
    "two_line.rs": "/// One.\n/// Two.\nfn f() {}\n",
    "two_trailing.c": "int a; // a\nint b; // b\nint c;\n",
    "strings.rs": "fn f<'a>(x: &'a str) -> char {\n    let s = \"// a\";\n    let r = r#\"/* b */\"#;\n    let t = \"/// c\";\n    '/'\n}\n",
    "strings.cpp": "const char *a = \"// a\";\nconst char *b = R\"x(// b)x\";\nconst char *c = \"/* c */\";\nint d = '/';\n",
    "shell.sh": "#!/bin/sh\necho \"$#\" ${#a} '# x'\ncat <<'EOF'\n# one\n# two\n# three\nEOF\necho $'# y'\n",
    "escaped_heredoc.sh": "#!/bin/sh\ncat <<\\EOF\n# one\n# two\n# three\nEOF\n",
    "pragma.py": "import a  # noqa\nimport b  # noqa\nimport c  # noqa\n",
    "allowed.c": "int a;\n// one\n// two\n// three\n",
}


def run(tmp, name, text, allow=""):
    (tmp / name).write_text(text)
    (tmp / "allow").write_text(allow)
    return subprocess.run(
        [sys.executable, str(CHECKER), "--allow", "allow", name],
        cwd=tmp,
        capture_output=True,
        text=True,
    )


class CheckComments(unittest.TestCase):
    def test_bloat_fails(self):
        with tempfile.TemporaryDirectory() as d:
            for name, (text, rule) in FAILING.items():
                with self.subTest(name=name):
                    result = run(Path(d), name, text)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(f"{name}:", result.stdout)
                    self.assertIn(f": {rule}: ", result.stdout)

    def test_allowed_shapes_pass(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text in PASSING.items():
                with self.subTest(name=name):
                    allow = "allowed.c\n" if name == "allowed.c" else ""
                    result = run(Path(d), name, text, allow)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
