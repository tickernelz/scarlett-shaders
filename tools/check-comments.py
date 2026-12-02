#!/usr/bin/env python3
"""Fail on comment blocks, long docstrings and comment-heavy files in hand-written source."""

import argparse
import ast
import fnmatch
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

C_LIKE = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".inc", ".hlsl", ".rs"}
SHELL = {".sh", ".bash"}
PYTHON = {".py"}

MAX_BLOCK = 2
MAX_DOC = 2
MAX_TRAILING = 2
MAX_DENSITY = 0.10
DENSITY_MIN_CODE = 50

PRAGMA = re.compile(
    r"NOLINT|noqa|type:\s*ignore|clang-format|pylint:|pyright:|mypy:|shellcheck\s|"
    r"rustfmt::|fmt:\s*(off|on|skip)|-\*-|coding[:=]|vim:"
)
LICENSE = re.compile(
    r"SPDX-License-Identifier|Copyright|Licensed under|\b[A-Z][A-Za-z.-]* License\b|LICENSE|"
    r"Permission is hereby granted"
)
RAW_RUST = re.compile(r'b?r(#*)"')
RAW_CPP = re.compile(r'(?:u8|[uUL])?R"([^ ()\\\t\n]{0,16})\(')
CHAR_RUST = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]{1,6}\}|.)|[^\\'\n])'")
CHAR_C = re.compile(r"'(?:\\.|[^\\'\n])*'")
SHELL_SHEBANG = re.compile(r"#![^\n]*\b(?:ba|da|k|z)?sh\b")
HEREDOC = re.compile(r"<<(-?)[ \t]*(\\?)(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\3")


class Scan:
    def __init__(self):
        self.code = set()
        self.notes = {}

    def note(self, line, text, doc):
        old = self.notes.get(line)
        if old:
            self.notes[line] = (old[0], old[1] or doc)
        else:
            self.notes[line] = (text.strip(), doc)

    def mark(self, first, last):
        self.code.update(range(first, last + 1))


def scan_c(text, rust):
    s = Scan()
    i, n, line = 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in " \t\r\f\v":
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            body = text[i:j]
            s.note(line, body, body.startswith(("///", "//!")) and not body.startswith("////"))
            i = j
            continue
        if text.startswith("/*", i):
            doc = text.startswith(("/**", "/*!"), i) and not text.startswith(("/**/", "/***"), i)
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("*/", j):
                    depth -= 1
                    j += 2
                elif rust and text.startswith("/*", j):
                    depth += 1
                    j += 2
                else:
                    j += 1
            parts = text[i:j].split("\n")
            for k, part in enumerate(parts):
                s.note(line + k, part, doc)
            line, i = line + len(parts) - 1, j
            continue
        ident_before = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
        raw = None if ident_before else (RAW_RUST if rust else RAW_CPP).match(text, i)
        if raw:
            close = ('"' + raw.group(1)) if rust else (")" + raw.group(1) + '"')
            j = text.find(close, raw.end())
            j = n if j < 0 else j + len(close)
            last = line + text.count("\n", i, j)
            s.mark(line, last)
            line, i = last, j
            continue
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            last = line + text.count("\n", i, j)
            s.mark(line, last)
            line, i = last, j
            continue
        if c == "'":
            m = (CHAR_RUST if rust else CHAR_C).match(text, i)
            s.code.add(line)
            i = m.end() if m else i + 1
            continue
        s.code.add(line)
        i += 1
    return s


def scan_shell(text):
    s = Scan()
    quote = None
    pending = []
    heredoc = None
    for ln, raw in enumerate(text.split("\n"), 1):
        if heredoc:
            s.code.add(ln)
            word, dash = heredoc
            if (raw.lstrip("\t") if dash else raw) == word:
                heredoc = pending.pop(0) if pending else None
            continue
        if ln == 1 and raw.startswith("#!"):
            continue
        i = 0
        while i < len(raw):
            c = raw[i]
            if quote:
                s.code.add(ln)
                if c == "\\" and quote != "'":
                    i += 2
                    continue
                if c == ("'" if quote == "$" else quote):
                    quote = None
                i += 1
                continue
            if c in " \t\r":
                i += 1
                continue
            if c == "#" and (i == 0 or raw[i - 1] in " \t;|&()"):
                s.note(ln, raw[i:], False)
                break
            s.code.add(ln)
            if c == "\\":
                i += 2
                continue
            if c == "$" and raw.startswith("$'", i):
                quote = "$"
                i += 2
                continue
            if c in "'\"\x60":
                quote = c
                i += 1
                continue
            arithmetic = raw.count("((", 0, i) > raw.count("))", 0, i)
            if c == "<" and raw.startswith("<<", i) and not raw.startswith("<<<", i) and raw[i - 1 : i] != "<" and not arithmetic:
                m = HEREDOC.match(raw, i)
                if m:
                    pending.append((m.group(4), bool(m.group(1))))
                    i = m.end()
                    continue
            i += 1
        if pending and not quote:
            heredoc = pending.pop(0)
    return s


def scan_python(text):
    s = Scan()
    skip = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.ENCODING}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            if not (tok.start[0] == 1 and tok.string.startswith("#!")):
                s.note(tok.start[0], tok.string, False)
        elif tok.type not in skip:
            s.mark(tok.start[0], tok.end[0])
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                head = text.split("\n")[first.lineno - 1]
                for ln in range(first.lineno, first.end_lineno + 1):
                    s.code.discard(ln)
                    s.notes[ln] = (head.strip(), True)
    return s


def scan(path, text):
    suffix = path.suffix.lower()
    if suffix in PYTHON:
        return scan_python(text)
    if suffix in SHELL or (suffix == "" and SHELL_SHEBANG.match(text)):
        return scan_shell(text)
    if suffix in C_LIKE:
        return scan_c(text, suffix == ".rs")
    return None


def runs(lines):
    group = []
    for ln in lines:
        if group and ln != group[-1] + 1:
            yield group
            group = []
        group.append(ln)
    if group:
        yield group


def header_lines(s, total):
    head = []
    for ln in range(1, total + 1):
        if ln in s.code:
            break
        if ln in s.notes:
            head.append(ln)
    return head if any(LICENSE.search(s.notes[ln][0]) for ln in head[:2]) else []


def check(name, s, total):
    for ln in header_lines(s, total):
        del s.notes[ln]
    for ln in [ln for ln, (text, _) in s.notes.items() if PRAGMA.search(text)]:
        del s.notes[ln]
    findings = []
    alone = sorted(ln for ln in s.notes if ln not in s.code)
    for group in runs(alone):
        doc = all(s.notes[ln][1] for ln in group)
        if len(group) > (MAX_DOC if doc else MAX_BLOCK):
            rule = "docstring" if doc else "comment-block"
            findings.append((group[0], rule, f"{len(group)} lines: {s.notes[group[0]][0]}"))
    for group in runs(sorted(ln for ln in s.notes if ln in s.code)):
        if len(group) > MAX_TRAILING:
            findings.append((group[0], "trailing-comments", f"{len(group)} lines: {s.notes[group[0]][0]}"))
    code = len(s.code)
    if code > DENSITY_MIN_CODE and len(s.notes) > MAX_DENSITY * code:
        findings.append((1, "comment-density", f"{len(s.notes)} comment lines for {code} code lines"))
    longest = max((len(g) for g in runs(alone)), default=0)
    return sorted(findings), code, len(s.notes), longest


def load_allow(path):
    if not path or not Path(path).is_file():
        return []
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def allowed(name, patterns):
    return any(name.startswith(p) if p.endswith("/") else fnmatch.fnmatch(name, p) for p in patterns)


def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True).stdout
    return [p for p in out.decode().split("\0") if p]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="files to check; default: every tracked file")
    parser.add_argument("--allow", default=".comments-allow", help="file of allow-listed paths and globs")
    args = parser.parse_args()
    patterns = load_allow(args.allow)
    files = code = comments = longest = 0
    findings = 0
    for name in args.paths or tracked():
        path = Path(name)
        if allowed(name, patterns) or path.is_symlink() or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            result = scan(path, text)
        except (SyntaxError, tokenize.TokenError) as err:
            line = getattr(err, "lineno", None) or (err.args[1][0] if len(err.args) > 1 else 1)
            print(f"{name}:{line}: parse-error: {err.args[0]}")
            files += 1
            findings += 1
            continue
        if result is None:
            continue
        found, c, k, run = check(name, result, text.count("\n") + 1)
        files += 1
        code += c
        comments += k
        longest = max(longest, run)
        for line, rule, excerpt in found:
            print(f"{name}:{line}: {rule}: {excerpt[:80]}")
        findings += len(found)
    print(
        f"check-comments: {files} files, {code} code lines, {comments} comment lines, "
        f"longest comment block {longest} lines, {findings} findings",
        file=sys.stderr,
    )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
