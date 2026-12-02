#!/usr/bin/env python3
"""Fail a pull request whose title or body skips the shared template, reason, evidence or checklist."""

import argparse
import os
import re
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / ".github" / "pull_request_template.md"
REQUIRED = ("What changes", "Why", "How it was verified", "Checklist")
MAX_TITLE = 72
MIN_REASON_WORDS = 5
MIN_ITEM_REASON_WORDS = 2

TITLE = re.compile(
    r"^(?:build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test)"
    r"(?:\([a-z0-9][a-z0-9._/-]*\))?!?: \S"
)
TASK_ID = re.compile(r"zha[-_]?[0-9]{3,}", re.I)
MILESTONE = re.compile(r"\bM[0-9][a-z]?\b")
INDONESIAN = re.compile(
    r"\b(y[a]ng|tid[a]k|unt[u]k|den[g]an|adal[a]h|sud[a]h|bi[s]a|kar[e]na|jik[a]|ak[a]n|d[a]n|"
    r"ata[u]|da[r]i|pad[a]|dal[a]m|har[u]s|han[y]a)\b"
)
COMMENT = re.compile(r"<!--.*?-->", re.S)
FENCE_LINE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^#{1,2}\s+(\S.*)$")
ITEM = re.compile(r"^\s*[-*+]\s+\[([ xX])\]\s*(.*)$")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")
INLINE_CODE = re.compile(r"`([^`\n]+)`")
COMMAND = re.compile(
    r"^\s*(?:\$\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*(?:sudo\s+|timeout\s+\S+\s+|env\s+)*"
    r"(?:bash|sh|python3?|pytest|make|cmake|ctest|ninja|cargo|rustc|go|git|gh|npm|pnpm|npx|node|bun|"
    r"wine64|wine|sha256sum|md5sum|diff|cmp|grep|rg|awk|sed|wc|ls|cat|curl|objdump|nm|clang\S*|gcc|"
    r"g\+\+|x86_64-w64-mingw32-\S+|\.{1,2}/\S+|tools/\S+)(?=\s|$)"
)
RESULT_NOTE = re.compile(r"\s(?:#|->|=>|\u2192)\s*\S")
RESULT_WORD = re.compile(
    r"\b(?:prints?|printed|pass(?:es|ed)?|fail(?:s|ed)?|exit(?:s|ed)?|returns?|returned|reports?|"
    r"reported|shows?|showed|outputs?|ok|green|red|findings?)\b|\d",
    re.I,
)
RUN_LINK = re.compile(r"https?://\S*(?:/actions/runs/\d+|/job/\d+|gist\.github\.com/\S+|\.log\b|\.txt\b)")
ARROW = re.compile(r"\d[\d.,%A-Za-z]*\s*(?:->|=>|\u2192)\s*\d")
NUMBER = re.compile(r"\d")
TEST_NAME = re.compile(
    r"\btest_\w+|\b\w+\.(?:test|spec)\.\w+|\bRan \d+ tests?\b|\b\d+ (?:tests? )?passed\b|::test\w*"
)


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def squash(text):
    return " ".join(text.split()).lower()


def words(text):
    return WORD.findall(text)


def split_sections(text):
    order = []
    found = {}
    name = None
    fenced = False
    for line in text.split("\n"):
        if FENCE_LINE.match(line):
            fenced = not fenced
        elif not fenced:
            heading = HEADING.match(line)
            if heading:
                title = heading.group(1).rstrip().rstrip("#").rstrip()
                name = title.lower()
                if name not in found:
                    order.append(title)
                    found[name] = []
                continue
        if name is not None:
            found[name].append(line)
    return order, {key: "\n".join(lines) for key, lines in found.items()}


def outside_fences(text):
    kept = []
    fenced = False
    for line in text.split("\n"):
        if FENCE_LINE.match(line):
            fenced = not fenced
        elif not fenced:
            kept.append(line)
    return kept


def fenced_blocks(text):
    blocks = []
    current = None
    for line in text.split("\n"):
        if FENCE_LINE.match(line):
            if current is None:
                current = []
            else:
                blocks.append(current)
                current = None
        elif current is not None:
            current.append(line)
    return blocks


def load_template(path):
    text = normalize(path.read_text())
    order, sections = split_sections(text)
    missing = [name for name in REQUIRED if name.lower() not in sections]
    if missing:
        raise ValueError(f"{path}: template lacks {', '.join(missing)}")
    placeholders = [squash(c[4:-3]) for c in COMMENT.findall(text)]
    labels = []
    for line in sections["checklist"].split("\n"):
        item = ITEM.match(line)
        if item:
            labels.append(item.group(2).rstrip())
    return order, [p for p in placeholders if p], labels


def has_evidence(text):
    if RUN_LINK.search(text) or ARROW.search(text) or TEST_NAME.search(text):
        return True
    lowered = text.lower()
    if re.search(r"\bbefore\b", lowered) and re.search(r"\bafter\b", lowered) and len(NUMBER.findall(text)) >= 2:
        return True
    for block in fenced_blocks(text):
        lines = [line for line in block if line.strip()]
        commands = [line for line in lines if COMMAND.match(line)]
        if commands and (len(commands) < len(lines) or any(RESULT_NOTE.search(c) for c in commands)):
            return True
    for line in outside_fences(text):
        for code in INLINE_CODE.finditer(line):
            if COMMAND.match(code.group(1)) and RESULT_WORD.search(line[code.end():]):
                return True
    return False


def has_reason(text):
    prose = INLINE_CODE.sub(" ", "\n".join(outside_fences(text)))
    sentences = re.split(r"(?<=[.!?])\s+|\n", prose)
    return any(len(words(sentence)) >= MIN_REASON_WORDS for sentence in sentences)


def check_title(title):
    findings = []
    if not title.strip():
        return [("title-format", "the title is empty")]
    if len(title) > MAX_TITLE:
        findings.append(("title-length", f"the title has {len(title)} characters; the limit is {MAX_TITLE}"))
    if not TITLE.match(title):
        findings.append(("title-format", "the title is not a Conventional Commit: type(scope): subject"))
    if TASK_ID.search(title) or MILESTONE.search(title):
        findings.append(("task-id", "the title carries an internal task or milestone code"))
    return findings


def check_checklist(text, labels):
    findings = []
    items = [ITEM.match(line) for line in text.split("\n")]
    items = [(item.group(1) != " ", item.group(2).rstrip()) for item in items if item]
    if not items:
        return [("checklist-removed", "the checklist has no items")]
    matched = set()
    for label in labels:
        key = squash(label)
        hit = next((i for i, (_, t) in enumerate(items) if squash(t).startswith(key)), None)
        if hit is None:
            findings.append(("checklist-removed", f"the item '{label}' was removed"))
            continue
        matched.add(hit)
        ticked, item_text = items[hit]
        if not ticked and len(words(squash(item_text)[len(key):])) < MIN_ITEM_REASON_WORDS:
            findings.append(("checklist-reason", f"'{label}' is unticked without a reason after it"))
    for index, (ticked, item_text) in enumerate(items):
        if index in matched or ticked:
            continue
        parts = re.split(r"\s[-\u2013\u2014]\s|:\s|\(", item_text, maxsplit=1)
        if len(parts) < 2 or len(words(parts[1])) < MIN_ITEM_REASON_WORDS:
            findings.append(("checklist-reason", f"'{item_text}' is unticked without a reason after it"))
    return findings


def check_body(body, template):
    order, placeholders, labels = template
    findings = []
    text = COMMENT.sub("", normalize(body))
    _, sections = split_sections(text)
    flat = squash(text)
    for placeholder in placeholders:
        if placeholder in flat:
            findings.append(("placeholder", f"the template text '{placeholder[:60]}' is still in the body"))
    if TASK_ID.search(text):
        findings.append(("task-id", "the body carries an internal task id"))
    for name in order:
        content = sections.get(name.lower())
        if content is None:
            findings.append(("section-missing", f"the section '## {name}' is missing"))
        elif not content.strip():
            findings.append(("section-empty", f"the section '## {name}' is empty"))
    why = sections.get("why", "")
    if why.strip() and not has_reason(why):
        findings.append(("why-reason", "'## Why' has no sentence giving the reason"))
    verified = sections.get("how it was verified", "")
    if verified.strip() and not has_evidence(verified):
        findings.append(
            (
                "evidence",
                "'## How it was verified' has no evidence: a command with its output, a before and "
                "after number, a test name, or a link to a CI run or log",
            )
        )
    checklist = sections.get("checklist", "")
    if checklist.strip():
        findings.extend(check_checklist(checklist, labels))
    return findings


def check(title, body, template):
    findings = check_title(title) + check_body(body, template)
    found = sorted(set(INDONESIAN.findall(f"{title}\n{COMMENT.sub('', body)}")))
    if found:
        findings.append(("language", f"Indonesian words: {', '.join(found)}; write the title and body in English"))
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", help="pull request title; defaults to PR_TITLE")
    parser.add_argument("--body-file", help="file holding the body, - for stdin; defaults to PR_BODY")
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    args = parser.parse_args()
    title = args.title if args.title is not None else os.environ.get("PR_TITLE")
    if title is None:
        parser.error("pass --title or set PR_TITLE")
    if args.body_file == "-":
        body = sys.stdin.read()
    elif args.body_file:
        body = Path(args.body_file).read_text()
    else:
        body = os.environ.get("PR_BODY", "")
    try:
        template = load_template(args.template)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    findings = check(title, body, template)
    prefix = "::error title=pull request format::" if os.environ.get("GITHUB_ACTIONS") == "true" else ""
    for rule, message in findings:
        print(f"{prefix}{rule}: {message}")
    print(f"pull request format: {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
