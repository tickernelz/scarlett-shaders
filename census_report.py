"""Turn census rows into per-stage coverage, per-class unlock counts and a greedy burn-down, and render the coverage page."""
import collections
import json
import re

STAGES = ("PS", "VS", "MS", "CS", "GS")
TOP_CLASSES = 40
TOP_STEPS = 40
STAGE_STEPS = 10
FAMILY = [
    (re.compile(r"^(v_cmpx?)_(?!class_)[a-z]+_([fiub]\d+)$"), r"\1_*_\2"),
    (re.compile(r"^v_mbcnt_(lo|hi)_"), "v_mbcnt_*_"),
    (re.compile(r"dwordx\d+$"), "dwordx*"),
    (re.compile(r"_format_(d16_)?[xyzw]+$"), r"_format_\1*"),
    (re.compile(r"^gpu_slot_\d+_"), "gpu_slot_*_"),
    (re.compile(r"^gpu_s\d+_unbound$"), "gpu_s*_unbound"),
    (re.compile(r"^gpu_sload_s\d+$"), "gpu_sload_s*"),
    (re.compile(r"^interp_attr_\d+_"), "interp_attr_*_"),
    (re.compile(r"^(vintrp_\w+)_\d+$"), r"\1_*"),
]
TOOL_MESSAGE = re.compile(r"^.*?(error|warning): ")


def family(op):
    for pattern, repl in FAMILY:
        op = pattern.sub(repl, op)
    return op


def tool_class(status, detail, stage):
    if status == "no_profile":
        return "no_dxc_profile_%s" % stage
    if status not in ("dxc_error", "dxv_reject"):
        return status
    text = TOOL_MESSAGE.sub("", detail or "")
    text = re.sub(r"'[^']*'", "'*'", text)
    text = re.sub(r"\d+", "N", text)
    return "%s: %s" % (status.split("_")[0], text[:80])


def record_classes(row):
    if row["blockers"]:
        return frozenset(family(op) for op in row["blockers"])
    if row["status"] == "valid":
        return frozenset()
    return frozenset([tool_class(row["status"], row.get("detail"), row["stage"])])


def burndown(sets, limit=None):
    groups = collections.Counter(sets)
    reached = groups.pop(frozenset(), 0)
    chosen = set()
    steps = []
    while groups and (limit is None or len(steps) < limit):
        sole = collections.Counter()
        weight = collections.Counter()
        for s, n in groups.items():
            rest = s - chosen
            if len(rest) == 1:
                sole[next(iter(rest))] += n
            for c in rest:
                weight[c] += n
        pick = min(weight, key=lambda c: (-sole[c], -weight[c], c))
        chosen.add(pick)
        gain = sum(n for s, n in groups.items() if s <= chosen)
        groups = collections.Counter({s: n for s, n in groups.items() if not s <= chosen})
        reached += gain
        steps.append({"class": pick, "gain": gain, "reached": reached})
    return steps


def build(rows, meta):
    sets = [record_classes(r) for r in rows]
    stages = {}
    for r, s in zip(rows, sets):
        st = stages.setdefault(r["stage"], collections.Counter())
        st["records"] += 1
        st["multi_hw_stage"] += r["hw_stages"] > 1
        st["lift_clean"] += not r["blockers"]
        st["compiles"] += r["status"] == "valid"
        st["equivalent"] += r["equivalent"] is True
        st["equivalent_checked"] += r["equivalent"] is not None
    blocked = collections.Counter()
    sole = collections.Counter()
    by_stage = collections.defaultdict(collections.Counter)
    sole_by_stage = collections.defaultdict(collections.Counter)
    ops = collections.defaultdict(collections.Counter)
    first = collections.Counter()
    for r, s in zip(rows, sets):
        for c in s:
            blocked[c] += 1
            by_stage[c][r["stage"]] += 1
        if len(s) == 1:
            c = next(iter(s))
            sole[c] += 1
            sole_by_stage[c][r["stage"]] += 1
        for op in r["blockers"]:
            ops[family(op)][op] += 1
        if r["blockers"]:
            first[family(r["blockers"][0])] += 1
    classes = [{"class": c, "blocked": blocked[c], "unlocks": sole[c], "blocked_by_stage": dict(by_stage[c]),
                "unlocks_by_stage": dict(sole_by_stage[c]), "ops": dict(ops[c].most_common())}
               for c in sorted(blocked, key=lambda c: (-sole[c], -blocked[c], c))]
    stage_burndown = {}
    for name in sorted(stages):
        stage_sets = [s for r, s in zip(rows, sets) if r["stage"] == name]
        stage_burndown[name] = burndown(stage_sets, STAGE_STEPS)
    n = len(rows)
    summary = {"records": n, "lift_clean": sum(st["lift_clean"] for st in stages.values()),
               "compiles": sum(st["compiles"] for st in stages.values()),
               "equivalent": sum(st["equivalent"] for st in stages.values()),
               "equivalent_checked": sum(st["equivalent_checked"] for st in stages.values()),
               "classes": len(classes), "distinct_ops": sum(len(v) for v in ops.values())}
    return {"meta": meta, "summary": summary,
            "stages": {k: dict(v) for k, v in sorted(stages.items())},
            "classes": classes, "burndown": burndown(sets), "stage_burndown": stage_burndown,
            "first_blocker": dict(first.most_common()),
            "label": "compiles = dxc+dxv on the lifted HLSL; equivalent = CPU evaluator ISA vs HLSL on the compiled records; "
                     "a class is a blocker family; unlocks = records whose only blocker is that class"}


def read_history(path):
    try:
        with open(path) as fp:
            return [json.loads(line) for line in fp if line.strip()]
    except FileNotFoundError:
        return []


def history_entry(report):
    m, s = report["meta"], report["summary"]
    return {"main": m["git_head"], "date": m["measured_on"], "lifter_digest": m["lifter_digest"],
            "records": s["records"], "lift_clean": s["lift_clean"], "compiles": s["compiles"],
            "equivalent": s["equivalent"],
            "stages": {k: [v["compiles"], v["records"]] for k, v in report["stages"].items()}}


def pct(a, b):
    return "%.1f%%" % (100.0 * a / b) if b else "-"


def cell(text):
    return str(text).replace("|", "\\|")


def render(report, history=()):
    m, s = report["meta"], report["summary"]
    stage_names = [k for k in STAGES if k in report["stages"]] + [k for k in report["stages"] if k not in STAGES]
    out = ["# Lifter coverage census", "",
           "Generated by `blocker_census.py` into [`coverage.json`](coverage.json); do not edit by hand. "
           "Measured on %s at `%s`, lifter digest `%s`, %d of %d records (stride %d), %d CPU lanes, %.0f s." % (
               m["measured_on"], (m["git_head"] or "?")[:12], m["lifter_digest"], s["records"], m["corpus_records"],
               m["stride"], m["lanes"], m["seconds"]), "",
           "**%d / %d records compile (%s), %d / %d of those equivalent on the CPU evaluator.** "
           "%d records lift without a blocker; %d blocker classes from %d distinct refusals." % (
               s["compiles"], s["records"], pct(s["compiles"], s["records"]), s["equivalent"], s["equivalent_checked"],
               s["lift_clean"], s["classes"], s["distinct_ops"]), "",
           "## Per stage", "",
           "| Stage | Records | Lift clean | Compiles | Compiles % | Equivalent | Two hardware stages |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in stage_names:
        st = report["stages"][k]
        out.append("| %s | %d | %d | %d | %s | %d / %d | %d |" % (
            k, st["records"], st["lift_clean"], st["compiles"], pct(st["compiles"], st["records"]),
            st["equivalent"], st["equivalent_checked"], st["multi_hw_stage"]))
    out += ["", "## Blocker classes by unlock count", "",
            "`Unlocks` counts records whose only remaining blocker is the class: fixing it lets them reach the next wall "
            "(DXC, dxv, or a refusal the lifter never reached). `Blocked` counts every record the class appears in.", "",
            "| # | Class | Unlocks | Blocked | %s | Refusals |" % " | ".join(stage_names),
            "| ---: | --- | ---: | ---: | %s | --- |" % " | ".join("---:" for _ in stage_names)]
    for i, c in enumerate(report["classes"][:TOP_CLASSES], 1):
        ops = ", ".join("`%s` %d" % (op, n) for op, n in list(c["ops"].items())[:3])
        out.append("| %d | `%s` | %d | %d | %s | %s |" % (
            i, cell(c["class"]), c["unlocks"], c["blocked"],
            " | ".join(str(c["blocked_by_stage"].get(k, 0)) for k in stage_names), ops))
    steps = report["burndown"]
    out += ["", "## Greedy burn-down", "",
            "Each step adds the class that unblocks the most records given the classes before it "
            "(ties: the class blocking the most records). `Reached` is the record count with no known blocker left.", "",
            "| Step | Class | + records | Reached | Reached % |", "| ---: | --- | ---: | ---: | ---: |"]
    for i, st in enumerate(steps[:TOP_STEPS], 1):
        out.append("| %d | `%s` | %d | %d | %s |" % (i, cell(st["class"]), st["gain"], st["reached"], pct(st["reached"], s["records"])))
    out += ["", "%d steps reach all %d records." % (len(steps), s["records"]), "", "## Burn-down per stage", ""]
    for k in stage_names:
        line = ", ".join("`%s` -> %d" % (cell(st["class"]), st["reached"]) for st in report["stage_burndown"][k])
        out.append("- **%s** (%d records, %d compile): %s" % (k, report["stages"][k]["records"], report["stages"][k]["compiles"], line or "nothing blocked"))
    out += ["", "## First blocker only", "",
            "The view `measure.py` reports: the first refusal per record. It hides every wall behind the first one.", "",
            "| Class | Records |", "| --- | ---: |"]
    for c, n in list(report["first_blocker"].items())[:15]:
        out.append("| `%s` | %d |" % (cell(c), n))
    if history:
        out += ["", "## History", "", "| Date | main | Lift clean | Compiles | Equivalent |", "| --- | --- | ---: | ---: | ---: |"]
        for h in history[-30:]:
            out.append("| %s | `%s` | %d | %d / %d | %d |" % (h["date"], h["main"][:12], h["lift_clean"], h["compiles"], h["records"], h["equivalent"]))
    out += ["", "## Method", "",
            "- Every record of `shaders.rpf` is decoded and lifted on its first hardware stage, as `measure.py` does. "
            "Compute records take `rsrc2` and `numthreads` from the FSSM descriptor, as `cs_gate.py` does.",
            "- After a refusal the census keeps lifting the next instruction, so every refusal of the record is listed. "
            "The first one is exact; a later one can be a consequence of the skipped instruction (for example an unknown SCC source).",
            "- A refusal in control-flow planning restarts the instruction pass in straight-line mode.",
            "- Records with no refusal are rendered, compiled with `dxc`, validated with `dxv`, and compiled ones are "
            "compared on the CPU evaluator. A DXC or dxv failure is its own class, with numbers and names masked.",
            "- Classes group refusals that differ only by a register, slot, width or compare condition; `coverage.json` "
            "keeps every raw refusal under its class.", ""]
    return "\n".join(out)
