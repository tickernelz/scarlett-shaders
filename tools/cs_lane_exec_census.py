#!/usr/bin/env python3
"""Compute (CS) census for the per-lane EXEC model: per-record lift, compile and equivalence.

census    writes one JSON row per CS record: blockers, dxc/dxv status, equivalence.
summarize compares two row files and classifies every record honestly:

  equivalence_gained      before mismatch, after equivalent
  newly_lifted_equivalent before blocked, after equivalent
  newly_lifted_unchecked  before blocked, after valid but no usable check (reason kept)
  lost_checks             before checked (equivalent or mismatch), after unchecked
  not_equivalent_after    after mismatch
  equivalence_regressions before equivalent, after mismatch

No record may be counted as a gain unless the before side was actually checked.
"""
import argparse
import hashlib
import json
import mmap
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import measure
import rpf9_shaders
from blocker_census import blockers, decode_stage

WORKER = {}


def init_worker(rpf, workdir, lanes):
    fp = open(rpf, "rb")
    WORKER.update(mm=mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ), lanes=lanes,
                  workdir=tempfile.mkdtemp(prefix="cs-census-", dir=workdir))
    WORKER["records"] = rpf9_shaders.scan(WORKER["mm"])


def census_record(index):
    rec = WORKER["records"][index]
    dxbc = rpf9_shaders.inflate_record(WORKER["mm"], rec[3], rec[4], rec[5])
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc)
    if rpf9_shaders.STAGE_ID.get(stage_id) != "CS":
        return None
    row = {"index": index, "name": rec[1].decode("latin1"),
           "sha256": hashlib.sha256(dxbc).hexdigest()[:16]}
    sig = measure.lift.record_signature(dxbc, "CS", stages[0]["fssm"])
    code = stages[0]["code"]
    try:
        found, hlsl = blockers(decode_stage(code), "cs", sig)
    except Exception as e:
        row.update(blockers=["decode_error_" + type(e).__name__], status="unsupported")
        return row
    row["blockers"] = found
    if found:
        row["status"] = "unsupported"
        return row
    try:
        status, detail = measure.compile_and_validate(hlsl, "CS", WORKER["workdir"], "r%d" % index)
    except subprocess.TimeoutExpired:
        status, detail = "dxc_timeout", ""
    row.update(status=status, detail=detail)
    if status != "valid":
        return row
    try:
        row["equivalent"], row["equiv_detail"] = measure.equivalence(code, "cs", WORKER["lanes"], sig)
    except Exception as e:
        row["equivalent"] = None
        row["equiv_detail"] = "evaluator_%s: %s" % (type(e).__name__, str(e)[:80])
    return row


def census(args):
    with open(args.rpf, "rb") as fp:
        total = len(rpf9_shaders.scan(mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)))
    os.makedirs(args.workdir, exist_ok=True)
    rows = []
    with Pool(args.jobs, init_worker, (args.rpf, args.workdir, args.lanes)) as pool:
        for row in pool.imap_unordered(census_record, range(total), chunksize=16):
            if row is not None:
                rows.append(row)
    rows.sort(key=lambda r: r["index"])
    with open(args.out, "w") as fp:
        for row in rows:
            fp.write(json.dumps(row, sort_keys=True) + "\n")
    valid = [r for r in rows if r.get("status") == "valid"]
    checked = [r for r in valid if r.get("equivalent") is not None]
    print("records=%d valid=%d checked=%d equivalent=%d mismatch=%d unchecked=%d"
          % (len(rows), len(valid), len(checked), sum(1 for r in checked if r["equivalent"]),
             sum(1 for r in checked if r["equivalent"] is False), len(valid) - len(checked)))


def classify_reason(detail):
    """Bucket an unchecked record by the reason the evaluator gave."""
    if not detail or detail == "checked_zero":
        return "checked_zero"
    if detail.startswith("refused: live lanes"):
        return "divergent"
    if detail.startswith("refused: "):
        return "refused:" + detail[len("refused: "):].split(" at ")[0].strip()
    if detail.startswith("evaluator_OverflowError"):
        return "evaluator_overflow"
    if detail.startswith("evaluator_Unsupported: "):
        return "refused:" + detail[len("evaluator_Unsupported: "):].split(" at ")[0].strip()
    return detail.split(":")[0].strip() or "checked_zero"


def load(path):
    return {int(r["index"]): r for r in (json.loads(line) for line in open(path))}


def state(row):
    if row is None:
        return "absent"
    if row.get("status") != "valid":
        return "blocked"
    if row.get("equivalent") is True:
        return "equivalent"
    if row.get("equivalent") is False:
        return "mismatch"
    return "unchecked"


def summarize(args):
    before, after = load(args.before), load(args.after)
    out = {"method": args.method, "lanes": args.lanes,
           "before": {"rows": args.before}, "after": {"rows": args.after},
           "counts": {}, "equivalence_gained": [], "newly_lifted_equivalent": [],
           "newly_lifted_unchecked": [], "newly_lifted_mismatch": [],
           "lost_checks": [], "not_equivalent_after": [], "equivalence_regressions": []}
    reasons = {}
    for index, a in sorted(after.items()):
        b = before.get(index)
        sb, sa = state(b), state(a)
        out["counts"][sa] = out["counts"].get(sa, 0) + 1
        entry = {"index": index, "name": a["name"]}
        if sb in ("equivalent", "mismatch") and sa == "unchecked":
            out["lost_checks"].append(dict(entry, before=sb, after_detail=a.get("equiv_detail", "")))
        if sb == "mismatch" and sa == "equivalent":
            out["equivalence_gained"].append(dict(entry, before_detail=(b or {}).get("equiv_detail", ""),
                                                  after_detail=a.get("equiv_detail", "")))
        elif sb == "mismatch" and sa == "mismatch":
            pass
        if sb == "blocked" and sa == "equivalent":
            out["newly_lifted_equivalent"].append(dict(entry, after_detail=a.get("equiv_detail", "")))
        if sb == "blocked" and sa == "mismatch":
            out["newly_lifted_mismatch"].append(dict(entry, after_detail=a.get("equiv_detail", "")))
        if sb == "blocked" and sa == "unchecked":
            detail = a.get("equiv_detail") or "checked_zero"
            reason = classify_reason(detail)
            reasons[reason] = reasons.get(reason, 0) + 1
            out["newly_lifted_unchecked"].append(dict(entry, reason=reason, detail=detail))
        if sa == "mismatch":
            out["not_equivalent_after"].append(dict(entry, after_detail=a.get("equiv_detail", "")))
        if sb == "equivalent" and sa == "mismatch":
            out["equivalence_regressions"].append(dict(entry, after_detail=a.get("equiv_detail", "")))
    out["unchecked_reasons"] = reasons
    with open(args.out, "w") as fp:
        json.dump(out, fp, indent=1, sort_keys=True)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in out.items() if k != "method"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("rpf")
    c.add_argument("--out", required=True)
    c.add_argument("--workdir", default=os.path.join(HERE, "..", "out", "cs-census"))
    c.add_argument("--jobs", type=int, default=4)
    c.add_argument("--lanes", type=int, default=8)
    c.set_defaults(func=census)
    s = sub.add_parser("summarize")
    s.add_argument("--before", required=True)
    s.add_argument("--after", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--lanes", type=int, default=8)
    s.add_argument("--method", default="census rows compared per record")
    s.set_defaults(func=summarize)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
