"""Full-corpus blocker census: every lift blocker of every record, then DXC, dxv and the CPU evaluator on the records that lift."""
import argparse
import datetime
import hashlib
import json
import mmap
import multiprocessing
import os
import struct
import subprocess
import sys
import tempfile
import time

import amdgcn
import census_report
import lift
import measure
import rpf9_shaders
from lift.lifter import Lifter

HERE = os.path.dirname(os.path.abspath(__file__))
LIFTER_SOURCES = ("amdgcn.py", "rpf9_shaders.py", "measure.py", "blocker_census.py", "census_report.py")
FSSM_RSRC2 = 0x138
FSSM_NUMTHREADS = 0x13C
WORKER = {}


def decode_stage(code):
    body, _ = amdgcn.split_stream(code)
    body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
    return amdgcn.decode(struct.pack("<%dI" % len(body), *body))


def blockers(ins, stage, sig):
    found = []

    def note(op):
        if op not in found:
            found.append(op)

    try:
        lifter = Lifter(stage, sig)
    except lift.Unsupported as e:
        return [e.op], None
    try:
        lifter.plan_control_flow(ins)
    except lift.Unsupported as e:
        note(e.op)
        lifter = Lifter(stage, sig)
    for i in ins:
        try:
            lifter.lift(i)
        except lift.Unsupported as e:
            note(e.op)
        except Exception as e:
            note("lifter_error_" + type(e).__name__)
    if found:
        return found, None
    try:
        if lifter.mode == "blocks":
            lifter.close_blocks()
        return [], lifter.render()
    except lift.Unsupported as e:
        return [e.op], None


def signature(dxbc, stage, fssm):
    sig = lift.stage_signature(dxbc)
    if stage == "CS":
        sig["rsrc2"] = struct.unpack_from("<I", fssm, FSSM_RSRC2)[0]
        sig["numthreads"] = struct.unpack_from("<3I", fssm, FSSM_NUMTHREADS)
    return sig


def init_worker(rpf, workdir, lanes):
    fp = open(rpf, "rb")
    WORKER.update(fp=fp, mm=mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ), lanes=lanes,
                  workdir=tempfile.mkdtemp(prefix="census-", dir=workdir))
    WORKER["records"] = rpf9_shaders.scan(WORKER["mm"])


def census_record(index):
    rec = WORKER["records"][index]
    dxbc = rpf9_shaders.inflate_record(WORKER["mm"], rec[3], rec[4], rec[5])
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc)
    stage = rpf9_shaders.STAGE_ID.get(stage_id, "KIND%d" % stage_id)
    row = {"index": index, "name": rec[1].decode("latin1"), "stage": stage, "hw_stages": len(stages),
           "sha256": hashlib.sha256(dxbc).hexdigest()[:16], "equivalent": None}
    if stage not in rpf9_shaders.STAGE_ID.values():
        row.update(blockers=["stage_kind_%d" % stage_id], status="unsupported")
        return row
    sig = signature(dxbc, stage, stages[0]["fssm"])
    code = stages[0]["code"]
    try:
        found, hlsl = blockers(decode_stage(code), stage.lower(), sig)
    except Exception as e:
        found, hlsl = ["decode_error_" + type(e).__name__], None
    row["blockers"] = found
    if found:
        row["status"] = "unsupported"
        return row
    try:
        row["status"], row["detail"] = measure.compile_and_validate(hlsl, stage, WORKER["workdir"], "r%d" % index)
    except subprocess.TimeoutExpired:
        row["status"], row["detail"] = "dxc_timeout", ""
    if row["status"] == "valid":
        try:
            row["equivalent"], row["equiv_detail"] = measure.equivalence(code, stage.lower(), WORKER["lanes"], sig)
        except Exception as e:
            row["equivalent"], row["equiv_detail"] = None, "evaluator_error %s: %s" % (type(e).__name__, str(e)[:120])
    return row


def source_digest(root=HERE):
    h = hashlib.sha256()
    paths = list(LIFTER_SOURCES)
    for pkg in ("lift", "evaluate"):
        paths += sorted(os.path.join(pkg, n) for n in os.listdir(os.path.join(root, pkg)) if n.endswith(".py"))
    for rel in paths:
        h.update(rel.encode() + b"\0")
        with open(os.path.join(root, rel), "rb") as fp:
            h.update(fp.read())
    return h.hexdigest()[:16]


def git_head(root=HERE):
    p = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rpf", nargs="?", default=os.environ.get("RPF_PATH", ""))
    ap.add_argument("--docs", default=os.path.join(HERE, "docs"), help="directory for coverage.json and coverage.md")
    ap.add_argument("--rows", default="", help="optional JSON lines file with one row per record")
    ap.add_argument("--history", default="", help="JSON lines burn-down history: this run is appended and the file rendered")
    ap.add_argument("--workdir", default=os.path.join(HERE, "out", "census"))
    ap.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--lanes", type=int, default=8, help="CPU equivalence lanes per compiled record (0 = skip)")
    ap.add_argument("--stride", type=int, default=1, help="census every Nth record (1 = the full corpus)")
    args = ap.parse_args()
    if not args.rpf:
        sys.exit("blocker_census: pass shaders.rpf or set RPF_PATH")
    os.makedirs(args.workdir, exist_ok=True)
    with open(args.rpf, "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        total = len(rpf9_shaders.scan(mm))
    indices = list(range(0, total, max(1, args.stride)))
    t0 = time.perf_counter()
    with multiprocessing.Pool(args.jobs, init_worker, (args.rpf, args.workdir, args.lanes)) as pool:
        rows = sorted(pool.imap_unordered(census_record, indices, chunksize=32), key=lambda r: r["index"])
    seconds = time.perf_counter() - t0
    meta = {"measured_on": datetime.date.today().isoformat(), "git_head": git_head(), "lifter_digest": source_digest(),
            "corpus_records": total, "stride": args.stride, "lanes": args.lanes, "seconds": round(seconds, 1),
            "command": "python3 blocker_census.py <shaders.rpf> --stride %d --lanes %d" % (args.stride, args.lanes)}
    report = census_report.build(rows, meta)
    history = []
    if args.history:
        history = census_report.read_history(args.history) + [census_report.history_entry(report)]
        with open(args.history, "w") as fp:
            fp.writelines(json.dumps(h, sort_keys=True) + "\n" for h in history)
    os.makedirs(args.docs, exist_ok=True)
    with open(os.path.join(args.docs, "coverage.json"), "w") as fp:
        json.dump(report, fp, indent=1)
        fp.write("\n")
    with open(os.path.join(args.docs, "coverage.md"), "w") as fp:
        fp.write(census_report.render(report, history))
    if args.rows:
        with open(args.rows, "w") as fp:
            for row in rows:
                fp.write(json.dumps(row) + "\n")
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
