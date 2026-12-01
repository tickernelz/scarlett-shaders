"""Compute gate: lift the shaders the exe handed to CreateComputePipelineStateX and report dxc, dxv and workgroup equivalence."""
import collections
import hashlib
import json
import mmap
import os
import struct
import sys
import time

import binding_plan
import exe_dxbc
import lift
import measure
import rpf9_shaders

DUMP, RPF, WORK, OUT = sys.argv[1:5]
ONLY = sys.argv[5] if len(sys.argv) > 5 else ""


def tsv(name, cols):
    rows = []
    for line in open(os.path.join(DUMP, name)):
        rows.append(dict(zip(cols, line.rstrip("\n").split("\t"))))
    return rows


def psv_numthreads(body, chunks):
    for fourcc, off, size in chunks:
        if fourcc == b"PSV0":
            data = body[off + 8:off + 8 + size]
            info = struct.unpack_from("<I", data, 0)[0]
            if info >= 48:
                return list(struct.unpack_from("<3I", data, 4 + 36))
    return None


calls = tsv("calls.tsv", ["call", "caller", "sha256", "size", "fresh", "rs", "ext", "types", "flags", "cached"])
os.makedirs(WORK, exist_ok=True)
with open(RPF, "rb") as fp:
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    im = {}
    for start, name, flags, code_off, dsize, usize in records:
        if name.startswith(b"im:"):
            body = rpf9_shaders.inflate_record(mm, code_off, dsize, usize)
            im[hashlib.sha256(body).hexdigest()] = name.decode("latin1")

plan = binding_plan.load()
rows = []
for c in calls:
    sha = c["sha256"]
    name = im.get(sha)
    if ONLY and ONLY not in (name or ""):
        continue
    row = {"sha256": sha, "rpf_name": name, "rs_sha256": c["rs"], "caller": c["caller"]}
    try:
        raw = open(os.path.join(DUMP, "cs-%s.bin" % sha), "rb").read()
        body, chunks = exe_dxbc.container_at(raw, 0)
        stage_id, stages = rpf9_shaders.dxil_stages(body)
        fssm = stages[0]["fssm"]
        fssm_threads = list(struct.unpack_from("<3I", fssm, 0x13C))
        psv = psv_numthreads(body, chunks)
        row["fssm_numthreads"] = fssm_threads
        row["psv0_numthreads"] = psv
        numthreads = tuple(psv) if psv is not None else tuple(fssm_threads)
        rsrc2 = struct.unpack_from("<I", fssm, 0x138)[0]
        row["fssm_rsrc2"] = "0x%08x" % rsrc2
        binding_plan.check(plan, sha, rsrc2)
        sig = {"in": rpf9_shaders.dxbc_signature(body, b"ISG1"),
               "out": rpf9_shaders.dxbc_signature(body, b"OSG1"), "numthreads": numthreads, "rsrc2": rsrc2}
        code = stages[0]["code"]
        t0 = time.perf_counter()
        lifter, ins = lift.lift_function(code, "cs", sig)
        hlsl = lifter.render()
        row["instructions"] = len(ins)
        row["layout"] = {"user_sgpr": lifter.user_sgpr, "group_regs": list(lifter.group_regs), "tidig": lifter.tidig}
        row["lift_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        with open(os.path.join(WORK, "cs_%s.hlsl" % sha[:16]), "w") as fh:
            fh.write(hlsl)
        status, detail = measure.compile_and_validate(hlsl, "CS", WORK, "cs_%s" % sha[:16])
        row.update({"status": status, "detail": detail})
        if status == "valid":
            ok, why = measure.equivalence_cs(code, sig)
            row["equivalent"] = ok
            row["equiv_detail"] = why
    except binding_plan.PlanError as e:
        row.update({"status": "plan_mismatch", "detail": str(e)[:160], "equivalent": None})
    except lift.Unsupported as e:
        row.update({"status": "unsupported", "detail": "%s@%d" % (e.op, e.offset), "equivalent": None})
    except Exception as e:
        row.update({"status": "lifter_error", "detail": "%s: %s" % (type(e).__name__, str(e)[:160]), "equivalent": None})
    rows.append(row)

tally = collections.Counter(r["status"] for r in rows)
classes = collections.Counter()
for r in rows:
    if r["status"] != "valid":
        classes["%s %s" % (r["status"], r["detail"].split("@")[0] if r["status"] == "unsupported" else r["detail"][:80])] += 1
summary = {
    "n": len(rows),
    "dxc_valid": tally["valid"],
    "dxc_error": tally["dxc_error"],
    "dxv_reject": tally["dxv_reject"],
    "unsupported": tally["unsupported"],
    "lifter_error": tally["lifter_error"],
    "plan_mismatch": tally["plan_mismatch"],
    "equivalent_of_valid": sum(1 for r in rows if r.get("equivalent") is True),
    "equivalent_checked": sum(1 for r in rows if r.get("equivalent") is not None),
    "numthreads_agree": "%d/%d" % (sum(1 for r in rows if r.get("psv0_numthreads") == r.get("fssm_numthreads")), len(rows)),
    "failure_classes": classes.most_common(),
    "label": "dxc_valid = dxc+dxv on the lifted HLSL; equivalent_of_valid = ISA reference vs lifted HLSL over the whole workgroup (written words and groupshared), no GPU readback",
}
with open(OUT, "w") as fh:
    json.dump({"summary": summary, "rows": rows}, fh, indent=1)
print(json.dumps(summary, indent=1))
