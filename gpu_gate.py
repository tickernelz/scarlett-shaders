"""GPU-path gate: lift the compute shaders with plan bindings, compile with DXC and check the root signature contract."""
import collections
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time

import binding_plan
import exe_dxbc
import gpu_bindings
import lift
import measure
import rpf9_shaders

DUMP, RPF, WORK, OUT = sys.argv[1:5]
ONLY = sys.argv[5] if len(sys.argv) > 5 and not sys.argv[5].startswith("--") else ""
SHIFT = 1 if "--mutate-blob" in sys.argv else 0
PLAN = next((a for a in sys.argv[6:] if not a.startswith("--")), gpu_bindings.PLAN)


def tsv(name, cols):
    return [dict(zip(cols, line.rstrip("\n").split("\t"))) for line in open(os.path.join(DUMP, name))]


def psv_numthreads(body, chunks):
    for fourcc, off, size in chunks:
        if fourcc == b"PSV0":
            data = body[off + 8:off + 8 + size]
            info = struct.unpack_from("<I", data, 0)[0]
            if info >= 48:
                return list(struct.unpack_from("<3I", data, 4 + 36))
    return None


DECL = re.compile(r"^.*?\bg_(srv|uav|cbv)(\d+) : register\(([tub])(\d+), space(\d+)\)", re.M)


def declarations_of(hlsl):
    return [(kind, int(index), letter, int(number), int(space)) for kind, index, letter, number, space in DECL.findall(hlsl)]


calls = tsv("calls.tsv", ["call", "caller", "sha256", "size", "fresh", "rs", "ext", "types", "flags", "cached"])
os.makedirs(WORK, exist_ok=True)
with open(RPF, "rb") as fp:
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    im = {}
    for start, name, flags, code_off, dsize, usize in records:
        if name.startswith(b"im:"):
            im[hashlib.sha256(rpf9_shaders.inflate_record(mm, code_off, dsize, usize)).hexdigest()] = name.decode("latin1")

plan = gpu_bindings.load(PLAN)
rows = []
for c in calls:
    sha = c["sha256"]
    row = {"sha256": sha, "rpf_name": im.get(sha), "rs_sha256": c["rs"], "caller": c["caller"]}
    if ONLY and ONLY not in (row["rpf_name"] or ""):
        continue
    try:
        rec = gpu_bindings.shader(plan, sha)
        lay = gpu_bindings.layout(plan, rec)
        raw = open(os.path.join(DUMP, "cs-%s.bin" % sha), "rb").read()
        body, chunks = exe_dxbc.container_at(raw, 0)
        stage_id, stages = rpf9_shaders.dxil_stages(body)
        fssm = stages[0]["fssm"]
        psv = psv_numthreads(body, chunks)
        numthreads = tuple(psv) if psv is not None else tuple(struct.unpack_from("<3I", fssm, 0x13C))
        rsrc2 = struct.unpack_from("<I", fssm, 0x138)[0]
        binding_plan.check(plan, sha, rsrc2)
        sig = {"in": rpf9_shaders.dxbc_signature(body, b"ISG1"), "out": rpf9_shaders.dxbc_signature(body, b"OSG1"),
               "numthreads": numthreads, "rsrc2": rsrc2}
        t0 = time.perf_counter()
        lifter, ins = lift.lift_function(stages[0]["code"], "cs", sig, bindings=lay)
        hlsl = lifter.render()
        row["lift_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        row["instructions"] = len(ins)
        row["slots"] = [[s, lay["slots"][s]["kind"], lay["slots"][s]["index"]] for s in lay["order"]]
        row["counts"] = dict(lay["counts"])
        if "g_mem" in hlsl or "g_out" in hlsl:
            row.update({"status": "leaked_cpu_memory", "detail": "g_mem/g_out in the GPU-path HLSL"})
            rows.append(row)
            continue
        game = plan["root_signatures"][rec["rs_sha256"]]
        blob = gpu_bindings.signature(lay, SHIFT)
        problems = gpu_bindings.problems(game, lay) + gpu_bindings.signature_matches(blob, lay)
        row["differences"] = gpu_bindings.differences(game, lay)
        declared = declarations_of(hlsl)
        expected = {"%s%d" % (entry["kind"], entry["index"]): (entry["register"], entry["space"])
                    for entry in lay["slots"].values()}
        for kind, index, letter, number, space in declared:
            want = expected.get("%s%d" % (kind, index))
            if want is None or want != ("%s%d" % (letter, number), space):
                problems.append("declaration %s%d space %d is not the plan register %s" % (letter, number, space, want))
        if len(declared) != sum(1 for s in lay["order"]):
            problems.append("declared %d resources for %d slots" % (len(declared), len(lay["order"])))
        row["widening"] = gpu_bindings.widening(game, lay)
        if problems:
            row.update({"status": "binding_mismatch", "detail": "; ".join(problems)[:200]})
        path = os.path.join(WORK, "cs_gpu_%s.hlsl" % sha[:16])
        with open(path, "w") as fh:
            fh.write(hlsl)
        rootsig = os.path.join(WORK, "rs_%s.rts0" % sha[:16])
        with open(rootsig, "wb") as fh:
            fh.write(blob)
        status, detail = measure.compile_and_validate(hlsl, "CS", WORK, "gpu" + sha[:8], rootsig=rootsig)
        row["status"] = status if not problems else "binding_mismatch"
        row["detail"] = "; ".join(problems)[:200] if problems else detail
    except binding_plan.PlanError as e:
        row.update({"status": "plan_mismatch", "detail": str(e)[:160]})
    except (KeyError, ValueError) as e:
        row.update({"status": "layout_error", "detail": str(e)[:160]})
    except Exception as e:
        if isinstance(e, lift.Unsupported):
            row.update({"status": "unsupported", "detail": "%s@%d" % (e.op, e.offset)})
        else:
            row.update({"status": "lifter_error", "detail": "%s: %s" % (type(e).__name__, str(e)[:160])})
    rows.append(row)

tally = collections.Counter(r.get("status") for r in rows)
summary = {"n": len(rows), "valid": tally["valid"], "dxc_error": tally["dxc_error"], "dxv_reject": tally["dxv_reject"],
           "unsupported": tally["unsupported"], "lifter_error": tally["lifter_error"], "plan_mismatch": tally["plan_mismatch"],
           "layout_error": tally["layout_error"], "binding_mismatch": tally["binding_mismatch"],
           "leaked_cpu_memory": tally["leaked_cpu_memory"],
           "failure_classes": sorted((k, v) for k, v in collections.Counter(r.get("detail") for r in rows if r.get("status") not in ("valid",)).items())}
with open(OUT, "w") as fh:
    json.dump({"summary": summary, "rows": rows}, fh, indent=1)
print(json.dumps(summary, indent=1))
