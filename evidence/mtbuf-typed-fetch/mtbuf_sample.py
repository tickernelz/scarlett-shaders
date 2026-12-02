"""Measure the typed-buffer loads of a shader-pack sample: which formats appear and whether the lifter models each one alone."""
import collections
import mmap
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, MODULE)

import amdgcn
import lift
import rpf9_shaders


def end(offset):
    return amdgcn.Decoded(offset, "sopp", 129, "s_endpgm", [0], {"simm16": 0, "simm16_signed": 0})


def lift_one(ins):
    try:
        lift.lift_function(None, "vs", {}, ins=[ins, end(4)])
    except lift.Unsupported as e:
        return e.op, e.detail
    except Exception as e:
        return type(e).__name__, str(e)[:80]
    return None, ""


def main():
    rpf = sys.argv[1]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    fp = open(rpf, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    shapes = collections.Counter()
    verdicts = collections.Counter()
    details = collections.Counter()
    records_with = 0
    scanned = 0
    for i, rec in enumerate(records):
        if scanned >= count:
            break
        dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
        stage_id, stages = rpf9_shaders.dxil_stages(dxbc)
        if rpf9_shaders.STAGE_ID.get(stage_id, "UNK") != "MS":
            continue
        scanned += 1
        ins_list = amdgcn.decode(stages[0]["code"])
        hits = [x for x in ins_list if x.format == "mtbuf"]
        if hits:
            records_with += 1
        for x in hits:
            name, widths, numfmt = amdgcn.mtbuf_spec(x.fields["fmt"])
            shapes[(x.name, name or "fmt_%d" % x.fields["fmt"])] += 1
            op, detail = lift_one(x)
            verdicts[op or "modelled"] += 1
            if op:
                details["%s: %s" % (op, detail)] += 1
    print("records scanned: %d (stage MS), records carrying a MTBUF load: %d" % (scanned, records_with))
    print("MTBUF loads: %d" % sum(shapes.values()))
    print("")
    print("by instruction and format:")
    for (op, fmt), n in sorted(shapes.items(), key=lambda kv: (-kv[1], kv[0])):
        print("  %-26s %-18s %d" % (op, fmt, n))
    print("")
    print("lift verdict per instruction:")
    for verdict, n in sorted(verdicts.items(), key=lambda kv: -kv[1]):
        print("  %-24s %d" % (verdict, n))
    for line, n in sorted(details.items(), key=lambda kv: -kv[1]):
        print("  refusal: %-60s %d" % (line[:60], n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
