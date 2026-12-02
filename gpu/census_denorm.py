"""Count hardware stages that execute a denormal-mode, SETREG or DX9-legacy instruction, and which hwreg a SETREG names."""
import argparse
import collections
import json
import mmap
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import rpf9_shaders

WATCHED = ("s_denorm_mode", "s_setreg_b32", "s_setreg_imm32_b32",
           "v_mul_legacy_f32", "v_fma_legacy_f32", "v_mad_legacy_f32", "v_fmac_legacy_f32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rpf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    fp = open(args.rpf, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    stage_hits = collections.Counter()
    instruction_hits = collections.Counter()
    hwregs = collections.Counter()
    mode_values = collections.Counter()
    stages = 0
    sample = []
    for i, rec in enumerate(records):
        if args.limit and i >= args.limit:
            break
        dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
        stage_id, hw = rpf9_shaders.dxil_stages(dxbc)
        for n, stage in enumerate(hw):
            stages += 1
            seen = set()
            for ins in amdgcn.decode(stage["code"]):
                if ins.name not in WATCHED:
                    continue
                instruction_hits[ins.name] += 1
                seen.add(ins.name)
                if ins.name.startswith("s_setreg"):
                    hwregs[ins.fields.get("simm16", 0) & 0x1F] += 1
                    if (ins.fields.get("simm16", 0) & 0x1F) == 1:
                        mode_values["0x%08x" % (ins.fields.get("literal", 0) & 0xFFFFFFFF)] += 1
            for name in seen:
                stage_hits[name] += 1
            if seen and len(sample) < 10:
                sample.append({"record": i, "name": rec[1].decode(), "hw_stage": n, "ops": sorted(seen)})
    out = {"records": len(records) if not args.limit else min(args.limit, len(records)),
           "stages": stages,
           "stages_with_op": dict(stage_hits),
           "instruction_count": dict(instruction_hits),
           "setreg_hwreg_id": {str(k): v for k, v in sorted(hwregs.items())},
           "mode_values": dict(mode_values.most_common(20)),
           "sample": sample}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("records", "stages", "stages_with_op", "setreg_hwreg_id")}, indent=1))


if __name__ == "__main__":
    main()
