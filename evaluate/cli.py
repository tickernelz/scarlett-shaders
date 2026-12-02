"""Command line: the ISA against the lifted HLSL for one record, and the workgroup runner."""

import sys

import lift
import rpf9_shaders

from .ops import bits, same_bits, u32
from .harness import cs_regs, render_env
from .isa import Isa


def swizzle_target(lane, imm):
    if imm & 0x8000:
        raise lift.Unsupported("isa-ds_swizzle_qdmode", 0)
    and_mask = imm & 0x1F
    or_mask = (imm >> 5) & 0x1F
    xor_mask = (imm >> 10) & 0x1F
    return (lane & ~0x1F) | ((((lane & 0x1F) & and_mask) | or_mask) ^ xor_mask)


def cs_workgroup(ins, numthreads, gid, mem, lds, key=0, layout=None, wave32=None):
    stops = frozenset(n for n, i in enumerate(ins) if i.name in ("s_barrier", "ds_swizzle_b32", "v_readlane_b32"))
    threads = numthreads[0] * numthreads[1] * numthreads[2]
    states = [Isa(ins, lane, regs=cs_regs(lane, numthreads, gid, key, layout), mem=mem, lds=lds, stage="cs",
                  wave32=wave32) for lane in range(threads)]
    for st in states:
        st.scc = 0
    pc = [0] * threads
    while True:
        live = []
        for n, st in enumerate(states):
            if pc[n] is None:
                continue
            kind, at = st.run_to(pc[n], stops)
            if kind == "barrier":
                pc[n] = at
                live.append(n)
            else:
                pc[n] = None
        if not live:
            return states
        if len({pc[n] for n in live}) != 1:
            raise lift.Unsupported("cs_workgroup_divergent_stop", ins[pc[live[0]]].offset)
        here = ins[pc[live[0]]]
        if here.name == "s_barrier":
            for n in live:
                pc[n] = pc[n] + 1
            continue
        f = here.fields
        if here.name == "ds_swizzle_b32":
            imm = f["offset0"] | (f["offset1"] << 8)
            vals = [st.v.get(f["vaddr"], 0) for st in states]
            for n in live:
                target = swizzle_target(n, imm)
                states[n].v[f["vdst"]] = vals[target] if 0 <= target < threads else 0
                pc[n] = pc[n] + 1
        else:
            for n in live:
                lane = states[n].val(f["src1"]) & 63
                peer = (n & ~0x3F) | lane
                states[n].s[f["vdst"]] = states[peer].val(f["src0"]) if 0 <= peer < threads else 0
                pc[n] = pc[n] + 1
    return states


def record0_cases(dxbc_bytes, lanes=(0, 1, 2)):
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    lifter, ins = lift.lift_function(stages[0]["code"], "vs")
    text = lifter.render()
    rows = []
    for lane in lanes:
        isa = Isa(ins, lane, stage="vs").run()
        hl = render_env(text, lane)
        for tgt in sorted(set(isa) | set(hl)):
            for k in range(4):
                want = isa.get(tgt, [None] * 4)[k]
                got = hl.get(tgt, [None] * 4)[k]
                got_bits = bits(got) if isinstance(got, float) else (u32(got) if got is not None else None)
                rows.append((lane, tgt, k, want, got_bits, want is None or same_bits(want, got_bits)))
    return rows


def main():
    dxbc = open(sys.argv[1], "rb").read()
    rows = record0_cases(dxbc)
    bad = [r for r in rows if not r[5]]
    for lane, tgt, k, want, got, ok in rows:
        print("lane=%d %-6s .%s isa=%08x hlsl=%08x %s" % (lane, tgt, "xyzw"[k], want or 0, got or 0, "OK" if ok else "MISMATCH"))
    print("components=%d mismatch=%d" % (len(rows), len(bad)))
    sys.exit(1 if bad else 0)
