"""Decode-only scans behind evidence/shift-operand/corpus.txt: 64-bit literal operands and shift amounts."""
import collections
import mmap
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import amdgcn
import rpf9_shaders


def main():
    base = (amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS) * 4
    literals = collections.Counter()
    shifts = collections.Counter()
    with open(sys.argv[1], "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        for rec in rpf9_shaders.scan(mm):
            dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
            for st in rpf9_shaders.dxil_stages(dxbc)[1]:
                words, _ = amdgcn.split_stream(st["code"])
                body = struct.pack("<%dI" % len(words[base // 4:]), *words[base // 4:])
                for ins in amdgcn.decode(body):
                    f = ins.fields
                    if ins.format in ("sop1", "sop2") and ins.name and ins.name.endswith("_b64"):
                        if f.get("ssrc0") == 255:
                            literals[(ins.format, ins.name, "ssrc0")] += 1
                        if f.get("ssrc1") == 255:
                            literals[(ins.format, ins.name, "ssrc1")] += 1
                    if ins.name in ("s_lshl_b64", "s_lshr_b64"):
                        shifts[(ins.name, source_class(f["ssrc1"]))] += 1
    print("64-bit SOP1/SOP2 operands that are a literal:", dict(literals))
    print("s_lshl_b64/s_lshr_b64 by ssrc1:", dict(sorted(shifts.items())))


def source_class(raw):
    if raw == 255:
        return "literal"
    if 240 <= raw <= 248:
        return "inline_%d" % raw
    if 128 <= raw <= 192:
        return "intconst_%d" % (raw - 128)
    if 193 <= raw <= 208:
        return "intneg_%d" % raw
    if raw in (106, 107, 124, 126, 127):
        return "special_%d" % raw
    if raw < 128:
        return "sgpr"
    return "other_%d" % raw


if __name__ == "__main__":
    main()
