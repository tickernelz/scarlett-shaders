"""Decode-only census of every hardware stage in shaders.rpf: size consistency and None-named instructions per opcode."""
import argparse
import collections
import json
import mmap
import os
import struct
import sys

import amdgcn
import rpf9_shaders

DEFAULT_RPF = os.environ.get("RPF_PATH", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rpf", nargs="?", default=DEFAULT_RPF)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(args.rpf, "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    base = (amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS) * 4
    stat = collections.Counter()
    none_by_op = collections.Counter()
    none_example = {}
    nsa = collections.Counter()
    mods = collections.Counter()
    for rec in records:
        dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
        for st in rpf9_shaders.dxil_stages(dxbc)[1]:
            words, _ = amdgcn.split_stream(st["code"])
            words = words[base // 4:]
            body = struct.pack("<%dI" % len(words), *words)
            stat["stages"] += 1
            decoded = amdgcn.decode(body)
            stat["instructions"] += len(decoded)
            last = decoded[-1]
            if last.name != "s_endpgm" or last.offset + last.size != len(body):
                stat["stages_misaligned"] += 1
                if stat["stages_misaligned"] <= 8:
                    stat["misaligned_example_%d" % stat["stages_misaligned"]] = "%s last=%s off=%d size=%d body=%d" % (
                        rec[1].decode()[:40], last.name, last.offset, last.size, len(body))
            for ins in decoded:
                f = ins.fields
                if ins.format == "mimg":
                    nsa[f["nsa"]] += 1
                if ins.format == "vop3":
                    if f["clamp"]:
                        mods["vop3_clamp"] += 1
                    if f["omod"]:
                        mods["vop3_omod_%d" % f["omod"]] += 1
                    if any(f["neg"]):
                        mods["vop3_neg"] += 1
                    if any(f["abs"]):
                        mods["vop3_abs"] += 1
                    if any(f["op_sel"]):
                        mods["vop3_op_sel"] += 1
                if ins.name is None and not f.get("modifier"):
                    label = "%s/0x%x" % (ins.format, ins.opcode or 0)
                    none_by_op[label] += 1
                    none_example.setdefault(label, " ".join("%08x" % x for x in ins.words))
    summary = {"records": len(records), **{k: v for k, v in stat.items()},
               "mimg_nsa": {str(k): v for k, v in sorted(nsa.items())},
               "vop3_modifiers": dict(sorted(mods.items())),
               "none_by_op": dict(none_by_op.most_common()), "none_examples": none_example}
    text = json.dumps(summary, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as fp:
            fp.write(text + chr(10))
    sys.exit(1 if stat["stages_misaligned"] else 0)


if __name__ == "__main__":
    main()
