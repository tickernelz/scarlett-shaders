"""Compile and validate the HLSL the lifter emits for one typed load of every modelled MTBUF format."""
import collections
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, MODULE)

import amdgcn
import lift

DXC = os.environ.get("DXC_DIR") or os.path.join(MODULE, "..", "..", "tools", "dxc")


def ins(offset, fmt, name, opcode, size, fields):
    return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)


def program(fmt, op):
    load = ins(0, "mtbuf", amdgcn.MTBUF_OPS[op], op, 8,
               {"op": op, "vdst": 4, "vaddr": 0, "srsrc": 0, "soffset": 0x80, "idxen": False,
                "offen": True, "offset": 0, "fmt": fmt, "glc": False, "dlc": False, "slc": False, "tfe": False})
    export = ins(8, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, True, True), "done": True,
                                         "compr": False, "vm": True, "src": [4, 5, 6, 7]})
    end = amdgcn.Decoded(16, "sopp", 129, "s_endpgm", [0], {"simm16": 0, "simm16_signed": 0})
    return [load, export, end]


def main():
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    tally = collections.Counter()
    for fmt in sorted(amdgcn.MTBUF_FORMATS):
        name, widths, numfmt = amdgcn.mtbuf_spec(fmt)
        if not amdgcn.mtbuf_supported(name, widths, numfmt):
            continue
        for op in range(4):
            lifter, _ = lift.lift_function(None, "ps", {}, ins=program(fmt, op))
            hlsl = os.path.join(work, "%s_op%d.hlsl" % (name, op))
            dxil = os.path.join(work, "%s_op%d.dxil" % (name, op))
            with open(hlsl, "w") as f:
                f.write(lifter.render())
            p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "ps_6_0", "-E", "main", "-Gis",
                                "-Fo", dxil, hlsl], capture_output=True, text=True, timeout=120)
            if p.returncode != 0:
                tally["dxc_error"] += 1
                print("dxc_error %s_op%d: %s" % (name, op, (p.stdout + p.stderr).strip().splitlines()[0][:140]))
                continue
            v = subprocess.run([os.path.join(DXC, "bin", "dxv"), dxil], capture_output=True, text=True, timeout=120)
            if v.returncode != 0:
                tally["dxv_reject"] += 1
                print("dxv_reject %s_op%d: %s" % (name, op, (v.stdout + v.stderr).strip().splitlines()[0][:140]))
                continue
            tally["valid"] += 1
    print("typed loads compiled: %s" % dict(tally))
    return 0 if tally["valid"] and not (tally["dxc_error"] + tally["dxv_reject"]) else 1


if __name__ == "__main__":
    sys.exit(main())
