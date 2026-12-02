"""Extract the DXBC containers embedded in the title executable and run the M8 lifter on each."""
import argparse
import collections
import hashlib
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import time

import amdgcn
import evaluate
import lift
import measure
import rpf9_shaders

MAGIC = b"DXBC"
XBCH = b"XBCH"


def container_at(mm, off):
    if off + 32 > len(mm) or mm[off:off + 4] != MAGIC:
        return None
    total, count = struct.unpack_from("<II", mm, off + 24)
    if total < 32 or count == 0 or count > 64 or 32 + 4 * count > total or off + total > len(mm):
        return None
    body = mm[off:off + total]
    try:
        chunks = rpf9_shaders.dxbc_chunks(body)
    except rpf9_shaders.Rpf9Error:
        return None
    return body, chunks


def scan(mm):
    found = []
    pos = 0
    while True:
        i = mm.find(MAGIC, pos)
        if i < 0:
            break
        pos = i + 4
        got = container_at(mm, i)
        if got:
            found.append((i,) + got)
    return found


def instr_text(ins):
    f = ins.fields
    return "%s %s" % (ins.name, " ".join("%s=%s" % (k, f[k]) for k in sorted(f) if k not in ("words",)))


def stream_of(code):
    body, _ = amdgcn.split_stream(code)
    body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
    return amdgcn.decode(struct.pack("<%dI" % len(body), *body))


def describe(body, chunks):
    info = {
        "size": len(body),
        "chunks": [{"fourcc": f.decode("latin1"), "offset": o, "size": s} for f, o, s in chunks],
        "sha256": hashlib.sha256(body).hexdigest(),
        "xbch_magic_count": sum(1 for i in range(len(body) - 3) if body[i:i + 4] == XBCH),
        "stage_id": None,
        "stage": None,
        "hw_stages": 0,
        "stage_err": None,
    }
    for fourcc, off, size in chunks:
        if fourcc == b"PRIV":
            data = body[off + 8:off + 8 + size]
            info["priv"] = {"size": size, "sha256_16": hashlib.sha256(data).hexdigest()[:16],
                            "head": " ".join("%02x" % b for b in data[:32])}
    try:
        stage_id, stages = rpf9_shaders.dxil_stages(body)
    except Exception as e:
        info["stage_err"] = "%s: %s" % (type(e).__name__, str(e)[:120])
        return info
    info["stage_id"] = stage_id
    info["stage"] = rpf9_shaders.STAGE_ID.get(stage_id, "UNK")
    info["hw_stages"] = len(stages)
    for n, st in enumerate(stages):
        ins = stream_of(st["code"])
        hist = collections.Counter(i.name for i in ins)
        info["hw_stage_%d" % n] = {
            "xdat_version": st["xdat_version"],
            "code_bytes": len(st["code"]),
            "fssm_bytes": len(st["fssm"]),
            "instructions": len(ins),
            "opcodes": hist.most_common(),
        }
    return info


def lift_stream(code, stage, workdir, tag, n, lanes, sig=None):
    ins = stream_of(code)
    row = {"hw_stage": n, "stage": stage, "instructions": len(ins)}
    isa = evaluate.Isa(ins, 0, stage=stage.lower(), wave32=(sig or {}).get("wave32"))
    try:
        isa.run()
    except lift.Unsupported as e:
        row["isa_runs"] = False
        row["isa_stop"] = "%s@%d" % (e.op, e.offset)
    except Exception as e:
        row["isa_runs"] = False
        row["isa_stop"] = "%s: %s" % (type(e).__name__, str(e)[:120])
    else:
        row["isa_runs"] = True
        row["isa_stop"] = None
    profile = {"VS": "vs_6_0", "PS": "ps_6_0", "CS": "cs_6_0", "GS": "gs_6_0", "MS": "ms_6_0"}.get(stage)
    t0 = time.perf_counter()
    try:
        lifter, lifted = lift.lift_function(code, stage.lower(), sig)
        hlsl = lifter.render()
    except lift.Unsupported as e:
        idx = [k for k, i in enumerate(ins) if i.offset == e.offset]
        row.update({"status": "unsupported", "detail": "%s@%d" % (e.op, e.offset), "detail_full": str(e),
                    "stop_index": idx[0] if idx else None,
                    "stop_instruction": instr_text(ins[idx[0]]) if idx else None,
                    "equivalent": None, "lift_ms": round((time.perf_counter() - t0) * 1000, 3)})
        return row
    except Exception as e:
        row.update({"status": "lifter_error", "detail": "%s: %s" % (type(e).__name__, str(e)[:160]),
                    "equivalent": None, "lift_ms": round((time.perf_counter() - t0) * 1000, 3)})
        return row
    row["lift_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    hlsl_path = os.path.join(workdir, "%s_s%d.hlsl" % (tag, n))
    with open(hlsl_path, "w") as fp:
        fp.write(hlsl)
    if profile is None:
        row.update({"status": "no_profile", "detail": "no DXC profile for stage %s" % stage})
    else:
        dxil_path = os.path.join(workdir, "%s_s%d.dxil" % (tag, n))
        p = subprocess.run([os.path.join(measure.DXC, "bin", "dxc"), "-T", profile, "-E", "main", "-Gis",
                            "-Fo", dxil_path, hlsl_path], capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            row.update({"status": "dxc_error", "detail": (p.stdout + p.stderr).strip().splitlines()[0][:200]})
        else:
            v = subprocess.run([os.path.join(measure.DXC, "bin", "dxv"), dxil_path], capture_output=True,
                               text=True, timeout=120)
            if v.returncode != 0:
                row.update({"status": "dxv_reject", "detail": (v.stdout + v.stderr).strip().splitlines()[0][:200]})
            else:
                row.update({"status": "valid", "detail": (v.stdout + v.stderr).strip().splitlines()[0][:200]})
    ok, detail = measure.equivalence(code, stage.lower(), lanes, sig)
    row["equivalent"] = ok
    row["equiv_detail"] = detail
    return row


SMEM_CASES = [
    {"op": 8, "sdst": 4, "sbase": 0, "soffset": 0xFA, "offset": 0, "glc": False},
    {"op": 8, "sdst": 7, "sbase": 12, "soffset": 0xFA, "offset": 0x24, "glc": False},
    {"op": 9, "sdst": 40, "sbase": 4, "soffset": 0, "offset": 0x100, "glc": True},
    {"op": 10, "sdst": 20, "sbase": 32, "soffset": 0, "offset": 0, "glc": False},
    {"op": 8, "sdst": 3, "sbase": 8, "soffset": 0, "offset": 0xFFFFF, "glc": False},
]

MUBUF_CASES = [
    {"op": 15, "vdst": 1, "vaddr": 1, "srsrc": 0, "soffset": 0x80, "offset": 0, "offen": True, "idxen": False},
    {"op": 14, "vdst": 0, "vaddr": 0, "srsrc": 0, "soffset": 0x80, "offset": 0, "offen": True, "idxen": False},
    {"op": 14, "vdst": 8, "vaddr": 7, "srsrc": 12, "soffset": 0x81, "offset": 0x24, "offen": True, "idxen": True},
    {"op": 12, "vdst": 16, "vaddr": 0, "srsrc": 4, "soffset": 0x80, "offset": 0x80, "offen": False, "idxen": False},
]


def encode_smem(c):
    w = (0x3D << 26) | (c["op"] << 18) | (int(c["glc"]) << 16) | (c["sdst"] << 6) | ((c["sbase"] // 4) << 1)
    w1 = ((c["soffset"] & 0xFF) << 24) | (c["offset"] & 0xFFFFF)
    return w, w1


def encode_mubuf(c):
    w = (0x38 << 26) | (c["op"] << 18) | (int(c["offen"]) << 12) | (int(c["idxen"]) << 13) | (c["offset"] & 0xFFF)
    w1 = ((c["soffset"] & 0xFF) << 24) | ((c["srsrc"] // 4) << 16) | (c["vdst"] << 8) | c["vaddr"]
    return w, w1


def disassemble(pairs):
    text = "\n".join(" ".join("0x%02x" % b for b in struct.pack("<II", w, w1)) for w, w1 in pairs)
    p = subprocess.run(["llvm-mc", "--disassemble", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1030"],
                       input=text, capture_output=True, text=True)
    return [ln.strip() for ln in p.stdout.splitlines()], p.stderr


def reassemble(line):
    p = subprocess.run(["llvm-mc", "--assemble", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1030", "--show-encoding"],
                       input=line + "\n", capture_output=True, text=True)
    m = re.search(r"encoding: \[([^]]*)\]", p.stdout)
    if m is None:
        return None, (p.stdout + p.stderr).strip()[:200]
    return bytes(int(x, 16) for x in m.group(1).split(",")), None


def roundtrip(fmt, case):
    if fmt == "smem":
        w, w1 = encode_smem(case)
    else:
        w, w1 = encode_mubuf(case)
    ins = amdgcn.decode_at([w, w1], 0)
    bad = []
    if ins.format != fmt:
        bad.append("format=%s want %s" % (ins.format, fmt))
    for key, value in case.items():
        got = ins.fields.get(key)
        if got != value:
            bad.append("%s=%r want %r" % (key, got, value))
    return ins, bad


def cmd_fieldmap(_args):
    failures = 0
    checks = 0
    for fmt, cases in (("smem", SMEM_CASES), ("mubuf", MUBUF_CASES)):
        text, err = disassemble([encode_smem(c) if fmt == "smem" else encode_mubuf(c) for c in cases])
        if err.strip():
            print("[fieldmap] llvm-mc stderr: %s" % err.strip().splitlines()[0])
        for case, line in zip(cases, text):
            ins, bad = roundtrip(fmt, case)
            w, w1 = encode_smem(case) if fmt == "smem" else encode_mubuf(case)
            back, err = reassemble(line)
            checks += 1
            if back != struct.pack("<II", w, w1):
                bad.append("reassembled %s want %s (%s)" % (back.hex() if back else None, struct.pack("<II", w, w1).hex(), err))
            if bad:
                failures += 1
                print("[fieldmap] FAIL %s %s" % (fmt, case))
                print("  llvm-mc: %s" % line)
                for b in bad:
                    print("  %s" % b)
            else:
                print("[fieldmap] ok   %s %s | %s" % (fmt, case, line))
    print("[fieldmap] %d/%d cases agree with llvm-mc" % (checks - failures, checks))
    return 0 if failures == 0 else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--index", type=int, help="lift only the container with this index")
    ap.add_argument("--fieldmap", action="store_true", help="check the smem/mubuf field decode against llvm-mc and exit")
    args = ap.parse_args()
    if args.fieldmap:
        return cmd_fieldmap(args)
    os.makedirs(args.workdir, exist_ok=True)
    with open(args.exe, "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    found = scan(mm)
    data = mm[:]
    rows = []
    for i, (off, body, chunks) in enumerate(found):
        if args.index is not None and i != args.index:
            continue
        row = {"index": i, "file_offset": off, "sha256_16": hashlib.sha256(body).hexdigest()[:16]}
        row.update(describe(body, chunks))
        with open(os.path.join(args.workdir, "exe%02d.dxbc" % i), "wb") as fp:
            fp.write(body)
        if row["stage_err"] is None:
            row["lift"] = [lift_stream(st["code"], row["stage"], args.workdir, "exe%02d" % i, n, args.lanes,
                                       lift.record_signature(body, row["stage"], st["fssm"]))
                           for n, st in enumerate(rpf9_shaders.dxil_stages(body)[1])]
        rows.append(row)
    summary = {
        "exe": os.path.abspath(args.exe),
        "exe_size": len(data),
        "exe_sha256": hashlib.sha256(data).hexdigest(),
        "dxbc_magic_count": data.count(MAGIC),
        "xbch_magic_count": data.count(XBCH),
        "containers": len(found),
        "measured": len(rows),
        "compiles": sum(1 for r in rows if r.get("lift") and all(s["status"] == "valid" for s in r["lift"])),
        "equivalent": sum(1 for r in rows if r.get("lift") and all(s.get("equivalent") is True for s in r["lift"])),
        "label": "compiles = dxc+dxv per hardware stage; equivalent = CPU evaluator ISA reference vs lifted HLSL",
    }
    with open(args.out, "w") as fp:
        json.dump({"summary": summary, "rows": rows}, fp, indent=1)
    print(json.dumps(summary, indent=1))
    for r in rows:
        print("container %d off=%d size=%d stage=%s hw=%d chunks=%s priv=%s" % (
            r["index"], r["file_offset"], r["size"], r["stage"], r["hw_stages"],
            ",".join(c["fourcc"] for c in r["chunks"]), r.get("priv", {}).get("head", "-")))
        for s in r.get("lift", []):
            print("  hw_stage %d: ins=%d isa_runs=%s status=%s equiv=%s %s" % (
                s["hw_stage"], s["instructions"], s.get("isa_runs"), s["status"], s.get("equivalent"), s["detail"]))
            if s.get("stop_instruction"):
                print("    at ins[%d]: %s" % (s["stop_index"], s["stop_instruction"]))


if __name__ == "__main__":
    main()