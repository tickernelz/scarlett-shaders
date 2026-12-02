"""Compute binding plan: which user SGPR carries which root signature parameter, per compute PSO."""
import argparse
import json
import os
import re
import struct
import sys

import amdgcn
import exe_dxbc
import lift
import rpf9_shaders

DRIVER_SGPRS = 4
APPEND = 0xFFFFFFFF
ZERO = 128
SLOT_BYTES = 32
PARAM_KINDS = {0: "descriptor_table", 1: "constants", 2: "root_cbv", 3: "root_srv", 4: "root_uav"}
RANGE_KINDS = {0: "srv", 1: "uav", 2: "cbv", 3: "sampler"}
VISIBILITY = {0: "all", 1: "vertex", 2: "hull", 3: "domain", 4: "geometry", 5: "pixel", 6: "amplification", 7: "mesh"}
RANGE_PREFIX = {"srv": "t", "uav": "u", "cbv": "b", "sampler": "s"}
PLAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compute_binding_plan.json")


class PlanError(Exception):
    pass


def rts0(blob):
    found = exe_dxbc.container_at(blob, 0)
    if found is None:
        raise PlanError("root signature is not a DXBC container")
    body, chunks = found
    for fourcc, off, size in chunks:
        if fourcc == b"RTS0":
            return body[off + 8:off + 8 + size]
    raise PlanError("DXBC container has no RTS0 chunk")


def root_signature(blob):
    data = rts0(blob)
    version, count, params_at, samplers, samplers_at, flags = struct.unpack_from("<6I", data, 0)
    if version not in (1, 2):
        raise PlanError("root signature version %d" % version)
    params = []
    for index in range(count):
        kind_id, visibility, at = struct.unpack_from("<3I", data, params_at + 12 * index)
        if kind_id not in PARAM_KINDS:
            raise PlanError("root parameter %d has type %d" % (index, kind_id))
        param = {"index": index, "kind": PARAM_KINDS[kind_id], "visibility": VISIBILITY.get(visibility, visibility)}
        if kind_id == 0:
            nranges, ranges_at = struct.unpack_from("<2I", data, at)
            stride = 24 if version == 2 else 20
            ranges = []
            cursor = 0
            for k in range(nranges):
                fields = struct.unpack_from("<6I" if version == 2 else "<5I", data, ranges_at + stride * k)
                rtype, num, reg, space = fields[:4]
                offset = fields[-1]
                start = cursor if offset == APPEND else offset
                kind = RANGE_KINDS[rtype]
                ranges.append({"kind": kind, "register": "%s%d" % (RANGE_PREFIX[kind], reg), "space": space,
                               "count": num, "flags": fields[4] if version == 2 else 0, "descriptor_offset": start})
                cursor = start + num
            param["ranges"] = ranges
        elif kind_id == 1:
            reg, space, values = struct.unpack_from("<3I", data, at)
            param.update({"register": "b%d" % reg, "space": space, "count": values})
        else:
            reg, space = struct.unpack_from("<2I", data, at)
            param.update({"register": "%s%d" % ("btu"[kind_id - 2], reg), "space": space})
        params.append(param)
    statics = []
    for k in range(samplers):
        reg, space, visibility = struct.unpack_from("<3I", data, samplers_at + 52 * k + 40)
        statics.append({"register": "s%d" % reg, "space": space, "visibility": VISIBILITY.get(visibility, visibility)})
    return {"version": "1.%d" % (version - 1), "flags": "0x%x" % flags, "params": params, "static_samplers": statics}


def param_width(param):
    if param["kind"] == "descriptor_table":
        return 1
    if param["kind"] == "constants":
        return param["count"]
    raise PlanError("root parameter %d is a %s; its user SGPR width is not proven" % (param["index"], param["kind"]))


def layout(rs, rsrc2):
    user, group, tidig = lift.cs_layout(rsrc2)
    sgprs = [{"sgpr": [0, DRIVER_SGPRS - 1], "role": "driver"}]
    at = DRIVER_SGPRS
    for param in rs["params"]:
        width = param_width(param)
        sgprs.append({"sgpr": [at, at + width - 1], "role": "root_param", "param": param["index"], "kind": param["kind"]})
        at += width
    if at != user:
        raise PlanError("RSRC2 0x%08x has %d user SGPRs; the root signature needs %d" % (rsrc2, user, at))
    return {"user_sgpr": user, "sgprs": sgprs, "group_id_sgpr": list(group), "thread_id_components": tidig}


def slot_kind(uses):
    ops = {use.split("@")[0] for use in uses}
    if any(op.startswith(("image_store", "image_atomic")) for op in ops):
        return "uav"
    if ops and all(op.startswith(("image_sample", "image_gather")) for op in ops):
        return "srv"
    if ops and all(op.startswith("image_load") for op in ops):
        return "image_read"
    if ops and all(op.startswith("s_buffer_load") for op in ops):
        return "cbv"
    return "unresolved"


def width_of(name):
    found = re.search(r"dword(?:x(\d+))?$", name or "")
    if not found:
        return 1
    return int(found.group(1) or 1)


def span(first, count):
    return set(range(first, first + count)) if first is not None and first < 106 else set()


def raw_sgpr(raw):
    return raw if raw <= 105 else None


def access(ins):
    f = ins.fields or {}
    name = ins.name or ""
    wide = 2 if name.endswith(("_b64", "_u64", "_i64")) else 1
    reads, writes = set(), set()
    if ins.format == "smem":
        reads |= span(f["sbase"], 2) | span(raw_sgpr(f["soffset"]), 1)
        writes |= span(f["sdst"], width_of(name))
    elif ins.format in ("sop1", "sop2", "sopc"):
        reads |= span(raw_sgpr(f["ssrc0"]), wide)
        if "ssrc1" in f:
            reads |= span(raw_sgpr(f["ssrc1"]), wide)
        if ins.format != "sopc":
            writes |= span(f["sdst"], wide)
    elif ins.format == "sopk":
        if name.startswith("s_movk"):
            writes |= span(f["sdst"], 1)
        elif name.startswith("s_cmpk"):
            reads |= span(f["sdst"], 1)
        else:
            reads |= span(f["sdst"], 1)
            writes |= span(f["sdst"], 1)
    elif ins.format in ("vop1", "vop2", "vopc", "vop3", "vop3p") and name != "v_nop":
        for key in ("src0", "src1", "src2"):
            op = f.get(key)
            if isinstance(op, amdgcn.Operand) and op.kind == "sgpr":
                reads |= span(op.value, 1)
        if "sdst" in f and ins.format == "vop1":
            writes |= span(f["sdst"], 1)
        elif name.startswith(("v_readlane", "v_readfirstlane")):
            writes |= span(f["vdst"], 1)
        elif name.startswith("v_cmp") and ins.format == "vop3":
            writes |= span(f["vdst"], 2)
    elif ins.format in ("mubuf", "mtbuf"):
        reads |= span(f["srsrc"], 4) | span(raw_sgpr(f["soffset"]), 1)
    elif ins.format == "mimg":
        reads |= span(f["srsrc"], 8)
        if "sample" in name or "gather" in name:
            reads |= span(f["ssamp"], 4)
    return reads, writes


def instructions(code):
    body, _ = amdgcn.split_stream(code)
    body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
    return amdgcn.decode(struct.pack("<%dI" % len(body), *body))


def isa_evidence(code, plan):
    user = plan["user_sgpr"]
    owner = {}
    for entry in plan["sgprs"]:
        for reg in range(entry["sgpr"][0], entry["sgpr"][1] + 1):
            owner[reg] = entry
    first = {}
    zero = set()
    table_loads = []
    reads = {}
    live = {}
    for ins in instructions(code):
        got, put = access(ins)
        for key, kind in (("srsrc", ins.format), ("sbase", ins.format), ("ssamp", "sampler")):
            reg = (ins.fields or {}).get(key)
            if ins.format in ("smem", "mubuf", "mtbuf", "mimg") and reg in live and (key != "ssamp" or reg in got):
                load, word = live[reg]
                use = "%s%s" % (ins.name, "" if word == 0 else "@dword%d" % word)
                if use not in load["uses"]:
                    load["uses"].append(use)
        for reg in got:
            if reg < user:
                first.setdefault(reg, "read")
                reads.setdefault(reg, []).append(ins.offset)
        for reg in put:
            if reg < user:
                first.setdefault(reg, "write")
        if ins.format == "smem" and ins.fields["sbase"] < user:
            base = ins.fields["sbase"]
            entry = owner[base]
            if entry.get("kind") != "descriptor_table" or entry["sgpr"][0] != base:
                raise PlanError("%s at 0x%x loads through s%d, which is not a descriptor table" % (ins.name, ins.offset, base))
            if base + 1 not in zero:
                raise PlanError("%s at 0x%x reads s[%d:%d] before the shader zeroes s%d" % (ins.name, ins.offset, base, base + 1, base + 1))
            if ins.fields["offset"] % SLOT_BYTES:
                raise PlanError("%s at 0x%x reads table byte %d, not a %d-byte slot" % (ins.name, ins.offset, ins.fields["offset"], SLOT_BYTES))
            table_loads.append({"param": entry["param"], "slot": ins.fields["offset"] // SLOT_BYTES, "op": ins.name,
                                "dwords": width_of(ins.name), "uses": []})
        for reg in put:
            live.pop(reg, None)
        if table_loads and ins.format == "smem" and ins.fields["sbase"] < user:
            for word in range(table_loads[-1]["dwords"]):
                live[ins.fields["sdst"] + word] = (table_loads[-1], word)
        for reg in put:
            if ins.format == "sop1" and ins.name == "s_mov_b32" and ins.fields["ssrc0"] == ZERO:
                zero.add(reg)
            else:
                zero.discard(reg)
    driver = sorted(reg for reg in range(DRIVER_SGPRS) if first.get(reg) == "read")
    if driver:
        raise PlanError("shader reads driver SGPRs %s before writing them" % driver)
    params = []
    for entry in plan["sgprs"][1:]:
        regs = range(entry["sgpr"][0], entry["sgpr"][1] + 1)
        params.append({"param": entry["param"], "read_first": [first.get(reg) == "read" for reg in regs],
                       "reads": sum(len(reads.get(reg, ())) for reg in regs)})
    for load in table_loads:
        load["kind"] = slot_kind(load["uses"])
    table_loads.sort(key=lambda load: (load["param"], load["slot"]))
    return {"params": params, "table_slots": table_loads}


def shader_bits(blob):
    body, _ = exe_dxbc.container_at(blob, 0)
    _, stages = rpf9_shaders.dxil_stages(body)
    fssm = stages[0]["fssm"]
    return struct.unpack_from("<I", fssm, 0x138)[0], stages[0]["code"]


def build(dump, names):
    calls = [line.rstrip("\n").split("\t") for line in open(os.path.join(dump, "calls.tsv"))]
    signatures = {}
    shaders = []
    for call in calls:
        sha, rs_sha = call[2], call[5]
        if rs_sha not in signatures:
            with open(os.path.join(dump, "rs-%s.bin" % rs_sha), "rb") as fh:
                signatures[rs_sha] = root_signature(fh.read())
        with open(os.path.join(dump, "cs-%s.bin" % sha), "rb") as fh:
            rsrc2, code = shader_bits(fh.read())
        plan = layout(signatures[rs_sha], rsrc2)
        row = {"sha256": sha, "rpf_name": names.get(sha), "rs_sha256": rs_sha, "rsrc2": "0x%08x" % rsrc2}
        row.update(plan)
        row["isa"] = isa_evidence(code, plan)
        shaders.append(row)
    shaders.sort(key=lambda r: r["sha256"])
    return {"label": "user SGPR -> root parameter per compute PSO. s0..s3 are driver-owned and no shader reads them before writing; "
                     "root parameters follow from s4 in parameter order (descriptor table = 1 SGPR, a 32-bit pointer whose high "
                     "word the shader zeroes; constants = 1 SGPR per 32-bit value); group-id SGPRs follow the user SGPRs. "
                     "isa.table_slots: 32-byte table slots the shader loads, kind from the op that consumes the descriptor "
                     "(image_read = image_load only: SRV or read-only UAV)",
            "generator": "python3 binding_plan.py build <compute dump dir> --names evidence/compute-lift/cs_gate.json",
            "root_signatures": dict(sorted(signatures.items())), "shaders": shaders}


def check(plan, sha, rsrc2):
    for row in plan["shaders"]:
        if row["sha256"] == sha:
            got = layout(plan["root_signatures"][row["rs_sha256"]], rsrc2)
            want = {k: row[k] for k in got}
            if got != want:
                raise PlanError("shader %s: RSRC2 0x%08x gives %s, the plan says %s" % (sha[:16], rsrc2, got, want))
            return row
    raise PlanError("shader %s has no binding plan" % sha[:16])


def load(path=PLAN):
    with open(path) as fh:
        return json.load(fh)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("build", "verify"))
    ap.add_argument("dump")
    ap.add_argument("--names")
    ap.add_argument("--out", default=PLAN)
    args = ap.parse_args(argv)
    names = {}
    if args.names:
        names = {r["sha256"]: r["rpf_name"] for r in json.load(open(args.names))["rows"]}
    plan = build(args.dump, names)
    text = json.dumps(plan, indent=1) + "\n"
    if args.command == "build":
        with open(args.out, "w") as fh:
            fh.write(text)
        print("%d shaders, %d root signatures -> %s" % (len(plan["shaders"]), len(plan["root_signatures"]), args.out))
        return 0
    with open(args.out) as fh:
        same = fh.read() == text
    print("%s matches %s: %s" % (args.out, args.dump, same))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
