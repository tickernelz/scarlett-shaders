"""PC resource bindings for the compute lifter, derived from compute_binding_plan.json (ZHA-8665)."""
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "compute_binding_plan.json")
SLOT_BYTES = 32
KINDS = ("srv", "uav", "cbv")
ROOT_REGISTER = ("b", 502)
VERSION = 2


def load(path=PLAN):
    with open(path) as fh:
        return json.load(fh)


def shader(plan, sha256):
    for rec in plan["shaders"]:
        if rec["sha256"] == sha256:
            return rec
    raise KeyError("shader %s is not in the binding plan" % sha256)


def kind_of(name):
    if name == "image_read":
        return "srv"
    if name not in KINDS:
        raise ValueError("slot kind %r has no PC binding" % name)
    return name


def layout(plan, rec):
    table_sgpr = None
    constant_sgpr = None
    for sgpr in rec["sgprs"]:
        if sgpr.get("role") != "root_param":
            continue
        if sgpr.get("kind") == "descriptor_table":
            table_sgpr = sgpr["sgpr"][0]
        elif sgpr.get("kind") == "constants":
            constant_sgpr = sgpr["sgpr"][0]
    if table_sgpr is None:
        raise ValueError("%s has no descriptor table" % rec["rpf_name"])
    slots = {}
    order = []
    for entry in rec["isa"]["table_slots"]:
        slot, kind = entry["slot"], kind_of(entry["kind"])
        have = slots.get(slot)
        if have and have["kind"] != kind:
            raise ValueError("%s slot %d is both %s and %s" % (rec["rpf_name"], slot, have["kind"], kind))
        if have is None:
            have = slots[slot] = {"slot": slot, "kind": kind, "uses": []}
            order.append(slot)
        have["uses"].append(entry["op"])
    counts = {kind: 0 for kind in KINDS}
    for slot in order:
        entry = slots[slot]
        entry["index"] = counts[entry["kind"]]
        counts[entry["kind"]] += 1
    rs = plan["root_signatures"][rec["rs_sha256"]]
    bases = {}
    constants = 0
    for param in rs["params"]:
        if param["kind"] == "descriptor_table":
            for rng in param["ranges"]:
                base = (rng["register"][0], int(rng["register"][1:]), rng["space"])
                if bases.setdefault(rng["kind"], base) != base:
                    raise ValueError("%s: the game root signature has two %s ranges (%s and %s%d space %d)"
                                     % (rec["rpf_name"], rng["kind"], bases[rng["kind"]], base[0], base[1], base[2]))
        elif param["kind"] == "constants":
            constants = param["count"]
    for slot in order:
        entry = slots[slot]
        if entry["kind"] not in bases:
            raise ValueError("%s reads %s slot %d, the game root signature declares no %s range"
                             % (rec["rpf_name"], entry["kind"], slot, entry["kind"]))
        letter, number, space = bases[entry["kind"]]
        entry["register"] = "%s%d" % (letter, number + entry["index"])
        entry["space"] = space
        entry["buffer"] = "g_cb%d" % entry["index"]
    return {"sha256": rec["sha256"], "rpf_name": rec["rpf_name"], "rs_sha256": rec["rs_sha256"],
            "table_sgpr": table_sgpr, "constant_sgpr": constant_sgpr, "slots": slots, "bases": bases,
            "order": order, "counts": counts, "constants": constants}


def resource_name(entry):
    return "g_%s%d" % (entry["kind"], entry["index"])


def resource_register(entry):
    return entry["register"]


def resource_class(entry, dims):
    texture = "Texture2DArray" if dims.get(entry["slot"]) == "arr" else "Texture2D"
    if entry["kind"] == "uav":
        texture = "RW" + texture
    return "%s<uint4>" % texture


def buffer_name(entry):
    return "g_cb%d" % entry["index"]


def declarations(lay, dims, sizes):
    lines = []
    for slot in lay["order"]:
        entry = lay["slots"][slot]
        if entry["kind"] == "cbv":
            lines.append("cbuffer %s : register(%s, space%d) { uint4 %s[%d]; };"
                         % (resource_name(entry), resource_register(entry), entry["space"], entry["buffer"], max(1, sizes.get(slot, 1))))
            continue
        lines.append("%s %s : register(%s, space%d);" % (resource_class(entry, dims), resource_name(entry), resource_register(entry), entry["space"]))
    if lay["constants"]:
        lines.append("cbuffer g_rootc : register(%s%d, space0) { uint4 g_rc[%d]; };" % (ROOT_REGISTER[0], ROOT_REGISTER[1], max(1, (lay["constants"] + 3) // 4)))
    return lines


RANGE_KIND = {"srv": 0, "uav": 1, "cbv": 2}


def ranges(lay, offset_shift=0):
    return [(RANGE_KIND[lay["slots"][slot]["kind"]], 1, int(lay["slots"][slot]["register"][1:]),
             lay["slots"][slot]["space"], 1, slot + offset_shift)
            for slot in lay["order"]]


def signature(lay, offset_shift=0):
    params = [(0, ranges(lay, offset_shift))]
    if lay["constants"]:
        params.append((1, (ROOT_REGISTER[1], 0, lay["constants"])))
    body = bytearray(struct.pack("<6I", VERSION, len(params), 24, 0, 0, 0))
    headers = len(body)
    body += bytes(12 * len(params))
    for index, (kind, fields) in enumerate(params):
        at = len(body)
        struct.pack_into("<3I", body, headers + 12 * index, kind, 0, at)
        if kind == 0:
            body += struct.pack("<2I", len(fields), at + 8)
            for rng in fields:
                body += struct.pack("<6I", *rng)
        else:
            body += struct.pack("<3I", *fields)
    chunk = b"RTS0" + struct.pack("<I", len(body)) + bytes(body)
    return b"DXBC" + bytes(16) + struct.pack("<IIII", 1, 36 + len(chunk), 1, 36) + chunk



def signature_matches(blob, lay):
    out = []
    parsed = binding_plan_root_signature(blob)
    params = parsed["params"]
    want = ["descriptor_table"] + (["constants"] if lay["constants"] else [])
    if [p["kind"] for p in params] != want:
        out.append("emitted parameter kinds %s" % [p["kind"] for p in params])
        return out
    seen = set()
    by_offset = {r["descriptor_offset"]: r for r in params[0]["ranges"]}
    for slot in lay["order"]:
        entry = lay["slots"][slot]
        rng = by_offset.get(slot)
        if rng is None:
            out.append("no emitted range at table offset %d" % slot)
            continue
        if rng["count"] != 1:
            out.append("range at offset %d has count %d" % (slot, rng["count"]))
        if (rng["kind"], rng["register"], rng["space"]) != (entry["kind"], entry["register"], entry["space"]):
            out.append("range at offset %d is %s %s space %d, the slot is %s %s space %d"
                       % (slot, rng["kind"], rng["register"], rng["space"], entry["kind"], entry["register"], entry["space"]))
        seen.add(slot)
    extra = sorted(set(by_offset) - seen)
    if extra:
        out.append("emitted ranges with no slot: %s" % extra)
    if lay["constants"]:
        game = params[1]
        if (game["register"], game["space"], game["count"]) != ("b%d" % ROOT_REGISTER[1], 0, lay["constants"]):
            out.append("root constant %s space %d count %d" % (game["register"], game["space"], game["count"]))
    return out


def binding_plan_root_signature(blob):
    import binding_plan
    return binding_plan.root_signature(blob)


def problems(game_rs, lay):
    out = []
    params = game_rs["params"]
    want = ["descriptor_table"] + (["constants"] if lay["constants"] else [])
    if [p["kind"] for p in params] != want:
        out.append("parameter kinds %s differ from the game root signature %s"
                   % (want, [p["kind"] for p in params]))
        return out
    ranges = params[0]["ranges"]
    for kind in KINDS:
        if not lay["counts"][kind]:
            continue
        letter, number, space = lay["bases"][kind]
        same = [r for r in ranges if r["kind"] == kind and r["space"] == space]
        if not same:
            out.append("the game root signature has no %s range in space %d" % (kind, space))
        elif all(int(r["register"][1:]) != number for r in same):
            out.append("the game root signature puts %s at %s space %d, the plan at %s%d space %d"
                       % (kind, same[0]["register"], space, letter, number, space))
    if lay["constants"]:
        game = params[1]
        if (game["register"], game["space"], game["count"]) != ("b%d" % ROOT_REGISTER[1], 0, lay["constants"]):
            out.append("root constants %s space %d count %d differ from the layout"
                       % (game["register"], game["space"], game["count"]))
    return out


def widening(game_rs, lay):
    out = []
    for rng in game_rs["params"][0]["ranges"]:
        kind = rng["kind"]
        if not lay["counts"].get(kind):
            continue
        letter, number, space = lay["bases"][kind]
        if (rng["register"][0], int(rng["register"][1:]), rng["space"]) != (letter, number, space):
            continue
        if lay["counts"][kind] > rng["count"]:
            out.append("%s slots %d, game declares %d" % (kind, lay["counts"][kind], rng["count"]))
    return out


def differences(game_rs, lay):
    out = []
    samplers = game_rs.get("static_samplers") or []
    if samplers:
        out.append("%d static samplers dropped (the GPU path samples with the reference filter, no sampler resource)" % len(samplers))
    for kind in KINDS:
        if lay["counts"][kind] and game_rs["params"][0]["ranges"]:
            declared = [r["count"] for r in game_rs["params"][0]["ranges"]
                        if r["kind"] == kind and r["register"] == lay["bases"][kind][0] + str(lay["bases"][kind][1])]
            if declared and declared[0] != lay["counts"][kind]:
                out.append("%s range split per slot: %d descriptors in the PC table, the game declares %d"
                           % (kind, lay["counts"][kind], declared[0]))
    return out
