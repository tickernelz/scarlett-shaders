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
                bases.setdefault(rng["kind"], (rng["register"][0], int(rng["register"][1:]), rng["space"]))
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


def ranges(lay):
    return [(RANGE_KIND[kind], lay["counts"][kind], lay["bases"][kind][1], lay["bases"][kind][2], 1, 0)
            for kind in KINDS if lay["counts"][kind]]


def signature(lay):
    params = [(0, ranges(lay))]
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


def problems(game_rs, lay):
    out = []
    params = game_rs["params"]
    want = ["descriptor_table"] + (["constants"] if lay["constants"] else [])
    if [p["kind"] for p in params] != want:
        out.append("parameter kinds %s differ from the game root signature %s"
                   % (want, [p["kind"] for p in params]))
        return out
    game_ranges = {(r["kind"], r["register"], r["space"]) for r in params[0]["ranges"]}
    for kind in KINDS:
        if not lay["counts"][kind]:
            continue
        letter, number, space = lay["bases"][kind]
        if (kind, "%s%d" % (letter, number), space) not in game_ranges:
            out.append("the game root signature has no %s range at %s%d space %d" % (kind, letter, number, space))
    if lay["constants"]:
        game = params[1]
        if (game["register"], game["space"], game["count"]) != ("b%d" % ROOT_REGISTER[1], 0, lay["constants"]):
            out.append("root constants %s space %d count %d differ from the layout"
                       % (game["register"], game["space"], game["count"]))
    return out


def widening(game_rs, lay):
    out = []
    for rng in game_rs["params"][0]["ranges"]:
        for kind in KINDS:
            if lay["counts"].get(kind) and lay["bases"].get(kind, (None, None))[1] == int(rng["register"][1:]) \
                    and lay["counts"][kind] > rng["count"]:
                out.append("%s slots %d, game declares %d" % (kind, lay["counts"][kind], rng["count"]))
    return out
