"""GPU parity gate: lift a record, compile with DXC, run the DXIL on the PC D3D12 device, compare every exported word with the ISA interpreter."""
import argparse
import hashlib
import json
import math
import mmap
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(HERE)
sys.path.insert(0, MODULE)

import amdgcn
import evaluate
import lift
import rpf9_shaders
import vectors

DXC = os.environ.get("DXC_DIR") or os.path.join(MODULE, "..", "..", "tools", "dxc")
PROFILE = {"VS": "vs_6_0", "PS": "ps_6_0", "CS": "cs_6_0", "GS": "gs_6_0", "MS": "vs_6_0"}


S_PROLOGUE = re.compile(r"^\s*uint (s\d+) = _rc\(")
PS_PIXEL_POSITION = (0x3F000000, 0x3F000000, 0x00000000)
PS_FRONT_FACING = False
PS_SYSTEM_PARAMS = ("svpos", "isfront")


def init_lines(text, vid):
    v = {}
    s = {}
    for line in text.splitlines():
        m = re.match(r"\s*uint (v\d+) = (\d+)u;\s*$", line)
        if m:
            v[int(m.group(1)[1:])] = int(m.group(2))
            continue
        m = re.match(r"\s*uint v(\d+) = asuint\(svpos\.([xyz])\);\s*$", line)
        if m:
            v[int(m.group(1))] = PS_PIXEL_POSITION["xyz".index(m.group(2))]
            continue
        m = re.match(r"\s*uint v(\d+) = \(isfront \? 1u : 0u\);\s*$", line)
        if m:
            v[int(m.group(1))] = 1 if PS_FRONT_FACING else 0
            continue
        if not S_PROLOGUE.match(line):
            continue
        m = re.match(r"^\s*uint (s\d+) = _rc\((vid|\d+)u?, (\d+)u\);\s*$", line)
        if not m:
            raise ValueError("unparsed scalar prologue: %s" % line.strip())
        key = vid if m.group(2) == "vid" else int(m.group(2))
        s[int(m.group(1)[1:])] = evaluate.mix32((key * 0xC2B2AE35 + int(m.group(3)) * 0x27D4EB2F) & 0xFFFFFFFF)
    return v, s


def oracle(text, ins, vid, stage=None, cost=None):
    v, s = init_lines(text, vid)
    v[0] = vid
    state = evaluate.Isa(ins, vid, regs=(v, s, 0), stage=stage)
    out = state.run()
    return out, {}


def gs_source(outs):
    stride = 4 * 4 * len(outs)
    fields = []
    stores = []
    for n, (tgt, sem) in enumerate(outs):
        fields.append("float4 f%d : %s;" % (n, sem))
        stores.append("    g_out.Store4(base + i * %du + %du, asuint(input[i].f%d));" % (stride, n * 16, n))
    return ("RWByteAddressBuffer g_out : register(u0);\n"
            "struct GSIn { %s };\n"
            "struct GSOut { float4 p : TEXCOORD0; };\n"
            "[maxvertexcount(3)]\n"
            "void main(triangle GSIn input[3], uint prim : SV_PrimitiveID, inout PointStream<GSOut> s) {\n"
            "  uint base = prim * %du;\n"
            "  [unroll] for (uint i = 0u; i < 3u; i++) {\n"
            "%s\n"
            "    GSOut o; o.p = float4(0.0, 0.0, 0.0, 1.0); s.Append(o);\n"
            "  }\n"
            "}\n") % (" ".join(fields), 3 * stride, "\n".join(stores))


def ps_capture_vs(text):
    m = re.search(r"main\(([^)]*)\)\s*\{", text)
    if not m:
        raise ValueError("no main signature in the lifted pixel shader")
    fields = []
    assigns = []
    for param in [p.strip() for p in m.group(1).split(",") if p.strip()]:
        name, sem = [x.strip() for x in param.split(":")]
        name = name.split()[-1]
        if name in PS_SYSTEM_PARAMS:
            continue
        attr = int(name[2:])
        words = [evaluate.interp_value(0, attr, c) for c in range(4)]
        fields.append("float4 %s : %s" % (name, sem))
        assigns.append("o.%s = float4(%s);" % (name, ", ".join("asfloat(0x%08Xu)" % w for w in words)))
    fields.append("float4 p : SV_Position")
    body = "\n".join("    " + a for a in assigns)
    return ("struct PSCapOut { %s };\n"
            "PSCapOut main(uint vid : SV_VertexID) {\n"
            "    float2 xy = (vid == 0u) ? float2(-1.0, -1.0) : ((vid == 1u) ? float2(3.0, -1.0) : float2(-1.0, 3.0));\n"
            "    PSCapOut o;\n"
            "    o.p = float4(xy, 0.0, 1.0);\n"
            "%s\n"
            "    return o;\n"
            "}\n") % ("; ".join(fields) + "; ", body)


def stage_of(dxbc):
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc)
    return rpf9_shaders.STAGE_ID.get(stage_id, "UNK"), stages


def memory_uses(text):
    body = text[text.index("main("):]
    return len(re.findall(r"_ld\(", body))


def prepare(args):
    evaluate.set_flush(args.denorm == "flush")
    os.makedirs(args.dir, exist_ok=True)
    for sub in ("hlsl", "dxil", "gs", "so", "logs"):
        os.makedirs(os.path.join(args.dir, sub), exist_ok=True)
    fp = open(args.rpf, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    rows = []
    manifest = []
    for i, rec in enumerate(records):
        if i >= args.count:
            break
        dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
        stage, stages = stage_of(dxbc)
        if args.stage and stage != args.stage:
            continue
        row = {"index": i, "name": rec[1].decode(), "stage": stage,
               "sha256": hashlib.sha256(dxbc).hexdigest()[:16]}
        try:
            sig = lift.record_signature(dxbc, stage, stages[0]["fssm"])
            lifter, ins = lift.lift_function(stages[0]["code"], stage.lower(), sig)
            text = lifter.render()
            if stage == "VS" and (lifter.vs_attrs or lifter.vs_instance):
                raise lift.Unsupported("parity_vertex_inputs", 0)
        except lift.Unsupported as e:
            row.update({"status": "unsupported", "detail": "%s@%d" % (e.op, e.offset)})
            rows.append(row)
            continue
        except Exception as e:
            row.update({"status": "lifter_error", "detail": "%s: %s" % (type(e).__name__, str(e)[:120])})
            rows.append(row)
            continue
        ld = memory_uses(text)
        outs = lifter.targets()
        so_entries = []
        for tgt, sem in outs:
            if sem == "SV_Position":
                so_entries.append("SV_Position:0:4")
            elif sem.startswith("TEXCOORD"):
                so_entries.append("%s:%s:4" % ("TEXCOORD", sem[len("TEXCOORD"):]))
            else:
                so_entries.append("%s:0:4" % sem)
        so_spec = ",".join(so_entries)
        hlsl_path = os.path.join(args.dir, "hlsl", "%04d.hlsl" % i)
        with open(hlsl_path, "w") as f:
            f.write(text)
        pixel = stage == "PS"
        if pixel:
            gs_text = ps_capture_vs(text)
            pair_type = "vs_6_0"
        else:
            gs_text = gs_source(outs)
            pair_type = "gs_6_0"
        gs_hlsl = os.path.join(args.dir, "gs", "%04d.hlsl" % i)
        gs_path = os.path.join(args.dir, "gs", "%04d.dxbc" % i)
        with open(gs_hlsl, "w") as f:
            f.write(gs_text)
        p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", pair_type, "-E", "main", "-Fo", gs_path, gs_hlsl],
                           capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            row.update({"status": "pair_error", "detail": (p.stdout + p.stderr).strip().splitlines()[0][:160]})
            rows.append(row)
            continue
        stride_words = 4 * len(outs)
        row.update({"status": "lifted", "ins": len(ins), "so": so_spec, "stride_words": stride_words, "ld": ld,
                    "gs_sha256": hashlib.sha256(open(gs_path, "rb").read()).hexdigest()[:16],
                    "exports": sorted(lifter.exports.keys()), "hlsl": os.path.basename(hlsl_path)})
        variants = [("plain", []), ("Gis", ["-Gis"])]
        row["dxil"] = {}
        for tag, extra in variants:
            dxil_path = os.path.join(args.dir, "dxil", "%04d_%s.dxbc" % (i, tag))
            cmd = [os.path.join(DXC, "bin", "dxc"), "-T", PROFILE[stage], "-E", "main"] + extra + \
                  ["-Fo", dxil_path, hlsl_path]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if p.returncode != 0:
                row["dxil"][tag] = {"status": "dxc_error", "detail": (p.stdout + p.stderr).strip().splitlines()[0][:160]}
                continue
            row["dxil"][tag] = {"status": "ok", "sha256": hashlib.sha256(open(dxil_path, "rb").read()).hexdigest()[:16]}
            first, second = (gs_path, dxil_path) if pixel else (dxil_path, gs_path)
            manifest.append("%04d_%s %s%s %s%s %d%s" % (
                i, tag, args.path_prefix, os.path.abspath(first),
                args.path_prefix, os.path.abspath(second), stride_words, " ps" if pixel else ""))
        rows.append(row)
    with open(os.path.join(args.dir, "prepare.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(args.dir, "jobs.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    indices = list(range(args.vertices))
    with open(os.path.join(args.dir, "indices.bin"), "wb") as f:
        f.write(struct.pack("<%dI" % len(indices), *indices))
    words = int(os.environ.get("MS_MEM_WORDS", "65536"))
    with open(os.path.join(args.dir, "mem.bin"), "wb") as f:
        f.write(struct.pack("<%dI" % words, *[evaluate.mem_word(4 * k) for k in range(words)]))
    with open(os.path.join(args.dir, "run.json"), "w") as f:
        json.dump({"denorm": args.denorm, "stage": args.stage, "count": args.count,
                   "vertices": args.vertices}, f, indent=1)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(json.dumps({"records": len(rows), "status": counts, "jobs": len(manifest),
                      "vertices": args.vertices}, indent=1))
    return 0


def is_nan_bits(w):
    return (w & 0x7F800000) == 0x7F800000 and (w & 0x007FFFFF) != 0


def same_word(a, b, ulps=0):
    a &= 0xFFFFFFFF
    b &= 0xFFFFFFFF
    if a == b or (is_nan_bits(a) and is_nan_bits(b)):
        return True
    return ulps > 0 and ulp_distance(a, b) <= ulps


def ulp_distance(a, b):
    a &= 0xFFFFFFFF
    b &= 0xFFFFFFFF
    if a == b or (is_nan_bits(a) and is_nan_bits(b)):
        return 0
    if is_nan_bits(a) or is_nan_bits(b):
        return 0xFFFFFFFF
    def key(x):
        return (~x & 0xFFFFFFFF) if x & 0x80000000 else (x | 0x80000000)
    d = key(a) - key(b)
    return d if d >= 0 else -d


def nudge_word(word, steps):
    w = word & 0xFFFFFFFF
    if (w & 0x7F800000) == 0x7F800000:
        return w
    moved = (w & 0x80000000) | (((w & 0x7FFFFFFF) + steps) & 0x7FFFFFFF)
    if is_nan_bits(moved):
        return w
    return moved


ULP_TABLE_PATH = os.path.join(HERE, "ulp_table.json")


def ulp_table():
    path = os.environ.get("ULP_TABLE") or ULP_TABLE_PATH
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        doc = json.load(f)
    return {op: int(v["budget"]) for op, v in doc["ops"].items() if int(v["budget"]) > 0}


def compare(args):
    recorded = None
    run_path = os.path.join(args.dir, "run.json")
    if os.path.exists(run_path):
        with open(run_path) as f:
            recorded = json.load(f).get("denorm")
    if recorded != args.denorm:
        print(json.dumps({"error": "denorm mode mismatch" if recorded else "no recorded denorm mode",
                          "recorded": recorded, "run": args.denorm}))
        return 2
    evaluate.set_flush(args.denorm == "flush")
    if args.mem_offset:
        mem_word_orig = evaluate.mem_word
        evaluate.mem_word = lambda a: mem_word_orig(a + args.mem_offset)
    with open(os.path.join(args.dir, "prepare.json")) as f:
        rows = json.load(f)
    cost = ulp_table()
    d = os.path.dirname(MODULE)
    fp = open(args.rpf, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    results = []
    lcg_seed = None
    try:
        for row in rows:
            if row["status"] != "lifted":
                results.append({"index": row["index"], "name": row["name"], "status": row["status"],
                                "detail": row.get("detail", "")})
                continue
            i = row["index"]
            dxbc = rpf9_shaders.inflate_record(mm, records[i][3], records[i][4], records[i][5])
            stage, stages = stage_of(dxbc)
            lifter, ins = lift.lift_function(stages[0]["code"], stage.lower(),
                                             lift.record_signature(dxbc, stage, stages[0]["fssm"]))
            text = lifter.render()
            outs = lifter.targets()
            targets = [t for t, sem in outs]
            prepared_text = None
            hlsl_name = row.get("hlsl")
            if hlsl_name:
                hlsl_path = os.path.join(args.dir, "hlsl", hlsl_name)
                if os.path.exists(hlsl_path):
                    with open(hlsl_path) as f:
                        prepared_text = f.read()
            current_hlsl_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            prepared_hlsl_sha256 = (hashlib.sha256(prepared_text.encode("utf-8")).hexdigest()[:16]
                                    if prepared_text is not None else None)
            for tag in ("plain", "Gis"):
                info = row["dxil"].get(tag)
                if not info or info.get("status") != "ok":
                    results.append({"index": i, "name": row["name"], "variant": tag, "status": "no_dxil"})
                    continue
                if prepared_text is None or prepared_text != text:
                    results.append({"index": i, "name": row["name"], "variant": tag, "status": "stale_readback",
                                    "prepared_hlsl_sha256": prepared_hlsl_sha256,
                                    "current_hlsl_sha256": current_hlsl_sha256})
                    continue
                so_path = os.path.join(args.dir, "so", "%04d_%s.bin" % (i, tag))
                if not os.path.exists(so_path):
                    results.append({"index": i, "name": row["name"], "variant": tag, "status": "no_readback"})
                    continue
                with open(so_path, "rb") as f:
                    readback = f.read()
                words = struct.unpack("<%dI" % (len(readback) // 4), readback)
                checked = 0
                nan_both = 0
                bad = 0
                default_words = 0
                default_bad = 0
                first_default = ""
                tolerated = 0
                widest = 0
                first = ""
                per_vertex = os.path.getsize(so_path) // (len(targets) * 16)
                assert per_vertex * len(targets) * 4 == len(words), "readback size does not match layout"
                for vid in range(per_vertex):
                    base = vid * len(targets) * 4
                    isa, tol = oracle(text, ins, vid + args.vid_offset, stage.lower(), cost)
                    for n, tgt in enumerate(targets):
                        want = isa.get(tgt, [None] * 4)
                        tgt_tol = tol.get(tgt, [0, 0, 0, 0])
                        for k in range(4):
                            if want[k] is None:
                                if getattr(args, "default_words", "expect") == "skip":
                                    continue
                                got = words[base + n * 4 + k]
                                default_words += 1
                                if got != 0:
                                    default_bad += 1
                                    if not first_default:
                                        first_default = "vid=%d %s.%s gpu=%08x default=00000000" % (vid, tgt, "xyzw"[k], got)
                                continue
                            got = words[base + n * 4 + k]
                            if is_nan_bits(got) and is_nan_bits(want[k]):
                                nan_both += 1
                            if args.nudge:
                                got = nudge_word(got, args.nudge)
                            budget = args.force_budget or (tgt_tol[k] if tgt_tol else 0)
                            delta = ulp_distance(got, want[k])
                            checked += 1
                            if budget:
                                tolerated += 1
                                if delta > widest:
                                    widest = delta
                            if not same_word(got, want[k], budget):
                                bad += 1
                                if not first:
                                    first = "vid=%d %s.%s gpu=%08x isa=%08x ulp=%d budget=%d" % (
                                        vid, tgt, "xyzw"[k], got, want[k] & 0xFFFFFFFF, delta, budget)
                results.append({"index": i, "name": row["name"], "variant": tag, "status": "ok",
                                "vertices": per_vertex, "words": checked, "written": per_vertex * len(targets) * 4,
                                "nan_both": nan_both, "decidable": checked - nan_both,
                                "default_words": default_words, "default_mismatch": default_bad,
                                "first_default": first_default,
                                "mismatch": bad, "first": first,
                                "targets": targets, "dxil_sha256": info["sha256"],
                                "tolerated_words": tolerated, "widest_ulp": widest})
    finally:
        mm.close()
        fp.close()
    stale = [r for r in results if r["status"] == "stale_readback"]
    if stale:
        print(json.dumps({"error": "stale readback", "denorm": args.denorm, "count": len(stale),
                          "hint": "the lift text differs from the one prepare saved with the readback; run prepare and the device jobs again",
                          "first": stale[0]}, indent=1))
        return 2
    default_mode = getattr(args, "default_words", "expect")
    suffix = "" if default_mode == "expect" else "_defaultskip"
    name = "parity_denorm_%s%s.json" % (args.denorm, suffix) if (args.vid_offset == 0 and args.mem_offset == 0 and args.nudge == 0 and not args.force_budget) else \
        "parity_vid_offset%d_mem_offset%d_nudge%d_budget%d_denorm_%s%s.json" % (
            args.vid_offset, args.mem_offset, args.nudge, args.force_budget, args.denorm, suffix)
    with open(os.path.join(args.dir, name), "w") as f:
        json.dump({"denorm": args.denorm, "denorm_recorded": recorded, "default_words_mode": default_mode,
                   "results": results}, f, indent=1)
    ok_variants = [r for r in results if r["status"] == "ok"]
    for tag in ("plain", "Gis"):
        sel = [r for r in ok_variants if r["variant"] == tag]
        passed = [r for r in sel if r["mismatch"] == 0 and r.get("default_mismatch", 0) == 0]
        words = sum(r["words"] for r in sel)
        default_words = sum(r.get("default_words", 0) for r in sel)
        checked = words + default_words
        written = sum(r.get("written", 0) for r in sel)
        nan = sum(r.get("nan_both", 0) for r in sel)
        decidable = words - nan
        mism = sum(r["mismatch"] for r in sel)
        no_readback = len([r for r in results if r["status"] == "no_readback" and r.get("variant") == tag])
        no_dxil = len([r for r in results if r["status"] == "no_dxil" and r.get("variant") == tag])
        print(json.dumps({"variant": tag, "denorm": args.denorm, "default_words_mode": default_mode,
                          "records": len(sel), "pass": len(passed),
                          "no_readback": no_readback, "no_dxil": no_dxil,
                          "words": words, "default_words": default_words, "checked": checked, "written": written,
                          "nan_both": nan, "decidable": decidable,
                          "coverage": round(checked / written, 4) if written else None,
                          "coverage_exported": round(words / written, 4) if written else None,
                          "coverage_decidable": round(decidable / written, 4) if written else None,
                          "mismatch": mism,
                          "default_mismatch": sum(r.get("default_mismatch", 0) for r in sel),
                          "tolerated_words": sum(r["tolerated_words"] for r in sel),
                          "widest_ulp": max([r["widest_ulp"] for r in sel] or [0]),
                          "failing": [r["name"] for r in sel if r["mismatch"] or r.get("default_mismatch")][:8]}, indent=1))
    failed = [r for r in ok_variants if r["mismatch"] or r.get("default_mismatch", 0)]
    unchecked = [r for r in results if r["status"] in ("no_readback", "no_dxil")]
    return 1 if (failed or unchecked or not ok_variants) else 0



TYPED_FORMATS = {
    "8_UNORM": ("R8_UNORM", 61, 1, "float"), "8_SNORM": ("R8_SNORM", 63, 1, "float"),
    "8_UINT": ("R8_UINT", 62, 1, "uint"), "8_SINT": ("R8_SINT", 64, 1, "uint"),
    "16_UNORM": ("R16_UNORM", 56, 2, "float"), "16_SNORM": ("R16_SNORM", 58, 2, "float"),
    "16_UINT": ("R16_UINT", 57, 2, "uint"), "16_SINT": ("R16_SINT", 59, 2, "uint"),
    "16_FLOAT": ("R16_FLOAT", 54, 2, "float"),
    "32_FLOAT": ("R32_FLOAT", 41, 4, "float"), "32_UINT": ("R32_UINT", 42, 4, "uint"),
    "32_SINT": ("R32_SINT", 43, 4, "uint"),
    "8_8_UNORM": ("R8G8_UNORM", 49, 2, "float"), "8_8_SNORM": ("R8G8_SNORM", 51, 2, "float"),
    "8_8_UINT": ("R8G8_UINT", 50, 2, "uint"), "8_8_SINT": ("R8G8_SINT", 52, 2, "uint"),
    "16_16_UNORM": ("R16G16_UNORM", 35, 4, "float"), "16_16_SNORM": ("R16G16_SNORM", 37, 4, "float"),
    "16_16_UINT": ("R16G16_UINT", 36, 4, "uint"), "16_16_SINT": ("R16G16_SINT", 38, 4, "uint"),
    "16_16_FLOAT": ("R16G16_FLOAT", 34, 4, "float"),
    "32_32_FLOAT": ("R32G32_FLOAT", 16, 8, "float"), "32_32_UINT": ("R32G32_UINT", 17, 8, "uint"),
    "32_32_SINT": ("R32G32_SINT", 18, 8, "uint"),
    "8_8_8_8_UNORM": ("R8G8B8A8_UNORM", 28, 4, "float"), "8_8_8_8_SNORM": ("R8G8B8A8_SNORM", 31, 4, "float"),
    "8_8_8_8_UINT": ("R8G8B8A8_UINT", 30, 4, "uint"), "8_8_8_8_SINT": ("R8G8B8A8_SINT", 32, 4, "uint"),
    "16_16_16_16_UNORM": ("R16G16B16A16_UNORM", 11, 8, "float"),
    "16_16_16_16_SNORM": ("R16G16B16A16_SNORM", 13, 8, "float"),
    "16_16_16_16_UINT": ("R16G16B16A16_UINT", 12, 8, "uint"),
    "16_16_16_16_SINT": ("R16G16B16A16_SINT", 14, 8, "uint"),
    "16_16_16_16_FLOAT": ("R16G16B16A16_FLOAT", 10, 8, "float"),
    "32_32_32_32_FLOAT": ("R32G32B32A32_FLOAT", 2, 16, "float"),
    "32_32_32_32_UINT": ("R32G32B32A32_UINT", 3, 16, "uint"),
    "32_32_32_32_SINT": ("R32G32B32A32_SINT", 4, 16, "uint"),
    "2_10_10_10_UNORM": ("R10G10B10A2_UNORM", 24, 4, "float"),
    "2_10_10_10_UINT": ("R10G10B10A2_UINT", 25, 4, "uint"),
}

TYPED_SWEEP = {2: 4, 8: 256, 10: 1024, 16: 4096, 32: 256}


def typed_format_id(name):
    return next(k for k, v in amdgcn.MTBUF_FORMATS.items() if v == name)


def typed_codes(width, index):
    size = TYPED_SWEEP[width]
    if width in (2, 8, 10):
        return index & ((1 << width) - 1)
    if width == 16:
        edges = [0, 1, 2, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF]
        k = index % size
        return edges[k] if k < len(edges) else (k * 4099) & 0xFFFF
    edges = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
             0x7F800000, 0xFF800000, 0x007FFFFF, 0x3F800000]
    k = index % size
    return edges[k] if k < len(edges) else (k * 0x9E3779B1) & 0xFFFFFFFF


def typed_elements(name):
    widths = amdgcn.mtbuf_spec(typed_format_id(name))[1]
    count = TYPED_SWEEP[max(widths)]
    elements = []
    for i in range(count):
        value = bit = 0
        for c, w in enumerate(widths):
            value |= typed_codes(w, i + c * (TYPED_SWEEP[w] // 4 + 1)) << bit
            bit += w
        elements.append(value)
    return widths, count, elements


TYPED_CS = """Buffer<%s4> g_in : register(t0);
RWByteAddressBuffer g_out : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    uint i = t.x;
    if (i >= %du) return;
    %s4 v = g_in[i];
    g_out.Store(i * 16u, %s);
    g_out.Store(i * 16u + 4u, %s);
    g_out.Store(i * 16u + 8u, %s);
    g_out.Store(i * 16u + 12u, %s);
}
"""


TYPED_LIFT_CS = """%s
RWByteAddressBuffer g_out : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    uint i = t.x;
    if (i >= %du) return;
    uint a = i * %du;
    %s
}
"""


def typed_lift_cs(name):
    widths = amdgcn.mtbuf_spec(typed_format_id(name))[1]
    count = TYPED_SWEEP[max(widths)]
    elem = TYPED_FORMATS[name][2]
    numfmt = amdgcn.mtbuf_spec(typed_format_id(name))[2]
    stores = []
    bit = 0
    for k, w in enumerate(widths):
        stores.append("g_out.Store(i * 16u + %du, %s);" % (4 * k, lift.mtb_convert_expr(numfmt, lift.mtb_field_expr("a", bit, w), w)))
        bit += w
    for c in range(len(widths), 4):
        stores.append("g_out.Store(i * 16u + %du, %s);" % (4 * c, lift.mtb_pad_expr(c, numfmt)))
    src_text = TYPED_LIFT_CS % (lift.PRELUDE, count, elem, " ".join(stores))
    return src_text, count, elem


def typed_prepare(args):
    for sub in ("hlsl", "cs", "in", "out", "logs"):
        os.makedirs(os.path.join(args.dir, sub), exist_ok=True)
    manifest = []
    rows = []
    for name in sorted(TYPED_FORMATS):
        dxgi, num, elem, kind = TYPED_FORMATS[name]
        widths, count, elements = typed_elements(name)
        raw = b"".join(b"".join(struct.pack("<I", (v >> (32 * d)) & 0xFFFFFFFF) for d in range((elem + 3) // 4))[:elem]
                       for v in elements)
        path = os.path.join(args.dir, "in", name + ".bin")
        with open(path, "wb") as f:
            f.write(raw)
        pick = [("asuint(v.%s)" % c) if kind == "float" else ("v.%s" % c) for c in "xyzw"]
        src_text = TYPED_CS % (kind, count, kind, pick[0], pick[1], pick[2], pick[3])
        hlsl_path = os.path.join(args.dir, "hlsl", name + ".hlsl")
        with open(hlsl_path, "w") as f:
            f.write(src_text)
        dxil_path = os.path.join(args.dir, "cs", name + ".dxbc")
        p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "cs_6_0", "-E", "main", "-Fo", dxil_path, hlsl_path],
                           capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            rows.append({"name": name, "status": "dxc_error", "detail": (p.stdout + p.stderr).strip().splitlines()[0][:160]})
            continue
        manifest.append("typed %s %s%s %u %u %u %s%s" % (name, args.path_prefix, os.path.abspath(dxil_path), num, elem, count,
                                                         args.path_prefix, os.path.abspath(path)))
        rows.append({"name": name, "status": "ok", "dxgi": dxgi, "format": num, "element_bytes": elem,
                     "count": count, "widths": list(widths)})
        lift_path = os.path.join(args.dir, "hlsl", name + "_lift.hlsl")
        lift_text, lift_count, lift_elem = typed_lift_cs(name)
        with open(lift_path, "w") as f:
            f.write(lift_text)
        lift_dxil = os.path.join(args.dir, "cs", name + "_lift.dxbc")
        p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "cs_6_0", "-E", "main", "-Fo", lift_dxil, lift_path],
                           capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            rows.append({"name": name + "_lift", "status": "dxc_error", "detail": (p.stdout + p.stderr).strip().splitlines()[0][:160]})
            continue
        manifest.append("lift %s_lift %s%s 0 %u %u %s%s" % (name, args.path_prefix, os.path.abspath(lift_dxil), lift_elem,
                                                            lift_count, args.path_prefix, os.path.abspath(path)))
        rows.append({"name": name + "_lift", "status": "ok", "dxgi": None, "element_bytes": elem,
                     "count": lift_count, "widths": list(widths), "lifted": True})
    with open(os.path.join(args.dir, "typed_jobs.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    with open(os.path.join(args.dir, "typed_prepare.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print(json.dumps({"formats": len(rows), "jobs": len(manifest),
                      "failed": [r["name"] for r in rows if r["status"] != "ok"]}, indent=1))
    return 0


def typed_compare(args):
    with open(os.path.join(args.dir, "typed_prepare.json")) as f:
        rows = json.load(f)
    results = []
    for row in rows:
        if row["status"] != "ok":
            results.append(row)
            continue
        name = row["name"]
        widths, count, elem = row["widths"], row["count"], row["element_bytes"]
        numfmt = amdgcn.mtbuf_spec(typed_format_id(name))[2] if not row.get("lifted") else ""
        base = name[:-5] if row.get("lifted") else name
        raw = open(os.path.join(args.dir, "in", base + ".bin"), "rb").read()
        out_path = os.path.join(args.dir, "out", name + ".bin")
        if not os.path.exists(out_path):
            results.append({"name": name, "status": "no_readback", "detail": ""})
            continue
        got = struct.unpack("<%dI" % (os.path.getsize(out_path) // 4), open(out_path, "rb").read())
        checked = bad = 0
        first = ""
        if row.get("lifted"):
            bad = checked = 0
            first = ""
            hw_path = os.path.join(args.dir, "out", base + ".bin")
            if not os.path.exists(hw_path):
                results.append({"name": name, "status": "no_hardware", "detail": ""})
                continue
            hw = struct.unpack("<%dI" % (os.path.getsize(hw_path) // 4), open(hw_path, "rb").read())
            for i in range(count * 4):
                checked += 1
                if not same_word(got[i], hw[i]):
                    bad += 1
                    if not first:
                        first = "element=%d.%d emitted=%08x hw=%08x" % (i // 4, i % 4, got[i], hw[i])
            results.append({"name": name, "status": "ok", "elements": count, "words": checked,
                            "mismatch": bad, "first": first, "dxgi": "emitted text"})
            continue
        for i in range(count):
            element = raw[i * elem:(i + 1) * elem]
            base = i * 4
            bit = 0
            for c, w in enumerate(widths):
                want = evaluate.mtb_conv(numfmt, evaluate.mtb_bytes(lambda a, b=element: b[a], 0, bit, w), w)
                bit += w
                checked += 1
                if not same_word(got[base + c], want):
                    bad += 1
                    if not first:
                        first = "element=%d channel=%d gpu=%08x model=%08x" % (i, c, got[base + c], want)
            for c in range(len(widths), 4):
                want = evaluate.mtb_pad(c, numfmt)
                checked += 1
                if not same_word(got[base + c], want):
                    bad += 1
                    if not first:
                        first = "element=%d channel=%d gpu=%08x pad=%08x" % (i, c, got[base + c], want)
        results.append({"name": name, "status": "ok", "elements": count, "words": checked,
                        "mismatch": bad, "first": first, "dxgi": row["dxgi"]})
    with open(os.path.join(args.dir, "typed_compare.json"), "w") as f:
        json.dump(results, f, indent=1)
    ok = [r for r in results if r["status"] == "ok"]
    emitted = [r for r in ok if r.get("dxgi") == "emitted text"]
    bad_rows = [r for r in results if r["status"] != "ok" or r["mismatch"]]
    print(json.dumps({"formats": len(results), "measured": len(ok), "pass": sum(1 for r in ok if r["mismatch"] == 0),
                      "emitted": {"measured": len(emitted), "words": sum(r["words"] for r in emitted),
                                  "mismatch": sum(r["mismatch"] for r in emitted)},
                      "words": sum(r["words"] for r in ok), "mismatch": sum(r["mismatch"] for r in ok),
                      "failing": [r["name"] + ": " + r["first"] for r in ok if r["mismatch"]][:6],
                      "skipped": [r["name"] for r in results if r["status"] != "ok"]}, indent=1))
    for row in bad_rows:
        print("typed-compare fail: %s %s" % (row["name"], row.get("first") or row["status"]))
    return 1 if bad_rows else 0


PROBE_VS = """struct O { float4 pos0 : SV_Position; float4 param0 : TEXCOORD0; float4 param1 : TEXCOORD1; };
O main(uint vid : SV_VertexID) {
    float a = (vid == 0u) ? 4097.0f : ((vid == 1u) ? 1.0f : 3.0f);
    float d = (vid == 0u) ? asfloat(0x00000001u) : ((vid == 1u) ? asfloat(0x00800000u) : asfloat(0x00000002u));
    uint fused = asuint(mad(a, a, -16785408.0f));
    uint ab = (vid == 0u) ? 0x00000001u : ((vid == 1u) ? 0x007FFFFFu : ((vid == 2u) ? 0x00800000u : ((vid == 3u) ? 0x00000000u : ((vid == 4u) ? 0xFF800000u : 0x80000001u))));
    uint bb = (vid == 0u) ? 0x3F800000u : ((vid == 1u) ? 0x3F800000u : ((vid == 2u) ? 0x3F000000u : ((vid == 3u) ? 0x7F800000u : ((vid == 4u) ? 0x00000000u : 0x3F800000u))));
    uint raw = asuint(asfloat(ab) * asfloat(bb));
    uint emu = mul_legacy_bits(ab, bb);
    O o;
    o.pos0 = float4(asfloat(fused), asfloat(ab), asfloat(bb), 1.0f);
    o.param0 = float4(asfloat(raw), asfloat(asuint(d * 1.0f)), 0.0f, 0.0f);
    o.param1 = float4(asfloat(emu), 0.0f, 0.0f, 0.0f);
    return o;
}
"""


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def fused_mad(a, b, c):
    from fractions import Fraction
    p = Fraction(a) * Fraction(b) + Fraction(c)
    return p


def round_rational(fr):
    v = float(fr)
    return struct.unpack("<I", struct.pack("<f", v))[0]


MATH_OPS = [
    ("rcp", "v_rcp_f32", "rcp(f(x))"),
    ("rsqrt", "v_rsq_f32", "rsqrt(f(x))"),
    ("sqrt", "v_sqrt_f32", "sqrt(f(x))"),
    ("exp2", "v_exp_f32", "exp2(f(x))"),
    ("log2", "v_log_f32", "log2(f(x))"),
    ("sin", "v_sin_f32", "sin(f(x) * 6.283185307179586)"),
    ("cos", "v_cos_f32", "cos(f(x) * 6.283185307179586)"),
    ("rcp_iflag", "v_rcp_iflag_f32", "rcp_iflag(f(x))"),
]
MATH_VERTICES = 256


def math_input(vid):
    h = evaluate.mix32((vid * 2654435761) & 0xFFFFFFFF)
    k = vid >> 3
    e = 100 + ((h >> 23) % 45)
    inb = ((e << 23) | (h & 0x7FFFFF)) & 0xFFFFFFFF
    if k < 4:
        inb &= 0xFF800000
    elif k < 8:
        inb |= 0x7FFFFF
    if 20 <= k < 24:
        inb |= 0x80000000
    return inb


def probe_math_hlsl():
    arms = []
    for n, (op, ref, expr) in enumerate(MATH_OPS):
        arms.append("    %s (op == %du) { y = %s; }" % ("if" if n == 0 else "else if", n, expr.replace("f(a)", "f(x)")))
    return ("struct O { float4 p : SV_Position; };\n"
            "O main(uint vid : SV_VertexID) {\n"
            "    uint k = vid >> 3u;\n"
            "    uint op = vid & 7u;\n"
            "    uint h = _mix(vid * 2654435761u);\n"
            "    uint e = 100u + ((h >> 23u) % 45u);\n"
            "    uint inb = (e << 23u) | (h & 0x7FFFFFu);\n"
            "    if (k < 4u) { inb = inb & 0xFF800000u; }\n"
            "    else if (k < 8u) { inb = inb | 0x7FFFFFu; }\n"
            "    if (k >= 20u && k < 24u) { inb = inb | 0x80000000u; }\n"
            "    float x = asfloat(inb);\n"
            "    float y = 0.0;\n"
            "__ARMS__\n"
            "    O o;\n"
            "    o.p = float4(asfloat(inb), asfloat(asuint(y)), 0.0, 1.0);\n"
            "    return o;\n"
            "}\n").replace("__ARMS__", "\n".join(arms))


def probe_math(args):
    os.makedirs(args.dir, exist_ok=True)
    for sub in ("hlsl", "dxil", "gs", "so", "logs"):
        os.makedirs(os.path.join(args.dir, sub), exist_ok=True)
    hlsl = os.path.join(args.dir, "hlsl", "math.hlsl")
    with open(hlsl, "w") as f:
        f.write(lift.PRELUDE + probe_math_hlsl())
    outs = [("p", "SV_Position")]
    gs_hlsl = os.path.join(args.dir, "gs", "math.hlsl")
    gs_path = os.path.join(args.dir, "gs", "math.dxbc")
    with open(gs_hlsl, "w") as f:
        f.write(gs_source(outs))
    p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "gs_6_0", "-E", "main", "-Fo", gs_path, gs_hlsl],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        print("gs compile failed: " + (p.stdout + p.stderr)[:400])
        return 1
    manifest = []
    for tag, extra in (("plain", []), ("Gis", ["-Gis"])):
        dxbc = os.path.join(args.dir, "dxil", "math_%s.dxbc" % tag)
        p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "vs_6_0", "-E", "main"] + extra +
                           ["-Fo", dxbc, hlsl], capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            print("vs compile failed (%s): %s" % (tag, (p.stdout + p.stderr)[:400]))
            return 1
        manifest.append("math_%s %s%s %s%s 4" % (tag, args.path_prefix, os.path.abspath(dxbc),
                                                 args.path_prefix, os.path.abspath(gs_path)))
    with open(os.path.join(args.dir, "jobs.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    with open(os.path.join(args.dir, "indices.bin"), "wb") as f:
        f.write(struct.pack("<%dI" % MATH_VERTICES, *range(MATH_VERTICES)))
    print(json.dumps({"jobs": len(manifest), "vertices": MATH_VERTICES}, indent=1))
    return 0


def probe_math_compare(args):
    out = {"vertices": MATH_VERTICES, "inputs_per_op": MATH_VERTICES // len(MATH_OPS),
           "ops": {}, "rows": []}
    for tag in ("plain", "Gis"):
        path = os.path.join(args.dir, "so", "math_%s.bin" % tag)
        rows = []
        ops = {}
        if not os.path.exists(path):
            out["ops"][tag] = {"status": "no_readback"}
            continue
        raw = open(path, "rb").read()
        w = struct.unpack("<%dI" % (len(raw) // 4), raw)
        echo_bad = 0
        for vid in range(MATH_VERTICES):
            base = vid * 4
            inb = math_input(vid)
            if w[base] != inb:
                echo_bad += 1
                continue
            op, ref, expr = MATH_OPS[vid & 7]
            model = vectors.REF[ref](inb)
            got = w[base + 1]
            delta = ulp_distance(got, model)
            row = {"vid": vid, "op": op, "in": "0x%08x" % inb, "device": "0x%08x" % got,
                   "model": "0x%08x" % model, "ulp": delta, "exact": same_word(got, model)}
            rows.append(row)
            slot = ops.setdefault(op, {"ref": ref, "samples": 0, "exact": 0, "max_ulp": 0, "worst": []})
            slot["samples"] += 1
            slot["exact"] += 1 if row["exact"] else 0
            if delta > slot["max_ulp"]:
                slot["max_ulp"] = delta
            slot["worst"] = sorted(slot["worst"] + [row], key=lambda r: -r["ulp"])[:3]
        out["ops"][tag] = ops
        out["echo_mismatch_" + tag] = echo_bad
        out["rows"] = [r for r in rows if not r["exact"]]
    with open(os.path.join(args.dir, "math_probe.json"), "w") as f:
        json.dump(out, f, indent=1)
    table = {"source": "gpu/evidence/device-math/math_probe.json", "method": "device DXIL vs the ISA reference function on 32 inputs per op",
             "inputs_per_op": MATH_VERTICES // len(MATH_OPS), "ops": {}}
    for op, ref, expr in MATH_OPS:
        plain = out["ops"].get("plain", {}).get(op, {})
        gis = out["ops"].get("Gis", {}).get(op, {})
        measured = max(plain.get("max_ulp", 0), gis.get("max_ulp", 0))
        table["ops"][op] = {"model_ref": ref, "lift_template": expr,
                            "measured_max_ulp": measured, "budget": measured}
    with open(os.path.join(args.dir, "ulp_table.json"), "w") as f:
        json.dump(table, f, indent=1)
    print(json.dumps({"plain": out["ops"].get("plain", {}), "Gis": out["ops"].get("Gis", {}),
                      "echo_mismatch": out.get("echo_mismatch_plain", 0)}, indent=1))
    return 0

def probe(args):
    os.makedirs(args.dir, exist_ok=True)
    for sub in ("hlsl", "dxil", "gs", "so", "logs"):
        os.makedirs(os.path.join(args.dir, sub), exist_ok=True)
    hlsl = os.path.join(args.dir, "hlsl", "probe.hlsl")
    with open(hlsl, "w") as f:
        f.write(lift.PRELUDE + PROBE_VS)
    outs = [("pos0", "SV_Position"), ("param0", "TEXCOORD0"), ("param1", "TEXCOORD1")]
    gs_hlsl = os.path.join(args.dir, "gs", "probe.hlsl")
    gs_path = os.path.join(args.dir, "gs", "probe.dxbc")
    with open(gs_hlsl, "w") as f:
        f.write(gs_source(outs))
    p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "gs_6_0", "-E", "main", "-Fo", gs_path, gs_hlsl],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        print("gs compile failed: " + (p.stdout + p.stderr)[:400])
        return 1
    manifest = []
    for tag, extra in (("plain", []), ("Gis", ["-Gis"])):
        dxbc = os.path.join(args.dir, "dxil", "probe_%s.dxbc" % tag)
        p = subprocess.run([os.path.join(DXC, "bin", "dxc"), "-T", "vs_6_0", "-E", "main"] + extra +
                           ["-Fo", dxbc, hlsl], capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            print("vs compile failed (%s): %s" % (tag, (p.stdout + p.stderr)[:400]))
            return 1
        manifest.append("probe_%s %s%s %s%s 12" % (tag, args.path_prefix, os.path.abspath(dxbc),
                                                   args.path_prefix, os.path.abspath(gs_path)))
    with open(os.path.join(args.dir, "jobs.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    with open(os.path.join(args.dir, "indices.bin"), "wb") as f:
        f.write(struct.pack("<18I", *range(18)))
    print(json.dumps({"jobs": len(manifest), "vertices": 18}, indent=1))
    return 0


def preserve_bits(a, b):
    fa, fb = evaluate.f32(a), evaluate.f32(b)
    if (fa == 0.0 and math.isinf(fb)) or (fb == 0.0 and math.isinf(fa)):
        return 0x7FC00000
    return evaluate.f32bits(fa * fb)


def probe_compare(args):
    fused_exact = {}
    for vid in (0, 1, 2):
        a = 4097.0 if vid == 0 else (1.0 if vid == 1 else 3.0)
        fused_exact[vid] = round_rational(fused_mad(a, a, -16785408.0))
    denorms = {0: 0x00000001, 1: 0x00800000, 2: 0x00000002}
    out = []
    for tag in ("plain", "Gis"):
        path = os.path.join(args.dir, "so", "probe_%s.bin" % tag)
        if not os.path.exists(path):
            out.append({"variant": tag, "status": "no_readback"})
            continue
        raw = open(path, "rb").read()
        w = struct.unpack("<%dI" % (len(raw) // 4), raw)
        rows = []
        matches = 0
        preserve_hits = 0
        for vid in range(6):
            base = vid * 12
            ab, bb = w[base + 1], w[base + 2]
            got_raw, got_emu, got_denorm = w[base + 4], w[base + 8], w[base + 5]
            flush = vectors.mul_legacy_bits(ab, bb)
            pres = preserve_bits(ab, bb)
            matches += same_word(got_emu, flush)
            preserve_hits += same_word(got_raw, pres)
            row = {"vid": vid, "a": "0x%08x" % ab, "b": "0x%08x" % bb,
                   "raw_gpu": "0x%08x" % got_raw, "preserve_model": "0x%08x" % pres,
                   "flush_model": "0x%08x" % flush, "emulated_gpu": "0x%08x" % got_emu,
                   "raw_matches_preserve": same_word(got_raw, pres), "raw_matches_flush": same_word(got_raw, flush),
                   "emulation_matches_flush": same_word(got_emu, flush)}
            if vid in denorms:
                row.update({"denorm_gpu": "0x%08x" % got_denorm, "denorm_expect": "0x%08x" % denorms[vid],
                            "denorm_match": got_denorm == denorms[vid], "fused_gpu": "0x%08x" % w[base],
                            "fused_exact": "0x%08x" % fused_exact[vid],
                            "fused_match": w[base] == fused_exact[vid]})
            rows.append(row)
        out.append({"variant": tag, "status": "ok", "arms": rows, "arms_total": 6,
                    "emulation_matches_flush": matches, "raw_matches_preserve": preserve_hits})
    with open(os.path.join(args.dir, "probe.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


def Fraction_float(x):
    from fractions import Fraction
    return Fraction(x)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("rpf")
    p.add_argument("--dir", required=True)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--stage", default="VS")
    p.add_argument("--vertices", type=int, default=63)
    p.add_argument("--path-prefix", default="")
    p.add_argument("--denorm", choices=("flush", "preserve"), default="flush")
    p.set_defaults(fn=prepare)
    pr = sub.add_parser("probe")
    pr.add_argument("--dir", required=True)
    pr.add_argument("--path-prefix", default="")
    pr.set_defaults(fn=probe)
    pc = sub.add_parser("probe-compare")
    pc.add_argument("--dir", required=True)
    pc.set_defaults(fn=probe_compare)
    pm = sub.add_parser("probe-math")
    pm.add_argument("--dir", required=True)
    pm.add_argument("--path-prefix", default="")
    pm.set_defaults(fn=probe_math)
    pmc = sub.add_parser("probe-math-compare")
    pmc.add_argument("--dir", required=True)
    pmc.set_defaults(fn=probe_math_compare)
    pp = sub.add_parser("typed-prepare")
    pp.add_argument("--dir", required=True)
    pp.add_argument("--path-prefix", default="")
    pp.set_defaults(fn=typed_prepare)
    ptc = sub.add_parser("typed-compare")
    ptc.add_argument("--dir", required=True)
    ptc.set_defaults(fn=typed_compare)
    c = sub.add_parser("compare")
    c.add_argument("rpf")
    c.add_argument("--dir", required=True)
    c.add_argument("--vid-offset", type=int, default=0)
    c.add_argument("--mem-offset", type=int, default=0)
    c.add_argument("--nudge", type=int, default=0, help="add N ulps to every compared word: negative control for the tolerance")
    c.add_argument("--force-budget", type=int, default=0, help="override the per-word budget: comparator control on real readback")
    c.add_argument("--denorm", choices=("flush", "preserve"), default="flush")
    c.add_argument("--default-words", choices=("expect", "skip"), default="expect",
                   help="a word the record does not export must be the declared default (0); skip compares exports only")
    c.set_defaults(fn=compare)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
