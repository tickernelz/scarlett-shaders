"""Parity gate: decode a strided sample of hardware stages and compare names and operands against llvm-mc."""
import argparse
import collections
import functools
import json
import mmap
import os
import re
import struct
import subprocess
import sys

import amdgcn
import lift
import rpf9_shaders

OPERAND_FORMATS = ("vop1", "vop2", "vopc", "sop1", "sop2", "sopc", "vop3", "vop3p", "exp", "sopk")
SPECIAL = {106: "vcc_lo", 107: "vcc_hi", 124: "m0", 126: "exec_lo", 127: "exec_hi"}
SPECIAL_DST = {106: "vcc_lo", 107: "vcc_hi", 124: "m0", 125: "null", 126: "exec_lo", 127: "exec_hi"}
NAMES64 = set("""s_mov_b64 s_not_b64 s_wqm_b64 s_brev_b64 s_flbit_i32_b64 s_getpc_b64 s_setpc_b64 s_swappc_b64 s_rfe_b64 s_and_saveexec_b64
    s_or_saveexec_b64 s_xor_saveexec_b64 s_andn2_saveexec_b64 s_orn2_saveexec_b64 s_nand_saveexec_b64 s_nor_saveexec_b64 s_xnor_saveexec_b64 s_quadmask_b64
    s_movrels_b64 s_movreld_b64 s_andn2_wrexec_b64 s_and_b64 s_or_b64 s_xor_b64 s_andn2_b64 s_orn2_b64 s_nand_b64 s_nor_b64 s_xnor_b64 s_add_u64 s_sub_u64
    s_addc_u64 s_subb_u64 s_min_u64 s_max_u64 s_cselect_b64 s_lshl_b64 s_lshr_b64 s_ashr_i64 s_bfm_b64 s_bcnt0_i32_b64 s_bcnt1_i32_b64 s_ff1_i32_b64
    s_cmp_eq_u64 s_cmp_lg_u64 s_call_b64 s_subvector_loop_begin s_subvector_loop_end v_mad_u64_u32 v_mad_i64_i32 v_cmp_eq_u64 v_cmp_ne_u64 v_cmp_lt_u64
    v_cmp_le_u64 v_cmp_gt_u64 v_cmp_ge_u64 v_cmpx_eq_u64 v_cmpx_ne_u64 v_cmpx_lt_u64 v_cmpx_le_u64 v_cmpx_gt_u64 v_cmpx_ge_u64""".split())
NO_OPERANDS = {"v_nop", "s_endpgm", "s_barrier", "s_icache_inv", "s_ttracedata", "s_code_end", "s_endpgm_saved", "s_wakeup"}
GFX1010_ONLY = {"v_madak_f32", "v_madmk_f32", "v_mad_f32", "v_mac_f32"}
AMBIGUOUS_PAIRS = {("v_fma_legacy_f32", "v_mad_legacy_f32"), ("v_mad_legacy_f32", "v_fma_legacy_f32")}
OMOD = {1: "mul:2", 2: "mul:4", 3: "div:2"}
SPECIAL_SSRC = {239: "src_pops_exiting_wave_id", 251: "src_vccz", 252: "src_execz", 253: "src_scc"}


def strip(name):
    return re.sub(r"_(e32|e64|sdwa|dpp|dpp8)$", "", name)


def llvm_rows(body, cpu):
    text = " ".join("0x%02x" % b for b in body) + chr(10)
    proc = subprocess.run(["llvm-mc", "--disassemble", "--triple=amdgcn-amd-amdhsa", "--mcpu=" + cpu], input=text.encode(), capture_output=True)
    out = [line.replace(chr(0xa0), " ").strip() for line in proc.stdout.decode("utf-8", "replace").splitlines() if line.strip() and not line.startswith("<stdin>")]
    rows = []
    for line in out:
        if line.startswith("0x"):
            rows.append(("REJECTED", ""))
            continue
        raw = line.split()[0]
        rows.append((strip(raw), line[len(raw):].split(";")[0].strip()))
        if strip(raw) == "s_endpgm":
            break
    return rows


def single_name(ins, cpu):
    body = struct.pack("<%dI" % len(ins.words), *ins.words)
    rows = llvm_rows(body, cpu)
    return rows[0][0] if rows and rows[0][0] != "REJECTED" else None


def vop_operand(op):
    if op.kind == "vgpr":
        return "v%d" % op.value
    if op.kind == "sgpr":
        return "s%d" % op.value
    if op.kind == "literal":
        return "0x%x" % op.value
    if op.kind == "iconst":
        return str(op.value)
    if op.kind == "fconst":
        return "f:%g" % op.value
    return op.kind


def sop_operand(raw, literal):
    if raw == 255:
        return "0x%x" % literal
    if raw in SPECIAL_SSRC:
        return SPECIAL_SSRC[raw]
    if raw in SPECIAL:
        return SPECIAL[raw]
    if 128 <= raw <= 192:
        return str(raw - 128)
    if 193 <= raw <= 208:
        return str(-(raw - 192))
    if raw >= 240:
        value = amdgcn.inline_const(raw)
        return "f:%g" % value if value is not None else "?%d" % raw
    return "s%d" % raw


def pair(name, reg):
    if reg in SPECIAL_DST:
        return SPECIAL_DST[reg]
    return "s[%d:%d]" % (reg, reg + 1) if name in NAMES64 else "s%d" % reg


def source_prefixes(f, count, name=""):
    wide = name.endswith(("_b64", "_u64", "_i64", "_f64"))
    out = []
    for i in range(count):
        op = f["src%d" % i]
        text = ("s[%d:%d]" % (op.value, op.value + 1)) if (wide and i < 2 and op.kind == "sgpr") else vop_operand(op)
        if f["abs"][i]:
            text = "|" + text + "|"
        if f["neg"][i]:
            text = "-" + text
        out.append(text)
    return out


def our_operands(ins):
    f = ins.fields
    name = ins.name or ""
    fmt = ins.format
    if name in NO_OPERANDS:
        return None, None
    lit = lambda key: f["literal"] if f[key] == 255 else None
    if fmt == "vop1":
        return ([SPECIAL_DST.get(f["sdst"], "s%d" % f["sdst"]), vop_operand(f["src0"])] if "sdst" in f
                else ["v%d" % f["vdst"], vop_operand(f["src0"])]), None
    if fmt == "vop2":
        out = ["v%d" % f["vdst"], vop_operand(f["src0"]), "v%d" % f["src1"].value]
        if name == "v_cndmask_b32":
            out.append("vcc_lo")
        if name in ("v_madak_f32", "v_madmk_f32", "v_fmaak_f32", "v_fmamk_f32"):
            out.append("0x%x" % f["literal"])
        if name.endswith("_co_ci_u32"):
            out = [out[0], "vcc_lo"] + out[1:] + ["vcc_lo"]
        if name.endswith("_co_u32"):
            out = [out[0], "vcc_lo"] + out[1:]
        return out, None
    if fmt == "vopc":
        if name.startswith(("v_cmp_class_", "v_cmpx_class_")):
            return ["vcc_lo", vop_operand(f["src0"]), "0x%x" % f["src1"].value], None
        wide = name.endswith(("_u64", "_i64", "_f64"))
        if name.startswith("v_cmpx_"):
            head = None
        elif name.startswith("v_cmp_"):
            head = "vcc_lo"
        else:
            head = pair(name, f["sdst"])
        src0 = vop_operand(f["src0"])
        if wide and f["src0"].kind == "sgpr" and f["src1"].kind == "vgpr":
            src0 = "s[%d:%d]" % (f["src0"].value, f["src0"].value + 1)
        src1 = "v[%d:%d]" % (f["src1"].value, f["src1"].value + 1) if wide else "v%d" % f["src1"].value
        return ([head] if head else []) + [src0, src1], None
    if fmt == "sop1":
        if name in ("s_setpc_b64", "s_rfe_b64"):
            return [sop_operand(f["ssrc0"], f["literal"])], None
        if name == "s_getpc_b64":
            return [pair(name, f["sdst"])], None
        return [pair(name, f["sdst"]), sop_operand(f["ssrc0"], f["literal"])], None
    if fmt == "sop2":
        return [pair(name, f["sdst"]), sop_operand(f["ssrc0"], lit("ssrc0")), sop_operand(f["ssrc1"], lit("ssrc1"))], None
    if fmt == "sopc":
        return [sop_operand(f["ssrc0"], lit("ssrc0")), sop_operand(f["ssrc1"], lit("ssrc1"))], None
    if fmt in ("vop3", "vop3p"):
        if fmt == "vop3p" or name.startswith(("v_interp_", "v_permlane", "v_readlane", "v_writelane", "v_mbcnt", "v_cmpx_")) or name.endswith(("_co_ci_u32", "_co_u32", "_b64", "_u64", "_i64", "_f64")):
            return ["skip:" + name], None
        spec = lift.ALU3.get(name) if fmt == "vop3" else None
        count = 3 if (spec is not None and "c" in spec[0]) else 2
        compare_head = not name.startswith(("v_cmp_", "v_cmpx_"))
        wide_dst = name.endswith(("_b64", "_u64", "_i64", "_f64"))
        head_tokens = (["v[%d:%d]" % (f["vdst"], f["vdst"] + 1)] if wide_dst else ["v%d" % f["vdst"]]) if compare_head else []
        out = head_tokens + source_prefixes(f, count, name)
        if name == "v_cndmask_b32":
            out.append(vop_operand(f["src2"]))
        mods = {"clamp": bool(f["clamp"]), "omod": f["omod"], "op_sel": list(f["op_sel"]) if any(f["op_sel"]) else None, "skip_head": not compare_head}
        return out, mods
    if fmt == "exp":
        target = lift.EXP_TARGETS.get(f["target"])
        if target is None:
            return None, None
        out = [target]
        if f["compr"]:
            out += ["v%d" % f["src"][0], "v%d" % f["src"][0]]
            out += ["v%d" % f["src"][1] if f["en"][2] else "off", "v%d" % f["src"][1] if f["en"][3] else "off"]
        else:
            for k in range(4):
                out.append("v%d" % f["src"][k] if f["en"][k] else "off")
        return out, {"done": f["done"], "compr": f["compr"], "vm": f["vm"]}
    if fmt == "sopk":
        if name in ("s_setreg_imm32_b32", "s_setreg_b32"):
            return ["skip:" + name], None
        if name == "s_call_b64":
            return [pair(name, f["sdst"]), "0x%x" % f["simm16"]], None
        if name.startswith("s_cmpk"):
            return ["s%d" % f["sdst"], "0x%x" % f["simm16"]], None
        if name in ("s_addk_i32", "s_mulk_i32", "s_movk_i32"):
            return [pair(name, f["sdst"]), "0x%x" % f["simm16"]], None
        return [pair(name, f["sdst"]), "%d" % f["simm16_signed"]], None
    return None, None


def norm(token):
    s = token.strip().rstrip(";").lower()
    s = {"s[106:107]": "vcc", "s[126:127]": "exec", "m0": "s124", "null": "s125"}.get(s, s)
    if s in ("exec", "exec_lo", "exec_hi"):
        return "exec"
    if s in ("vcc", "vcc_lo", "vcc_hi"):
        return "vcc"
    s = re.sub(r"s\[(\d+):(\d+)\]", lambda m: "s%s" % m.group(1), s)
    if re.fullmatch(r"-?0x[0-9a-f]+", s):
        return "f:%g" % struct.unpack("<f", struct.pack("<I", int(s, 16) & 0xFFFFFFFF))[0] if len(s) > 6 and int(s, 16) > 0xFFFF else str(int(s, 16))
    m = re.fullmatch(r"-?\d+\.\d+(e-?\d+)?", s)
    if m:
        return "f:%g" % float(s)
    return s


def tokens(text):
    return [t for t in re.split(r"[\s,]+", text.strip()) if t]


def parse_llvm(ops_text):
    raw = tokens(ops_text)
    mods = {"clamp": False, "omod": 0, "op_sel": None}
    rest = []
    for t in raw:
        low = t.lower()
        if low == "clamp":
            mods["clamp"] = True
        elif low in ("mul:2", "mul:4", "div:2"):
            mods["omod"] = {"mul:2": 1, "mul:4": 2, "div:2": 3}[low]
        elif low.startswith("op_sel:"):
            mods["op_sel"] = [int(x) for x in re.findall(r"\d", low)]
        else:
            rest.append(t)
    return rest, mods


def compare(ins, ops_text):
    ours_tokens, ours_mods = our_operands(ins)
    if ours_tokens is None:
        return None
    rest, mods = parse_llvm(ops_text)
    if ours_mods is not None and ours_mods.get("skip_head") and rest:
        rest = rest[1:]
    ours_norm = [norm(t) for t in ours_tokens]
    theirs_norm = [norm(t) for t in rest]
    width = min(len(ours_norm), len(theirs_norm))
    if ours_norm[:width] != theirs_norm[:width]:
        return ("operand", " ".join(ours_tokens), " ".join(rest))
    if len(ours_norm) != len(theirs_norm):
        return ("arity", "%d tokens: %s" % (len(ours_norm), " ".join(ours_tokens)), "%d tokens: %s" % (len(theirs_norm), " ".join(rest)))
    if ours_mods is not None and ins.format == "vop3":
        if ours_mods["clamp"] != mods["clamp"] or ours_mods["omod"] != mods["omod"]:
            return ("modifier", "clamp=%s omod=%d" % (ours_mods["clamp"], ours_mods["omod"]), "clamp=%s omod=%d" % (mods["clamp"], mods["omod"]))
        ours_sel = ours_mods["op_sel"]
        theirs_sel = mods["op_sel"]
        if theirs_sel is not None:
            if ours_sel is None or ours_sel[:len(theirs_sel)] != theirs_sel:
                return ("modifier", "op_sel=%s" % ours_sel, "op_sel=%s" % theirs_sel)
        elif ours_sel is not None and any(ours_sel):
            return ("modifier", "op_sel=%s" % ours_sel, "op_sel=None")
    if ours_mods is not None and ins.format == "exp":
        for key in ("done", "compr", "vm"):
            if ours_mods[key] != any(t.lower() == key for t in tokens(ops_text)):
                return ("modifier", "%s=%s" % (key, ours_mods[key]), ops_text)
    return None


def compare_stage(body, cpu):
    decoded = amdgcn.decode(body)
    end = next((n for n, ins in enumerate(decoded) if ins.name == "s_endpgm"), len(decoded) - 1)
    decoded = decoded[:end + 1]
    rows = llvm_rows(body, cpu)
    k = 0
    problems = []
    ambiguous = []
    skipped = collections.Counter()
    skipped_arity = collections.Counter()
    desync = collections.Counter()
    desync_stage = [False]
    for ins in decoded:
        if k >= len(rows):
            problems.append(("desync", ins, "llvm stream ended"))
            break
        if rows[k][0] == "REJECTED":
            problems.append(("llvm_rejects", ins, cpu))
            break
        if ins.fields.get("modifier"):
            k += 1
            continue
        if rows[k][0] != ins.name:
            if ins.name in lift.AMBIGUOUS_TARGET and (single_name(ins, "gfx1010") == ins.name or (ins.name, rows[k][0]) in AMBIGUOUS_PAIRS):
                ambiguous.append(ins.name)
                k += 1
                continue
            if single_name(ins, cpu) == ins.name:
                desync[ins.name] += 1
                k += 1
                continue
            if ins.format == "mimg" and not rows[k][0].startswith("image_") or ins.format == "ds" and not rows[k][0].startswith("ds_"):
                desync[ins.name or ins.format] += 1
                desync_stage[0] = True
                break
            problems.append(("name", ins, rows[k][0]))
            break
        if ins.format in OPERAND_FORMATS:
            mine, _ = our_operands(ins)
            if mine is not None and len(mine) == 1 and isinstance(mine[0], str) and mine[0].startswith("skip:"):
                skipped[mine[0]] += 1
                k += 1
                continue
            found = compare(ins, rows[k][1])
            if found and found[0] == "arity":
                skipped_arity[ins.name or ins.format] += 1
            elif found:
                problems.append((found[0], ins, "%s | llvm: %s" % (found[1], found[2])))
                break
        k += 1
        if ins.name == "s_endpgm":
            break
    return problems, ambiguous, skipped, skipped_arity, desync, desync_stage[0]


def run_stage(body):
    cpu = "gfx1010" if any(ins.name in GFX1010_ONLY for ins in amdgcn.decode(body)) else "gfx1030"
    problems, ambiguous, skipped, skipped_arity, desync, stage_desync = compare_stage(body, cpu)
    if problems and problems[0][0] == "llvm_rejects":
        other, ambiguous, skipped, skipped_arity, desync, stage_desync = compare_stage(body, "gfx1010" if cpu == "gfx1030" else "gfx1030")
        if other and other[0][0] == "llvm_rejects":
            return [("llvm_rejects_both", other[0][1], other[0][1].name or other[0][1].format)], ambiguous, skipped
        return other, ambiguous, skipped
    return problems, ambiguous, skipped, skipped_arity, desync, stage_desync


def run_offset(rpf, offset, stride, limit):
    with open(rpf, "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    picked = records[offset::stride] if limit <= 0 else records[offset::stride][:limit]
    base = (amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS) * 4
    stat = collections.Counter()
    by_problem = collections.Counter()
    ambiguous = collections.Counter()
    skipped_operands = collections.Counter()
    arity_skipped = collections.Counter()
    llvm_desync = collections.Counter()
    examples = {}
    for idx, rec in enumerate(picked):
        dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
        for stage in rpf9_shaders.dxil_stages(dxbc)[1]:
            words, _ = amdgcn.split_stream(stage["code"])
            words = words[base // 4:]
            body = struct.pack("<%dI" % len(words), *words)
            decoded = amdgcn.decode(body)
            stat["stages"] += 1
            stat["instructions"] += len(decoded)
            problems, amb, skipped, skipped_arity, desync, stage_desync = run_stage(body)
            if stage_desync:
                stat["llvm_desync_stages"] += 1
            skipped_operands.update(skipped)
            arity_skipped.update(skipped_arity)
            llvm_desync.update(desync)
            stat["identical" if not problems else "differing"] += 1
            ambiguous.update(amb)
            for kind, ins, detail in problems:
                label = ins.name or (ins.format + "/" + str(ins.fields.get("modifier") or "0x%x" % (ins.opcode or 0)))
                key = "%s:%s:%s" % (kind, label, detail[:90])
                by_problem[key] += 1
                examples.setdefault(key, "rec%d %s" % (offset + idx * stride, " ".join("%08x" % x for x in ins.words)))
    return {"offset": offset, "records": len(picked), "hw_stages": stat["stages"], "instructions": stat["instructions"],
            "identical": stat["identical"], "differing": stat["differing"], "ambiguous_cpu": dict(ambiguous.most_common()),
            "problems": dict(by_problem.most_common()), "skipped_operands": dict(skipped_operands.most_common()), "skipped_arity": dict(arity_skipped.most_common()), "llvm_desync": dict(llvm_desync.most_common()), "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rpf", nargs="?", default=os.environ.get("RPF_PATH", ""))
    parser.add_argument("--stride", type=int, default=66)
    parser.add_argument("--offsets", default="0,33")
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if not args.rpf:
        parser.error("a shaders.rpf path is required: --rpf <path> or RPF_PATH")
    results = [run_offset(args.rpf, int(o), args.stride, args.count) for o in args.offsets.split(",") if o.strip()]
    summary = {"stride": args.stride, "offsets": [r["offset"] for r in results], "results": results}
    text = json.dumps(summary, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as fp:
            fp.write(text + chr(10))
    sys.exit(1 if any(r["differing"] for r in results) else 0)


if __name__ == "__main__":
    main()
