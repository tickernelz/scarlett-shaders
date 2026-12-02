"""Extract and verify shader records of an RPF9 shader archive (shaders.rpf) into a content-hash cache."""
import argparse
import collections
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import zlib

MAGIC_RPF9 = b"9FPR"
RECORD_MAGIC = b"\xe7\xdc\x0d\x00"
RECORD_MAGIC_U32 = 0x000DDCE7
RECORD_TAIL_LEN = 12
RECORD_GAP_MAX = 16 << 20
DXBC = b"DXBC"
DXBC_VERSION = 1
DXBC_MAX_CHUNKS = 64
DXIL_PART_MAGIC = 0x0066
DXIL_VERSION = 0x106
DXIL_HEADER_LEN = 20
DXIL_CLOSING_LEN = 28
DXIL_MAX_ALIGN = 3
XDAT = b"XDAT"
XDAT_SIZE = 36
XDAT_GAP = {3: 16, 4: 28}
BITCODE_SIZE_STUB = 4
XBCH = b"XBCH"
XBCH_VERSION = 3
XBCH_HEADER_LEN = 24
FSSM = b"FSSM"
FSSM_CODE_OFFSET_FIELD = 0xC0
CODE_PROLOGUE_LEN = 8
S_ENDPGM = 0xBF810000
S_CODE_END = 0xBF9F0000
DXIL_SHADER_KIND = {0: "pixel", 1: "vertex", 2: "geometry", 5: "compute", 13: "mesh"}
STAGE_ID = {0: "PS", 1: "VS", 2: "GS", 5: "CS", 13: "MS"}
NAME_RE = re.compile(rb"[A-Za-z0-9_:.\-]+")
NAME_SUFFIX = b"_Wrapped"
NAME_MIN = 8
NAME_MAX = 400
HEADER_LEN = 17
TRAILER_LEN = 160
ERR_PREFIX = "[rpf9_shaders]"
BITCODE_MARKERS = (b"BC\xc0\xde", b"\xde\xc0C\x42", b"\x0b\x17\xc0\xde", b"\xde\xc0\x17\x0b", b"llvm.", b"dx.op.")


class Rpf9Error(Exception):
    pass


def fail(msg):
    sys.stderr.write("%s %s\n" % (ERR_PREFIX, msg))
    sys.exit(2)


def read_header(mm):
    if len(mm) < 16 + TRAILER_LEN:
        raise Rpf9Error("file shorter than header plus trailer")
    magic, toc_end, entries_end, trailer = struct.unpack_from("<4sIII", mm, 0)
    if magic != MAGIC_RPF9:
        raise Rpf9Error("bad magic %r" % magic)
    if toc_end < entries_end or entries_end < 16:
        raise Rpf9Error("toc end %d / entries end %d out of order" % (toc_end, entries_end))
    if trailer != TRAILER_LEN:
        raise Rpf9Error("unexpected trailer length %d" % trailer)


def record_at(mm, nul):
    best = None
    for length in range(NAME_MIN, NAME_MAX):
        start = nul - length
        if start < 1:
            break
        if mm[start - 1] == length + 1 and NAME_RE.fullmatch(mm[start:nul]):
            best = (start - 1, bytes(mm[start:nul]))
    if best is None or not best[1].endswith(NAME_SUFFIX):
        return None
    start, name = best
    if mm[start - 1] != 0:
        return None
    if nul + 1 + HEADER_LEN > len(mm):
        return None
    flags, dsize, magic, dsize2, usize = struct.unpack_from("<BIIII", mm, nul + 1)
    if magic != RECORD_MAGIC_U32 or dsize != dsize2 or not (0 < dsize <= usize):
        return None
    code_off = nul + 1 + HEADER_LEN
    if code_off + dsize > len(mm):
        return None
    return start, name, flags, code_off, dsize, usize


def scan(mm):
    read_header(mm)
    records = []
    pos = 0x10
    find = mm.find
    while True:
        hit = find(RECORD_MAGIC, pos)
        if hit < 0:
            break
        if hit - pos > RECORD_GAP_MAX:
            raise Rpf9Error("record after 0x%x is missing (next magic %d bytes later at 0x%x)" % (records[-1][0] if records else 0x10, hit - pos, hit))
        rec = record_at(mm, hit - 6)
        if rec is None:
            raise Rpf9Error("unreadable record at 0x%x" % (hit - 6))
        records.append(rec)
        pos = rec[3] + rec[4]
    return records


def build_index(records):
    index = {}
    for rec in records:
        index.setdefault(rec[1], []).append(rec)
    return index


def inflate_record(mm, code_off, dsize, usize):
    d = zlib.decompressobj(-15)
    try:
        out = d.decompress(mm[code_off:code_off + dsize], usize + 1)
    except zlib.error as e:
        raise Rpf9Error("deflate error at 0x%x: %s" % (code_off, e))
    if not d.eof or len(out) != usize:
        raise Rpf9Error("inflate mismatch at 0x%x: got %d want %d eof=%s" % (code_off, len(out), usize, d.eof))
    if len(d.unused_data) != RECORD_TAIL_LEN:
        raise Rpf9Error("record tail is %d bytes at 0x%x, want %d" % (len(d.unused_data), code_off, RECORD_TAIL_LEN))
    if out[:4] != DXBC:
        raise Rpf9Error("not DXBC at 0x%x" % code_off)
    return out


def dxbc_chunks(dxbc):
    total, count = struct.unpack_from("<II", dxbc, 24)
    if total != len(dxbc) or count == 0 or count > DXBC_MAX_CHUNKS or 32 + 4 * count > len(dxbc):
        raise Rpf9Error("malformed DXBC header")
    chunks = []
    for i in range(count):
        off, = struct.unpack_from("<I", dxbc, 32 + 4 * i)
        if off + 8 > len(dxbc):
            raise Rpf9Error("chunk %d offset 0x%x out of range" % (i, off))
        fourcc, size = struct.unpack_from("<4sI", dxbc, off)
        if off + 8 + size > len(dxbc):
            raise Rpf9Error("chunk %d size %d out of range" % (i, size))
        chunks.append((fourcc, off, size))
    return chunks


SIG_SYSTEM = {1: "SV_Position", 2: "SV_ClipDistance", 3: "SV_CullDistance", 4: "SV_RenderTargetArrayIndex",
              5: "SV_ViewportArrayIndex", 6: "SV_VertexID", 7: "SV_PrimitiveID", 8: "SV_InstanceID",
              9: "SV_IsFrontFace", 10: "SV_SampleIndex", 11: "SV_FinalQuadEdgeTessfactor",
              12: "SV_FinalQuadInsideTessfactor", 13: "SV_FinalTriEdgeTessfactor",
              14: "SV_FinalTriInsideTessfactor", 15: "SV_FinalLineDetailTessfactor",
              16: "SV_FinalLineDensityTessfactor", 64: "SV_Target", 65: "SV_Depth", 66: "SV_Coverage",
              67: "SV_DepthGreaterEqual", 68: "SV_DepthLessEqual"}
SIG_COMPONENTS = {1: "uint4", 2: "int4", 3: "float4"}


def dxbc_signature(dxbc, fourcc):
    """Parse an ISG1/OSG1 signature chunk: [{semantic, index, system, type, register, mask}, ...]."""
    for name, off, size in dxbc_chunks(dxbc):
        if name != fourcc:
            continue
        count, stride = struct.unpack_from("<II", dxbc, off + 8)
        if stride != 8 or off + 16 + 32 * count > off + 8 + size:
            raise Rpf9Error("malformed %s chunk" % fourcc.decode())
        out = []
        for i in range(count):
            _, name_off, index, system, ctype, register, mask, precision = struct.unpack_from("<8I", dxbc, off + 16 + 32 * i)
            start = off + 8 + name_off
            end = dxbc.index(b"\0", start)
            kind = SIG_SYSTEM.get(system, "sv_%d" % system)
            out.append({"semantic": kind if system else dxbc[start:end].decode("latin1"), "index": index,
                        "system": system, "type": SIG_COMPONENTS.get(ctype, "type_%d" % ctype),
                        "register": register, "mask": mask & 0xFF, "rw": (mask >> 8) & 0xFF,
                        "min_precision": precision})
        return out
    return None


PSV_KIND = {1: "SV_VertexID", 2: "SV_InstanceID", 3: "SV_Position", 4: "SV_RenderTargetArrayIndex",
            5: "SV_ViewportArrayIndex", 6: "SV_ClipDistance", 7: "SV_CullDistance", 10: "SV_PrimitiveID",
            12: "SV_SampleIndex", 13: "SV_IsFrontFace", 14: "SV_Coverage", 15: "SV_InnerCoverage", 16: "SV_Target",
            17: "SV_Depth"}
PSV_RUNTIME_INFO1_LEN = 36
PSV_SIG_COUNTS_AT = 28
PSV_ELEMENT = "<IIBBBBBBBB"


def psv_signature(dxbc):
    """PSV0 signature elements in declaration order: {"in": [...], "out": [...]}, or None without them."""
    for fourcc, off, size in dxbc_chunks(dxbc):
        if fourcc != b"PSV0":
            continue
        psv = dxbc[off + 8:off + 8 + size]
        info_len, = struct.unpack_from("<I", psv, 0)
        if info_len < PSV_RUNTIME_INFO1_LEN:
            return None
        n_in, n_out = psv[4 + PSV_SIG_COUNTS_AT], psv[4 + PSV_SIG_COUNTS_AT + 1]
        at = 4 + info_len
        resources, = struct.unpack_from("<I", psv, at)
        at += 4
        if resources:
            stride, = struct.unpack_from("<I", psv, at)
            at += 4 + stride * resources
        strings_len, = struct.unpack_from("<I", psv, at)
        strings = psv[at + 4:at + 4 + strings_len]
        at += 4 + strings_len
        index_count, = struct.unpack_from("<I", psv, at)
        indexes = struct.unpack_from("<%dI" % index_count, psv, at + 4)
        at += 4 + 4 * index_count
        if n_in + n_out == 0:
            return {"in": [], "out": []}
        stride, = struct.unpack_from("<I", psv, at)
        at += 4
        if at + stride * (n_in + n_out) > len(psv):
            raise Rpf9Error("PSV0 signature elements run past the chunk")
        elements = []
        for i in range(n_in + n_out):
            name_at, index_at, rows, row, cols, kind, ctype, interp, _, _ = struct.unpack_from(PSV_ELEMENT, psv, at + stride * i)
            name = strings[name_at:strings.index(b"\0", name_at)].decode("latin1") or PSV_KIND.get(kind, "sv_kind_%d" % kind)
            elements.append({"semantic": name, "indexes": list(indexes[index_at:index_at + rows]), "rows": rows, "row": row,
                             "cols": cols & 0xF, "col": (cols >> 4) & 3, "kind": kind, "interp": interp})
        return {"in": elements[:n_in], "out": elements[n_in:]}
    return None


def dxil_part(dxbc):
    for fourcc, off, size in dxbc_chunks(dxbc):
        if fourcc == b"DXIL":
            return dxbc[off + 8:off + 8 + size]
    raise Rpf9Error("DXBC has no DXIL chunk")


def dxil_stages(dxbc):
    part = dxil_part(dxbc)
    total = len(part)
    magic, stage_id, dwords = struct.unpack_from("<HHI", part, 0)
    if magic != DXIL_PART_MAGIC or dwords * 4 != total or part[8:12] != b"DXIL":
        raise Rpf9Error("bad DXIL part header")
    if struct.unpack_from("<II", part, 12) != (DXIL_VERSION, total - 12):
        raise Rpf9Error("bad DXIL part version/size")
    closing = part[total - DXIL_CLOSING_LEN:]
    cmagic, cstage, cw, cfourcc, cver, csize, ccount = struct.unpack_from("<HHI4sIII", closing, 0)
    if (cmagic, cstage, cfourcc, cver, csize, ccount) != (DXIL_PART_MAGIC, stage_id, b"DXIL", DXIL_VERSION, 16, 4):
        raise Rpf9Error("bad DXIL closing frame")
    if not cw & 0x80000000 or closing[24:] != b"NOBC":
        raise Rpf9Error("bad DXIL closing flags")
    pos = DXIL_HEADER_LEN
    stages = []
    while True:
        pad = 0
        while pos + pad < total - DXIL_CLOSING_LEN and part[pos + pad] == 0 and pad < DXIL_MAX_ALIGN:
            pad += 1
        start = pos + pad
        if part[start:start + 4] == XBCH:
            xdat_version = None
            xbch = start
        elif part[start + 4:start + 8] == XDAT:
            bitcode_size, _, xdat_version, xsize = struct.unpack_from("<I4sII", part, start)
            if bitcode_size != BITCODE_SIZE_STUB or xsize != XDAT_SIZE or xdat_version not in XDAT_GAP:
                raise Rpf9Error("bad XDAT header at %d" % start)
            xbch = start + 16 + XDAT_SIZE + XDAT_GAP[xdat_version]
        else:
            break
        if part[xbch:xbch + 4] != XBCH:
            raise Rpf9Error("XBCH not at %d" % xbch)
        ver, csize, pad0, usize, pad1 = struct.unpack_from("<IIIII", part, xbch + 4)
        if ver != XBCH_VERSION or pad0 or pad1:
            raise Rpf9Error("bad XBCH header")
        d = zlib.decompressobj(15)
        try:
            inner = d.decompress(part[xbch + XBCH_HEADER_LEN:total - DXIL_CLOSING_LEN], usize + 1)
        except zlib.error as e:
            raise Rpf9Error("XBCH zlib error: %s" % e)
        consumed = total - DXIL_CLOSING_LEN - len(d.unused_data) - (xbch + XBCH_HEADER_LEN)
        if not d.eof or consumed != csize:
            raise Rpf9Error("XBCH compressed size mismatch: %d want %d" % (consumed, csize))
        if inner[:4] != FSSM or len(inner) != usize:
            raise Rpf9Error("XBCH payload is not FSSM of %d bytes" % usize)
        coff, csize2 = struct.unpack_from("<QQ", inner, FSSM_CODE_OFFSET_FIELD)
        if csize2 < CODE_PROLOGUE_LEN or csize2 % 4 or coff + csize2 > len(inner):
            raise Rpf9Error("FSSM code section out of range")
        code = inner[coff:coff + csize2]
        words = struct.unpack("<%dI" % (csize2 // 4), code)
        if S_ENDPGM not in words or words[-1] != S_CODE_END:
            raise Rpf9Error("FSSM code section lacks S_ENDPGM/S_CODE_END")
        stages.append({"xdat_version": xdat_version, "code": code, "fssm": inner})
        pos = total - DXIL_CLOSING_LEN - len(d.unused_data)
    gap = part[pos:total - DXIL_CLOSING_LEN]
    if len(gap) > DXIL_MAX_ALIGN or any(gap):
        raise Rpf9Error("unexpected bytes before DXIL closing frame")
    if not stages:
        raise Rpf9Error("DXIL part has no hardware stage")
    return stage_id, stages


def verify_record(mm, rec, census):
    dxbc = inflate_record(mm, rec[3], rec[4], rec[5])
    census["records"] += 1
    census["name anchor byte 0x00 before length byte"] += (mm[rec[0] - 1] == 0)
    for fourcc, _, _ in dxbc_chunks(dxbc):
        census["chunk:" + fourcc.decode("latin1")] += 1
    for marker in BITCODE_MARKERS:
        if marker in dxbc:
            census["dxbc bitcode marker:" + marker.decode("latin1")] += 1
    stage_id, stages = dxil_stages(dxbc)
    census["shader kind:" + DXIL_SHADER_KIND.get(stage_id, "unknown_%d" % stage_id)] += 1
    census["stage id:%d" % stage_id] += 1
    census["hardware stages per record:%d" % len(stages)] += 1
    for stage in stages:
        census["hardware stages"] += 1
        census["xdat version:%s" % stage["xdat_version"]] += 1
        census["code bytes"] += len(stage["code"])
        first, second = struct.unpack_from("<II", stage["code"], 0)
        census["prologue second dword:%d" % second] += 1
        if first == 0 and second == 0:
            census["prologue all zero"] += 1
        for marker in BITCODE_MARKERS:
            if marker in stage["fssm"]:
                census["fssm bitcode marker:" + marker.decode("latin1")] += 1
    return hashlib.sha256(dxbc).hexdigest()


def cmd_scan(mm, args):
    records = scan(mm)
    if not records:
        fail("no shader records found")
    index = build_index(records)
    sizes_c = sorted(r[4] for r in records)
    sizes_u = sorted(r[5] for r in records)
    total_c = sum(sizes_c)
    total_u = sum(sizes_u)
    sys.stdout.write(json.dumps({
        "records": len(records),
        "first_record_offset": records[0][0],
        "first_stream_end": records[0][3] + records[0][4] - RECORD_TAIL_LEN,
        "last_record_offset": records[-1][0],
        "last_stream_end": records[-1][3] + records[-1][4] - RECORD_TAIL_LEN,
        "distinct_names": len(index),
        "names_with_variants": sum(1 for v in index.values() if len(v) > 1),
        "all_compressed": all(r[4] < r[5] for r in records),
        "record_total": total_c,
        "dxbc_total": total_u,
        "ratio": round(total_c / total_u, 4),
        "record_tail_bytes_per_record": RECORD_TAIL_LEN,
        "stream_total": total_c - RECORD_TAIL_LEN * len(records),
        "compressed": {"min": sizes_c[0], "median": sizes_c[len(sizes_c) // 2], "max": sizes_c[-1]},
        "uncompressed": {"min": sizes_u[0], "median": sizes_u[len(sizes_u) // 2], "max": sizes_u[-1]},
    }, indent=2) + "\n")


def cmd_verify(mm, args):
    records = scan(mm)
    census = collections.Counter()
    shas = set()
    for rec in records:
        shas.add(verify_record(mm, rec, census))
    ordered = collections.OrderedDict(sorted(census.items()))
    ordered["distinct dxbc sha256"] = len(shas)
    sys.stdout.write(json.dumps(ordered, indent=2) + "\n")


def cmd_extract(mm, args):
    records = scan(mm)
    index = build_index(records)
    hits = index.get(args.name.encode())
    if not hits:
        fail("shader %r not found among %d records" % (args.name, len(records)))
    try:
        os.makedirs(args.cache, exist_ok=True)
    except OSError as e:
        fail(str(e))
    written = []
    for start, name, flags, code_off, dsize, usize in hits:
        dxbc = inflate_record(mm, code_off, dsize, usize)
        dxil_stages(dxbc)
        digest = hashlib.sha256(dxbc).hexdigest()
        path = os.path.join(args.cache, digest + ".dxbc")
        if not os.path.exists(path):
            try:
                with open(path, "wb") as fp:
                    fp.write(dxbc)
            except OSError as e:
                fail(str(e))
        written.append({"record_offset": start, "flags": flags, "bytes": len(dxbc), "sha256": digest, "path": path})
    sys.stdout.write(json.dumps({"name": args.name, "variants": written}, indent=2) + "\n")


def cmd_dump(mm, args):
    records = scan(mm)
    index = build_index(records)
    hits = index.get(args.name.encode())
    if not hits:
        fail("shader %r not found among %d records" % (args.name, len(records)))
    if not 0 <= args.variant < len(hits):
        fail("variant %d out of range (%d variants)" % (args.variant, len(hits)))
    dxbc = inflate_record(mm, hits[args.variant][3], hits[args.variant][4], hits[args.variant][5])
    dxil_stages(dxbc)
    sys.stdout.buffer.write(dxbc)


def cmd_stages(mm, args):
    records = scan(mm)
    index = build_index(records)
    hits = index.get(args.name.encode())
    if not hits:
        fail("shader %r not found among %d records" % (args.name, len(records)))
    out = []
    for start, name, flags, code_off, dsize, usize in hits:
        stage_id, stages = dxil_stages(inflate_record(mm, code_off, dsize, usize))
        out.append({"record_offset": start, "stage": STAGE_ID.get(stage_id, "UNKNOWN_%d" % stage_id),
                    "hardware_stages": [{"xdat_version": st["xdat_version"], "code_bytes": len(st["code"]), "fssm_bytes": len(st["fssm"])} for st in stages]})
    sys.stdout.write(json.dumps({"name": args.name, "variants": out}, indent=2) + "\n")


def cmd_disasm(mm, args):
    records = scan(mm)
    index = build_index(records)
    hits = index.get(args.name.encode())
    if not hits:
        fail("shader %r not found among %d records" % (args.name, len(records)))
    if not 0 <= args.variant < len(hits):
        fail("variant %d out of range (%d variants)" % (args.variant, len(hits)))
    stage_id, stages = dxil_stages(inflate_record(mm, hits[args.variant][3], hits[args.variant][4], hits[args.variant][5]))
    if not 0 <= args.hw_stage < len(stages):
        fail("hardware stage %d out of range (%d)" % (args.hw_stage, len(stages)))
    code = stages[args.hw_stage]["code"][CODE_PROLOGUE_LEN:]
    sys.stdout.write(" ".join("0x%02x" % b for b in code) + "\n")


COMMANDS = {"scan": cmd_scan, "extract": cmd_extract, "dump": cmd_dump, "disasm": cmd_disasm, "stages": cmd_stages, "verify": cmd_verify}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("rpf")
        if name not in ("scan", "verify"):
            sp.add_argument("--name", required=True)
            if name == "extract":
                sp.add_argument("--cache", required=True)
            else:
                sp.add_argument("--variant", type=int, default=0)
            if name == "disasm":
                sp.add_argument("--hw-stage", type=int, default=0)
    args = ap.parse_args()
    try:
        with open(args.rpf, "rb") as fp:
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError) as e:
        fail("cannot map %s: %s" % (args.rpf, e))
    try:
        COMMANDS[args.cmd](mm, args)
    except (Rpf9Error, struct.error, OSError) as e:
        fail(str(e))


if __name__ == "__main__":
    main()
