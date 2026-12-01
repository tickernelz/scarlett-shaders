"""Read the engine's pipeline cache (shader pack) shipped in the tail of shaders.rpf and join its compute entries to the shader records."""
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

import rpf9_shaders

ERR_PREFIX = "[shader_pack]"
MAGIC = b"PS\x00\x09"
ZLIB_HEAD = b"\x78\xda"
HEADER_LEN = 0x80
GRAPHICS_ENTRY_LEN = 0x70
COMPUTE_ENTRY_LEN = 0x18
TABLE_ENTRY_LEN = 8
FEED = 1 << 20
KEY_LEN = 8
PACKET_NUMTHREADS = 0x0C
PACKET_RSRC1 = 0x14
PACKET_RSRC2 = 0x18
PACKET_LEN = 0x1C
FSSM_RSRC2 = 0x138
FSSM_NUMTHREADS = 0x13C
FSSM_MIN_LEN = FSSM_NUMTHREADS + 12
PSV0_NUMTHREADS = 4 + 36
PSV0_INFO_WITH_NUMTHREADS = 48
COMPUTE_KIND = 5
CS_NAME = re.compile(rb"(^|:)CS_")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
RSRC2_FIELDS = (("SCRATCH_EN", 0, 1), ("USER_SGPR", 1, 5), ("TRAP_PRESENT", 6, 1), ("TGID_X_EN", 7, 1),
                ("TGID_Y_EN", 8, 1), ("TGID_Z_EN", 9, 1), ("TG_SIZE_EN", 10, 1), ("TIDIG_COMP_CNT", 11, 2),
                ("EXCP_EN_MSB", 13, 2), ("LDS_SIZE", 15, 9), ("EXCP_EN", 24, 7))

ComputeEntry = collections.namedtuple("ComputeEntry", "index key packet meta program cs_meta")


class PackError(Exception):
    pass


def fail(msg):
    sys.stderr.write("%s %s\n" % (ERR_PREFIX, msg))
    sys.exit(2)


def inflate_stream(mm, pos, end):
    d = zlib.decompressobj()
    out = []
    fed = pos
    while not d.eof:
        if fed >= end:
            raise PackError("zlib stream at 0x%x runs past the end of the file" % pos)
        step = min(FEED, end - fed)
        try:
            out.append(d.decompress(mm[fed:fed + step]))
        except zlib.error as e:
            raise PackError("zlib stream at 0x%x is corrupt: %s" % (pos, e))
        fed += step
    return b"".join(out), fed - len(d.unused_data)


def expected_size(h):
    return (HEADER_LEN + h["graphics"] * GRAPHICS_ENTRY_LEN + h["compute"] * COMPUTE_ENTRY_LEN
            + (h["blobs"] + h["programs"]) * TABLE_ENTRY_LEN + h["blob_bytes"] + h["program_bytes"])


def parse_header(data):
    if len(data) < HEADER_LEN or data[:4] != MAGIC:
        raise PackError("no shader pack magic %r at the first zlib stream" % MAGIC)
    graphics, compute, blobs, programs, blob_bytes, program_bytes = struct.unpack_from("<6I", data, 0x50)
    try:
        driver_build = data[0x04:0x24].split(b"\0")[0].decode("ascii")
        compiler = data[0x24:0x48].split(b"\0")[0].decode("ascii")
    except UnicodeDecodeError:
        raise PackError("shader pack header strings are not ASCII")
    return {
        "driver_build": driver_build,
        "compiler": compiler,
        "fingerprint": "0x%016x" % struct.unpack_from("<Q", data, 0x48)[0],
        "graphics": graphics, "compute": compute, "blobs": blobs, "programs": programs,
        "blob_bytes": blob_bytes, "program_bytes": program_bytes,
    }


def read_pack(mm, start):
    pos = mm.find(ZLIB_HEAD, start)
    if pos < 0:
        raise PackError("no zlib stream after the last shader record at 0x%x" % start)
    first = pos
    parts = []
    streams = 0
    size = 0
    want = None
    while True:
        data, pos = inflate_stream(mm, pos, len(mm))
        parts.append(data)
        streams += 1
        size += len(data)
        if want is None:
            want = expected_size(parse_header(data))
        if size >= want:
            break
        nxt = mm.find(ZLIB_HEAD, pos)
        if nxt < 0:
            raise PackError("pack ends after %d of %d bytes" % (size, want))
        if mm[pos:nxt].count(0) != nxt - pos:
            raise PackError("non-zero padding between zlib streams at 0x%x" % pos)
        pos = nxt
    if size != want:
        raise PackError("inflated %d bytes, header sizes add up to %d" % (size, want))
    return b"".join(parts), {"first_stream": first, "end": pos, "streams": streams}


class Pack:
    def __init__(self, data):
        self.data = data
        self.header = h = parse_header(data)
        self.graphics_at = HEADER_LEN
        self.compute_at = self.graphics_at + h["graphics"] * GRAPHICS_ENTRY_LEN
        self.blob_table_at = self.compute_at + h["compute"] * COMPUTE_ENTRY_LEN
        self.program_table_at = self.blob_table_at + h["blobs"] * TABLE_ENTRY_LEN
        self.blob_data_at = self.program_table_at + h["programs"] * TABLE_ENTRY_LEN
        self.program_data_at = self.blob_data_at + h["blob_bytes"]
        self.blob_table = self._table(self.blob_table_at, h["blobs"], h["blob_bytes"], "blob")
        self.program_table = self._table(self.program_table_at, h["programs"], h["program_bytes"], "program")
        self.compute = []
        for i in range(h["compute"]):
            key, packet, meta, program, cs_meta = struct.unpack_from("<8sIIII", data, self.compute_at + i * COMPUTE_ENTRY_LEN)
            for kind, idx, limit in (("packet", packet, h["blobs"]), ("meta", meta, h["blobs"]),
                                     ("program", program, h["programs"]), ("cs_meta", cs_meta, h["blobs"])):
                if idx >= limit:
                    raise PackError("compute entry %d: %s index %d out of %d" % (i, kind, idx, limit))
            self.compute.append(ComputeEntry(i, key, packet, meta, program, cs_meta))

    def _table(self, at, count, limit, kind):
        rows = [struct.unpack_from("<II", self.data, at + i * TABLE_ENTRY_LEN) for i in range(count)]
        for i, (off, size) in enumerate(rows):
            if off + size > limit:
                raise PackError("%s %d: [0x%x, +0x%x) past its data (0x%x)" % (kind, i, off, size, limit))
        return rows

    def blob(self, i):
        off, size = self.blob_table[i]
        return self.data[self.blob_data_at + off:self.blob_data_at + off + size]

    def program(self, i):
        off, size = self.program_table[i]
        return self.data[self.program_data_at + off:self.program_data_at + off + size]


def packet_fields(packet):
    if len(packet) < PACKET_LEN:
        raise PackError("packet blob is %d B, shorter than 0x%x" % (len(packet), PACKET_LEN))
    return {"numthreads": list(struct.unpack_from("<3H", packet, PACKET_NUMTHREADS)),
            "rsrc1": struct.unpack_from("<I", packet, PACKET_RSRC1)[0],
            "rsrc2": struct.unpack_from("<I", packet, PACKET_RSRC2)[0]}


def hex_packet(fields):
    return {"numthreads": fields["numthreads"], "rsrc1": "0x%08x" % fields["rsrc1"], "rsrc2": "0x%08x" % fields["rsrc2"]}


def rsrc2_fields(value):
    return {name: (value >> shift) & ((1 << width) - 1) for name, shift, width in RSRC2_FIELDS}


def record_key(mm, rec):
    _, _, _, code_off, dsize, _ = rec
    tail_at = code_off + dsize - rpf9_shaders.RECORD_TAIL_LEN
    return bytes(mm[tail_at:tail_at + KEY_LEN])


def psv0_numthreads(body):
    for fourcc, off, size in rpf9_shaders.dxbc_chunks(body):
        if fourcc == b"PSV0":
            data = body[off + 8:off + 8 + size]
            if len(data) >= PSV0_NUMTHREADS + 12 and struct.unpack_from("<I", data, 0)[0] >= PSV0_INFO_WITH_NUMTHREADS:
                return list(struct.unpack_from("<3I", data, PSV0_NUMTHREADS))
    return None


def join(mm, records, pack):
    by_key = {}
    for e in pack.compute:
        if e.key in by_key:
            raise PackError("compute key %s appears twice (entries %d, %d)" % (e.key.hex(), by_key[e.key].index, e.index))
        by_key[e.key] = e
    rows = []
    stats = collections.Counter()
    rsrc2_diff = collections.Counter()
    rsrc2_changed = collections.Counter()
    joined = set()
    for rec in records:
        start, name, _, code_off, dsize, usize = rec
        entry = by_key.get(record_key(mm, rec))
        named = bool(CS_NAME.search(name))
        stats["cs_named_records"] += named
        stats["cs_named_in_pack"] += named and entry is not None
        body = rpf9_shaders.inflate_record(mm, code_off, dsize, usize)
        kind, stages = rpf9_shaders.dxil_stages(body)
        if kind != COMPUTE_KIND:
            stats["pack_key_on_non_compute_record"] += entry is not None
            continue
        stats["compute_records"] += 1
        if entry is None:
            stats["compute_records_not_in_pack"] += 1
            continue
        stats["compute_records_in_pack"] += 1
        joined.add(entry.index)
        if not stages or len(stages[0]["fssm"]) < FSSM_MIN_LEN:
            raise PackError("compute record %s at 0x%x has no FSSM of 0x%x B" % (name.decode("latin1"), start, FSSM_MIN_LEN))
        fssm = stages[0]["fssm"]
        rsrc2, nx, ny, nz = struct.unpack_from("<IIII", fssm, FSSM_RSRC2)
        pk = packet_fields(pack.blob(entry.packet))
        psv = psv0_numthreads(body)
        stats["numthreads_packet_eq_fssm"] += pk["numthreads"] == [nx, ny, nz]
        stats["numthreads_packet_eq_psv0"] += pk["numthreads"] == psv
        stats["rsrc2_packet_eq_fssm"] += pk["rsrc2"] == rsrc2
        if pk["rsrc2"] != rsrc2:
            a, b = rsrc2_fields(rsrc2), rsrc2_fields(pk["rsrc2"])
            changed = [f for f in a if a[f] != b[f]]
            rsrc2_diff[",".join("%s %d->%d" % (f, a[f], b[f]) for f in changed)] += 1
            rsrc2_changed.update(changed)
        rows.append({"record_offset": start, "name": name.decode("latin1"),
                     "dxbc_sha256": hashlib.sha256(body).hexdigest(), "pack_index": entry.index,
                     "key": entry.key.hex(), "numthreads": pk["numthreads"], "fssm_numthreads": [nx, ny, nz],
                     "psv0_numthreads": psv, "packet_rsrc1": "0x%08x" % pk["rsrc1"],
                     "packet_rsrc2": "0x%08x" % pk["rsrc2"], "fssm_rsrc2": "0x%08x" % rsrc2})
    pack_only = [e for e in pack.compute if e.index not in joined]
    stats["pack_compute_joined"] = len(joined)
    stats["pack_compute_only"] = len(pack_only)
    return rows, stats, rsrc2_diff, rsrc2_changed, pack_only


def spans(values):
    out = []
    for v in sorted(values):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return ",".join("%d" % a if a == b else "%d..%d" % (a, b) for a, b in out)


def dump_shas(path, name):
    out = []
    with open(os.path.join(path, name)) as fp:
        for n, line in enumerate(fp, 1):
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3 or not SHA256_HEX.fullmatch(cols[2]):
                raise PackError("run dump %s line %d: column 3 is not a sha256" % (name, n))
            out.append(cols[2])
    return out


def read_run_dump(path, pack, rows):
    by_sha = {r["dxbc_sha256"]: r for r in rows}
    cs = dump_shas(path, "calls.tsv")
    ds = dump_shas(path, "deserialize67.tsv")
    indices = [by_sha[s]["pack_index"] if s in by_sha else None for s in cs]
    programs = collections.defaultdict(list)
    for e in pack.compute:
        programs[pack.program(e.program)].append(e.index)
    ds_indices = []
    ambiguous = 0
    for sha in ds:
        code = open(os.path.join(path, "ds67-%s.code" % sha), "rb").read()
        hits = programs.get(code, [])
        ambiguous += len(hits) > 1
        ds_indices.append(hits[0] if len(hits) == 1 else None)
    return {"create_calls": len(cs), "create_in_pack": sum(i is not None for i in indices),
            "create_pack_indices": spans(i for i in indices if i is not None),
            "deserialize_calls": len(ds), "deserialize_code_equal_to_one_pack_program": sum(i is not None for i in ds_indices),
            "deserialize_code_shared_by_several_entries": ambiguous,
            "deserialize_pack_indices": spans(i for i in ds_indices if i is not None)}


def run(args):
    with open(args.rpf, "rb") as fp:
        if os.fstat(fp.fileno()).st_size == 0:
            raise PackError("%s is empty" % args.rpf)
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        records = rpf9_shaders.scan(mm)
        if not records:
            raise PackError("no shader records, so no pack tail")
        records_end = max(r[3] + r[4] for r in records)
        data, where = read_pack(mm, records_end)
        gap = mm[records_end:where["first_stream"]]
        pack = Pack(data)
        rows, stats, rsrc2_diff, rsrc2_changed, pack_only = join(mm, records, pack)
    summary = {
        "records_end": "0x%x" % records_end, "first_stream": "0x%x" % where["first_stream"],
        "gap_before_pack_bytes": len(gap), "gap_before_pack_nonzero_bytes": len(gap) - gap.count(0),
        "pack_end": "0x%x" % where["end"], "streams": where["streams"], "inflated_bytes": len(data),
        "inflated_sha256": hashlib.sha256(data).hexdigest(), "header": pack.header,
        "join": dict(stats), "rsrc2_packet_vs_fssm_differences": rsrc2_diff.most_common(),
        "rsrc2_fields_changed": dict(rsrc2_changed),
        "compute_entries_sharing_program_bytes": len(pack.compute) - len({pack.program(e.program) for e in pack.compute}),
        "pack_only": [{"index": e.index, "key": e.key.hex(), "program_bytes": len(pack.program(e.program)),
                       **hex_packet(packet_fields(pack.blob(e.packet)))} for e in pack_only],
    }
    if args.dump:
        summary["run"] = read_run_dump(args.dump, pack, rows)
    if args.out:
        with open(args.out, "w") as fp:
            json.dump({"summary": summary, "compute": rows}, fp, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rpf")
    ap.add_argument("--dump", help="SK_CS_DUMP directory of a game run (calls.tsv, deserialize67.tsv, ds67-*.code)")
    ap.add_argument("--out", help="write the per-record join as JSON")
    args = ap.parse_args()
    try:
        summary = run(args)
    except (rpf9_shaders.Rpf9Error, PackError) as e:
        fail(str(e))
    except (OSError, ValueError, struct.error, zlib.error) as e:
        fail("%s: %s" % (type(e).__name__, e))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
