"""MTBUF vectors for vectors.py: format coverage against the ISA reference and the emitted HLSL, and the conversion model."""
from fractions import Fraction

import amdgcn
import evaluate as ev
import lift
from evaluate import bits, u32


MTBUF_MEM = [0x00000000, 0xFFFFFFFF, 0x0000FF00, 0x80000000, 0x0000FFFF, 0x7F7FFFFF,
             0x00FFFFFF, 0x3C003C00, 0x00000001, 0xFF800000, 0x0000FFFE, 0x00008000,
             0x00000002, 0x7FFFFFFF, 0x0000F0F0, 0x00FF00FF]


def mtbuf_word(fmt, op, vdst=4, vaddr=0, srsrc=0, offset=0, soffset=0x80):
    w0 = 0xE8081000 + (fmt - 1) * 0x80000 + (op << 16)
    w1 = vaddr | (vdst << 8) | ((srsrc // 4) << 16) | (soffset << 24)
    return [w0, w1]


def ref_unorm(width):
    top = (1 << width) - 1
    return lambda code: 0x3F800000 if code >= top else ev.from_frac(Fraction(code, top))


def ref_snorm(width):
    top = (1 << (width - 1)) - 1
    return lambda code: ev.from_frac(Fraction(max(-top, min(top, code - (1 << width) if code >> (width - 1) else code)), top))


REF_MODEL = {}


def _ref_scaled(width, signed):
    def conv(code):
        value = code - (1 << width) if signed and code >> (width - 1) else code
        return ev.from_frac(Fraction(value))

    return conv


def _ref_int(width, signed):
    def conv(code):
        value = code - (1 << width) if signed and code >> (width - 1) else code
        return u32(value)

    return conv


for _w in (2, 8, 10, 16, 32):
    REF_MODEL[("UNORM", _w)] = ref_unorm(_w)
    REF_MODEL[("SNORM", _w)] = ref_snorm(_w)
    REF_MODEL[("USCALED", _w)] = _ref_scaled(_w, False)
    REF_MODEL[("SSCALED", _w)] = _ref_scaled(_w, True)
    REF_MODEL[("UINT", _w)] = _ref_int(_w, False)
    REF_MODEL[("SINT", _w)] = _ref_int(_w, True)
    REF_MODEL[("FLOAT", _w)] = (lambda code: code) if _w == 32 else ev.f16_to_f32

MTBUF_SWEEP = {2: 1, 8: 1, 10: 1, 16: 257, 32: 0x10000001}


def mtbuf_ops():
    def ins(offset, fmt, name, opcode, size, fields):
        return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)

    def load(offset, words, op, vaddr=0, offset_bytes=0):
        w0, w1 = words
        return ins(offset, "mtbuf", amdgcn.MTBUF_OPS[op], op, 8,
                   {"op": op, "vdst": 4, "vaddr": vaddr, "srsrc": 0, "soffset": w1 >> 24,
                    "idxen": False, "offen": True, "offset": offset_bytes, "fmt": (w0 >> 19) & 0x7F,
                    "glc": False, "dlc": False, "slc": False, "tfe": False})

    def exp_mrt(offset, channels):
        en = tuple(k < channels for k in range(4))
        return ins(offset, "exp", "exp", 0, 8, {"target": 0, "en": en, "done": True,
                                                "compr": False, "vm": True, "src": [4, 5, 6, 7]})

    def end(offset):
        return ins(offset, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})

    saved = ev.mem_word
    rows = []
    try:
        ev.mem_word = lambda a: MTBUF_MEM[((a & 0xFFFFFFFC) >> 2) & 15]
        for fmt in sorted(amdgcn.MTBUF_FORMATS):
            name, widths, numfmt = amdgcn.mtbuf_spec(fmt)
            if not amdgcn.mtbuf_supported(name, widths, numfmt):
                continue
            bad = checked = 0
            for op, (vaddr, offset_bytes) in ((3, (0, 0)), (3, (2, 8)), (1, (2, 0)), (0, (0, 4))):
                words = mtbuf_word(fmt, op, vaddr=vaddr, offset=offset_bytes)
                mov = ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("sgpr", 4)})
                code = [mov, load(4, words, op, vaddr=vaddr, offset_bytes=offset_bytes), exp_mrt(12, op + 1), end(20)]
                try:
                    lifter, ins_list = lift.lift_function(None, "vs", {}, ins=code)
                    text = lifter.render()
                except Exception as e:
                    rows.append((name, "%s: %s" % (type(e).__name__, str(e)[:50])))
                    bad += 1
                    continue
                for lane in range(4):
                    isa = ev.Isa(ins_list, lane).run()
                    hl = ev.render_env(text, lane)
                    for tgt in sorted(set(isa) | set(hl)):
                        for k in range(4):
                            want = isa.get(tgt, [None] * 4)[k]
                            if want is None:
                                continue
                            got = hl.get(tgt, [None] * 4)[k]
                            checked += 1
                            want = ev.bits(want) if isinstance(want, float) else want
                            if not ev.same_bits(want, ev.bits(got) if isinstance(got, float) else got):
                                bad += 1
                                if bad < 2:
                                    rows.append((name, "op%d lane=%d %s.%d isa=%08x hlsl=%08x"
                                                 % (op, lane, tgt, k, want, ev.bits(got) if isinstance(got, float) else (got or 0))))
            rows.append((name, "ok" if not bad else "components=%d mismatch=%d" % (checked, bad)))
    finally:
        ev.mem_word = saved
    return rows


def mtbuf_model():
    pairs = set()
    for fmt in sorted(amdgcn.MTBUF_FORMATS):
        name, widths, numfmt = amdgcn.mtbuf_spec(fmt)
        if amdgcn.mtbuf_supported(name, widths, numfmt):
            for width in widths:
                pairs.add((numfmt, width))
    rows = []
    bad = checked = 0
    for numfmt, width in sorted(pairs):
        ref = REF_MODEL[(numfmt, width)]
        step = MTBUF_SWEEP[width]
        codes = list(range(0, 1 << width, step))
        codes += [0, 1, (1 << width) - 1, 1 << (width - 1), (1 << (width - 1)) - 1]
        for code in codes:
            want = ref(code)
            got = ev.mtb_conv(numfmt, code, width)
            checked += 1
            if not ev.same_bits(want, got):
                bad += 1
                if bad < 4:
                    rows.append(("%s_%d" % (numfmt, width), "code=%d want=%08x got=%08x" % (code, want, got)))
    rows.append(("mtbuf_model", "ok" if not bad else "components=%d mismatch=%d" % (checked, bad)))
    return rows
